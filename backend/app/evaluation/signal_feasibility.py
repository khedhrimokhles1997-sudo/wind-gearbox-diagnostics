"""Engineering/data feasibility audits for optional SCADA context signals.

Pressure, particle and auxiliary channels are reconstructed independently of
event response.  The pressure decision gate rejects unverified units/scaling;
event windows are reported only afterwards as a consistency check.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.data.reconstruction import (
    FileReconstructionReport,
    SparseRowReconstructionConfig,
    reconstruct_sparse_csv,
)
from app.data.schema import (
    ACTIVE_POWER,
    AMBIENT_TEMPERATURE,
    GEARBOX_BEARING_TEMPERATURE,
    GEARBOX_OIL_TEMPERATURE,
    GENERATOR_SPEED,
    NACELLE_TEMPERATURE,
    PITCH_ANGLE,
    ROTOR_SPEED,
    WIND_SPEED,
)
from app.evaluation.event_registry import EventRegistry

TIMESTAMP_RAW = "Date and time"
PRESSURE_CHANNELS = (
    "Gear oil inlet pressure (bar)",
    "Gear oil pump pressure (bar)",
)
PARTICLE_CHANNELS = ("Metal particle count", "Metal particle count counter")
AUXILIARY_CHANNELS = (
    "Gear oil inlet temperature (Â°C)",
    "Front bearing temperature (Â°C)",
    "Gearbox speed (RPM)",
    "Drive train acceleration (mm/ss)",
    "Rotor bearing temp (Â°C)",
    "Generator bearing front temperature (Â°C)",
    "Generator bearing rear temperature (Â°C)",
)
AUDIT_CHANNELS = PRESSURE_CHANNELS + PARTICLE_CHANNELS + AUXILIARY_CHANNELS
OPERATING_RAW_TO_CANONICAL = {
    "Wind speed (m/s)": WIND_SPEED,
    "Power (kW)": ACTIVE_POWER,
    "Rotor speed (RPM)": ROTOR_SPEED,
    "Generator RPM (RPM)": GENERATOR_SPEED,
    "Blade angle (pitch position) A (\N{DEGREE SIGN})": PITCH_ANGLE,
    "Ambient temperature (converter) (\N{DEGREE SIGN}C)": AMBIENT_TEMPERATURE,
    "Nacelle temperature (\N{DEGREE SIGN}C)": NACELLE_TEMPERATURE,
    "Gear oil temperature (\N{DEGREE SIGN}C)": GEARBOX_OIL_TEMPERATURE,
    "Rear bearing temperature (\N{DEGREE SIGN}C)": GEARBOX_BEARING_TEMPERATURE,
}
RECONSTRUCTION_CHANNELS = AUDIT_CHANNELS + tuple(OPERATING_RAW_TO_CANONICAL)
RECONSTRUCTION_BATCHES = (
    ("pressure_operating", PRESSURE_CHANNELS + tuple(OPERATING_RAW_TO_CANONICAL)),
    ("particle", PARTICLE_CHANNELS),
    ("auxiliary", AUXILIARY_CHANNELS),
)
OPERATING_COLUMNS = tuple(OPERATING_RAW_TO_CANONICAL.values())


class PressureClassification(StrEnum):
    PRIMARY_THIRD_RESIDUAL = "PRIMARY_THIRD_RESIDUAL"
    SECONDARY_CONTEXT_SIGNAL = "SECONDARY_CONTEXT_SIGNAL"
    POSSIBLY_USABLE_AFTER_TRANSFORMATION = "POSSIBLY_USABLE_AFTER_TRANSFORMATION"
    NOT_SUITABLE = "NOT_SUITABLE"
    NOT_INTERPRETABLE = "NOT_INTERPRETABLE"


class PressureVerdict(StrEnum):
    VALIDATED_FOR_MODEL_TARGET = "VALIDATED_FOR_MODEL_TARGET"
    POSSIBLY_USABLE_AFTER_TRANSFORMATION = "POSSIBLY_USABLE_AFTER_TRANSFORMATION"
    CONTEXT_ONLY = "CONTEXT_ONLY"
    NOT_INTERPRETABLE = "NOT_INTERPRETABLE"


class ParticleRole(StrEnum):
    CORE_RESIDUAL = "CORE_RESIDUAL"
    SUPPORTING_EVIDENCE = "SUPPORTING_EVIDENCE"
    CONTEXT_ONLY = "CONTEXT_ONLY"
    NOT_INTERPRETABLE = "NOT_INTERPRETABLE"


@dataclass(frozen=True)
class SignalAuditDataset:
    frame: pd.DataFrame
    reconstruction_reports: tuple[FileReconstructionReport, ...]


@dataclass(frozen=True)
class PressureChannelResult:
    exact_raw_name: str
    proposed_internal_name: str
    unit_label: str
    metadata_description: str
    apparent_location: str
    identity_sufficiently_clear: bool
    overall_statistics: dict[str, Any]
    turbine_year_statistics: tuple[dict[str, Any], ...]
    data_quality_findings: dict[str, Any]
    operating_relationships: dict[str, Any]
    event_sanity_checks: tuple[dict[str, Any], ...]
    classification: PressureClassification
    model_target_suitability: str


@dataclass(frozen=True)
class PressureAuditReport:
    channels: tuple[PressureChannelResult, PressureChannelResult]
    cross_channel_comparison: dict[str, Any]
    selected_channel: str
    verdict: PressureVerdict
    selection_rationale: str
    selected_based_on_failure_anomaly: bool = False


@dataclass(frozen=True)
class ParticleAuditReport:
    channel_statistics: tuple[dict[str, Any], ...]
    counter_behaviour: dict[str, Any]
    k4_2023_context: dict[str, Any]
    semantics: str
    negative_value_explanation: str
    recommended_role: ParticleRole


def _turbine_from_path(path: Path) -> str:
    match = re.search(r"Turbine_Data_Kelmarsh_(\d+)_", path.name)
    if match is None:
        raise ValueError(f"Cannot identify turbine from {path.name}")
    return f"Kelmarsh {match.group(1)}"


def _header_signature(value: str) -> str:
    """Normalize only known degree-symbol decoding variants for identity matching."""

    return (
        value.replace("Â°", "<DEG>")
        .replace("Â�", "<DEG>")
        .replace("°", "<DEG>")
        .replace("�", "<DEG>")
    )


def _resolved_audit_headers(path: Path, intended_channels: tuple[str, ...]) -> dict[str, str]:
    try:
        header = pd.read_csv(path, skiprows=9, nrows=0, encoding="utf-8").columns
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot inspect audit headers in {path}") from exc
    available = {str(item).removeprefix("#").lstrip() for item in header}
    resolved: dict[str, str] = {}
    for intended in intended_channels:
        candidates = [
            actual
            for actual in available
            if actual == intended or _header_signature(actual) == _header_signature(intended)
        ]
        if len(candidates) > 1:
            raise ValueError(
                f"Audit signal {intended!r} has {len(candidates)} matching headers in {path.name}"
            )
        if candidates:
            resolved[intended] = candidates[0]
    return resolved


def load_audit_signals(
    paths: tuple[Path, ...],
    *,
    reconstruction: SparseRowReconstructionConfig,
    batch_names: tuple[str, ...] | None = None,
) -> SignalAuditDataset:
    """Reconstruct all audited raw channels without choosing duplicate rows."""

    batches: tuple[tuple[str, tuple[str, ...]], ...] = RECONSTRUCTION_BATCHES
    if batch_names is not None:
        unknown = set(batch_names).difference(name for name, _ in RECONSTRUCTION_BATCHES)
        if unknown:
            raise ValueError(f"Unknown audit reconstruction batches: {sorted(unknown)}")
        batches = tuple(item for item in RECONSTRUCTION_BATCHES if item[0] in batch_names)
    frames: list[pd.DataFrame] = []
    reports: list[FileReconstructionReport] = []
    for path in paths:
        parts: list[pd.DataFrame] = []
        for batch_name, intended_channels in batches:
            resolved = _resolved_audit_headers(path, intended_channels)
            selected = tuple(
                resolved[channel] for channel in intended_channels if channel in resolved
            )
            if not selected:
                continue
            reconstructed = reconstruct_sparse_csv(
                path,
                timestamp_column=TIMESTAMP_RAW,
                selected_columns=selected,
                core_columns=selected,
                encoding="utf-8",
                skip_lines=9,
                header_comment_prefix="#",
                missing_value_tokens=("NaN",),
                config=reconstruction,
            )
            actual_to_intended = {actual: intended for intended, actual in resolved.items()}
            part = reconstructed.frame[[TIMESTAMP_RAW, *selected]].rename(
                columns=actual_to_intended
            )
            part = part.rename(columns=OPERATING_RAW_TO_CANONICAL)
            parts.append(part)
            reports.append(
                replace(
                    reconstructed.report,
                    source_file=f"{reconstructed.report.source_file}::{batch_name}",
                )
            )
        if not parts:
            raise ValueError(f"No audit channels are available in {path.name}")
        frame = parts[0]
        for part in parts[1:]:
            frame = frame.merge(part, on=TIMESTAMP_RAW, how="outer", validate="one_to_one")
        for channel in (*AUDIT_CHANNELS, *OPERATING_COLUMNS):
            if channel not in frame.columns:
                frame[channel] = np.nan
        frame["timestamp"] = pd.to_datetime(
            frame.pop(TIMESTAMP_RAW), utc=True, errors="coerce", format="mixed"
        )
        frame["turbine_id"] = _turbine_from_path(path)
        frame["year"] = frame["timestamp"].dt.year.astype("Int64")
        frames.append(frame)
    return SignalAuditDataset(pd.concat(frames, ignore_index=True), tuple(reports))


def _longest_constant_run(values: pd.Series) -> int:
    values = values.dropna().reset_index(drop=True)
    if values.empty:
        return 0
    groups = values.ne(values.shift()).cumsum()
    return int(values.groupby(groups).size().max())


def _statistics(frame: pd.DataFrame, channel: str) -> dict[str, Any]:
    values = pd.to_numeric(frame[channel], errors="coerce")
    valid = values.dropna()
    quantiles = valid.quantile([0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999])
    ordered = frame.assign(__value=values).sort_values(["turbine_id", "timestamp"])
    differences = ordered.groupby("turbine_id", observed=True)["__value"].diff().dropna()
    difference_mad = (
        float((differences - differences.median()).abs().median()) if len(differences) else 0.0
    )
    jump_threshold = 10.0 * difference_mad
    return {
        "row_count": len(frame),
        "valid_count": len(valid),
        "missing_fraction": float(values.isna().mean()),
        "coverage_start_utc": (
            None if frame["timestamp"].dropna().empty else frame["timestamp"].min().isoformat()
        ),
        "coverage_end_utc": (
            None if frame["timestamp"].dropna().empty else frame["timestamp"].max().isoformat()
        ),
        "minimum": None if valid.empty else float(valid.min()),
        "maximum": None if valid.empty else float(valid.max()),
        "mean": None if valid.empty else float(valid.mean()),
        "median": None if valid.empty else float(valid.median()),
        "standard_deviation": None if valid.empty else float(valid.std()),
        "quantiles": {str(key): float(value) for key, value in quantiles.items()},
        "negative_count": int(valid.lt(0).sum()),
        "zero_count": int(valid.eq(0).sum()),
        "unique_count": int(valid.nunique()),
        "longest_repeated_constant_run": _longest_constant_run(ordered["__value"]),
        "difference_mad": difference_mad,
        "abrupt_jump_count_10_difference_mad": (
            int(differences.abs().gt(jump_threshold).sum()) if jump_threshold > 0 else 0
        ),
        "downward_reset_count_10_difference_mad": (
            int(differences.lt(-jump_threshold).sum()) if jump_threshold > 0 else 0
        ),
    }


def _turbine_year_statistics(frame: pd.DataFrame, channel: str) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    grouped = frame.groupby(["turbine_id", "year"], observed=True, dropna=False)
    for (turbine, year), group in grouped:
        year_value: int | str = "unknown" if str(year) == "<NA>" else int(str(year))
        rows.append({"turbine": str(turbine), "year": year_value, **_statistics(group, channel)})
    return tuple(rows)


def _merge_operating(audit: pd.DataFrame, operating_frame: pd.DataFrame | None) -> pd.DataFrame:
    missing_operating = [column for column in OPERATING_COLUMNS if column not in audit.columns]
    if operating_frame is None or not missing_operating:
        return audit
    available = [column for column in missing_operating if column in operating_frame.columns]
    keys = operating_frame[["timestamp", "turbine_id", *available]].copy()
    keys["timestamp"] = pd.to_datetime(keys["timestamp"], utc=True)
    keys = keys.drop_duplicates(["timestamp", "turbine_id"])
    return audit.merge(keys, on=["timestamp", "turbine_id"], how="left", validate="one_to_one")


def _operating_relationships(frame: pd.DataFrame, channel: str) -> dict[str, Any]:
    values = pd.to_numeric(frame[channel], errors="coerce")
    correlations: dict[str, float | None] = {}
    for column in OPERATING_COLUMNS:
        if column not in frame.columns:
            correlations[column] = None
            continue
        other = pd.to_numeric(frame[column], errors="coerce")
        valid = values.notna() & other.notna()
        correlations[column] = (
            None if valid.sum() < 3 else float(values.loc[valid].corr(other.loc[valid]))
        )
    if ACTIVE_POWER not in frame.columns:
        operating_median = None
        non_operating_median = None
    else:
        power = pd.to_numeric(frame[ACTIVE_POWER], errors="coerce")
        operating_median = values.loc[power.ge(50) & values.notna()].median()
        non_operating_median = values.loc[power.lt(50) & values.notna()].median()
    return {
        "pearson_correlations": correlations,
        "operating_state_proxy": "active_power >= 50 kW",
        "operating_median": (None if pd.isna(operating_median) else float(operating_median)),
        "non_operating_median": (
            None if pd.isna(non_operating_median) else float(non_operating_median)
        ),
    }


def _event_sanity(
    frame: pd.DataFrame, channel: str, registry: EventRegistry
) -> tuple[dict[str, Any], ...]:
    wanted = {"K4-2024-LOW-PRESSURE", "K2-2022-OIL-PUMP"}
    rows: list[dict[str, Any]] = []
    for case in registry.cases:
        if case.case_id not in wanted:
            continue
        onset = pd.Timestamp(case.start_utc)
        onset = onset.tz_localize("UTC") if onset.tzinfo is None else onset.tz_convert("UTC")
        values = pd.to_numeric(frame[channel], errors="coerce")
        mask = (
            (frame["turbine_id"] == case.turbine)
            & frame["timestamp"].between(onset - pd.Timedelta(days=7), onset + pd.Timedelta(days=7))
            & values.notna()
        )
        subset = values.loc[mask]
        rows.append(
            {
                "case_id": case.case_id,
                "window": "onset +/- 7 days",
                "valid_count": len(subset),
                "minimum": None if subset.empty else float(subset.min()),
                "median": None if subset.empty else float(subset.median()),
                "maximum": None if subset.empty else float(subset.max()),
                "selection_role": "post-classification consistency check only",
            }
        )
    return tuple(rows)


def _pressure_classification(stats: dict[str, Any]) -> tuple[PressureClassification, str]:
    valid = int(stats["valid_count"])
    if valid == 0:
        return PressureClassification.NOT_SUITABLE, "No valid observations."
    q999 = float(stats["quantiles"].get("0.999", np.nan))
    minimum = float(stats["minimum"])
    maximum = float(stats["maximum"])
    if minimum < 0 or maximum > 100 or q999 > 100:
        return (
            PressureClassification.NOT_INTERPRETABLE,
            "The raw header says bar, but negative and/or >100-bar values violate the "
            "engineering plausibility screen. No supplied metadata verifies a sentinel, "
            "scale factor or conversion, so transformation would be guesswork.",
        )
    if float(stats["missing_fraction"]) > 0.2 or int(stats["unique_count"]) < 20:
        return (
            PressureClassification.NOT_SUITABLE,
            "Coverage or variation is insufficient for a continuous model target.",
        )
    return (
        PressureClassification.SECONDARY_CONTEXT_SIGNAL,
        "Numerical behaviour is plausible, but the supplied export has no manufacturer "
        "channel dictionary verifying physical location and scaling; target validation "
        "therefore remains incomplete.",
    )


def _cross_channel(frame: pd.DataFrame) -> dict[str, Any]:
    first = pd.to_numeric(frame[PRESSURE_CHANNELS[0]], errors="coerce")
    second = pd.to_numeric(frame[PRESSURE_CHANNELS[1]], errors="coerce")
    valid = first.notna() & second.notna()
    paired = pd.DataFrame({"inlet": first.loc[valid], "pump": second.loc[valid]})
    lagged: dict[str, float | None] = {}
    for lag in (-1, 0, 1):
        shifted = paired["pump"].shift(lag)
        mask = paired["inlet"].notna() & shifted.notna()
        lagged[str(lag)] = (
            None if mask.sum() < 3 else float(paired.loc[mask, "inlet"].corr(shifted.loc[mask]))
        )
    return {
        "paired_count": len(paired),
        "pearson_correlation": (
            None if len(paired) < 3 else float(paired["inlet"].corr(paired["pump"]))
        ),
        "spearman_correlation": (
            None
            if len(paired) < 3
            else float(paired["inlet"].corr(paired["pump"], method="spearman"))
        ),
        "lagged_pump_relative_to_inlet_samples": lagged,
        "physical_ordering_inference": (
            "Not established: names alone cannot verify upstream/downstream location."
        ),
        "redundancy_inference": "Not established while scale/semantics remain unverified.",
    }


def audit_pressure_channels(
    dataset: SignalAuditDataset,
    registry: EventRegistry,
    *,
    operating_frame: pd.DataFrame | None = None,
) -> PressureAuditReport:
    frame = _merge_operating(dataset.frame, operating_frame)
    results: list[PressureChannelResult] = []
    internal_names = ("gear_oil_inlet_pressure", "gear_oil_pump_pressure")
    locations = (
        "Name suggests gearbox-circuit inlet; physical location is not verified.",
        "Name suggests pump/subsystem measurement; physical location is not verified.",
    )
    for channel, internal, location in zip(
        PRESSURE_CHANNELS, internal_names, locations, strict=True
    ):
        stats = _statistics(frame, channel)
        classification, suitability = _pressure_classification(stats)
        results.append(
            PressureChannelResult(
                exact_raw_name=channel,
                proposed_internal_name=internal,
                unit_label="bar (raw column label; scale not verified)",
                metadata_description=(
                    "No manufacturer channel dictionary was supplied; the export metadata "
                    "identifies Senvion MM92 turbines only."
                ),
                apparent_location=location,
                identity_sufficiently_clear=False,
                overall_statistics=stats,
                turbine_year_statistics=_turbine_year_statistics(frame, channel),
                data_quality_findings={
                    "negative_values_present": int(stats["negative_count"]) > 0,
                    "zero_values_present": int(stats["zero_count"]) > 0,
                    "sentinel_or_scaling_finding": (
                        "Extreme values are present, but no repeated code or scale factor is "
                        "asserted without metadata. Sparse reconstruction cannot create a new "
                        "numeric value; it only retains uniquely supported raw values."
                    ),
                    "year_and_turbine_shifts": (
                        "See turbine_year_statistics; shifts are descriptive and do not "
                        "establish a conversion."
                    ),
                },
                operating_relationships=_operating_relationships(frame, channel),
                event_sanity_checks=_event_sanity(frame, channel, registry),
                classification=classification,
                model_target_suitability=suitability,
            )
        )
    decisions = tuple(results)
    if any(
        item.classification is PressureClassification.PRIMARY_THIRD_RESIDUAL for item in decisions
    ):
        selected = next(
            item.exact_raw_name
            for item in decisions
            if item.classification is PressureClassification.PRIMARY_THIRD_RESIDUAL
        )
        verdict = PressureVerdict.VALIDATED_FOR_MODEL_TARGET
    elif all(item.classification is PressureClassification.NOT_INTERPRETABLE for item in decisions):
        selected = "NONE"
        verdict = PressureVerdict.NOT_INTERPRETABLE
    elif any(
        item.classification is PressureClassification.POSSIBLY_USABLE_AFTER_TRANSFORMATION
        for item in decisions
    ):
        selected = "NONE"
        verdict = PressureVerdict.POSSIBLY_USABLE_AFTER_TRANSFORMATION
    else:
        selected = "NONE"
        verdict = PressureVerdict.CONTEXT_ONLY
    rationale = (
        "Neither channel has verified physical semantics and scaling. The event response was "
        "not used for ranking; no guessed transformation is permitted."
        if selected == "NONE"
        else "Selected from physical meaning, verified scale, coverage and model suitability."
    )
    return PressureAuditReport(
        channels=(decisions[0], decisions[1]),
        cross_channel_comparison=_cross_channel(frame),
        selected_channel=selected,
        verdict=verdict,
        selection_rationale=rationale,
    )


def audit_particle_channels(
    dataset: SignalAuditDataset, registry: EventRegistry
) -> ParticleAuditReport:
    frame = dataset.frame
    stats = tuple(
        {"exact_raw_name": channel, **_statistics(frame, channel)} for channel in PARTICLE_CHANNELS
    )
    counter = pd.to_numeric(frame[PARTICLE_CHANNELS[1]], errors="coerce")
    ordered = frame.assign(__counter=counter).sort_values(["turbine_id", "timestamp"])
    differences = ordered.groupby("turbine_id", observed=True)["__counter"].diff().dropna()
    resets = int(differences.lt(0).sum())
    increases = int(differences.gt(0).sum())
    unchanged = int(differences.eq(0).sum())
    case = next((item for item in registry.cases if item.case_id == "K4-2023-GEARBOX"), None)
    if case is None:
        context: dict[str, Any] = {"available": False}
    else:
        onset = pd.Timestamp(case.start_utc)
        onset = onset.tz_localize("UTC") if onset.tzinfo is None else onset.tz_convert("UTC")
        end = pd.Timestamp(case.end_utc or case.start_utc)
        end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
        subset = frame.loc[
            (frame["turbine_id"] == case.turbine)
            & frame["timestamp"].between(onset, end, inclusive="both")
        ]
        context = {
            "available": not subset.empty,
            "case_id": case.case_id,
            "role": "independent contextual/status corroboration only",
            "channel_statistics": {
                channel: _statistics(subset, channel) for channel in PARTICLE_CHANNELS
            },
        }
    count_stats = stats[0]
    counter_stats = stats[1]
    if int(count_stats["negative_count"]) > 0 or int(counter_stats["negative_count"]) > 0:
        role = ParticleRole.NOT_INTERPRETABLE
    elif increases > 0 and resets / max(len(differences), 1) < 0.05:
        role = ParticleRole.SUPPORTING_EVIDENCE
    else:
        role = ParticleRole.CONTEXT_ONLY
    return ParticleAuditReport(
        channel_statistics=stats,
        counter_behaviour={
            "transitions": len(differences),
            "increases": increases,
            "unchanged": unchanged,
            "decreases_or_resets": resets,
            "monotonic_non_decreasing_fraction": (
                None if differences.empty else float(differences.ge(0).mean())
            ),
            "semantics_verified": False,
        },
        k4_2023_context=context,
        semantics=(
            "The raw names distinguish an interval count from a counter, but units, reset "
            "policy and quality-code semantics are not supplied."
        ),
        negative_value_explanation=(
            "Negative values are present in the raw export. No supplied metadata establishes "
            "whether they are sentinels, offsets or corruption, so no explanation or "
            "transformation is asserted."
            if int(count_stats["negative_count"]) + int(counter_stats["negative_count"]) > 0
            else "No negative values observed."
        ),
        recommended_role=role,
    )


def audit_auxiliary_channels(dataset: SignalAuditDataset) -> tuple[dict[str, Any], ...]:
    return tuple(
        {"exact_raw_name": channel, **_statistics(dataset.frame, channel)}
        for channel in AUXILIARY_CHANNELS
    )


def _flatten(prefix: str, value: Any, rows: list[dict[str, Any]]) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(f"{prefix}.{key}" if prefix else str(key), item, rows)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _flatten(f"{prefix}[{index}]", item, rows)
    else:
        rows.append({"metric": prefix, "value": value})


def _write_flat_csv(path: Path, payload: dict[str, Any]) -> None:
    rows: list[dict[str, Any]] = []
    _flatten("", payload, rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerows(rows)


def write_pressure_report(report: PressureAuditReport, directory: Path) -> tuple[Path, Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    payload = asdict(report)
    json_path = directory / "pressure_feasibility_report.json"
    csv_path = directory / "pressure_feasibility_report.csv"
    md_path = directory / "pressure_feasibility_report.md"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    _write_flat_csv(csv_path, payload)
    lines = ["# Oil-pressure feasibility audit", ""]
    for channel in report.channels:
        stats = channel.overall_statistics
        lines.extend(
            [
                f"## {channel.exact_raw_name}",
                "",
                f"- Unit: {channel.unit_label}",
                f"- Valid/missing: {stats['valid_count']:,} / {stats['missing_fraction']:.2%}",
                f"- Observed range: {stats['minimum']} to {stats['maximum']}",
                f"- Classification: `{channel.classification.value}`",
                f"- Suitability: {channel.model_target_suitability}",
                "",
            ]
        )
    lines.extend(
        [
            "## Pressure comparison and decision",
            "",
            f"Selected channel: `{report.selected_channel}`  ",
            f"Verdict: `{report.verdict.value}`  ",
            f"Selected from strongest event anomaly: `{report.selected_based_on_failure_anomaly}`",
            "",
            report.selection_rationale,
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, json_path, md_path


def write_particle_report(report: ParticleAuditReport, directory: Path) -> tuple[Path, Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    payload = asdict(report)
    json_path = directory / "particle_feasibility_report.json"
    csv_path = directory / "particle_feasibility_report.csv"
    md_path = directory / "particle_feasibility_report.md"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    _write_flat_csv(csv_path, payload)
    md_path.write_text(
        "\n".join(
            [
                "# Particle-signal feasibility audit",
                "",
                report.semantics,
                "",
                report.negative_value_explanation,
                "",
                f"Recommended role: `{report.recommended_role.value}`",
                "",
                "K4-2023 use is contextual only; temperature residuals do not diagnose "
                "particle generation.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return csv_path, json_path, md_path


def write_auxiliary_report(rows: tuple[dict[str, Any], ...], directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    payload = {"signals": rows, "role": "descriptive context only; not headline targets"}
    json_path = directory / "auxiliary_signal_quality.json"
    csv_path = directory / "auxiliary_signal_quality.csv"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    _write_flat_csv(csv_path, payload)
    return csv_path, json_path
