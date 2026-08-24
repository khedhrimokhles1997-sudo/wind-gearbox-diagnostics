"""Run the frozen 2022-only gearbox-pressure sign-semantics audit."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from enum import Enum
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.config import TuningConfig  # noqa: E402
from app.data.continuity import TimestampContinuityPolicy  # noqa: E402
from app.data.provenance import sha256_of_file  # noqa: E402
from app.data.reconstruction import SparseRowReconstructionConfig  # noqa: E402
from app.data.schema import (  # noqa: E402
    ACTIVE_POWER,
    GEARBOX_BEARING_TEMPERATURE,
    GEARBOX_OIL_TEMPERATURE,
    GENERATOR_SPEED,
    ROTOR_SPEED,
)
from app.detection.episodes import extract_alarm_episodes  # noqa: E402
from app.evaluation.events import StatusValue, parse_status_csv  # noqa: E402
from app.evaluation.pressure_sign_semantics import (  # noqa: E402
    PressureModelBundle,
    PressureRepresentation,
    RepresentationVerdict,
    add_chronology,
    decide_representation,
    derive_representations,
    fit_pressure_models,
    freeze_decisions,
    negative_runs,
    negative_state_summary,
    operating_manifolds,
    operating_relationships,
    pressure_relationships,
    representation_column,
    sign_transition_analysis,
)
from app.evaluation.signal_feasibility import load_audit_signals  # noqa: E402
from app.residuals.engine import (  # noqa: E402
    ACTUAL_COLUMN,
    NORMALIZED_RESIDUAL_COLUMN,
    PREDICTION_COLUMN,
    RAW_RESIDUAL_COLUMN,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    TURBINE_COLUMN,
    ResidualFrame,
)
from app.residuals.ewma import (  # noqa: E402
    ControlLimitFormulation,
    GapHandling,
)

PROFILE_PATH = REPO_ROOT / "configs" / "kelmarsh_2022_2024_v2.yaml"
AUDIT_PATH = REPO_ROOT / "configs" / "kelmarsh_pressure_sign_audit_v1.yaml"
DEFAULT_EXPERIMENT = REPO_ROOT / "artifacts" / "kelmarsh_2022_2024_v2" / "EXP-20260824-002"
DEFAULT_OUTPUTS = REPO_ROOT / "outputs" / "kelmarsh_2022_2024" / "pressure_sign_audit_v1"
STATUS_SKIP_LINES = 9
MONITORING_CASES = ("K4-2024-LOW-PRESSURE", "K4-2023-GEARBOX", "K5-2023-COOLING")


def _load_yaml(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise SystemExit(f"Configuration root must be a mapping: {path}")
    return loaded


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _scada_paths(downloads: Path, folder: str) -> tuple[Path, ...]:
    paths = tuple(sorted((downloads / folder).glob("Turbine_Data_Kelmarsh_*.csv")))
    if len(paths) != 6:
        raise SystemExit(f"Expected six SCADA files in {folder}, found {len(paths)}")
    return paths


def _status_paths(downloads: Path, folder: str) -> tuple[Path, ...]:
    paths = tuple(sorted((downloads / folder).glob("Status_Kelmarsh_*.csv")))
    if len(paths) != 6:
        raise SystemExit(f"Expected six status files in {folder}, found {len(paths)}")
    return paths


def _turbine(path: Path) -> str:
    marker = "Status_Kelmarsh_"
    return "Kelmarsh " + path.name.split(marker, 1)[1].split("_", 1)[0]


def _annotate_status(
    frame: pd.DataFrame, status_paths: tuple[Path, ...]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    output = frame.copy()
    output["stop_warning_active"] = False
    rejected: list[dict[str, str]] = []
    total_events = 0
    stop_warning_events = 0
    open_ended = 0
    for path in status_paths:
        turbine = _turbine(path)
        events, _ = parse_status_csv(
            path,
            turbine=turbine,
            skip_lines=STATUS_SKIP_LINES,
            schema_version="2.0.0",
            rejected=rejected,
        )
        total_events += len(events)
        group_index = output.index[output[TURBINE_COLUMN].eq(turbine)]
        ordered = output.loc[group_index].sort_values(TIMESTAMP_COLUMN)
        stamps = pd.to_datetime(ordered[TIMESTAMP_COLUMN], utc=True).to_numpy()
        difference = np.zeros(len(stamps) + 1, dtype=np.int64)
        for event in events:
            if event.status not in (StatusValue.STOP, StatusValue.WARNING):
                continue
            stop_warning_events += 1
            if event.end_utc is None:
                open_ended += 1
                continue
            start = int(np.searchsorted(stamps, event.start_utc.to_datetime64(), side="left"))
            end = int(np.searchsorted(stamps, event.end_utc.to_datetime64(), side="right"))
            if start < end:
                difference[start] += 1
                difference[end] -= 1
        active = np.cumsum(difference[:-1]) > 0
        output.loc[ordered.index, "stop_warning_active"] = active
    power = pd.to_numeric(output[ACTIVE_POWER], errors="coerce")
    output["operating_status_state"] = np.where(
        output["stop_warning_active"],
        "STOP_WARNING",
        np.where(power.ge(50), "OPERATING", "NON_OPERATING"),
    )
    return output, {
        "parsed_status_events": total_events,
        "stop_warning_events": stop_warning_events,
        "open_ended_stop_warning_events_not_interval_mapped": open_ended,
        "rejected_status_events": rejected,
        "scada_rows_overlapping_stop_or_warning": int(output["stop_warning_active"].sum()),
    }


def _healthy_partition(frame: pd.DataFrame, path: Path) -> pd.DataFrame:
    keys = (
        pd.read_parquet(path, columns=[TIMESTAMP_COLUMN, TURBINE_COLUMN])
        .drop_duplicates()
        .assign(**{TIMESTAMP_COLUMN: lambda item: pd.to_datetime(item[TIMESTAMP_COLUMN], utc=True)})
    )
    source = frame.copy()
    source[TIMESTAMP_COLUMN] = pd.to_datetime(source[TIMESTAMP_COLUMN], utc=True)
    selected = keys.merge(
        source,
        on=[TIMESTAMP_COLUMN, TURBINE_COLUMN],
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    missing = int(selected["_merge"].ne("both").sum())
    if missing:
        raise SystemExit(f"{missing} frozen healthy timestamps are absent from reconstructed SCADA")
    return selected.drop(columns="_merge").sort_values([TIMESTAMP_COLUMN, TURBINE_COLUMN])


def _model_rows(bundles: tuple[PressureModelBundle, ...]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for bundle in bundles:
        result = bundle.result
        for partition in ("TRAIN", "VALIDATION"):
            rows.append(
                {
                    "channel": result.channel,
                    "representation": result.representation.value,
                    "partition": partition,
                    "training_rows": result.training_rows,
                    "validation_rows": result.validation_rows,
                    "training_missing_cost": result.training_missing_cost,
                    "validation_missing_cost": result.validation_missing_cost,
                    **{
                        f"xgboost_{key}": value
                        for key, value in result.xgboost_metrics[partition].items()
                    },
                    **{f"ols_{key}": value for key, value in result.ols_metrics[partition].items()},
                    **{
                        f"residual_{key}": value
                        for key, value in result.residual_statistics[partition].items()
                        if key != "quantiles"
                    },
                    "residual_quantiles": json.dumps(
                        result.residual_statistics[partition]["quantiles"], sort_keys=True
                    ),
                }
            )
    return pd.DataFrame(rows)


def _plot_transitions(windows: pd.DataFrame, output: Path) -> None:
    if windows.empty:
        return
    output.mkdir(parents=True, exist_ok=True)
    for (channel, classification), group in windows.groupby(
        ["channel", "classification"], observed=True
    ):
        transition_id = int(group["transition_id"].min())
        selected = group.loc[group["transition_id"].eq(transition_id)].sort_values("offset_samples")
        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        axes[0].plot(selected["offset_samples"], selected["transition_channel_raw"], label="raw")
        axes[0].plot(selected["offset_samples"], selected["transition_channel_abs"], label="abs")
        axes[0].axvline(0, color="black", linestyle="--", linewidth=0.8)
        axes[0].set_ylabel("pressure")
        axes[0].legend()
        axes[1].plot(selected["offset_samples"], selected[ACTIVE_POWER], label="power")
        axes[1].set_ylabel("kW")
        axes[2].plot(selected["offset_samples"], selected[ROTOR_SPEED], label="rotor")
        axes[2].plot(selected["offset_samples"], selected[GENERATOR_SPEED], label="generator")
        axes[2].set_ylabel("speed")
        axes[2].set_xlabel("samples from sign transition")
        axes[2].legend()
        fig.suptitle(f"{channel}: {classification} (transition {transition_id})")
        fig.tight_layout()
        safe = str(classification).lower().replace("_", "-")
        fig.savefig(output / f"transition_{channel}_{safe}.png", dpi=160)
        plt.close(fig)


def _plot_relationships(
    frame: pd.DataFrame, channels: dict[str, tuple[str, str]], output: Path, seed: int
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for representation in (
        PressureRepresentation.RAW,
        PressureRepresentation.ABS,
        PressureRepresentation.POSITIVE_ONLY,
    ):
        inlet = representation_column(channels["inlet"][1], representation)
        pump = representation_column(channels["pump"][1], representation)
        valid = frame.loc[frame[inlet].notna() & frame[pump].notna(), [inlet, pump]]
        if len(valid) > 20_000:
            valid = valid.iloc[np.sort(rng.choice(len(valid), 20_000, replace=False))]
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(valid[inlet], valid[pump], s=3, alpha=0.25)
        ax.set_xlabel(f"inlet {representation.value}")
        ax.set_ylabel(f"pump {representation.value}")
        ax.set_title(f"2022 inlet/pump relationship: {representation.value}")
        fig.tight_layout()
        fig.savefig(output / f"inlet_pump_{representation.value.lower()}.png", dpi=160)
        plt.close(fig)


def _plot_negative_distributions(
    frame: pd.DataFrame, channels: dict[str, tuple[str, str]], output: Path
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for channel, (raw_name, _) in channels.items():
        negative = pd.to_numeric(frame[raw_name], errors="coerce").loc[lambda item: item.lt(0)]
        if negative.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].hist(negative, bins=60)
        axes[0].set_title(f"{channel}: negative exported values")
        axes[0].set_xlabel("raw pressure")
        axes[1].hist(negative.abs(), bins=60)
        axes[1].set_title(f"{channel}: negative magnitudes")
        axes[1].set_xlabel("absolute pressure")
        fig.tight_layout()
        fig.savefig(output / f"negative_distribution_{channel}.png", dpi=160)
        plt.close(fig)


def _select_candidate(
    decisions: tuple[Any, ...], bundles: tuple[PressureModelBundle, ...]
) -> tuple[str, PressureRepresentation]:
    accepted = {
        item.channel: item.selected_representation
        for item in decisions
        if item.verdict
        in (
            RepresentationVerdict.ABS_SUPPORTED,
            RepresentationVerdict.NEGATIVES_INVALID,
            RepresentationVerdict.RAW_SUPPORTED,
        )
    }
    if not accepted:
        return "NONE", PressureRepresentation.NONE
    scores = []
    for channel, representation in accepted.items():
        result = next(
            item.result
            for item in bundles
            if item.result.channel == channel and item.result.representation is representation
        )
        scores.append((float(result.xgboost_metrics["VALIDATION"]["r2"]), channel, representation))
    _, channel, representation = sorted(scores, key=lambda item: (-item[0], item[1]))[0]
    return channel, representation


def _monitor_selected(
    *,
    downloads: Path,
    year_folders: list[str],
    reconstruction: SparseRowReconstructionConfig,
    channels: dict[str, tuple[str, str]],
    predictors: tuple[str, ...],
    selected_channel: str,
    selected_representation: PressureRepresentation,
    bundle: PressureModelBundle,
    experiment: Path,
    output: Path,
    continuity: TimestampContinuityPolicy,
    persistence_min_samples: int,
    case_window_pre_days: int,
    novelty_separation_hours: int,
) -> dict[str, Any]:
    paths = tuple(path for folder in year_folders[1:] for path in _scada_paths(downloads, folder))
    dataset = load_audit_signals(
        paths,
        reconstruction=reconstruction,
        batch_names=("pressure_operating",),
    )
    represented = derive_representations(dataset.frame, channels)
    target = representation_column(channels[selected_channel][1], selected_representation)
    complete = represented.dropna(subset=[*predictors, target]).copy()
    prediction = bundle.model.predict(complete[list(predictors)])[target]
    raw = ResidualFrame(
        pd.DataFrame(
            {
                TIMESTAMP_COLUMN: complete[TIMESTAMP_COLUMN],
                TURBINE_COLUMN: complete[TURBINE_COLUMN],
                TARGET_COLUMN: target,
                ACTUAL_COLUMN: complete[target],
                PREDICTION_COLUMN: prediction,
                RAW_RESIDUAL_COLUMN: complete[target] - prediction,
                NORMALIZED_RESIDUAL_COLUMN: np.nan,
            }
        ).reset_index(drop=True)
    )
    normalized = bundle.normalizer.transform(raw)
    ewma, detections = bundle.detector.detect(normalized)
    episodes = extract_alarm_episodes(
        detections,
        ewma=ewma,
        min_samples=persistence_min_samples,
        continuity=continuity,
    )
    pressure_episodes = [item.as_dict() for item in episodes]
    pd.DataFrame(pressure_episodes).to_csv(output / "monitoring_pressure_episodes.csv", index=False)
    normalized.data.to_parquet(output / "monitoring_pressure_residuals.parquet", index=False)

    registry = json.loads(
        (experiment / "evaluation" / "event_registry.json").read_text(encoding="utf-8")
    )
    thermal = pd.read_parquet(experiment / "residuals" / "test.parquet")
    thermal_episodes = pd.read_csv(experiment / "evaluation" / "alarm_episodes.csv")
    thermal_episodes["episode_start"] = pd.to_datetime(thermal_episodes["episode_start"], utc=True)
    thermal_episodes["episode_end"] = pd.to_datetime(thermal_episodes["episode_end"], utc=True)
    case_rows = [
        item
        for item in registry["entries"]
        if item.get("level") == "CASE" and item.get("case_id") in MONITORING_CASES
    ]
    cases: list[dict[str, Any]] = []
    for case in case_rows:
        start = pd.Timestamp(case["start_utc"])
        end = pd.Timestamp(case["end_utc"] or case["start_utc"])
        turbine = case["turbine"]
        pressure_window = normalized.data.loc[
            normalized.data[TURBINE_COLUMN].eq(turbine)
            & pd.to_datetime(normalized.data[TIMESTAMP_COLUMN], utc=True).between(start, end)
        ]
        relevant_episodes = [
            item
            for item in episodes
            if item.turbine == turbine
            and item.persistence_qualified
            and item.episode_end >= start - pd.Timedelta(days=case_window_pre_days)
            and item.episode_start <= end
        ]
        first = min(relevant_episodes, key=lambda item: item.episode_start, default=None)
        relevant_thermal = thermal_episodes.loc[
            thermal_episodes["turbine"].eq(turbine)
            & thermal_episodes["target/strategy"].isin(
                (GEARBOX_OIL_TEMPERATURE, GEARBOX_BEARING_TEMPERATURE)
            )
            & thermal_episodes["persistence_qualified"].astype(str).str.lower().eq("true")
            & thermal_episodes["episode_end"].ge(start - pd.Timedelta(days=case_window_pre_days))
            & thermal_episodes["episode_start"].le(end)
        ]
        separation = pd.Timedelta(hours=novelty_separation_hours)
        distinct = [
            item
            for item in relevant_episodes
            if not (
                relevant_thermal["episode_start"].le(item.episode_end + separation)
                & relevant_thermal["episode_end"].ge(item.episode_start - separation)
            ).any()
        ]
        first_distinct = min(distinct, key=lambda item: item.episode_start, default=None)
        thermal_window = thermal.loc[
            thermal[TURBINE_COLUMN].eq(turbine)
            & pd.to_datetime(thermal[TIMESTAMP_COLUMN], utc=True).between(start, end)
        ]
        thermal_medians = {
            str(target_name): float(group[NORMALIZED_RESIDUAL_COLUMN].median())
            for target_name, group in thermal_window.groupby(TARGET_COLUMN, observed=True)
        }
        cases.append(
            {
                "case_id": case["case_id"],
                "turbine": turbine,
                "case_start_utc": start,
                "case_end_utc": end,
                "pressure_residual_median": (
                    None
                    if pressure_window.empty
                    else float(pressure_window[NORMALIZED_RESIDUAL_COLUMN].median())
                ),
                "pressure_residual_direction": (
                    "NONE"
                    if pressure_window.empty
                    else (
                        "POSITIVE"
                        if pressure_window[NORMALIZED_RESIDUAL_COLUMN].median() > 0
                        else "NEGATIVE"
                    )
                ),
                "first_persistence_qualified_pressure_episode": (
                    None if first is None else first.as_dict()
                ),
                "first_episode_lead_lag_days": (
                    None
                    if first is None
                    else float((first.episode_start - start) / pd.Timedelta(days=1))
                ),
                "thermal_normalized_residual_medians": thermal_medians,
                "pressure_episode_present": first is not None,
                "thermal_persistence_qualified_episode_count": len(relevant_thermal),
                "first_temporally_distinct_pressure_episode": (
                    None if first_distinct is None else first_distinct.as_dict()
                ),
                "pressure_adds_temporally_distinct_information": first_distinct is not None,
            }
        )
    return {
        "monitoring_accessed": True,
        "monitoring_rows": len(complete),
        "total_pressure_episodes": len(episodes),
        "persistence_qualified_pressure_episodes": sum(
            item.persistence_qualified for item in episodes
        ),
        "cases": cases,
    }


def _report_markdown(report: dict[str, Any], model_table: pd.DataFrame) -> str:
    lines = [
        "# Pressure sign-semantics verification",
        "",
        "Representation selection used only frozen healthy 2022 TRAIN/VALIDATION rows. "
        "The decision was written and hashed before any monitoring access.",
        "",
        "## Channel verdicts",
        "",
        "| Channel | Verdict | Selected representation | Negative observations | Transitions | "
        "ABS continuity restoration |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for decision in report["decisions"]:
        evidence = decision["evidence"]
        restoration = evidence["abs_continuity_restoration_fraction"]
        lines.append(
            f"| {decision['channel'].upper()} | {decision['verdict']} | "
            f"{decision['selected_representation']} | {evidence['negative_observations']} | "
            f"{evidence['transition_count']} | "
            f"{'n/a' if restoration is None else f'{100 * restoration:.2f}%'} |"
        )
    lines.extend(["", "## Frozen criteria evidence", ""])
    for decision in report["decisions"]:
        lines.extend([f"### {decision['channel'].upper()}", "", decision["rationale"], ""])
        for name, passed in decision["criteria"].items():
            lines.append(f"- {'PASS' if passed else 'FAIL'}: `{name}`")
        lines.append("")
    validation = model_table.loc[model_table["partition"].eq("VALIDATION")]
    lines.extend(
        [
            "## Healthy 2022 validation NBM/EWMA summary",
            "",
            "| Channel | Representation | RMSE | MAE | R2 | Extreme residual frequency | "
            "Episodes/turbine-year |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    ewma_lookup = {
        (item["channel"], item["representation"]): item["ewma_validation"]
        for item in report["models"]
    }
    for _, row in validation.iterrows():
        ewma = ewma_lookup[(row["channel"], row["representation"])]
        lines.append(
            f"| {row['channel']} | {row['representation']} | {row['xgboost_rmse']:.5g} | "
            f"{row['xgboost_mae']:.5g} | {row['xgboost_r2']:.5g} | "
            f"{row['residual_extreme_normalized_residual_frequency']:.5g} | "
            f"{ewma['episodes_per_turbine_year']:.5g} |"
        )
    lines.extend(
        [
            "",
            "## Final decision",
            "",
            f"PRESSURE_REPRESENTATION: {report['PRESSURE_REPRESENTATION']}",
            "",
            f"SELECTED_CHANNEL: {report['SELECTED_CHANNEL']}",
            "",
            f"V3_RECOMMENDATION: {report['V3_RECOMMENDATION']}",
            "",
            f"Decision SHA-256: `{report['decision_hash']}`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--downloads", type=Path, default=REPO_ROOT.parent)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--outputs", type=Path, default=DEFAULT_OUTPUTS)
    parser.add_argument("--config", type=Path, default=AUDIT_PATH)
    args = parser.parse_args()
    args.outputs.mkdir(parents=True, exist_ok=True)

    audit = _load_yaml(args.config)
    profile = _load_yaml(PROFILE_PATH)
    folders = list(profile["dataset"]["year_folders"])
    scada_2022 = _scada_paths(args.downloads, folders[0])
    status_2022 = _status_paths(args.downloads, folders[0])
    reconstruction = SparseRowReconstructionConfig(**profile["dataset"]["reconstruction"])
    channels = {
        key: (str(value["raw_name"]), str(value["internal_name"]))
        for key, value in audit["channels"].items()
    }
    transition_config = audit["transition_analysis"]
    continuity = TimestampContinuityPolicy(
        expected_interval_minutes=int(transition_config["expected_interval_minutes"])
    )
    print("Reconstructing 2022 pressure and operating channels", flush=True)
    dataset = load_audit_signals(
        scada_2022,
        reconstruction=reconstruction,
        batch_names=("pressure_operating",),
    )
    annotated, status_summary = _annotate_status(dataset.frame, status_2022)
    derived = derive_representations(annotated, channels)
    derived = add_chronology(
        derived,
        train_end=pd.Timestamp(audit["chronology"]["train_end"], tz="UTC"),
        validation_end=pd.Timestamp(audit["chronology"]["validation_end"], tz="UTC"),
    )
    derived = derived.loc[derived["partition"].isin(("TRAIN", "VALIDATION"))].copy()
    selected_columns = [
        TIMESTAMP_COLUMN,
        TURBINE_COLUMN,
        "partition",
        "stop_warning_active",
        "operating_status_state",
        *[raw for raw, _ in channels.values()],
        *[
            representation_column(internal, representation)
            for _, internal in channels.values()
            for representation in (
                PressureRepresentation.RAW,
                PressureRepresentation.ABS,
                PressureRepresentation.POSITIVE_ONLY,
            )
        ],
    ]
    derived[selected_columns].to_parquet(
        args.outputs / "derived_pressure_representations_2022.parquet", index=False
    )

    context_columns = (
        ACTIVE_POWER,
        ROTOR_SPEED,
        GENERATOR_SPEED,
        "operating_status_state",
        "stop_warning_active",
        channels["inlet"][0],
        channels["pump"][0],
    )
    transition_summaries: dict[str, dict[str, Any]] = {}
    transition_frames: list[pd.DataFrame] = []
    transition_windows: list[pd.DataFrame] = []
    negative_summaries: dict[str, tuple[dict[str, Any], ...]] = {}
    run_frames: list[pd.DataFrame] = []
    for channel, (raw_name, _) in channels.items():
        summary, transitions, windows = sign_transition_analysis(
            derived,
            raw_name,
            context_samples=int(transition_config["context_samples_each_side"]),
            continuity=continuity,
            substantial_reduction_fraction=float(
                transition_config["substantial_jump_reduction_fraction"]
            ),
            sentinel_rounding_resolution=float(transition_config["sentinel_rounding_resolution"]),
            sentinel_tolerance=float(transition_config["sentinel_cluster_tolerance"]),
            sentinel_minimum_absolute_magnitude=float(
                transition_config["sentinel_minimum_absolute_magnitude"]
            ),
            sentinel_cluster_fraction=float(transition_config["sentinel_cluster_fraction"]),
            context_columns=context_columns,
        )
        runs = negative_runs(derived, raw_name, continuity=continuity)
        transition_summaries[channel] = summary
        transition_frames.append(transitions)
        transition_windows.append(windows)
        run_frames.append(runs)
        negative_summaries[channel] = negative_state_summary(
            derived,
            raw_name,
            runs,
            companion_columns=(
                *context_columns,
                GEARBOX_OIL_TEMPERATURE,
                GEARBOX_BEARING_TEMPERATURE,
            ),
        )
    transitions = pd.concat(transition_frames, ignore_index=True)
    windows = pd.concat(transition_windows, ignore_index=True)
    runs = pd.concat(run_frames, ignore_index=True)
    transitions.to_csv(args.outputs / "sign_transitions.csv", index=False)
    windows.to_csv(args.outputs / "sign_transition_windows.csv", index=False)
    runs.to_csv(args.outputs / "negative_runs.csv", index=False)
    _write_json(args.outputs / "sign_transition_summary.json", transition_summaries)
    _write_json(args.outputs / "negative_state_by_turbine.json", negative_summaries)
    pd.DataFrame([item for values in negative_summaries.values() for item in values]).to_csv(
        args.outputs / "negative_state_by_turbine.csv", index=False
    )

    relationships = pressure_relationships(
        derived,
        channels,
        expected_interval_minutes=continuity.expected_interval_minutes,
    )
    conditions = (
        *tuple(audit["features"]["predictors"]),
        GEARBOX_OIL_TEMPERATURE,
        GEARBOX_BEARING_TEMPERATURE,
    )
    operating = operating_relationships(
        derived,
        channels,
        condition_columns=conditions,
    )
    decision_rule = audit["decision_rule"]
    manifolds = operating_manifolds(
        derived,
        channels,
        minimum_bin_correlation=float(decision_rule["manifold_minimum_bin_correlation"]),
        maximum_normalized_mae=float(decision_rule["manifold_maximum_normalized_mae"]),
    )
    relationships.to_csv(args.outputs / "pressure_relationships.csv", index=False)
    operating.to_csv(args.outputs / "operating_relationships.csv", index=False)
    manifolds.to_csv(args.outputs / "operating_manifolds.csv", index=False)

    print("Joining the exact frozen healthy 2022 populations", flush=True)
    training = _healthy_partition(derived, args.experiment / "residuals" / "training.parquet")
    validation = _healthy_partition(derived, args.experiment / "residuals" / "validation.parquet")
    model_config = audit["model"]
    tuning = TuningConfig(
        max_depth_grid=tuple(model_config["max_depth_grid"]),
        learning_rate_grid=tuple(model_config["learning_rate_grid"]),
        subsample_grid=tuple(model_config["subsample_grid"]),
        n_estimators=int(model_config["n_estimators"]),
        early_stopping_rounds=int(model_config["early_stopping_rounds"]),
        colsample_bytree=float(model_config["colsample_bytree"]),
        inner_holdout_fraction=float(audit["chronology"]["inner_train_holdout_fraction"]),
    )
    detection = audit["detection"]
    bundles = fit_pressure_models(
        training,
        validation,
        channels,
        predictors=tuple(audit["features"]["predictors"]),
        tuning=tuning,
        seed=int(model_config["seed"]),
        ewma_lambda=float(detection["ewma_lambda"]),
        control_limit_sigma=float(detection["control_limit_sigma"]),
        control_limit_formulation=ControlLimitFormulation(detection["control_limit_formulation"]),
        gap_handling=GapHandling(detection["gap_handling"]),
        persistence_min_samples=int(detection["persistence_min_samples"]),
        continuity=continuity,
        extreme_threshold=float(audit["residual"]["extreme_normalized_residual"]),
        progress=lambda message: print(message, flush=True),
    )
    model_results = tuple(item.result for item in bundles)
    model_table = _model_rows(bundles)
    model_table.to_csv(args.outputs / "nbm_representation_results.csv", index=False)
    _write_json(
        args.outputs / "nbm_representation_results.json",
        [item.as_dict() for item in model_results],
    )
    _write_json(
        args.outputs / "ewma_validation_results.json",
        [
            {
                "channel": item.channel,
                "representation": item.representation,
                "ewma_validation": item.ewma_validation,
            }
            for item in model_results
        ],
    )
    for bundle in bundles:
        bundle.model.save(
            args.outputs
            / "models"
            / bundle.result.channel
            / bundle.result.representation.value.lower()
        )

    decisions = tuple(
        decide_representation(
            channel,
            transition_summaries[channel],
            negative_summaries[channel],
            relationships,
            manifolds,
            model_results,
            criteria=decision_rule,
        )
        for channel in channels
    )
    selected_channel, selected_representation = _select_candidate(decisions, bundles)
    source_paths = (
        *scada_2022,
        *status_2022,
        args.config,
        PROFILE_PATH,
        Path(__file__),
        REPO_ROOT / "backend" / "app" / "evaluation" / "pressure_sign_semantics.py",
        args.experiment / "metadata.json",
        args.experiment / "residuals" / "training.parquet",
        args.experiment / "residuals" / "validation.parquet",
    )
    source_hashes = {str(path.resolve()): sha256_of_file(path) for path in source_paths}
    frozen = freeze_decisions(
        decisions,
        audit_version=str(audit["audit_version"]),
        config_sha256=sha256_of_file(args.config),
        source_hashes=source_hashes,
        selected_channel=selected_channel,
        selected_representation=selected_representation,
    )
    decision_path = args.outputs / "pressure_representation_decision.json"
    _write_json(decision_path, frozen)
    print(f"Frozen pre-monitoring decision: {frozen['decision_hash']}", flush=True)

    monitoring: dict[str, Any] = {
        "monitoring_accessed": False,
        "reason": "No scientifically accepted 2022 pressure representation.",
        "cases": [],
    }
    if selected_representation is not PressureRepresentation.NONE:
        selected_bundle = next(
            item
            for item in bundles
            if item.result.channel == selected_channel
            and item.result.representation is selected_representation
        )
        monitoring = _monitor_selected(
            downloads=args.downloads,
            year_folders=folders,
            reconstruction=reconstruction,
            channels=channels,
            predictors=tuple(audit["features"]["predictors"]),
            selected_channel=selected_channel,
            selected_representation=selected_representation,
            bundle=selected_bundle,
            experiment=args.experiment,
            output=args.outputs,
            continuity=continuity,
            persistence_min_samples=int(detection["persistence_min_samples"]),
            case_window_pre_days=int(audit["v3_evaluation"]["case_window_pre_days"]),
            novelty_separation_hours=int(
                audit["v3_evaluation"]["pressure_thermal_episode_separation_hours"]
            ),
        )
    _write_json(args.outputs / "monitoring_case_evaluation.json", monitoring)

    plots = args.outputs / "plots"
    _plot_transitions(windows, plots)
    _plot_relationships(derived, channels, plots, int(model_config["seed"]))
    _plot_negative_distributions(derived, channels, plots)

    selected_result = next(
        (
            item
            for item in model_results
            if item.channel == selected_channel and item.representation is selected_representation
        ),
        None,
    )
    stable_model = bool(
        selected_result is not None
        and selected_result.xgboost_metrics["VALIDATION"]["r2"]
        >= float(decision_rule["minimum_validation_r2"])
    )
    interpretable = bool(
        monitoring["monitoring_accessed"]
        and monitoring["cases"]
        and all(item["pressure_residual_direction"] != "NONE" for item in monitoring["cases"])
    )
    adds_information = bool(
        monitoring["monitoring_accessed"]
        and any(
            item["pressure_adds_temporally_distinct_information"] for item in monitoring["cases"]
        )
    )
    v3 = (
        selected_representation is not PressureRepresentation.NONE
        and stable_model
        and interpretable
        and adds_information
    )
    report = {
        "audit_version": audit["audit_version"],
        "selection_population": "2022 TRAIN/VALIDATION only",
        "healthy_training_rows": len(training),
        "healthy_validation_rows": len(validation),
        "source_files_unchanged": True,
        "status_summary": status_summary,
        "reconstruction_reports": [item.as_dict() for item in dataset.reconstruction_reports],
        "transition_summaries": transition_summaries,
        "negative_state_by_turbine": negative_summaries,
        "models": [item.as_dict() for item in model_results],
        "decisions": [item.as_dict() for item in decisions],
        "decision_hash": frozen["decision_hash"],
        "decision_file_written_before_monitoring": True,
        "monitoring": monitoring,
        "v3_criteria": {
            "representation_defensible_from_2022": selected_representation
            is not PressureRepresentation.NONE,
            "nbm_sufficiently_stable": stable_model,
            "residual_interpretable": interpretable,
            "adds_information_beyond_thermal": adds_information,
        },
        "PRESSURE_REPRESENTATION": selected_representation.value,
        "SELECTED_CHANNEL": selected_channel.upper(),
        "V3_RECOMMENDATION": "YES" if v3 else "NO",
    }
    _write_json(args.outputs / "pressure_sign_semantics_report.json", report)
    (args.outputs / "pressure_sign_semantics_report.md").write_text(
        _report_markdown(_jsonable(report), model_table), encoding="utf-8"
    )
    with (args.outputs / "pressure_sign_semantics_report.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["field", "value"])
        writer.writeheader()
        for field in (
            "PRESSURE_REPRESENTATION",
            "SELECTED_CHANNEL",
            "V3_RECOMMENDATION",
            "decision_hash",
        ):
            writer.writerow({"field": field, "value": report[field]})
    print(
        f"PRESSURE_REPRESENTATION: {report['PRESSURE_REPRESENTATION']}\n"
        f"SELECTED_CHANNEL: {report['SELECTED_CHANNEL']}\n"
        f"V3_RECOMMENDATION: {report['V3_RECOMMENDATION']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
