"""Resume V2 downstream reports from a persisted experiment without refitting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.data.provenance import sha256_of_file  # noqa: E402
from app.data.reconstruction import SparseRowReconstructionConfig  # noqa: E402
from app.detection.episodes import AlarmEpisode  # noqa: E402
from app.evaluation.event_plots import write_multi_event_figures  # noqa: E402
from app.evaluation.event_registry import (  # noqa: E402
    build_event_registry,
    load_event_selection_profile,
    write_event_registry,
)
from app.evaluation.fmea_cases import (  # noqa: E402
    evaluate_fmea_cases,
    write_fmea_case_results,
)
from app.evaluation.multi_event import (  # noqa: E402
    evaluate_multi_event_cases,
    write_multi_event_evaluation,
)
from app.evaluation.signal_feasibility import (  # noqa: E402
    PressureVerdict,
    audit_auxiliary_channels,
    audit_particle_channels,
    audit_pressure_channels,
    load_audit_signals,
    write_auxiliary_report,
    write_particle_report,
    write_pressure_report,
)
from app.fmea.knowledge_base import (  # noqa: E402
    FmeaKnowledgeBase,
    default_ruleset_path,
)
from app.residuals.ewma import (  # noqa: E402
    ControlLimitFormulation,
    ControlLimitSpec,
    EwmaSeries,
)

PROFILE_PATH = REPO_ROOT / "configs" / "kelmarsh_2022_2024_v2.yaml"
SELECTION_PATH = REPO_ROOT / "configs" / "kelmarsh_2022_2024_event_selection_v1.yaml"


def _profile() -> dict[str, Any]:
    payload = yaml.safe_load(PROFILE_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit("V2 profile root must be a mapping")
    return payload


def _paths(downloads: Path, profile: dict[str, Any], prefix: str) -> tuple[Path, ...]:
    paths = tuple(
        sorted(
            path
            for folder_name in profile["dataset"]["year_folders"]
            for path in (downloads / folder_name).glob(f"{prefix}_Kelmarsh_*.csv")
        )
    )
    if len(paths) != 18:
        raise SystemExit(f"Expected 18 {prefix} files, found {len(paths)}")
    return paths


def _load_episodes(path: Path) -> list[AlarmEpisode]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [
        AlarmEpisode(
            turbine=item["turbine"],
            target_or_strategy=item["target/strategy"],
            direction=int(item["direction"]),
            episode_start=pd.Timestamp(item["episode_start"]),
            episode_end=pd.Timestamp(item["episode_end"]),
            sample_count=int(item["sample_count"]),
            duration_minutes=float(item["duration_minutes"]),
            maximum_ewma=item["maximum_EWMA"],
            mean_ewma=item["mean_EWMA"],
            persistence_qualified=bool(item["persistence_qualified"]),
            gap_terminated=bool(item["gap_terminated"]),
            direction_terminated=bool(item["direction_terminated"]),
        )
        for item in payload
    ]


def _load_ewma(path: Path) -> tuple[EwmaSeries, ...]:
    frame = pd.read_parquet(path)
    streams: list[EwmaSeries] = []
    for (turbine, target), group in frame.groupby(["turbine", "target"], observed=True):
        ordered = group.sort_values("timestamp_utc").reset_index(drop=True)
        formulation = ControlLimitFormulation(str(ordered["limit_formulation"].iloc[0]))
        streams.append(
            EwmaSeries(
                turbine=str(turbine),
                target=str(target),
                timestamps=pd.to_datetime(ordered["timestamp_utc"], utc=True),
                values=ordered["ewma"],
                upper=ordered["upper_control_limit"],
                lower=ordered["lower_control_limit"],
                lam=float(ordered["lambda"].iloc[0]),
                spec=ControlLimitSpec(
                    sigma_multiplier=float(ordered["sigma_multiplier"].iloc[0]),
                    formulation=formulation,
                ),
            )
        )
    return tuple(streams)


def _merge_data_quality(
    source: Path,
    destinations: tuple[Path, ...],
    *,
    auxiliary: tuple[dict[str, Any], ...],
    reconstruction: tuple[dict[str, Any], ...],
) -> None:
    payload = json.loads(source.read_text(encoding="utf-8")) if source.is_file() else {}
    payload["auxiliary_signal_quality"] = auxiliary
    payload["signal_audit_reconstruction"] = reconstruction
    for directory in destinations:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "data_quality_summary.json").write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8"
        )
        rows = [
            {
                "section": "auxiliary_signal_quality",
                "dimension": item["exact_raw_name"],
                "value": json.dumps(item, default=str),
            }
            for item in auxiliary
        ]
        rows.extend(
            {
                "section": "signal_audit_reconstruction",
                "dimension": item["source_file"],
                "value": json.dumps(item, default=str),
            }
            for item in reconstruction
        )
        pd.DataFrame(rows).to_csv(directory / "data_quality_summary.csv", index=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--downloads", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=REPO_ROOT / "artifacts" / "kelmarsh_2022_2024_v2",
    )
    parser.add_argument(
        "--outputs",
        type=Path,
        default=REPO_ROOT / "outputs" / "kelmarsh_2022_2024" / "v2",
    )
    parser.add_argument("--events-only", action="store_true")
    args = parser.parse_args()

    profile = _profile()
    experiment = args.artifacts / args.experiment
    evaluation_directory = experiment / "evaluation"
    residuals = pd.read_parquet(experiment / "residuals" / "test.parquet")
    ewma = _load_ewma(evaluation_directory / "ewma_test.parquet")
    episodes = _load_episodes(args.outputs / "alarm_episodes.json")
    registry = build_event_registry(
        load_event_selection_profile(SELECTION_PATH),
        _paths(args.downloads, profile, "Status"),
    )
    for directory in (args.outputs, evaluation_directory):
        write_event_registry(registry, directory)

    multi_event = evaluate_multi_event_cases(
        registry,
        residuals,
        episodes,
        headline_window_days=profile["event_association"]["headline_window_days"],
        sensitivity_window_days=tuple(profile["event_association"]["sensitivity_window_days"]),
        expected_interval_minutes=profile["dataset"]["expected_interval_minutes"],
    )
    knowledge_base = FmeaKnowledgeBase.load(default_ruleset_path())
    fmea = evaluate_fmea_cases(
        registry,
        episodes,
        knowledge_base,
        association_days=profile["event_association"]["headline_window_days"],
    )
    for directory in (args.outputs, evaluation_directory):
        write_multi_event_evaluation(multi_event, directory)
        write_fmea_case_results(fmea, directory)
        write_multi_event_figures(registry, residuals, ewma, episodes, directory / "plots")

    if args.events_only:
        print(json.dumps({"experiment_id": args.experiment, "status": "EVENTS_REFRESHED"}))
        return 0

    reconstruction = SparseRowReconstructionConfig.model_validate(
        profile["dataset"]["reconstruction"]
    )
    audit_dataset = load_audit_signals(
        _paths(args.downloads, profile, "Turbine_Data"),
        reconstruction=reconstruction,
    )
    pressure = audit_pressure_channels(audit_dataset, registry)
    particle = audit_particle_channels(audit_dataset, registry)
    auxiliary = audit_auxiliary_channels(audit_dataset)
    reconstruction_rows = tuple(item.as_dict() for item in audit_dataset.reconstruction_reports)
    for directory in (args.outputs, evaluation_directory):
        write_pressure_report(pressure, directory)
        write_particle_report(particle, directory)
        write_auxiliary_report(auxiliary, directory)
    _merge_data_quality(
        args.outputs / "data_quality_summary.json",
        (args.outputs, evaluation_directory),
        auxiliary=auxiliary,
        reconstruction=reconstruction_rows,
    )

    summary = {
        "experiment_id": args.experiment,
        "profile_version": profile["profile_version"],
        "registry_version": registry.registry_version,
        "registry_hash": registry.registry_hash,
        "independent_cases": len(registry.cases),
        "eligible_detection_cases": len(multi_event.detection_results),
        "pressure_selected_channel": pressure.selected_channel,
        "pressure_verdict": pressure.verdict.value,
        "v3_activated": False,
        "v3_reason": (
            "Pressure did not pass VALIDATED_FOR_MODEL_TARGET; V3 is forbidden."
            if pressure.verdict is not PressureVerdict.VALIDATED_FOR_MODEL_TARGET
            else "V3 requires a separate preregistered implementation."
        ),
        "fmea_v1_sha256": sha256_of_file(default_ruleset_path()),
        "status": "V2_PIPELINE_AND_POSTPROCESS_COMPLETE",
    }
    (args.outputs / "v2_run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (evaluation_directory / "v2_run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
