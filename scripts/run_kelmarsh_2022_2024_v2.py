"""Execute the frozen 2022-2024 two-thermal-target Kelmarsh study."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.config import (  # noqa: E402
    AppConfig,
    DetectionConfig,
    EvaluationConfig,
    HealthyStateConfig,
    ModelConfig,
    NormalizationMethod,
    ResidualConfig,
    ThresholdStatsSource,
    TuningConfig,
)
from app.data.continuity import TimestampContinuityPolicy  # noqa: E402
from app.data.guards import FeatureConfig  # noqa: E402
from app.data.healthy_state import (  # noqa: E402
    ExclusionWindow,
    deduplicate_exclusion_windows,
)
from app.data.mapping import load_mapping  # noqa: E402
from app.data.provenance import sha256_of_file  # noqa: E402
from app.data.reconstruction import SparseRowReconstructionConfig  # noqa: E402
from app.data.schema import VariableRole, kelmarsh_v2_schema  # noqa: E402
from app.data.splitting import ExperimentFlags, SplitSpec, SplitStrategy  # noqa: E402
from app.data.target_quality import write_target_quality_reports  # noqa: E402
from app.detection.episodes import (  # noqa: E402
    AlarmEpisode,
    extract_alarm_episodes,
    extract_state_episodes,
)
from app.detection.matched_fpr import (  # noqa: E402
    ObservationBasis,
    TwoTargetMonitoringPipeline,
    TwoTargetStrategy,
)
from app.evaluation.event_plots import write_multi_event_figures  # noqa: E402
from app.evaluation.event_registry import (  # noqa: E402
    EventRegistry,
    build_event_registry,
    load_event_selection_profile,
    write_event_registry,
)
from app.evaluation.events import StatusValue, parse_status_csv  # noqa: E402
from app.evaluation.false_alarm import (  # noqa: E402
    evaluate_common_burden_false_alarms,
    write_false_alarm_summary,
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
from app.experiments.runner import (  # noqa: E402
    PipelineInputs,
    PipelineResult,
    assert_reproducible_code_state,
    run_experiment,
)
from app.experiments.store import ArtifactStore  # noqa: E402
from app.fmea.knowledge_base import (  # noqa: E402
    FmeaKnowledgeBase,
    default_ruleset_path,
)

PROFILE_PATH = REPO_ROOT / "configs" / "kelmarsh_2022_2024_v2.yaml"
MAPPING_PATH = REPO_ROOT / "configs" / "kelmarsh_scada_2022_2024_v2.yaml"
EVENT_SELECTION_PATH = REPO_ROOT / "configs" / "kelmarsh_2022_2024_event_selection_v1.yaml"
STATUS_SKIP_LINES = 9


def _load_profile() -> dict[str, Any]:
    loaded = yaml.safe_load(PROFILE_PATH.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise SystemExit("V2 profile root must be a mapping")
    return loaded


def _scada_paths(downloads: Path, profile: dict[str, Any]) -> tuple[Path, ...]:
    folders = [downloads / name for name in profile["dataset"]["year_folders"]]
    paths = tuple(
        sorted(path for folder in folders for path in folder.glob("Turbine_Data_Kelmarsh_*.csv"))
    )
    if len(paths) != 18:
        raise SystemExit(f"Expected 18 V2 turbine-data files, found {len(paths)}")
    return paths


def _status_paths(downloads: Path, profile: dict[str, Any]) -> tuple[Path, ...]:
    folders = [downloads / name for name in profile["dataset"]["year_folders"]]
    paths = tuple(
        sorted(path for folder in folders for path in folder.glob("Status_Kelmarsh_*.csv"))
    )
    if len(paths) != 18:
        raise SystemExit(f"Expected 18 V2 status files, found {len(paths)}")
    return paths


def _turbine(path: Path) -> str:
    return "Kelmarsh " + path.name.split("Status_Kelmarsh_")[1].split("_")[0]


def _status_and_registry_windows(
    status_paths: tuple[Path, ...],
    registry: EventRegistry,
) -> tuple[
    tuple[ExclusionWindow, ...],
    tuple[ExclusionWindow, ...],
    tuple[ExclusionWindow, ...],
    dict[str, Any],
]:
    alarm_windows: list[ExclusionWindow] = []
    status_rows = 0
    stop_warning_without_end = 0
    rejected: list[dict[str, str]] = []
    for path in status_paths:
        events, _ = parse_status_csv(
            path,
            turbine=_turbine(path),
            skip_lines=STATUS_SKIP_LINES,
            schema_version="2.0.0",
            rejected=rejected,
        )
        status_rows += len(events)
        for event in events:
            if event.status not in (StatusValue.STOP, StatusValue.WARNING):
                continue
            if event.end_utc is None:
                stop_warning_without_end += 1
                continue
            alarm_windows.append(
                ExclusionWindow(
                    event.turbine,
                    event.start_utc,
                    event.end_utc,
                    "alarm_period",
                )
            )

    fault_windows: list[ExclusionWindow] = []
    maintenance_windows: list[ExclusionWindow] = []
    for milestone in registry.milestones:
        if milestone.healthy_reference_exclusion:
            fault_windows.append(
                ExclusionWindow(
                    milestone.turbine,
                    pd.Timestamp(milestone.start_utc),
                    pd.Timestamp(milestone.end_utc or milestone.start_utc),
                    "known_fault_period",
                )
            )
        if milestone.maintenance_comment:
            maintenance_windows.append(
                ExclusionWindow(
                    milestone.turbine,
                    pd.Timestamp(milestone.start_utc),
                    pd.Timestamp(milestone.end_utc or milestone.start_utc),
                    "maintenance_period",
                )
            )

    alarm, alarm_duplicates = deduplicate_exclusion_windows(alarm_windows)
    faults, fault_duplicates = deduplicate_exclusion_windows(fault_windows)
    maintenance, maintenance_duplicates = deduplicate_exclusion_windows(maintenance_windows)
    return (
        faults,
        alarm,
        maintenance,
        {
            "status_rows_parsed": status_rows,
            "status_rows_rejected": len(rejected),
            "stop_warning_without_end": stop_warning_without_end,
            "alarm_windows": len(alarm),
            "registry_fault_windows": len(faults),
            "maintenance_comment_windows": len(maintenance),
            "duplicate_windows_removed": (
                alarm_duplicates + fault_duplicates + maintenance_duplicates
            ),
            "curtailment_supported": True,
            "curtailment_automatically_excluded": False,
            "maintenance_comments_preserved": True,
        },
    )


def _app_config(profile: dict[str, Any]) -> AppConfig:
    healthy = profile["healthy_reference"]
    detection = profile["detection"]
    seeds = profile["seeds"]
    return AppConfig(
        healthy_state=HealthyStateConfig(
            exclude_alarm_periods=True,
            fault_pre_exclusion_days=healthy["pre_event_exclusion_days"],
            maintenance_post_exclusion_days=healthy["post_maintenance_exclusion_days"],
            minimum_active_power_kw=healthy["minimum_active_power_kw"],
        ),
        model=ModelConfig(
            seed=seeds["model"],
            tuning=TuningConfig(
                inner_holdout_fraction=profile["chronology"][
                    "inner_train_holdout_fraction"
                ]
            ),
        ),
        residual=ResidualConfig(
            normalization=NormalizationMethod.MAD,
            threshold_stats_source=ThresholdStatsSource.TRAINING,
        ),
        detection=DetectionConfig(
            ewma_lambda=detection["ewma_lambda"],
            control_limit_sigma=detection["control_limit_sigma"],
            control_limit_formulation=detection["control_limit_formulation"],
            persistence_min_samples=detection["persistence_min_samples"],
            gap_handling=detection["gap_handling"],
            expected_interval_minutes=detection["expected_interval_minutes"],
        ),
        evaluation=EvaluationConfig(
            event_match_window_days=profile["event_association"]["headline_window_days"],
            bootstrap_seed=seeds["bootstrap"],
        ),
    )


def _pipeline_inputs(
    downloads: Path,
    profile: dict[str, Any],
    registry: EventRegistry,
    approved_by: str,
) -> tuple[PipelineInputs, dict[str, Any]]:
    schema = kelmarsh_v2_schema()
    mapping = load_mapping(MAPPING_PATH, schema)
    predictors = tuple(
        sorted(
            spec.canonical
            for spec in mapping.columns.values()
            if schema.variable(spec.canonical).role is VariableRole.PREDICTOR
        )
    )
    targets = tuple(
        sorted(
            spec.canonical
            for spec in mapping.columns.values()
            if schema.variable(spec.canonical).role is VariableRole.TARGET
        )
    )
    if predictors != tuple(sorted(profile["features"]["predictors"])):
        raise SystemExit("V2 mapping predictors disagree with the frozen profile")
    if targets != tuple(sorted(profile["features"]["targets"])):
        raise SystemExit("V2 mapping targets disagree with the frozen profile")

    status_paths = _status_paths(downloads, profile)
    faults, alarms, maintenance, status_stats = _status_and_registry_windows(
        status_paths, registry
    )
    chronology = profile["chronology"]
    reconstruction = profile["dataset"]["reconstruction"]
    registry_metadata = {
        "version": registry.registry_version,
        "hash": registry.registry_hash,
        "created_at_utc": registry.created_at_utc.isoformat(),
        "source_hashes": registry.source_hashes,
        "selection_profile": EVENT_SELECTION_PATH.name,
        "selection_profile_sha256": sha256_of_file(EVENT_SELECTION_PATH),
        "inclusion_basis": registry.inclusion_basis,
        "cases": [
            {
                "case_id": case.case_id,
                "case_role": case.case_role,
                "evidence_level": case.evidence_level,
                "confidence": case.confidence,
            }
            for case in registry.cases
        ],
    }
    return (
        PipelineInputs(
            schema=schema,
            mapping=mapping,
            source_paths=_scada_paths(downloads, profile),
            feature=FeatureConfig(predictors=predictors, targets=targets),
            split_spec=SplitSpec(
                strategy=SplitStrategy.EXPLICIT_DATES,
                train_end=date.fromisoformat(str(chronology["train_end"])),
                validation_end=date.fromisoformat(str(chronology["validation_end"])),
            ),
            flags=ExperimentFlags(thesis_official=True),
            cleaning_operations=(
                "drop_unparseable_timestamps",
                "nullify_impossible_target_values",
                "drop_missing_any_target",
                "nullify_impossible_predictor_values",
                "drop_missing_any_predictor",
            ),
            fault_windows=faults,
            alarm_windows=alarms,
            maintenance_windows=maintenance,
            modelling_span=(date(2022, 1, 1), date(2024, 12, 31)),
            seeds={"plotting": profile["seeds"]["plotting"]},
            supplier_note=(
                "Kelmarsh 2022-2024 V2 frozen implementation profile; approved by "
                + approved_by
            ),
            reconstruction=SparseRowReconstructionConfig.model_validate(reconstruction),
            event_registry_metadata=registry_metadata,
            study_protocol=profile,
        ),
        status_stats,
    )


def _multiplier_grid(profile: dict[str, Any]) -> tuple[float, ...]:
    spec = profile["false_alarm"]["multiplier_grid"]
    values: list[float] = []
    current = float(spec["start"])
    while current <= float(spec["stop"]) + 1e-12:
        values.append(round(current, 10))
        step = (
            float(spec["fine_step"])
            if current < float(spec["fine_step_until"])
            else float(spec["coarse_step"])
        )
        current += step
    return tuple(values)


def _v2_pipelines(
    result: PipelineResult,
    targets: tuple[str, str],
    partition: str,
) -> tuple[TwoTargetMonitoringPipeline, TwoTargetMonitoringPipeline]:
    streams = result.ewma_series[partition]
    return (
        TwoTargetMonitoringPipeline(
            streams,
            strategy=TwoTargetStrategy.INDEPENDENT_UNION,
            targets=targets,
        ),
        TwoTargetMonitoringPipeline(
            streams,
            strategy=TwoTargetStrategy.COORDINATED_SAME_DIRECTION,
            targets=targets,
        ),
    )


def _write_alarm_episodes(
    result: PipelineResult,
    pipelines: tuple[TwoTargetMonitoringPipeline, TwoTargetMonitoringPipeline],
    config: AppConfig,
    directory: Path,
) -> tuple[Path, Path, tuple[AlarmEpisode, ...]]:
    continuity = TimestampContinuityPolicy(
        expected_interval_minutes=config.detection.expected_interval_minutes
    )
    episodes: list[AlarmEpisode] = extract_alarm_episodes(
        list(result.detections["test"]),
        ewma=list(result.ewma_series["test"]),
        min_samples=config.detection.persistence_min_samples,
        continuity=continuity,
    )
    for pipeline in pipelines:
        for turbine, states in pipeline.alarm_states(
            config.detection.control_limit_sigma
        ).items():
            episodes.extend(
                extract_state_episodes(
                    turbine=turbine,
                    target_or_strategy=pipeline.name,
                    timestamps=states.index,
                    states=states,
                    min_samples=config.detection.persistence_min_samples,
                    continuity=continuity,
                )
            )
    rows = [episode.as_dict() for episode in episodes]
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / "alarm_episodes.csv"
    json_path = directory / "alarm_episodes.json"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return csv_path, json_path, tuple(episodes)


def _write_data_quality(
    result: PipelineResult,
    status_stats: dict[str, Any],
    directory: Path,
    *,
    auxiliary_quality: tuple[dict[str, Any], ...] = (),
    signal_reconstruction: tuple[dict[str, Any], ...] = (),
) -> tuple[Path, Path]:
    stamps = result.cleaned.frame["timestamp"]
    usable = {
        str(year): int(count)
        for year, count in stamps.dt.year.value_counts().sort_index().items()
    }
    reconstruction = (
        None
        if result.cleaned.reconstruction is None
        else result.cleaned.reconstruction.as_dict()
    )
    payload = {
        "usable_canonical_rows_by_year": usable,
        "reconstruction": reconstruction,
        "target_quality": result.target_quality.as_dict(),
        "validation": result.dataset_report.as_dict(),
        "cleaning": result.cleaning_audit.as_dict(),
        "status": status_stats,
        "split": result.metrics["split"],
        "auxiliary_signal_quality": auxiliary_quality,
        "signal_audit_reconstruction": signal_reconstruction,
    }
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "data_quality_summary.json"
    csv_path = directory / "data_quality_summary.csv"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    rows = [
        {"section": "usable_rows", "dimension": year, "value": count}
        for year, count in usable.items()
    ]
    if reconstruction is not None:
        for item in reconstruction["files"]:
            rows.extend(
                {
                    "section": "reconstruction",
                    "dimension": f"{item['source_file']}:{key}",
                    "value": value,
                }
                for key, value in item.items()
                if key != "conflict_samples"
            )
    rows.extend(
        {"section": "status", "dimension": key, "value": value}
        for key, value in status_stats.items()
    )
    rows.extend(
        {
            "section": "auxiliary_signal_quality",
            "dimension": str(item["exact_raw_name"]),
            "value": json.dumps(item, default=str),
        }
        for item in auxiliary_quality
    )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["section", "dimension", "value"])
        writer.writeheader()
        writer.writerows(rows)
    return csv_path, json_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--downloads", type=Path, required=True)
    parser.add_argument("--approved-by", required=True)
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
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    profile = _load_profile()
    status_paths = _status_paths(args.downloads, profile)
    registry = build_event_registry(
        load_event_selection_profile(EVENT_SELECTION_PATH), status_paths
    )
    write_event_registry(registry, args.outputs)
    inputs, status_stats = _pipeline_inputs(
        args.downloads, profile, registry, args.approved_by
    )
    config = _app_config(profile)
    assert_reproducible_code_state(inputs.schema.schema_version, allow_dirty=args.allow_dirty)
    experiment_id, result = run_experiment(config, inputs, ArtifactStore(args.artifacts))
    experiment_directory = args.artifacts / experiment_id / "evaluation"
    write_event_registry(registry, experiment_directory)
    write_target_quality_reports(result.target_quality, args.outputs)

    targets = tuple(sorted(inputs.feature.targets))
    if len(targets) != 2:
        raise SystemExit("Headline V2 must contain exactly two targets")
    typed_targets = (targets[0], targets[1])
    validation_pipelines = _v2_pipelines(result, typed_targets, "validation")
    monitoring_pipelines = _v2_pipelines(result, typed_targets, "test")
    continuity = TimestampContinuityPolicy(
        expected_interval_minutes=config.detection.expected_interval_minutes
    )
    false_alarm = evaluate_common_burden_false_alarms(
        validation_pipelines,
        multiplier_grid=_multiplier_grid(profile),
        tolerance_fraction=profile["false_alarm"][
            "threshold_matching_tolerance_fraction"
        ],
        persistence_min_samples=config.detection.persistence_min_samples,
        continuity=continuity,
        observation_basis=ObservationBasis.ROW_TIME,
    )
    write_false_alarm_summary(false_alarm, args.outputs)
    write_false_alarm_summary(false_alarm, experiment_directory)
    _, _, monitoring_episodes = _write_alarm_episodes(
        result, monitoring_pipelines, config, args.outputs
    )
    _write_alarm_episodes(result, monitoring_pipelines, config, experiment_directory)

    multi_event = evaluate_multi_event_cases(
        registry,
        result.residuals["test"].data,
        list(monitoring_episodes),
        headline_window_days=profile["event_association"]["headline_window_days"],
        sensitivity_window_days=tuple(
            profile["event_association"]["sensitivity_window_days"]
        ),
        expected_interval_minutes=config.detection.expected_interval_minutes,
    )
    write_multi_event_evaluation(multi_event, args.outputs)
    write_multi_event_evaluation(multi_event, experiment_directory)

    knowledge_base = FmeaKnowledgeBase.load(default_ruleset_path())
    fmea_results = evaluate_fmea_cases(
        registry,
        list(monitoring_episodes),
        knowledge_base,
        association_days=profile["event_association"]["headline_window_days"],
    )
    write_fmea_case_results(fmea_results, args.outputs)
    write_fmea_case_results(fmea_results, experiment_directory)

    write_multi_event_figures(
        registry,
        result.residuals["test"].data,
        result.ewma_series["test"],
        list(monitoring_episodes),
        args.outputs / "plots",
    )
    write_multi_event_figures(
        registry,
        result.residuals["test"].data,
        result.ewma_series["test"],
        list(monitoring_episodes),
        experiment_directory / "plots",
    )

    if inputs.reconstruction is None:
        raise SystemExit("V2 signal audits require the frozen sparse-row reconstruction policy")
    audit_dataset = load_audit_signals(
        _scada_paths(args.downloads, profile),
        reconstruction=inputs.reconstruction,
    )
    pressure_report = audit_pressure_channels(
        audit_dataset,
        registry,
        operating_frame=result.cleaned.frame,
    )
    particle_report = audit_particle_channels(audit_dataset, registry)
    auxiliary_quality = audit_auxiliary_channels(audit_dataset)
    signal_reconstruction = tuple(
        item.as_dict() for item in audit_dataset.reconstruction_reports
    )
    for directory in (args.outputs, experiment_directory):
        write_pressure_report(pressure_report, directory)
        write_particle_report(particle_report, directory)
        write_auxiliary_report(auxiliary_quality, directory)
        _write_data_quality(
            result,
            status_stats,
            directory,
            auxiliary_quality=auxiliary_quality,
            signal_reconstruction=signal_reconstruction,
        )

    summary = {
        "experiment_id": experiment_id,
        "profile_version": profile["profile_version"],
        "registry_version": registry.registry_version,
        "registry_hash": registry.registry_hash,
        "schema_version": inputs.schema.schema_version,
        "mapping_hash": inputs.mapping.mapping_hash,
        "targets": list(inputs.feature.targets),
        "predictors": list(inputs.feature.predictors),
        "independent_cases": len(registry.cases),
        "eligible_detection_cases": len(multi_event.detection_results),
        "pressure_selected_channel": pressure_report.selected_channel,
        "pressure_verdict": pressure_report.verdict.value,
        "v3_activated": False,
        "v3_reason": (
            "Pressure did not pass VALIDATED_FOR_MODEL_TARGET; V3 is forbidden."
            if pressure_report.verdict is not PressureVerdict.VALIDATED_FOR_MODEL_TARGET
            else "V3 requires a separate preregistered implementation and was not run as V2."
        ),
        "fmea_v1_sha256": sha256_of_file(default_ruleset_path()),
        "status": "V2_PIPELINE_COMPLETE",
    }
    (args.outputs / "v2_run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
