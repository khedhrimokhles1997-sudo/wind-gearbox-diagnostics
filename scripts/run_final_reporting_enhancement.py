# ruff: noqa: E501
"""Reporting-only enhancement of the frozen Kelmarsh thesis results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import textwrap
from collections import defaultdict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND = REPO_ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from app.data.continuity import TimestampContinuityPolicy, continuity_breaks  # noqa: E402
from app.data.schema import (  # noqa: E402
    GEARBOX_BEARING_TEMPERATURE,
    GEARBOX_OIL_TEMPERATURE,
)
from app.detection.episodes import (  # noqa: E402
    AlarmEpisode,
    extract_alarm_episodes,
    extract_state_episodes,
)
from app.detection.matched_fpr import (  # noqa: E402
    TwoTargetMonitoringPipeline,
    TwoTargetStrategy,
)
from app.evaluation.event_registry import EventRegistry, RegistryEntry  # noqa: E402
from app.evaluation.final_audit import (  # noqa: E402
    canonical_json_bytes,
    sha256_file,
    verify_hashed_freeze,
    write_hashed_freeze,
)
from app.evaluation.final_reporting import (  # noqa: E402
    CandidateBehaviour,
    WindowMetrics,
    background_availability,
    classify_candidate_behaviour,
    classify_coverage_trend,
    first_episode_lead_time,
    nearest_observation,
    rate_ratio,
    summarize_burden,
    summarize_window,
)
from app.fmea.fuzzy_v2 import FuzzyBounds, evaluate_fuzzy_rules  # noqa: E402
from app.fmea.knowledge_base import FmeaKnowledgeBase, default_ruleset_path  # noqa: E402
from app.residuals.ewma import (  # noqa: E402
    ControlLimitFormulation,
    ControlLimitSpec,
    DetectionSeries,
    EwmaSeries,
)

OIL = GEARBOX_OIL_TEMPERATURE
BEARING = GEARBOX_BEARING_TEMPERATURE
TARGETS = (BEARING, OIL)
RULE_IDS = tuple(f"FMEA-{index:03d}" for index in range(1, 5))
STRATEGIES = tuple(strategy.value for strategy in TwoTargetStrategy)
INDEPENDENT = TwoTargetStrategy.INDEPENDENT_UNION.value
COORDINATED = TwoTargetStrategy.COORDINATED_SAME_DIRECTION.value
CONFIG_PATH = REPO_ROOT / "configs" / "kelmarsh_final_reporting_v1.yaml"
FMEA_PATH = default_ruleset_path()
VERIFY_NAME = "final_reporting_input_verification.json"
SPEC_NAME = "final_reporting_prespecification.md"
PLACEHOLDERS = {"", "nan", "none", "null", "n/a", "na"}
VERDICT_CODES = {
    "TEMPORALLY_SPECIFIC_AND_INTERPRETABLE": "A",
    "DETECTION_STRONG_INTERPRETATION_PARTIAL": "B",
    "EVENT_ASSOCIATION_PRESENT_BUT_SPECIFICITY_LIMITED": "C",
    "LIMITED_EVENT_SPECIFICITY_AND_MECHANISM_ISOLATION": "D",
}


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def load_config() -> dict[str, Any]:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def paths(config: dict[str, Any], artifacts_root: Path) -> dict[str, Path]:
    experiment = artifacts_root / str(config["experiment_id"])
    evaluation = experiment / "evaluation"
    frozen = config["frozen_inputs"]
    final = REPO_ROOT / str(frozen["final_results_directory"])
    fuzzy = REPO_ROOT / str(frozen["fuzzy_results_directory"])
    pressure = REPO_ROOT / str(frozen["pressure_results_directory"])
    return {
        "experiment": experiment,
        "evaluation": evaluation,
        "metadata": experiment / "metadata.json",
        "model": experiment / "model" / "thesis" / "__multi__.ubj",
        "model_meta": experiment / "model" / "thesis" / "meta.json",
        "model_duplicate": artifacts_root
        / "EXP-20260824-001"
        / "model"
        / "thesis"
        / "__multi__.ubj",
        "model_meta_duplicate": artifacts_root
        / "EXP-20260824-001"
        / "model"
        / "thesis"
        / "meta.json",
        "ewma_validation": evaluation / "ewma_validation.parquet",
        "detections_validation": evaluation / "detections_validation.parquet",
        "ewma_test": evaluation / "ewma_test.parquet",
        "detections_test": evaluation / "detections_test.parquet",
        "registry": evaluation / "event_registry.json",
        "final_freeze": final / "final_pre_results_freeze.json",
        "fuzzy_freeze": fuzzy / "fuzzy_fmea_v2_freeze.json",
        "fuzzy_invariance": fuzzy / "fuzzy_fmea_v2_invariance.json",
        "fuzzy_case_summary": fuzzy / "fuzzy_fmea_v2_case_summary.csv",
        "pressure_decision": pressure / "pressure_representation_decision.json",
    }


def json_dump(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(frame: pd.DataFrame) -> str:
    def cell(value: Any) -> str:
        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(value, default=str)
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.6g}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    columns = [cell(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    lines.extend(
        "| " + " | ".join(cell(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    )
    return "\n".join(lines)


def load_registry(path: Path) -> EventRegistry:
    raw = json.loads(path.read_text(encoding="utf-8"))
    for derived in ("registry_hash", "case_count", "milestone_count", "turbines_represented"):
        raw.pop(derived, None)
    return EventRegistry.model_validate(raw)


def pressure_decision_hash(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("decision_hash", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_inputs(args: argparse.Namespace) -> int:
    config = load_config()
    source = config["frozen_inputs"]
    item = paths(config, args.artifacts)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)

    final_digest = verify_hashed_freeze(item["final_freeze"])
    fuzzy_digest = verify_hashed_freeze(item["fuzzy_freeze"])
    final_freeze = json.loads(item["final_freeze"].read_text(encoding="utf-8"))
    fuzzy_freeze = json.loads(item["fuzzy_freeze"].read_text(encoding="utf-8"))
    fuzzy_invariance = json.loads(item["fuzzy_invariance"].read_text(encoding="utf-8"))
    registry = load_registry(item["registry"])
    metadata = json.loads(item["metadata"].read_text(encoding="utf-8"))
    model_meta = json.loads(item["model_meta"].read_text(encoding="utf-8"))
    pressure_payload = json.loads(item["pressure_decision"].read_text(encoding="utf-8"))

    detector_actual = {
        key: sha256_file(item[key])
        for key in ("ewma_validation", "detections_validation", "ewma_test", "detections_test")
    }
    model_checks = {
        "binary_expected_hash": sha256_file(item["model"]) == source["model_binary_sha256"],
        "metadata_expected_hash": sha256_file(item["model_meta"])
        == source["model_metadata_sha256"],
        "duplicate_binary_identical": sha256_file(item["model"])
        == sha256_file(item["model_duplicate"]),
        "duplicate_metadata_identical": sha256_file(item["model_meta"])
        == sha256_file(item["model_meta_duplicate"]),
        "metadata_matches_final_freeze": metadata["model"] == final_freeze["model_configuration"],
        "saved_model_hyperparameters_match_metadata": model_meta["hyperparameters"]
        == metadata["model"]["hyperparameters"],
        "saved_model_type_matches_metadata": model_meta["model_type"] == metadata["model"]["type"],
    }
    detector_checks = {
        key: detector_actual[key] == source["detector_artifact_sha256"][key]
        and detector_actual[key] == fuzzy_invariance["detector_artifact_sha256"][key]
        for key in detector_actual
    }
    fmea_checks = {
        "yaml_hash": sha256_file(FMEA_PATH) == source["fmea_v1_sha256"],
        "final_freeze_hash": final_freeze["fmea_v1"]["sha256"] == source["fmea_v1_sha256"],
        "fuzzy_freeze_hash": fuzzy_freeze["fmea_v1"]["sha256"] == source["fmea_v1_sha256"],
        "invariance_hash": fuzzy_invariance["fmea_v1_sha256"] == source["fmea_v1_sha256"],
    }
    membership_hash = hashlib.sha256(
        canonical_json_bytes(fuzzy_freeze["membership_specification"])
    ).hexdigest()
    mapping_hash = hashlib.sha256(
        canonical_json_bytes({"rules": fuzzy_freeze["rule_mapping"]})
    ).hexdigest()
    fuzzy_directory = item["fuzzy_freeze"].parent
    fuzzy_checks = {
        "freeze_hash": fuzzy_digest == source["fuzzy_v2_freeze_sha256"],
        "status": fuzzy_freeze["fuzzy_fmea_v2_freeze"] == "PASSED",
        "membership_hash": membership_hash == fuzzy_freeze["membership_specification_sha256"],
        "rule_mapping_hash": mapping_hash == fuzzy_freeze["rule_mapping_sha256"],
        "protocol_hash": sha256_file(REPO_ROOT / fuzzy_freeze["protocol_path"])
        == fuzzy_freeze["protocol_sha256"],
        "implementation_hash": sha256_file(BACKEND / "app" / "fmea" / "fuzzy_v2.py")
        == fuzzy_freeze["implementation_sha256"],
        "healthy_reference_hash": sha256_file(
            fuzzy_directory / "fuzzy_fmea_v2_healthy_reference.csv"
        )
        == fuzzy_freeze["healthy_reference_csv_sha256"],
        "healthy_report_hash": sha256_file(
            fuzzy_directory / "fuzzy_fmea_v2_healthy_reference_report.md"
        )
        == fuzzy_freeze["healthy_reference_report_sha256"],
        "membership_figure_hash": sha256_file(fuzzy_directory / "fuzzy_membership_functions.png")
        == fuzzy_freeze["membership_figure_sha256"],
        "prior_invariance_v1": bool(fuzzy_invariance["V1_UNCHANGED"]),
        "prior_invariance_detector": bool(fuzzy_invariance["DETECTOR_UNCHANGED"]),
        "invariance_self_reference": fuzzy_invariance["v2_freeze_sha256"]
        == source["fuzzy_v2_freeze_sha256"],
    }
    registry_checks = {
        "content_hash": registry.registry_hash == source["event_registry_hash"],
        "final_freeze_hash": final_freeze["event_registry"]["hash"]
        == source["event_registry_hash"],
        "metadata_hash": metadata["event_registry"]["hash"] == source["event_registry_hash"],
    }
    pressure_checks = {
        "decision_hash_recomputed": pressure_decision_hash(item["pressure_decision"])
        == source["pressure_decision_hash"],
        "stored_decision_hash": pressure_payload["decision_hash"]
        == source["pressure_decision_hash"],
        "final_freeze_hash": final_freeze["pressure_decision_sha256"]
        == source["pressure_decision_hash"],
        "selected_channel_none": pressure_payload["selected_channel_pre_monitoring"] == "NONE",
        "selected_representation_none": pressure_payload["selected_representation_pre_monitoring"]
        == "NONE",
    }
    freeze_checks = {
        "final_freeze_hash": final_digest == source["final_freeze_sha256"],
        "final_freeze_status": final_freeze["pre_results_freeze"] == "PASSED",
        "fuzzy_parent_freeze_status": fuzzy_freeze["pre_results_freeze"] == "PASSED",
    }
    status = {
        "MODEL_UNCHANGED": all(model_checks.values()),
        "DETECTOR_UNCHANGED": all(detector_checks.values()),
        "FMEA_V1_UNCHANGED": all(fmea_checks.values()),
        "FUZZY_V2_UNCHANGED": all(fuzzy_checks.values()),
        "EVENT_REGISTRY_UNCHANGED": all(registry_checks.values()),
        "PRESSURE_BRANCH_UNCHANGED": all(pressure_checks.values()),
        "FREEZE_RECORDS_UNCHANGED": all(freeze_checks.values()),
    }
    payload = {
        "pre_results_freeze": "PASSED" if all(status.values()) else "BLOCKED",
        "reporting_input_verification": "PASSED" if all(status.values()) else "BLOCKED",
        "created_at_utc": utc_now(),
        "reporting_config_sha256": sha256_file(CONFIG_PATH),
        "final_freeze_sha256": final_digest,
        "fuzzy_v2_freeze_sha256": fuzzy_digest,
        "status": status,
        "model_checks": model_checks,
        "detector_checks": detector_checks,
        "detector_artifact_sha256": detector_actual,
        "fmea_v1_checks": fmea_checks,
        "fuzzy_v2_checks": fuzzy_checks,
        "event_registry_checks": registry_checks,
        "pressure_checks": pressure_checks,
        "freeze_record_checks": freeze_checks,
        "reporting_rules": config["reporting_rules"],
        "frozen_objects_modified": False if all(status.values()) else None,
    }
    digest = write_hashed_freeze(payload, output / VERIFY_NAME)
    write_prespecification(output / SPEC_NAME, config, payload, digest)
    for key, value in status.items():
        print(f"{key}: {'YES' if value else 'NO'}")
    print(f"REPORTING_INPUT_VERIFICATION_SHA256: {digest}")
    return 0 if all(status.values()) else 2


def write_prespecification(
    path: Path, config: dict[str, Any], verification: dict[str, Any], digest: str
) -> None:
    rules = config["reporting_rules"]
    lines = [
        "# Final thesis reporting prespecification",
        "",
        "This is a reporting-only layer over frozen model, detector, registry, FMEA-v1, Fuzzy-FMEA-v2, and pressure decisions. It introduces no detector, threshold, merge, padding, de-duplication, fuzzy, or tuning change.",
        "",
        f"Input verification SHA-256: `{digest}`.",
        "",
        "## Frozen-object status",
        "",
        *[f"- {key}: {'YES' if value else 'NO'}" for key, value in verification["status"].items()],
        "",
        "## Deterministic reporting rules",
        "",
        f"- Fixed windows: {rules['fixed_pre_event_windows_days']} days before the first chronological registered milestone.",
        f"- Lead-time lookback: {rules['lead_time_lookback_days']} days; wording is always 'lead time to registered event/maintenance milestone'.",
        f"- Valid time: {rules['valid_time']}.",
        f"- Episode window inclusion: {rules['episode_window_inclusion']}.",
        f"- Occupied time: {rules['occupied_time']}.",
        f"- Same-turbine background: {rules['background_exclusion']}",
        f"- Boundary observation: {rules['boundary_observation']}.",
        f"- Major figure milestones: {rules['major_milestones']}",
        f"- Recovery: {rules['recovery_landmark']}; none is emitted unless the registry explicitly records recovery.",
        f"- Coverage trend: {rules['coverage_trend']}",
        f"- Candidate behaviour: {rules['candidate_behaviour']}",
        f"- Final verdict: {rules['final_verdict_logic']}",
        "",
        "The singular rate and coverage fields in the final cross-case table are coordinated same-direction results; detailed CSVs retain both independent and coordinated strategies.",
        "",
        f"Interpretation ceiling: {config['interpretation_ceiling']}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ewma_streams(frame: pd.DataFrame) -> list[EwmaSeries]:
    streams = []
    for (turbine, target), group in frame.groupby(["turbine", "target"], observed=True):
        ordered = group.sort_values("timestamp_utc").reset_index(drop=True)
        streams.append(
            EwmaSeries(
                turbine=str(turbine),
                target=str(target),
                timestamps=ordered["timestamp_utc"],
                values=ordered["ewma"],
                upper=ordered["upper_control_limit"],
                lower=ordered["lower_control_limit"],
                lam=float(ordered["lambda"].iloc[0]),
                spec=ControlLimitSpec(
                    sigma_multiplier=float(ordered["sigma_multiplier"].iloc[0]),
                    formulation=ControlLimitFormulation(str(ordered["limit_formulation"].iloc[0])),
                ),
            )
        )
    return streams


def detection_streams(frame: pd.DataFrame) -> list[DetectionSeries]:
    streams = []
    for (turbine, target), group in frame.groupby(["turbine", "target"], observed=True):
        ordered = group.sort_values("timestamp_utc").reset_index(drop=True)
        streams.append(
            DetectionSeries(
                turbine=str(turbine),
                target=str(target),
                timestamps=ordered["timestamp_utc"],
                states=ordered["state"],
                method_label=str(ordered["method_label"].iloc[0]),
            )
        )
    return streams


def strategy_states_and_episodes(
    streams: list[EwmaSeries], multipliers: dict[str, float]
) -> tuple[dict[str, dict[str, pd.Series]], dict[str, list[AlarmEpisode]]]:
    states_by_strategy: dict[str, dict[str, pd.Series]] = {}
    episodes_by_strategy: dict[str, list[AlarmEpisode]] = {}
    for strategy in TwoTargetStrategy:
        pipeline = TwoTargetMonitoringPipeline(streams, strategy=strategy, targets=TARGETS)
        states = pipeline.alarm_states(multipliers[strategy.value])
        states_by_strategy[strategy.value] = states
        episodes_by_strategy[strategy.value] = sorted(
            (
                episode
                for turbine, series in states.items()
                for episode in extract_state_episodes(
                    turbine=turbine,
                    target_or_strategy=strategy.value,
                    timestamps=series.index,
                    states=series,
                    min_samples=3,
                    continuity=TimestampContinuityPolicy(),
                )
            ),
            key=lambda episode: (episode.turbine, episode.episode_start),
        )
    return states_by_strategy, episodes_by_strategy


def primary_milestone(registry: EventRegistry, case: RegistryEntry) -> RegistryEntry:
    candidates = sorted(
        (item for item in registry.milestones if item.case_id == case.case_id),
        key=lambda item: item.start_utc,
    )
    if not candidates:
        raise RuntimeError(f"Case {case.case_id} has no registered milestone")
    return candidates[0]


def eligible_cases(registry: EventRegistry) -> list[RegistryEntry]:
    return [case for case in registry.cases if case.eligible_for_detection]


def case_exclusions(
    registry: EventRegistry, turbine: str
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    rows = []
    for case in eligible_cases(registry):
        if case.turbine != turbine:
            continue
        milestone = primary_milestone(registry, case)
        rows.append(
            (
                pd.Timestamp(milestone.start_utc) - pd.Timedelta(days=30),
                pd.Timestamp(case.end_utc or milestone.start_utc),
            )
        )
    return rows


def run_results(args: argparse.Namespace) -> int:
    config = load_config()
    source = paths(config, args.artifacts)
    output = args.output
    verify_hashed_freeze(output / VERIFY_NAME)
    verification = json.loads((output / VERIFY_NAME).read_text(encoding="utf-8"))
    if not all(verification["status"].values()):
        raise RuntimeError("Reporting aborted: a frozen input differs")
    if sha256_file(CONFIG_PATH) != verification["reporting_config_sha256"]:
        raise RuntimeError("Reporting specification changed after input verification")

    registry = load_registry(source["registry"])
    fuzzy_freeze = json.loads(source["fuzzy_freeze"].read_text(encoding="utf-8"))
    multipliers = {
        key: float(value) for key, value in fuzzy_freeze["matched_strategy_multipliers"].items()
    }
    interval = int(config["reporting_rules"]["expected_interval_minutes"])
    days_per_year = float(config["reporting_rules"]["days_per_year"])
    windows = [int(value) for value in config["reporting_rules"]["fixed_pre_event_windows_days"]]
    lookback = int(config["reporting_rules"]["lead_time_lookback_days"])

    ewma_validation = pd.read_parquet(source["ewma_validation"])
    ewma_test = pd.read_parquet(source["ewma_test"])
    detections_test = pd.read_parquet(source["detections_test"])
    validation_streams = ewma_streams(ewma_validation)
    test_streams = ewma_streams(ewma_test)
    validation_states, validation_episodes = strategy_states_and_episodes(
        validation_streams, multipliers
    )
    test_states, test_episodes = strategy_states_and_episodes(test_streams, multipliers)
    target_episodes = extract_alarm_episodes(
        detection_streams(detections_test),
        ewma=test_streams,
        min_samples=3,
        continuity=TimestampContinuityPolicy(),
    )

    burden_rows, _duration_rows = rq2_outputs(
        validation_states,
        validation_episodes,
        interval,
        days_per_year,
        output,
    )
    lead_rows = lead_time_outputs(registry, target_episodes, test_episodes, lookback)
    write_rows(output / "rq3_lead_time.csv", lead_rows)
    window_rows, background_rows, corroboration_rows = temporal_window_outputs(
        registry,
        test_states,
        test_episodes,
        windows,
        interval,
    )
    write_rows(output / "rq3_fixed_window_metrics.csv", window_rows)
    write_rows(output / "rq3_same_turbine_background.csv", background_rows)
    write_rows(output / "rq3_temporal_corroboration.csv", corroboration_rows)

    knowledge_base = FmeaKnowledgeBase.load(FMEA_PATH)
    bounds = {
        target: FuzzyBounds(**payload)
        for target, payload in fuzzy_freeze["thresholds_and_bounds"].items()
    }
    monitoring_wide = wide_ewma(ewma_test)
    landmark_rows, behaviour_rows = fuzzy_landmarks(
        registry,
        monitoring_wide,
        test_episodes[COORDINATED],
        knowledge_base,
        bounds,
        lookback,
        float(config["reporting_rules"]["exact_tie_tolerance"]),
    )
    write_rows(output / "rq3_fuzzy_landmarks.csv", landmark_rows)
    write_rows(output / "rq3_candidate_temporal_behaviour.csv", behaviour_rows)
    write_temporal_fuzzy_figures(
        registry,
        monitoring_wide,
        knowledge_base,
        bounds,
        output,
    )
    write_rq3_summary_figures(
        pd.DataFrame(window_rows),
        pd.DataFrame(background_rows),
        pd.DataFrame(landmark_rows),
        registry,
        output,
    )

    audit_rows, master_rows, verdict = interpretation_outputs(
        registry,
        pd.DataFrame(lead_rows),
        pd.DataFrame(window_rows),
        pd.DataFrame(background_rows),
        pd.DataFrame(corroboration_rows),
        pd.DataFrame(landmark_rows),
        pd.DataFrame(behaviour_rows),
        pd.read_csv(source["fuzzy_case_summary"]),
        config,
    )
    write_rows(output / "final_interpretation_audit.csv", audit_rows)
    write_rows(output / "final_rq3_cross_case.csv", master_rows)
    master_frame = pd.DataFrame(master_rows)
    (output / "final_rq3_cross_case.md").write_text(
        "# Final RQ3 cross-case results\n\n"
        "Singular window/background fields are coordinated same-direction results; the detailed CSVs retain both strategies. Lead time is to the registered event/maintenance milestone, not true fault onset.\n\n"
        + markdown_table(master_frame)
        + "\n",
        encoding="utf-8",
    )
    (output / "final_interpretation_audit.md").write_text(
        interpretation_audit_markdown(pd.DataFrame(audit_rows)), encoding="utf-8"
    )
    write_final_report(
        output / "final_reporting_results.md",
        pd.DataFrame(burden_rows),
        master_frame,
        pd.DataFrame(audit_rows),
        verdict,
        verification,
        config,
    )
    summary = {
        "FINAL_METHOD_VERDICT": verdict,
        "FINAL_METHOD_VERDICT_CODE": VERDICT_CODES[verdict],
        **verification["status"],
        "case_count": len(master_rows),
        "core_case_count": sum(case.case_role == "core_rq3" for case in eligible_cases(registry)),
        "reporting_only": True,
        "methodology_development_closed": True,
    }
    json_dump(output / "final_reporting_summary.json", summary)
    print(f"FINAL_METHOD_VERDICT: {VERDICT_CODES[verdict]}. {verdict}")
    print("METHODOLOGY_DEVELOPMENT: CLOSED")
    return 0


def rq2_outputs(
    states: dict[str, dict[str, pd.Series]],
    episodes: dict[str, list[AlarmEpisode]],
    interval: int,
    days_per_year: float,
    output: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    durations: list[dict[str, Any]] = []
    for strategy in STRATEGIES:
        indices = {
            turbine: pd.DatetimeIndex(series.index) for turbine, series in states[strategy].items()
        }
        result = summarize_burden(
            indices,
            episodes[strategy],
            interval_minutes=interval,
            days_per_year=days_per_year,
        )
        row = {"strategy": strategy, **asdict(result)}
        row["alarm_occupancy_percent"] = 100.0 * result.alarm_occupancy_fraction
        rows.append(row)
        number: dict[str, int] = defaultdict(int)
        for episode in episodes[strategy]:
            if not episode.persistence_qualified:
                continue
            number[episode.turbine] += 1
            durations.append(
                {
                    "strategy": strategy,
                    "turbine": episode.turbine,
                    "episode_number_within_turbine": number[episode.turbine],
                    "episode_start_utc": pd.Timestamp(episode.episode_start).isoformat(),
                    "episode_end_utc": pd.Timestamp(episode.episode_end).isoformat(),
                    "sample_count": episode.sample_count,
                    "duration_hours": episode.sample_count * interval / 60.0,
                    "direction": episode.direction,
                    "gap_terminated": episode.gap_terminated,
                    "direction_terminated": episode.direction_terminated,
                }
            )
    write_rows(output / "rq2_alarm_burden.csv", rows)
    write_rows(output / "rq2_episode_duration.csv", durations)
    figure_rq2_burden(pd.DataFrame(rows), output / "rq2_alarm_burden_comparison.png")
    return rows, durations


def figure_rq2_burden(frame: pd.DataFrame, path: Path) -> None:
    labels = ["Independent", "Coordinated"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    colors = ["#3B6FB6", "#B04A4A"]
    metrics = (
        ("episodes_per_turbine_year", "Episodes / turbine-year"),
        ("alarm_hours_per_turbine_year", "Alarm-hours / turbine-year"),
    )
    for axis, (column, ylabel) in zip(axes, metrics, strict=True):
        values = frame.set_index("strategy").loc[list(STRATEGIES), column].to_numpy(dtype=float)
        bars = axis.bar(labels, values, color=colors, width=0.62)
        axis.bar_label(bars, fmt="%.1f", padding=3)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.2)
        axis.set_ylim(0, max(values) * 1.18 if max(values) else 1)
    years = float(frame["observed_turbine_years"].iloc[0])
    hours = float(frame["valid_hours"].iloc[0])
    fig.suptitle(
        "Healthy validation operational alarm burden\n"
        f"(row-time denominator: {hours:,.0f} h = {years:.3f} turbine-years)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def lead_time_outputs(
    registry: EventRegistry,
    target_episodes: list[AlarmEpisode],
    strategy_episodes: dict[str, list[AlarmEpisode]],
    lookback: int,
) -> list[dict[str, Any]]:
    rows = []
    by_source = {
        OIL: target_episodes,
        BEARING: target_episodes,
        INDEPENDENT: strategy_episodes[INDEPENDENT],
        COORDINATED: strategy_episodes[COORDINATED],
    }
    for case in eligible_cases(registry):
        milestone = primary_milestone(registry, case)
        for source, all_episodes in by_source.items():
            candidates = [
                episode
                for episode in all_episodes
                if episode.turbine == case.turbine and (episode.target_or_strategy == source)
            ]
            episode, lead_days = first_episode_lead_time(
                candidates,
                milestone.start_utc,
                lookback_days=lookback,
            )
            rows.append(
                {
                    "case_id": case.case_id,
                    "turbine": case.turbine,
                    "source": source,
                    "registered_milestone_id": milestone.milestone_id,
                    "registered_event_or_maintenance_milestone_utc": pd.Timestamp(
                        milestone.start_utc
                    ).isoformat(),
                    "registered_description": "|".join(milestone.exact_status_descriptions),
                    "detection_status": "DETECTED" if episode is not None else "NO_DETECTION",
                    "first_persistence_qualified_episode_onset_utc": (
                        pd.Timestamp(episode.episode_start).isoformat() if episode else ""
                    ),
                    "lead_time_to_registered_event_or_maintenance_milestone_days": lead_days,
                    "lead_time_to_registered_event_or_maintenance_milestone_hours": (
                        None if lead_days is None else 24.0 * lead_days
                    ),
                    "lookback_days": lookback,
                }
            )
    return rows


def temporal_window_outputs(
    registry: EventRegistry,
    states: dict[str, dict[str, pd.Series]],
    episodes: dict[str, list[AlarmEpisode]],
    windows: list[int],
    interval: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    window_rows: list[dict[str, Any]] = []
    background_rows: list[dict[str, Any]] = []
    corroboration_rows: list[dict[str, Any]] = []
    for case in eligible_cases(registry):
        milestone = primary_milestone(registry, case)
        event = pd.Timestamp(milestone.start_utc)
        for strategy in STRATEGIES:
            index = pd.DatetimeIndex(states[strategy][case.turbine].index)
            case_episodes = [
                episode for episode in episodes[strategy] if episode.turbine == case.turbine
            ]
            availability = background_availability(index, case_exclusions(registry, case.turbine))
            background = summarize_window(
                index,
                case_episodes,
                index.min(),
                index.max() + pd.Timedelta(minutes=interval),
                interval_minutes=interval,
                availability=availability,
            )
            background_row = {
                "case_id": case.case_id,
                "turbine": case.turbine,
                "strategy": strategy,
                **_metric_payload("background", background),
                "background_exclusion_interval_count": len(case_exclusions(registry, case.turbine)),
            }
            background_rows.append(background_row)
            metrics_by_window: dict[int, WindowMetrics] = {}
            for days in windows:
                metrics = summarize_window(
                    index,
                    case_episodes,
                    event - pd.Timedelta(days=days),
                    event,
                    interval_minutes=interval,
                )
                metrics_by_window[days] = metrics
                episode_rate = metrics.episode_rate_per_turbine_day
                occupancy = metrics.occupancy_fraction
                window_rows.append(
                    {
                        "case_id": case.case_id,
                        "turbine": case.turbine,
                        "strategy": strategy,
                        "window_days": days,
                        "window_start_utc": (event - pd.Timedelta(days=days)).isoformat(),
                        "registered_milestone_utc": event.isoformat(),
                        **_metric_payload("pre_event", metrics),
                        "background_episode_rate_per_turbine_day": background.episode_rate_per_turbine_day,
                        "episode_rate_ratio_pre_event_to_background": rate_ratio(
                            episode_rate, background.episode_rate_per_turbine_day
                        ),
                        "episode_rate_absolute_difference_per_turbine_day": (
                            None
                            if episode_rate is None
                            or background.episode_rate_per_turbine_day is None
                            else episode_rate - background.episode_rate_per_turbine_day
                        ),
                        "background_alarm_occupancy_fraction": background.occupancy_fraction,
                        "alarm_occupancy_absolute_difference": (
                            None
                            if occupancy is None or background.occupancy_fraction is None
                            else occupancy - background.occupancy_fraction
                        ),
                    }
                )
            coverages = [metrics_by_window[days].occupancy_fraction for days in windows]
            corroboration_rows.append(
                {
                    "case_id": case.case_id,
                    "turbine": case.turbine,
                    "strategy": strategy,
                    **{
                        f"abnormal_evidence_{days}d": (
                            "YES" if metrics_by_window[days].persistent_episode_count > 0 else "NO"
                        )
                        for days in windows
                    },
                    "corroboration_30_14_7": "/".join(
                        "YES" if metrics_by_window[days].persistent_episode_count > 0 else "NO"
                        for days in windows
                    ),
                    "episode_coverage_approach_pattern": classify_coverage_trend(coverages).value,
                    **{
                        f"coverage_{days}d": metrics_by_window[days].occupancy_fraction
                        for days in windows
                    },
                }
            )
    return window_rows, background_rows, corroboration_rows


def _metric_payload(prefix: str, metrics: WindowMetrics) -> dict[str, Any]:
    return {
        f"{prefix}_valid_samples": metrics.valid_samples,
        f"{prefix}_valid_hours": metrics.valid_hours,
        f"{prefix}_valid_days": metrics.valid_days,
        f"{prefix}_persistent_episode_count": metrics.persistent_episode_count,
        f"{prefix}_episode_rate_per_turbine_day": metrics.episode_rate_per_turbine_day,
        f"{prefix}_occupied_samples": metrics.occupied_samples,
        f"{prefix}_qualifying_episode_duration_hours": metrics.occupied_hours,
        f"{prefix}_alarm_occupancy_fraction": metrics.occupancy_fraction,
        f"{prefix}_alarm_occupancy_percent": (
            None if metrics.occupancy_fraction is None else 100.0 * metrics.occupancy_fraction
        ),
    }


def wide_ewma(frame: pd.DataFrame) -> pd.DataFrame:
    return (
        frame.pivot(index=["turbine", "timestamp_utc"], columns="target", values="ewma")
        .reset_index()
        .sort_values(["turbine", "timestamp_utc"])
        .reset_index(drop=True)
    )


def support_point(
    row: pd.Series,
    knowledge_base: FmeaKnowledgeBase,
    bounds: dict[str, FuzzyBounds],
) -> dict[str, float]:
    matches = evaluate_fuzzy_rules(
        knowledge_base,
        {OIL: float(row[OIL]), BEARING: float(row[BEARING])},
        bounds,
    )
    return {
        match.rule_id: float(match.support)
        for match in matches
        if match.rule_id in RULE_IDS and match.support is not None
    }


def rank_support(support: dict[str, float], tolerance: float) -> dict[str, Any]:
    ranked = sorted(RULE_IDS, key=lambda rule_id: (-support[rule_id], rule_id))
    first, second = ranked[:2]
    margin = support[first] - support[second]
    return {
        "leading_rule_id": first,
        "leading_support": support[first],
        "second_rule_id": second,
        "second_support": support[second],
        "candidate_margin": margin,
        "exact_tie": "YES" if abs(margin) <= tolerance else "NO",
    }


def fuzzy_landmarks(
    registry: EventRegistry,
    monitoring_wide: pd.DataFrame,
    coordinated_episodes: list[AlarmEpisode],
    knowledge_base: FmeaKnowledgeBase,
    bounds: dict[str, FuzzyBounds],
    lookback: int,
    tolerance: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    mechanism = {rule.id: rule.mechanism for rule in knowledge_base.rules}
    rows: list[dict[str, Any]] = []
    behaviours: list[dict[str, Any]] = []
    for case in eligible_cases(registry):
        milestone = primary_milestone(registry, case)
        event = pd.Timestamp(milestone.start_utc)
        turbine = monitoring_wide.loc[monitoring_wide["turbine"].eq(case.turbine)].copy()
        index = pd.DatetimeIndex(turbine["timestamp_utc"])
        case_episodes = [
            episode for episode in coordinated_episodes if episode.turbine == case.turbine
        ]
        first_episode, _ = first_episode_lead_time(case_episodes, event, lookback_days=lookback)
        requested: list[tuple[str, pd.Timestamp | None]] = [
            ("30_day_pre_event_boundary", event - pd.Timedelta(days=30)),
            ("14_day_pre_event_boundary", event - pd.Timedelta(days=14)),
            ("7_day_pre_event_boundary", event - pd.Timedelta(days=7)),
            (
                "first_persistence_qualified_coordinated_episode",
                None if first_episode is None else pd.Timestamp(first_episode.episode_start),
            ),
            ("registered_event_or_maintenance_milestone", event),
        ]
        behaviour_landmarks = []
        point_by_name: dict[str, dict[str, Any]] = {}
        for name, stamp in requested:
            if stamp is None:
                rows.append(
                    {
                        "case_id": case.case_id,
                        "turbine": case.turbine,
                        "landmark": name,
                        "status": "NO_DETECTION",
                    }
                )
                continue
            nearest = nearest_observation(index, stamp)
            point = turbine.iloc[nearest.position]
            supports = support_point(point, knowledge_base, bounds)
            ranking = rank_support(supports, tolerance)
            payload = {
                "case_id": case.case_id,
                "turbine": case.turbine,
                "landmark": name,
                "status": "OBSERVED",
                "requested_timestamp_utc": nearest.requested_timestamp.isoformat(),
                "observed_timestamp_utc": nearest.observed_timestamp.isoformat(),
                "signed_time_offset_minutes": nearest.signed_offset_minutes,
                "oil_ewma_residual": float(point[OIL]),
                "bearing_ewma_residual": float(point[BEARING]),
                **{f"S{rule_id[-3:]}": supports[rule_id] for rule_id in RULE_IDS},
                **ranking,
                "leading_candidate": mechanism[ranking["leading_rule_id"]],
                "second_candidate": mechanism[ranking["second_rule_id"]],
            }
            rows.append(payload)
            point_by_name[name] = payload
            behaviour_landmarks.append(
                (
                    nearest.observed_timestamp,
                    str(ranking["leading_rule_id"]),
                    float(ranking["candidate_margin"]),
                )
            )
        rows.append(
            {
                "case_id": case.case_id,
                "turbine": case.turbine,
                "landmark": "post_intervention_recovery_point",
                "status": "NOT_AVAILABLE_NO_EXPLICIT_REGISTERED_RECOVERY",
            }
        )
        first_point = point_by_name.get("first_persistence_qualified_coordinated_episode")
        event_point = point_by_name.get("registered_event_or_maintenance_milestone")
        convergence = "INSUFFICIENT_DATA"
        if first_point is not None and event_point is not None:
            first_severity = max(
                abs(float(first_point["oil_ewma_residual"])),
                abs(float(first_point["bearing_ewma_residual"])),
            )
            event_severity = max(
                abs(float(event_point["oil_ewma_residual"])),
                abs(float(event_point["bearing_ewma_residual"])),
            )
            if event_severity > first_severity:
                convergence = (
                    "YES"
                    if float(event_point["candidate_margin"])
                    < float(first_point["candidate_margin"])
                    else "NO"
                )
            else:
                convergence = "NOT_TESTABLE_SEVERITY_DID_NOT_INCREASE"
        behaviours.append(
            {
                "case_id": case.case_id,
                "turbine": case.turbine,
                "temporal_candidate_behaviour": classify_candidate_behaviour(
                    behaviour_landmarks, tie_tolerance=tolerance
                ).value,
                "objective_landmarks_observed": len(behaviour_landmarks),
                "candidates_converged_as_residual_severity_increased": convergence,
            }
        )
    return rows, behaviours


def support_trajectory(
    frame: pd.DataFrame,
    knowledge_base: FmeaKnowledgeBase,
    bounds: dict[str, FuzzyBounds],
) -> pd.DataFrame:
    rows = []
    for _, point in frame.iterrows():
        rows.append(
            {
                "timestamp_utc": point["timestamp_utc"],
                **support_point(point, knowledge_base, bounds),
            }
        )
    return pd.DataFrame(rows)


def plot_observed_segments(
    axis: Any,
    timestamps: pd.Series,
    values: pd.Series,
    *,
    label: str,
    **plot_kwargs: Any,
) -> None:
    """Plot observed 10-minute segments without bridging telemetry gaps."""

    frame = pd.DataFrame({"timestamp_utc": timestamps, "value": values}).dropna()
    if frame.empty:
        return
    groups = continuity_breaks(frame["timestamp_utc"], TimestampContinuityPolicy()).cumsum()
    for number, (_, segment) in enumerate(frame.groupby(groups, sort=False)):
        axis.plot(
            segment["timestamp_utc"],
            segment["value"],
            label=label if number == 0 else "_nolegend_",
            **plot_kwargs,
        )


def major_milestones(registry: EventRegistry, case: RegistryEntry) -> list[RegistryEntry]:
    ordered = sorted(
        (item for item in registry.milestones if item.case_id == case.case_id),
        key=lambda item: item.start_utc,
    )
    selected = [ordered[0]]
    seen_comments: set[str] = set()
    for item in ordered:
        comment = item.maintenance_comment.strip()
        normalized = comment.casefold()
        if normalized in PLACEHOLDERS or normalized in seen_comments:
            continue
        seen_comments.add(normalized)
        if item not in selected:
            selected.append(item)
    return sorted(selected, key=lambda item: item.start_utc)


def write_temporal_fuzzy_figures(
    registry: EventRegistry,
    monitoring_wide: pd.DataFrame,
    knowledge_base: FmeaKnowledgeBase,
    bounds: dict[str, FuzzyBounds],
    output: Path,
) -> None:
    colors = {
        "FMEA-001": "#0B6672",
        "FMEA-002": "#8E2727",
        "FMEA-003": "#8A5606",
        "FMEA-004": "#4C7A8A",
    }
    for case in eligible_cases(registry):
        if case.case_role != "core_rq3":
            continue
        event = pd.Timestamp(primary_milestone(registry, case).start_utc)
        end = pd.Timestamp(case.end_utc or event)
        selected = monitoring_wide.loc[
            monitoring_wide["turbine"].eq(case.turbine)
            & monitoring_wide["timestamp_utc"].between(event - pd.Timedelta(days=30), end)
        ].copy()
        trajectory = support_trajectory(selected, knowledge_base, bounds)
        fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True, height_ratios=(1.25, 1.0))
        plot_observed_segments(
            axes[0],
            selected["timestamp_utc"],
            selected[OIL],
            label="Oil EWMA",
            color="#1f77b4",
            linewidth=0.8,
        )
        plot_observed_segments(
            axes[0],
            selected["timestamp_utc"],
            selected[BEARING],
            label="Bearing EWMA",
            color="#ff7f0e",
            linewidth=0.8,
        )
        for target, color in ((OIL, "#1f77b4"), (BEARING, "#ff7f0e")):
            threshold_label = (
                "Oil frozen thresholds" if target == OIL else "Bearing frozen thresholds"
            )
            axes[0].axhline(
                bounds[target].upper,
                color=color,
                linestyle="--",
                linewidth=0.7,
                label=threshold_label,
            )
            axes[0].axhline(
                bounds[target].lower,
                color=color,
                linestyle="--",
                linewidth=0.7,
                label="_nolegend_",
            )
        milestone_key = []
        for number, milestone in enumerate(major_milestones(registry, case)):
            stamp = pd.Timestamp(milestone.start_utc)
            axes[0].axvline(stamp, color="black", alpha=0.28, linewidth=0.7)
            axes[0].text(
                stamp,
                0.98,
                str(number + 1),
                transform=axes[0].get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=7,
            )
            comment = milestone.maintenance_comment.strip()
            description = (
                "|".join(milestone.exact_status_descriptions)
                if comment.casefold() in PLACEHOLDERS
                else comment
            )
            milestone_key.append(
                f"{number + 1}: {milestone.milestone_id}, {stamp:%Y-%m-%d}, {description}"
            )
        axes[0].set_ylabel("Normalised EWMA residual")
        axes[0].legend(ncol=2, loc="upper right", fontsize=8)
        axes[0].grid(alpha=0.15)
        for rule_id in RULE_IDS:
            plot_observed_segments(
                axes[1],
                trajectory["timestamp_utc"],
                trajectory[rule_id],
                label=rule_id,
                color=colors[rule_id],
                linewidth=0.8,
            )
        axes[1].set(ylabel="Rule-support intensity", xlabel="UTC", ylim=(0, 1))
        axes[1].legend(ncol=2, loc="upper right", fontsize=8)
        axes[1].grid(alpha=0.15)
        fig.suptitle(f"{case.case_id}: frozen thermal EWMA and time-varying fuzzy support")
        key = textwrap.fill("Major milestones - " + " | ".join(milestone_key), width=190)
        fig.text(0.01, 0.006, key, ha="left", va="bottom", fontsize=6)
        fig.tight_layout(rect=(0, 0.055, 1, 0.98))
        fig.savefig(output / f"rq3_{case.case_id}_temporal_fuzzy_support.png", dpi=180)
        plt.close(fig)


def write_rq3_summary_figures(
    windows: pd.DataFrame,
    background: pd.DataFrame,
    landmarks: pd.DataFrame,
    registry: EventRegistry,
    output: Path,
) -> None:
    core = [case.case_id for case in eligible_cases(registry) if case.case_role == "core_rq3"]
    coordinated = windows.loc[windows["strategy"].eq(COORDINATED) & windows["case_id"].isin(core)]
    fig, axis = plt.subplots(figsize=(9, 5))
    for case_id, group in coordinated.groupby("case_id", observed=True):
        ordered = group.set_index("window_days").loc[[30, 14, 7]]
        axis.plot(
            ["30d", "14d", "7d"],
            100.0 * ordered["pre_event_alarm_occupancy_fraction"],
            marker="o",
            label=case_id,
        )
        for x, (_, row) in enumerate(ordered.iterrows()):
            axis.annotate(
                f"{100.0 * row['pre_event_alarm_occupancy_fraction']:.1f}%\n{row['pre_event_valid_hours']:.0f} h",
                (x, 100.0 * row["pre_event_alarm_occupancy_fraction"]),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                fontsize=7,
            )
    axis.set(xlabel="Fixed pre-event window", ylabel="Alarm occupancy (% valid observed time)")
    axis.set_ylim(bottom=0)
    axis.grid(alpha=0.2)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / "rq3_pre_event_coverage.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(core), figsize=(14, 4.5), sharey=True)
    for axis, case_id in zip(np.atleast_1d(axes), core, strict=True):
        group = coordinated.loc[coordinated["case_id"].eq(case_id)].set_index("window_days")
        bg = background.loc[
            background["case_id"].eq(case_id) & background["strategy"].eq(COORDINATED),
            "background_episode_rate_per_turbine_day",
        ].iloc[0]
        values = [
            group.loc[30, "pre_event_episode_rate_per_turbine_day"],
            group.loc[14, "pre_event_episode_rate_per_turbine_day"],
            group.loc[7, "pre_event_episode_rate_per_turbine_day"],
            bg,
        ]
        bars = axis.bar(
            ["30d", "14d", "7d", "Background"],
            values,
            color=["#4C78A8", "#72A0C1", "#A5C8DF", "#777777"],
        )
        axis.bar_label(bars, fmt="%.2f", padding=2, fontsize=7, rotation=90)
        axis.set_title(case_id)
        axis.tick_params(axis="x", rotation=30)
        axis.grid(axis="y", alpha=0.2)
    np.atleast_1d(axes)[0].set_ylabel("Persistent episodes / observed turbine-day")
    fig.suptitle("Coordinated pre-event versus same-turbine background episode rate")
    fig.tight_layout()
    fig.savefig(output / "rq3_pre_event_vs_background.png", dpi=180)
    plt.close(fig)

    observed = landmarks.loc[
        landmarks["status"].eq("OBSERVED") & landmarks["case_id"].isin(core)
    ].copy()
    order = [
        "30_day_pre_event_boundary",
        "14_day_pre_event_boundary",
        "7_day_pre_event_boundary",
        "first_persistence_qualified_coordinated_episode",
        "registered_event_or_maintenance_milestone",
    ]
    labels = ["30d", "14d", "7d", "First coord.", "Milestone"]
    fig, axis = plt.subplots(figsize=(10, 5))
    for case_id, group in observed.groupby("case_id", observed=True):
        by_name = group.set_index("landmark")
        values = [
            by_name.loc[name, "candidate_margin"] if name in by_name.index else np.nan
            for name in order
        ]
        axis.plot(labels, values, marker="o", label=case_id)
    axis.set(
        xlabel="Objective temporal landmark", ylabel="Candidate separation (DeltaS)", ylim=(0, 1)
    )
    axis.grid(alpha=0.2)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output / "rq3_candidate_separation.png", dpi=180)
    plt.close(fig)


def interpretation_outputs(
    registry: EventRegistry,
    leads: pd.DataFrame,
    windows: pd.DataFrame,
    background: pd.DataFrame,
    corroboration: pd.DataFrame,
    landmarks: pd.DataFrame,
    behaviours: pd.DataFrame,
    fuzzy_case_summary: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    audit_rows = []
    master_rows = []
    for case in eligible_cases(registry):
        milestone = primary_milestone(registry, case)
        case_leads = leads.loc[leads["case_id"].eq(case.case_id)].set_index("source")
        case_windows = windows.loc[
            windows["case_id"].eq(case.case_id) & windows["strategy"].eq(COORDINATED)
        ].set_index("window_days")
        case_background = background.loc[
            background["case_id"].eq(case.case_id) & background["strategy"].eq(COORDINATED)
        ].iloc[0]
        case_corr = corroboration.loc[
            corroboration["case_id"].eq(case.case_id) & corroboration["strategy"].eq(COORDINATED)
        ].iloc[0]
        first = landmarks.loc[
            landmarks["case_id"].eq(case.case_id)
            & landmarks["landmark"].eq("first_persistence_qualified_coordinated_episode")
            & landmarks["status"].eq("OBSERVED")
        ]
        first_row = None if first.empty else first.iloc[0]
        behaviour = behaviours.loc[behaviours["case_id"].eq(case.case_id)].iloc[0]
        v1 = fuzzy_case_summary.loc[fuzzy_case_summary["case_id"].eq(case.case_id)].iloc[0]
        independent_lead = case_leads.loc[INDEPENDENT]
        coordinated_lead = case_leads.loc[COORDINATED]
        detected = coordinated_lead["detection_status"] == "DETECTED"
        independent_lead_value = (
            independent_lead["lead_time_to_registered_event_or_maintenance_milestone_days"]
            if independent_lead["detection_status"] == "DETECTED"
            else "NO_DETECTION"
        )
        coordinated_lead_value = (
            coordinated_lead["lead_time_to_registered_event_or_maintenance_milestone_days"]
            if detected
            else "NO_DETECTION"
        )
        rr30_raw = case_windows.loc[30, "episode_rate_ratio_pre_event_to_background"]
        rr30 = None if pd.isna(rr30_raw) else float(str(rr30_raw))
        enriched = (
            "UNDEFINED_BACKGROUND_RATE_ZERO" if rr30 is None else ("YES" if rr30 > 1.0 else "NO")
        )
        interpretation = first_row is not None and float(first_row["leading_support"]) > 0.0
        if first_row is None:
            first_rule_audit = "NO_DETECTION"
        elif first_row["exact_tie"] == "YES" and float(first_row["leading_support"]) <= 0.0:
            first_rule_audit = "NO_POSITIVE_FUZZY_SUPPORT_EXACT_TIE"
        elif first_row["exact_tie"] == "YES":
            first_rule_audit = (
                f"EXACT_TIE_{first_row['leading_rule_id']}_{first_row['second_rule_id']}"
            )
        else:
            first_rule_audit = first_row["leading_rule_id"]
        unique = False
        support_labels = ["DETECTION_SUPPORTED"] if detected else ["DETECTION_NOT_SUPPORTED"]
        if interpretation:
            support_labels.append("INTERPRETATION_SUPPORTED")
        if not unique:
            support_labels.append("UNIQUE_DIAGNOSIS_NOT_SUPPORTED")
        strongest = "; ".join(support_labels) or "NO_DETECTION_SUPPORT"
        audit_rows.append(
            {
                "case_id": case.case_id,
                "abnormal_thermal_behaviour_detected_before_registered_event": "YES"
                if detected
                else "NO",
                "independent_lead_time_to_registered_event_or_maintenance_milestone_days": independent_lead_value,
                "coordinated_lead_time_to_registered_event_or_maintenance_milestone_days": coordinated_lead_value,
                "abnormal_activity_enriched_vs_same_turbine_background_30d": enriched,
                "coordinated_30d_rate_ratio": rr30,
                "episode_occupancy_as_event_approached": case_corr[
                    "episode_coverage_approach_pattern"
                ],
                "temporally_corroborated_30_14_7": case_corr["corroboration_30_14_7"],
                "most_compatible_fuzzy_rule_at_first_coordinated_episode": (first_rule_audit),
                "leading_rule_support_at_first_coordinated_episode": (
                    None if first_row is None else first_row["leading_support"]
                ),
                "rule_remained_separated_from_alternatives": (
                    "YES"
                    if behaviour["temporal_candidate_behaviour"]
                    == CandidateBehaviour.PERSISTENT_SEPARATION.value
                    else "NO"
                ),
                "temporal_candidate_behaviour": behaviour["temporal_candidate_behaviour"],
                "candidates_converged_as_residual_severity_increased": behaviour[
                    "candidates_converged_as_residual_severity_increased"
                ],
                "anomaly_detection_support": "DETECTION_SUPPORTED" if detected else "NOT_SUPPORTED",
                "physical_interpretation_support": (
                    "INTERPRETATION_SUPPORTED" if interpretation else "NOT_SUPPORTED"
                ),
                "unique_mechanism_isolation_support": "UNIQUE_DIAGNOSIS_NOT_SUPPORTED",
                "strongest_defensible_interpretation": strongest,
                "cannot_conclude": config["interpretation_ceiling"],
            }
        )
        master_rows.append(
            {
                "Case": case.case_id,
                "Registered milestone": f"{milestone.milestone_id} - {pd.Timestamp(milestone.start_utc).isoformat()} - {'|'.join(milestone.exact_status_descriptions)}",
                "Independent lead time (days)": independent_lead_value,
                "Coordinated lead time (days)": coordinated_lead_value,
                "30d episode rate": case_windows.loc[30, "pre_event_episode_rate_per_turbine_day"],
                "14d episode rate": case_windows.loc[14, "pre_event_episode_rate_per_turbine_day"],
                "7d episode rate": case_windows.loc[7, "pre_event_episode_rate_per_turbine_day"],
                "Background episode rate": case_background[
                    "background_episode_rate_per_turbine_day"
                ],
                "30d rate ratio": case_windows.loc[
                    30, "episode_rate_ratio_pre_event_to_background"
                ],
                "14d rate ratio": case_windows.loc[
                    14, "episode_rate_ratio_pre_event_to_background"
                ],
                "7d rate ratio": case_windows.loc[7, "episode_rate_ratio_pre_event_to_background"],
                "30d coverage": case_windows.loc[30, "pre_event_alarm_occupancy_fraction"],
                "14d coverage": case_windows.loc[14, "pre_event_alarm_occupancy_fraction"],
                "7d coverage": case_windows.loc[7, "pre_event_alarm_occupancy_fraction"],
                "30/14/7 corroboration": case_corr["corroboration_30_14_7"],
                "Leading fuzzy candidate at first coordinated episode": (
                    "NO_DETECTION" if first_row is None else first_row["leading_candidate"]
                ),
                "Support at first coordinated episode": (
                    None if first_row is None else first_row["leading_support"]
                ),
                "Second candidate": (
                    "NO_DETECTION" if first_row is None else first_row["second_candidate"]
                ),
                "Candidate margin": None if first_row is None else first_row["candidate_margin"],
                "Temporal candidate behaviour": behaviour["temporal_candidate_behaviour"],
                "FMEA-v1 result": v1["fmea_v1_categorical_profile"],
                "Strongest defensible interpretation": strongest,
                "Key limitation": config["interpretation_ceiling"],
            }
        )
    core_ids = {case.case_id for case in eligible_cases(registry) if case.case_role == "core_rq3"}
    core_audit = [row for row in audit_rows if row["case_id"] in core_ids]
    all_detected = all(
        row["anomaly_detection_support"] == "DETECTION_SUPPORTED" for row in core_audit
    )
    separated = sum(
        row["temporal_candidate_behaviour"] == CandidateBehaviour.PERSISTENT_SEPARATION.value
        for row in core_audit
    )
    if all_detected and all(
        row["unique_mechanism_isolation_support"] != "UNIQUE_DIAGNOSIS_NOT_SUPPORTED"
        for row in core_audit
    ):
        verdict = "TEMPORALLY_SPECIFIC_AND_INTERPRETABLE"
    elif all_detected and separated >= 2:
        verdict = "DETECTION_STRONG_INTERPRETATION_PARTIAL"
    elif any(row["anomaly_detection_support"] == "DETECTION_SUPPORTED" for row in core_audit):
        verdict = "EVENT_ASSOCIATION_PRESENT_BUT_SPECIFICITY_LIMITED"
    else:
        verdict = "LIMITED_EVENT_SPECIFICITY_AND_MECHANISM_ISOLATION"
    return audit_rows, master_rows, verdict


def interpretation_audit_markdown(frame: pd.DataFrame) -> str:
    def display(value: Any, digits: int = 3) -> str:
        if isinstance(value, str):
            return value
        if pd.isna(value):
            return "NOT_AVAILABLE"
        return f"{float(value):.{digits}f}"

    lines = [
        "# Automated interpretation audit",
        "",
        "Every answer below is calculated from the frozen detector, registry, and Fuzzy-FMEA outputs. Lead time is to a registered event/maintenance milestone, not true physical onset.",
        "",
    ]
    for row in frame.itertuples(index=False):
        lines.extend(
            [
                f"## {row.case_id}",
                "",
                f"1. Abnormal thermal behaviour before milestone: {row.abnormal_thermal_behaviour_detected_before_registered_event}.",
                f"2. Independent/coordinated lead time: {display(row.independent_lead_time_to_registered_event_or_maintenance_milestone_days)} / {display(row.coordinated_lead_time_to_registered_event_or_maintenance_milestone_days)} days.",
                f"3. Enriched versus same-turbine background: {row.abnormal_activity_enriched_vs_same_turbine_background_30d} (30d coordinated RR={display(row.coordinated_30d_rate_ratio)}).",
                f"4. Episode occupancy approaching milestone: {row.episode_occupancy_as_event_approached}.",
                f"5. 30/14/7 temporal corroboration: {row.temporally_corroborated_30_14_7}.",
                f"6. Most compatible rule at first coordinated episode: {row.most_compatible_fuzzy_rule_at_first_coordinated_episode} (support={display(row.leading_rule_support_at_first_coordinated_episode)}).",
                f"7. Rule remained separated: {row.rule_remained_separated_from_alternatives}; behaviour={row.temporal_candidate_behaviour}.",
                f"8. Candidates converged as residual severity increased: {row.candidates_converged_as_residual_severity_increased}.",
                f"9. Evidence labels: {row.anomaly_detection_support}; {row.physical_interpretation_support}; {row.unique_mechanism_isolation_support}.",
                f"10. Cannot conclude: {row.cannot_conclude}",
                "",
            ]
        )
    return "\n".join(lines)


def write_final_report(
    path: Path,
    burden: pd.DataFrame,
    master: pd.DataFrame,
    audit: pd.DataFrame,
    verdict: str,
    verification: dict[str, Any],
    config: dict[str, Any],
) -> None:
    burden_view = burden[
        [
            "strategy",
            "persistent_episode_count",
            "episodes_per_turbine_year",
            "persistent_alarm_hours",
            "alarm_hours_per_turbine_year",
            "alarm_occupancy_percent",
            "median_episode_duration_hours",
            "p90_episode_duration_hours",
            "maximum_episode_duration_hours",
        ]
    ].copy()
    lines = [
        "# Final thesis results enhancement - reporting only",
        "",
        "## Freeze verification",
        "",
        *[f"- {key}: {'YES' if value else 'NO'}" for key, value in verification["status"].items()],
        "",
        "## RQ2 operational alarm burden",
        "",
        markdown_table(burden_view),
        "",
        "The two burden measures use separate axes in the comparison figure. "
        f"All denominators are {float(burden['valid_hours'].iloc[0]):,.0f} observed validation hours "
        f"({float(burden['observed_turbine_years'].iloc[0]):.3f} turbine-years).",
        "",
        "## RQ3 cross-case results",
        "",
        markdown_table(master),
        "",
        "## Automated evidence labels",
        "",
        markdown_table(
            audit[
                [
                    "case_id",
                    "anomaly_detection_support",
                    "physical_interpretation_support",
                    "unique_mechanism_isolation_support",
                    "temporal_candidate_behaviour",
                ]
            ]
        ),
        "",
        "## Final method verdict",
        "",
        f"**{VERDICT_CODES[verdict]}. {verdict}**",
        "",
        f"Interpretation ceiling: {config['interpretation_ceiling']}",
        "",
        "This closes methodology development. No additional detector, model, fuzzy system, membership, rule, threshold, sensor, or tuning step is proposed.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("verify", "results"))
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=REPO_ROOT / "artifacts" / "kelmarsh_2022_2024_v2",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "kelmarsh_2022_2024" / "final_reporting_v1",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return verify_inputs(args) if args.phase == "verify" else run_results(args)


if __name__ == "__main__":
    raise SystemExit(main())
