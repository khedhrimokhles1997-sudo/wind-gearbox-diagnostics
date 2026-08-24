# ruff: noqa: E501
"""Gated exploratory Fuzzy-FMEA v2 healthy reference and monitoring analysis."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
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

from app.data.continuity import TimestampContinuityPolicy  # noqa: E402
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
from app.fmea.episode_evaluation import (  # noqa: E402
    FmeaEpisodeEvidence,
    evaluate_fmea_episode,
)
from app.fmea.fuzzy_v2 import (  # noqa: E402
    FuzzyBounds,
    FuzzyEvaluationState,
    categorical_state,
    empirical_percentile,
    evaluate_fuzzy_rules,
    fuzzy_memberships,
    summarize_episode_rule,
    thermal_phenotype,
)
from app.fmea.knowledge_base import (  # noqa: E402
    FmeaKnowledgeBase,
    PatternState,
    default_ruleset_path,
)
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
CONFIG_PATH = REPO_ROOT / "configs" / "kelmarsh_fuzzy_fmea_v2.yaml"
FMEA_PATH = default_ruleset_path()
PRESPEC_NAME = "fuzzy_fmea_v2_prespecification.md"
REFERENCE_CSV = "fuzzy_fmea_v2_healthy_reference.csv"
REFERENCE_REPORT = "fuzzy_fmea_v2_healthy_reference_report.md"
FREEZE_NAME = "fuzzy_fmea_v2_freeze.json"
AUDIT_NAME = "fuzzy_fmea_v2_audit_log.jsonl"


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def load_config() -> dict[str, Any]:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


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
        return str(value).replace("|", "\\|").replace("\n", " ")

    columns = [cell(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    lines.extend(
        "| " + " | ".join(cell(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    )
    return "\n".join(lines)


def audit_event(path: Path, event: str, **details: Any) -> None:
    payload = {"timestamp_utc": utc_now(), "event": event, **details}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=str) + "\n")


def git_value(*args: str) -> str:
    executable = shutil.which("git")
    if executable is None and os.name == "nt":
        candidate = Path.home() / "AppData" / "Local" / "Programs" / "Git" / "cmd" / "git.exe"
        executable = str(candidate) if candidate.is_file() else None
    if executable is None:
        raise RuntimeError("Git executable is required for the v2 freeze")
    return subprocess.run(
        [executable, *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def artifact_paths(artifacts: Path, config: dict[str, Any]) -> dict[str, Path]:
    experiment = artifacts / str(config["experiment_id"])
    evaluation = experiment / "evaluation"
    final_output = REPO_ROOT / str(config["parent_final_results_directory"])
    return {
        "experiment": experiment,
        "evaluation": evaluation,
        "ewma_validation": evaluation / "ewma_validation.parquet",
        "detections_validation": evaluation / "detections_validation.parquet",
        "ewma_test": evaluation / "ewma_test.parquet",
        "detections_test": evaluation / "detections_test.parquet",
        "registry": evaluation / "event_registry.json",
        "final_freeze": final_output / "final_pre_results_freeze.json",
        "sensitivity": final_output / "rq2_prespecified_sensitivity.json",
    }


def verify_expected_hashes(paths: dict[str, Path], config: dict[str, Any]) -> dict[str, str]:
    expected = config["expected_hashes"]
    actual = {
        "final_pre_results_freeze": sha256_file(paths["final_freeze"]),
        "fmea_v1_yaml": sha256_file(FMEA_PATH),
        "parent_protocol": sha256_file(REPO_ROOT / str(config["parent_protocol"])),
        "ewma_validation": sha256_file(paths["ewma_validation"]),
        "detections_validation": sha256_file(paths["detections_validation"]),
        "ewma_test": sha256_file(paths["ewma_test"]),
        "detections_test": sha256_file(paths["detections_test"]),
    }
    mismatches = {
        key: {"expected": expected[key], "actual": value}
        for key, value in actual.items()
        if value != expected[key]
    }
    if mismatches:
        raise RuntimeError(f"Frozen parent artifact hash mismatch: {mismatches}")
    return actual


def bounds_from_frame(frame: pd.DataFrame) -> dict[str, FuzzyBounds]:
    result: dict[str, FuzzyBounds] = {}
    for target in TARGETS:
        target_frame = frame.loc[frame["target"].eq(target)]
        lower = target_frame["lower_control_limit"].drop_duplicates()
        upper = target_frame["upper_control_limit"].drop_duplicates()
        if len(lower) != 1 or len(upper) != 1:
            raise RuntimeError(f"Frozen bounds are not constant for {target}")
        result[target] = FuzzyBounds(float(lower.iloc[0]), float(upper.iloc[0]))
    return result


def bounds_payload(bounds: dict[str, FuzzyBounds]) -> dict[str, dict[str, float]]:
    return {
        target: {"lower": item.lower, "upper": item.upper}
        for target, item in sorted(bounds.items())
    }


def wide_ewma(frame: pd.DataFrame) -> pd.DataFrame:
    wide = (
        frame.pivot(index=["turbine", "timestamp_utc"], columns="target", values="ewma")
        .reset_index()
        .sort_values(["turbine", "timestamp_utc"])
        .reset_index(drop=True)
    )
    return wide


def rule_mapping(knowledge_base: FmeaKnowledgeBase) -> list[dict[str, Any]]:
    return [
        {
            "rule_id": rule.id,
            "mechanism": rule.mechanism,
            "antecedents": {
                signal: requirement.state.value
                for signal, requirement in rule.residual_pattern.items()
            },
            "fuzzy_translation": {
                signal: (
                    "1"
                    if requirement.state is PatternState.ANY
                    else f"mu_{requirement.state.value.upper()}"
                )
                for signal, requirement in rule.residual_pattern.items()
            },
            "and_operator": "minimum",
        }
        for rule in knowledge_base.rules
    ]


def healthy_reference_rows(
    frame: pd.DataFrame,
    knowledge_base: FmeaKnowledgeBase,
    bounds: dict[str, FuzzyBounds],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in wide_ewma(frame).itertuples(index=False):
        values = {OIL: float(getattr(item, OIL)), BEARING: float(getattr(item, BEARING))}
        for match in evaluate_fuzzy_rules(knowledge_base, values, bounds):
            if match.evaluation_state is FuzzyEvaluationState.NOT_EVALUABLE:
                continue
            rows.append(
                {
                    "turbine": item.turbine,
                    "timestamp_utc": pd.Timestamp(item.timestamp_utc).isoformat(),
                    "rule_id": match.rule_id,
                    "mechanism": match.mechanism,
                    "support": match.support,
                    "evaluation_state": match.evaluation_state.value,
                }
            )
    return rows


def healthy_report(reference: pd.DataFrame, knowledge_base: FmeaKnowledgeBase) -> str:
    rows = []
    for (rule_id, mechanism), group in reference.groupby(["rule_id", "mechanism"], observed=True):
        support = group["support"]
        rows.append(
            {
                "Rule": rule_id,
                "Candidate mechanism": mechanism,
                "N healthy points": len(support),
                "Minimum": f"{support.min():.4f}",
                "Median": f"{support.median():.4f}",
                "95th percentile": f"{support.quantile(0.95):.4f}",
                "Maximum": f"{support.max():.4f}",
                "Support > 0": _count_percent(int(support.gt(0).sum()), len(support)),
            }
        )
    not_evaluable = [
        rule.id for rule in knowledge_base.rules if rule.id not in set(reference["rule_id"])
    ]
    return (
        "# Fuzzy-FMEA v2 healthy reference\n\n"
        "This post-freeze exploratory reference uses every two-channel timestamp in frozen 2022 VALIDATION. Rule-support intensities are Mamdani/minimum matching degrees, not failure probabilities. The empirical percentile for an event value is the proportion of the rule's healthy supports less than or equal to that value.\n\n"
        + markdown_table(pd.DataFrame(rows))
        + "\n\n"
        + f"Not evaluable with the modelled channels: {', '.join(not_evaluable) or 'none'}. No unavailable channel was substituted.\n\n"
        + "Membership positions are the unchanged detector boundaries; no 2023-2024 outcome was accessed to construct this reference.\n"
    )


def write_membership_figure(path: Path, bounds: dict[str, FuzzyBounds]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    labels = ((OIL, "Oil EWMA"), (BEARING, "Bearing EWMA"))
    for axis, (target, title) in zip(axes, labels, strict=True):
        boundary = bounds[target]
        extent = 1.35 * max(-boundary.lower, boundary.upper)
        grid = np.linspace(-extent, extent, 801)
        memberships = [fuzzy_memberships(value, boundary) for value in grid]
        axis.plot(grid, [item.low for item in memberships], label="LOW", color="#2B6CB0")
        axis.plot(grid, [item.normal for item in memberships], label="NORMAL", color="#4A7C59")
        axis.plot(grid, [item.high for item in memberships], label="HIGH", color="#B03A2E")
        axis.axvline(boundary.lower, color="black", linestyle="--", linewidth=0.8)
        axis.axvline(0.0, color="grey", linestyle=":", linewidth=0.8)
        axis.axvline(boundary.upper, color="black", linestyle="--", linewidth=0.8)
        axis.set(title=title, xlabel="Frozen EWMA interpretation value", ylim=(-0.02, 1.02))
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Membership degree")
    axes[1].legend(loc="upper right")
    fig.suptitle("Exploratory Fuzzy-FMEA v2 memberships (frozen L/U)")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def matched_multipliers(path: Path) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload["configurations"][0]["matched"]["matched_outcomes"]
    result = {str(row["strategy"]): float(row["multiplier"]) for row in rows}
    expected = {strategy.value for strategy in TwoTargetStrategy}
    if set(result) != expected:
        raise RuntimeError(f"Matched strategy multipliers incomplete: {result}")
    return result


def prefreeze(args: argparse.Namespace) -> int:
    config = load_config()
    paths = artifact_paths(args.artifacts, config)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    audit = output / AUDIT_NAME
    audit.write_text("", encoding="utf-8")
    audit_event(audit, "FUZZY_V2_PREFREEZE_STARTED", monitoring_outcomes_accessed=False)

    final_digest = verify_hashed_freeze(paths["final_freeze"])
    if final_digest != config["expected_hashes"]["final_pre_results_freeze"]:
        raise RuntimeError("Unexpected parent final-results freeze")
    hashes = verify_expected_hashes(paths, config)
    audit_event(
        audit,
        "PARENT_HASHES_VERIFIED",
        note="monitoring artifacts byte-hashed only; outcomes not parsed",
        monitoring_outcomes_accessed=False,
    )
    if git_value("status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError("Tracked worktree must be clean before the fuzzy-v2 freeze")

    knowledge_base = FmeaKnowledgeBase.load(FMEA_PATH)
    validation = pd.read_parquet(paths["ewma_validation"])
    bounds = bounds_from_frame(validation)
    rows = healthy_reference_rows(validation, knowledge_base, bounds)
    reference_path = output / REFERENCE_CSV
    write_rows(reference_path, rows)
    reference = pd.DataFrame(rows)
    report_path = output / REFERENCE_REPORT
    report_path.write_text(healthy_report(reference, knowledge_base), encoding="utf-8")
    figure_path = output / "fuzzy_membership_functions.png"
    write_membership_figure(figure_path, bounds)
    audit_event(
        audit,
        "HEALTHY_2022_VALIDATION_REFERENCE_COMPLETE",
        healthy_rows=len(reference),
        monitoring_outcomes_accessed=False,
    )

    mapping = rule_mapping(knowledge_base)
    membership = config["membership"]
    procedure = {
        "partition": "frozen healthy 2022 VALIDATION",
        "unit": "one two-channel timestamp per evaluable rule",
        "inclusion": "all stored validation EWMA rows with both thermal channels",
        "percentile": config["summaries"]["healthy_percentile_definition"],
        "monitoring_used": False,
    }
    freeze = {
        "pre_results_freeze": "PASSED",
        "fuzzy_fmea_v2_freeze": "PASSED",
        "created_at_utc": utc_now(),
        "post_freeze_exploratory": True,
        "protocol_path": str(CONFIG_PATH.relative_to(REPO_ROOT)),
        "protocol_sha256": sha256_file(CONFIG_PATH),
        "prespecification_sha256": sha256_file(output / PRESPEC_NAME),
        "code_commit": git_value("rev-parse", "HEAD"),
        "implementation_sha256": sha256_file(BACKEND / "app" / "fmea" / "fuzzy_v2.py"),
        "membership_specification": membership,
        "membership_specification_sha256": hashlib.sha256(
            canonical_json_bytes(membership)
        ).hexdigest(),
        "rule_mapping": mapping,
        "rule_mapping_sha256": hashlib.sha256(canonical_json_bytes({"rules": mapping})).hexdigest(),
        "fmea_v1": {
            "path": str(FMEA_PATH.relative_to(REPO_ROOT)),
            "sha256": hashes["fmea_v1_yaml"],
        },
        "thresholds_and_bounds": bounds_payload(bounds),
        "healthy_reference_procedure": procedure,
        "healthy_reference_csv_sha256": sha256_file(reference_path),
        "healthy_reference_report_sha256": sha256_file(report_path),
        "membership_figure_sha256": sha256_file(figure_path),
        "parent_hashes": hashes,
        "matched_strategy_multipliers": matched_multipliers(paths["sensitivity"]),
        "matched_sensitivity_artifact_sha256": sha256_file(paths["sensitivity"]),
        "frozen_scope": config["scope"],
        "frozen_inference": config["inference"],
        "frozen_summaries": config["summaries"],
        "interpretation_ceiling": config["interpretation_ceiling"],
        "monitoring_outcomes_accessed_before_freeze": False,
    }
    digest = write_hashed_freeze(freeze, output / FREEZE_NAME)
    audit_event(
        audit,
        "FUZZY_V2_FREEZE_WRITTEN_AND_HASHED",
        freeze_sha256=digest,
        monitoring_outcomes_accessed=False,
    )
    print(f"FUZZY_FMEA_V2_PREFREEZE: PASSED\nV2_FREEZE_SHA256: {digest}")
    return 0


def load_registry(path: Path) -> EventRegistry:
    raw = json.loads(path.read_text(encoding="utf-8"))
    for derived in ("registry_hash", "case_count", "milestone_count", "turbines_represented"):
        raw.pop(derived, None)
    return EventRegistry.model_validate(raw)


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


def all_frozen_episodes(
    ewma: list[EwmaSeries],
    detections: list[DetectionSeries],
    multipliers: dict[str, float],
) -> list[AlarmEpisode]:
    episodes = extract_alarm_episodes(
        detections,
        ewma=ewma,
        min_samples=3,
        continuity=TimestampContinuityPolicy(),
    )
    for strategy in TwoTargetStrategy:
        pipeline = TwoTargetMonitoringPipeline(ewma, strategy=strategy, targets=TARGETS)
        states = pipeline.alarm_states(multipliers[strategy.value])
        episodes.extend(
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
        )
    return sorted(
        episodes,
        key=lambda item: (item.turbine, item.episode_start, item.target_or_strategy),
    )


def episode_v1_evidence(case: RegistryEntry, episode: AlarmEpisode) -> FmeaEpisodeEvidence:
    coordinated = episode.target_or_strategy == TwoTargetStrategy.COORDINATED_SAME_DIRECTION.value
    oil_direction = episode.direction if coordinated or episode.target_or_strategy == OIL else None
    bearing_direction = (
        episode.direction if coordinated or episode.target_or_strategy == BEARING else None
    )
    return FmeaEpisodeEvidence(
        case_id=case.case_id,
        turbine=case.turbine,
        episode_start=pd.Timestamp(episode.episode_start),
        episode_end=pd.Timestamp(episode.episode_end),
        oil_residual_direction=oil_direction,
        bearing_residual_direction=bearing_direction,
        persistence_samples=episode.sample_count,
        persistence_qualified=episode.persistence_qualified,
        representative_magnitude=episode.mean_ewma,
        peak_magnitude=episode.maximum_ewma,
        relative_timing=(
            "same-timestamp same-direction thermal alarm"
            if coordinated
            else "single/union episode; counterpart direction not inferred for FMEA v1"
        ),
        load_context="reported descriptively only; FMEA v1 defines no mechanical load threshold",
        simultaneous=coordinated,
    )


def selected_case_episodes(
    case: RegistryEntry,
    episodes: list[AlarmEpisode],
    association_days: int,
) -> list[AlarmEpisode]:
    start = pd.Timestamp(case.start_utc)
    end = pd.Timestamp(case.end_utc or case.start_utc)
    lower = start - pd.Timedelta(days=association_days)
    return [
        episode
        for episode in episodes
        if episode.persistence_qualified
        and episode.turbine == case.turbine
        and lower <= pd.Timestamp(episode.episode_start) <= end
    ]


def episode_rows(
    registry: EventRegistry,
    episodes: list[AlarmEpisode],
    monitoring_wide: pd.DataFrame,
    knowledge_base: FmeaKnowledgeBase,
    bounds: dict[str, FuzzyBounds],
    references: dict[str, np.ndarray],
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    wide_by_turbine = {
        turbine: group.set_index("timestamp_utc").sort_index()
        for turbine, group in monitoring_wide.groupby("turbine", observed=True)
    }
    long_rows: list[dict[str, Any]] = []
    episode_output: list[dict[str, Any]] = []
    association_days = int(config["scope"]["association_days"])
    overlap_margin = float(config["summaries"]["strong_overlap_margin_max"])

    for case in registry.cases:
        if not case.eligible_for_detection:
            continue
        candidates = selected_case_episodes(case, episodes, association_days)
        for number, episode in enumerate(candidates, start=1):
            episode_id = f"{case.case_id}-E{number:04d}"
            indexed = wide_by_turbine[case.turbine]
            selected = indexed.loc[
                (indexed.index >= pd.Timestamp(episode.episode_start))
                & (indexed.index <= pd.Timestamp(episode.episode_end))
            ].reset_index()
            if len(selected) != episode.sample_count:
                raise RuntimeError(
                    f"Episode {episode_id} has {episode.sample_count} detector samples but "
                    f"{len(selected)} two-channel EWMA samples"
                )
            oil_states = [categorical_state(value, bounds[OIL]) for value in selected[OIL]]
            bearing_states = [
                categorical_state(value, bounds[BEARING]) for value in selected[BEARING]
            ]
            phenotype = thermal_phenotype(oil_states, bearing_states)
            summaries = []
            for rule in knowledge_base.rules:
                summary = summarize_episode_rule(
                    rule,
                    selected["timestamp_utc"],
                    {OIL: selected[OIL], BEARING: selected[BEARING]},
                    bounds,
                )
                summaries.append(summary)
                row = {
                    "case_id": case.case_id,
                    "episode_id": episode_id,
                    "turbine": case.turbine,
                    "episode_source": episode.target_or_strategy,
                    "episode_start_utc": pd.Timestamp(episode.episode_start).isoformat(),
                    "episode_end_utc": pd.Timestamp(episode.episode_end).isoformat(),
                    "rule_id": summary.rule_id,
                    "mechanism": summary.mechanism,
                    "evaluation_state": summary.evaluation_state.value,
                    "support_at_onset": summary.support_at_onset,
                    "maximum_support": summary.maximum_support,
                    "median_support": summary.median_support,
                    "maximum_support_timestamp_utc": summary.maximum_support_timestamp_utc,
                }
                if summary.evaluation_state is FuzzyEvaluationState.EVALUABLE:
                    reference = references[summary.rule_id]
                    row.update(
                        {
                            "onset_healthy_reference_percentile": empirical_percentile(
                                reference, float(summary.support_at_onset)
                            ),
                            "maximum_healthy_reference_percentile": empirical_percentile(
                                reference, float(summary.maximum_support)
                            ),
                            "median_healthy_reference_percentile": empirical_percentile(
                                reference, float(summary.median_support)
                            ),
                        }
                    )
                long_rows.append(row)

            evaluable = [item for item in summaries if item.rule_id in RULE_IDS]
            ranked = sorted(
                evaluable,
                key=lambda item: (
                    -float(item.maximum_support or 0.0),
                    -float(item.median_support or 0.0),
                    item.rule_id,
                ),
            )
            first, second = ranked[:2]
            first_support = float(first.maximum_support or 0.0)
            second_support = float(second.maximum_support or 0.0)
            margin = first_support - second_support
            has_candidate = first_support > 0.0
            leading = first.mechanism if has_candidate else "NONE"
            runner_up = second.mechanism if has_candidate else "NONE"
            retained = (
                f"{leading}|{runner_up}" if has_candidate and margin <= overlap_margin else leading
            )
            v1 = evaluate_fmea_episode(
                knowledge_base,
                episode_v1_evidence(case, episode),
                case_rq3_eligible=case.eligible_for_RQ3,
            )
            row = {
                "case_id": case.case_id,
                "episode_id": episode_id,
                "turbine": case.turbine,
                "case_role": case.case_role,
                "event_category": case.event_category,
                "context_only": case.context_only,
                "eligible_for_RQ3": case.eligible_for_RQ3,
                "association_window_days": association_days,
                "episode_source": episode.target_or_strategy,
                "episode_direction": episode.direction,
                "episode_start_utc": pd.Timestamp(episode.episode_start).isoformat(),
                "episode_end_utc": pd.Timestamp(episode.episode_end).isoformat(),
                "persistence_samples": episode.sample_count,
                "persistence_qualified": episode.persistence_qualified,
                "gap_terminated": episode.gap_terminated,
                "direction_terminated": episode.direction_terminated,
                "thermal_phenotype": phenotype,
                "leading_candidate": leading,
                "retained_leading_candidates": retained,
                "leading_support": first_support,
                "second_candidate": runner_up,
                "second_support": second_support,
                "support_margin": margin,
                "candidates_overlap_strongly": bool(has_candidate and margin <= overlap_margin),
                "leading_healthy_reference_percentile": (
                    empirical_percentile(references[first.rule_id], first_support)
                    if has_candidate
                    else None
                ),
                "fmea_v1_headline_outcome": v1.headline_outcome.value,
                "fmea_v1_best_support_state": v1.best_support_state.value,
                "fmea_v1_matched_rule_ids": "|".join(v1.matched_rule_ids),
                "fmea_v1_rule_profile": ";".join(
                    f"{item.rule_id}:{item.evidence_state.value}" for item in v1.rule_results
                ),
                "operating_context": "No new load threshold; frozen FMEA-v1 context retained.",
                "interpretation_ceiling": config["interpretation_ceiling"],
            }
            for item in v1.rule_results:
                row[f"{item.rule_id}_v1_evidence_state"] = item.evidence_state.value
            for summary in summaries:
                row[f"{summary.rule_id}_support_at_onset"] = summary.support_at_onset
                row[f"{summary.rule_id}_maximum_support"] = summary.maximum_support
                row[f"{summary.rule_id}_median_support"] = summary.median_support
                row[f"{summary.rule_id}_maximum_timestamp_utc"] = (
                    summary.maximum_support_timestamp_utc
                )
            episode_output.append(row)
    return episode_output, long_rows


def case_summary_rows(
    registry: EventRegistry,
    episode_frame: pd.DataFrame,
    reference: pd.DataFrame,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    references = {
        rule_id: group["support"].to_numpy(dtype=float)
        for rule_id, group in reference.groupby("rule_id", observed=True)
    }
    mechanisms = {
        row.rule_id: row.mechanism
        for row in reference[["rule_id", "mechanism"]].drop_duplicates().itertuples(index=False)
    }
    rows: list[dict[str, Any]] = []
    overlap = float(config["summaries"]["strong_overlap_margin_max"])
    narrowing_percentile = float(config["summaries"]["meaningful_narrowing_percentile_min"])
    for case in registry.cases:
        if not case.eligible_for_detection:
            continue
        group = episode_frame.loc[episode_frame["case_id"].eq(case.case_id)]
        total = len(group)
        rule_stats = {}
        for rule_id in RULE_IDS:
            maxima = group[f"{rule_id}_maximum_support"].dropna().astype(float)
            medians = group[f"{rule_id}_median_support"].dropna().astype(float)
            maximum = float(maxima.max()) if len(maxima) else 0.0
            median = float(medians.median()) if len(medians) else 0.0
            rule_stats[rule_id] = {
                "maximum": maximum,
                "median": median,
                "percentile": empirical_percentile(references[rule_id], maximum),
            }
        ranked = sorted(
            RULE_IDS,
            key=lambda rule_id: (
                -rule_stats[rule_id]["maximum"],
                -rule_stats[rule_id]["median"],
                rule_id,
            ),
        )
        first, second = ranked[:2]
        first_support = rule_stats[first]["maximum"]
        second_support = rule_stats[second]["maximum"]
        margin = first_support - second_support
        has_candidate = first_support > 0.0
        strong_overlap = bool(has_candidate and margin <= overlap)
        meaningful = bool(
            has_candidate
            and margin > overlap
            and rule_stats[first]["percentile"] >= narrowing_percentile
        )
        phenotype = _distribution(group["thermal_phenotype"], total)
        v1_profile = _distribution(group["fmea_v1_headline_outcome"], total)
        dominant = _dominant(group["thermal_phenotype"], total)
        row: dict[str, Any] = {
            "case_id": case.case_id,
            "turbine": case.turbine,
            "case_role": case.case_role,
            "eligible_for_RQ3": case.eligible_for_RQ3,
            "persistence_qualified_episodes": total,
            "thermal_phenotype_distribution": phenotype,
            "dominant_thermal_phenotype": dominant,
            "fmea_v1_categorical_profile": v1_profile,
            "leading_candidate": mechanisms[first] if has_candidate else "NONE",
            "leading_rule_id": first if has_candidate else "NONE",
            "leading_support": first_support,
            "second_candidate": mechanisms[second] if has_candidate else "NONE",
            "second_rule_id": second if has_candidate else "NONE",
            "second_support": second_support,
            "support_margin": margin,
            "leading_healthy_reference_percentile": (
                rule_stats[first]["percentile"] if has_candidate else None
            ),
            "candidate_mechanisms_overlap_strongly": strong_overlap,
            "evidence_meaningfully_narrows_mechanism_family": meaningful,
            "available_thermal_signals_remain_insufficient": not meaningful,
            "interpretation_ceiling": config["interpretation_ceiling"],
        }
        for rule_id in RULE_IDS:
            row[f"{rule_id}_maximum_support"] = rule_stats[rule_id]["maximum"]
            row[f"{rule_id}_median_support"] = rule_stats[rule_id]["median"]
            row[f"{rule_id}_maximum_healthy_reference_percentile"] = rule_stats[rule_id][
                "percentile"
            ]
        rows.append(row)
    return rows


def _count_percent(count: int, total: int) -> str:
    percent = 100.0 * count / total if total else 0.0
    return f"{count} / {total} ({percent:.1f}%)"


def _distribution(values: pd.Series, total: int) -> str:
    counts = Counter(str(value) for value in values)
    return (
        "; ".join(
            f"{label}: {_count_percent(count, total)}" for label, count in sorted(counts.items())
        )
        or f"none: {_count_percent(0, total)}"
    )


def _dominant(values: pd.Series, total: int) -> str:
    counts = Counter(str(value) for value in values)
    if not counts:
        return f"none: {_count_percent(0, total)}"
    label, count = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0]
    return f"{label}: {_count_percent(count, total)}"


def support_timeline(
    frame: pd.DataFrame,
    knowledge_base: FmeaKnowledgeBase,
    bounds: dict[str, FuzzyBounds],
) -> pd.DataFrame:
    rows = []
    for item in frame.itertuples(index=False):
        matches = evaluate_fuzzy_rules(
            knowledge_base,
            {OIL: float(getattr(item, OIL)), BEARING: float(getattr(item, BEARING))},
            bounds,
        )
        rows.append(
            {
                "timestamp_utc": item.timestamp_utc,
                **{match.rule_id: match.support for match in matches if match.rule_id in RULE_IDS},
            }
        )
    return pd.DataFrame(rows)


def write_case_timelines(
    registry: EventRegistry,
    monitoring_wide: pd.DataFrame,
    knowledge_base: FmeaKnowledgeBase,
    bounds: dict[str, FuzzyBounds],
    output: Path,
    association_days: int,
) -> None:
    colors = {
        "FMEA-001": "#0B6672",
        "FMEA-002": "#8E2727",
        "FMEA-003": "#8A5606",
        "FMEA-004": "#4C7A8A",
    }
    for case in registry.cases:
        if not case.eligible_for_detection:
            continue
        lower = pd.Timestamp(case.start_utc) - pd.Timedelta(days=association_days)
        upper = pd.Timestamp(case.end_utc or case.start_utc)
        selected = monitoring_wide.loc[
            monitoring_wide["turbine"].eq(case.turbine)
            & monitoring_wide["timestamp_utc"].between(lower, upper)
        ].copy()
        timeline = support_timeline(selected, knowledge_base, bounds)
        fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True, height_ratios=(1.3, 1.0))
        axes[0].plot(selected["timestamp_utc"], selected[OIL], label="Oil EWMA", linewidth=0.8)
        axes[0].plot(
            selected["timestamp_utc"], selected[BEARING], label="Bearing EWMA", linewidth=0.8
        )
        for target, color in ((OIL, "#1f77b4"), (BEARING, "#ff7f0e")):
            axes[0].axhline(bounds[target].upper, color=color, linestyle="--", linewidth=0.7)
            axes[0].axhline(bounds[target].lower, color=color, linestyle="--", linewidth=0.7)
        milestones = [item for item in registry.milestones if item.case_id == case.case_id]
        for milestone in milestones:
            stamp = pd.Timestamp(milestone.start_utc)
            if lower <= stamp <= upper:
                axes[0].axvline(stamp, color="black", alpha=0.18, linewidth=0.6)
        axes[0].set_ylabel("EWMA / frozen bounds")
        axes[0].legend(ncol=2, loc="upper right")
        axes[0].grid(alpha=0.15)
        for rule_id in RULE_IDS:
            axes[1].plot(
                timeline["timestamp_utc"],
                timeline[rule_id],
                label=rule_id,
                color=colors[rule_id],
                linewidth=0.8,
            )
        axes[1].set(ylabel="Rule-support intensity", xlabel="UTC", ylim=(-0.02, 1.02))
        axes[1].legend(ncol=4, loc="upper right")
        axes[1].grid(alpha=0.15)
        fig.suptitle(f"Exploratory Fuzzy-FMEA v2 — {case.case_id}")
        fig.tight_layout()
        fig.savefig(output / f"fuzzy_fmea_case_timeline_{case.case_id}.png", dpi=170)
        plt.close(fig)


def write_heatmap(case_frame: pd.DataFrame, output: Path) -> None:
    matrix = case_frame.set_index("case_id")[[f"{rule_id}_maximum_support" for rule_id in RULE_IDS]]
    fig, axis = plt.subplots(figsize=(8, max(3.5, 0.8 * len(matrix))))
    image = axis.imshow(matrix.to_numpy(dtype=float), cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    axis.set_xticks(range(len(RULE_IDS)), labels=RULE_IDS)
    axis.set_yticks(range(len(matrix)), labels=matrix.index)
    for row in range(len(matrix)):
        for column in range(len(RULE_IDS)):
            value = float(matrix.iloc[row, column])
            axis.text(column, row, f"{value:.2f}", ha="center", va="center", color="black")
    axis.set_title("Case x mechanism: maximum episode support (prespecified)")
    fig.colorbar(image, ax=axis, label="Maximum rule-support intensity")
    fig.tight_layout()
    fig.savefig(output / "fuzzy_fmea_cross_case_heatmap.png", dpi=180)
    plt.close(fig)


def write_healthy_vs_event(reference: pd.DataFrame, cases: pd.DataFrame, output: Path) -> None:
    distributions = [
        reference.loc[reference["rule_id"].eq(rule_id), "support"].to_numpy(dtype=float)
        for rule_id in RULE_IDS
    ]
    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.boxplot(distributions, tick_labels=RULE_IDS, showfliers=False, whis=(5, 95))
    offsets = np.linspace(-0.18, 0.18, max(len(cases), 1))
    for offset, (_, case) in zip(offsets, cases.iterrows(), strict=True):
        values = [float(case[f"{rule_id}_maximum_support"]) for rule_id in RULE_IDS]
        axis.scatter(
            np.arange(1, 5) + offset,
            values,
            s=30,
            label=case["case_id"],
            alpha=0.85,
        )
    axis.set(
        ylabel="Rule-support intensity",
        title="Healthy validation distributions and event-case maxima",
        ylim=(-0.02, 1.02),
    )
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "fuzzy_fmea_healthy_vs_event.png", dpi=180)
    plt.close(fig)


def comparison_frame(cases: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Case": cases["case_id"],
            "FMEA-v1 result": cases["fmea_v1_categorical_profile"],
            "Dominant thermal phenotype": cases["dominant_thermal_phenotype"],
            "FMEA-001 support": cases["FMEA-001_maximum_support"],
            "FMEA-002 support": cases["FMEA-002_maximum_support"],
            "FMEA-003 support": cases["FMEA-003_maximum_support"],
            "FMEA-004 support": cases["FMEA-004_maximum_support"],
            "Leading candidate": cases["leading_candidate"],
            "Second candidate": cases["second_candidate"],
            "Support margin": cases["support_margin"],
            "Healthy-reference percentile": cases["leading_healthy_reference_percentile"],
            "Interpretation ceiling": cases["interpretation_ceiling"],
        }
    )


def findings_report(cases: pd.DataFrame, comparison: pd.DataFrame) -> str:
    useful = cases.loc[cases["evidence_meaningfully_narrows_mechanism_family"], "case_id"].tolist()
    overlap = cases.loc[cases["candidate_mechanisms_overlap_strongly"], "case_id"].tolist()
    little = cases.loc[cases["available_thermal_signals_remain_insufficient"], "case_id"].tolist()
    lines = [
        "# Exploratory Fuzzy-FMEA v2 monitoring findings",
        "",
        "Fuzzy-FMEA v2 was applied unchanged after its healthy-reference freeze and only to persistence-qualified episodes from the frozen detector. Supports are matching degrees, not probabilities or diagnoses.",
        "",
        markdown_table(comparison),
        "",
        "## Prespecified interpretation",
        "",
        f"- Useful graded narrowing under the prespecified descriptive rule: {', '.join(useful) or 'none'}.",
        f"- Strongly overlapping leading candidates (margin <= 0.10): {', '.join(overlap) or 'none'}.",
        f"- Thermal substrate remains insufficient for meaningful mechanism-family narrowing: {', '.join(little) or 'none'}.",
        "",
    ]
    for row in cases.itertuples(index=False):
        lines.extend(
            [
                f"### {row.case_id}",
                "",
                f"Persistence-qualified episodes: {row.persistence_qualified_episodes}. Dominant phenotype: {row.dominant_thermal_phenotype}. FMEA-v1 profile: {row.fmea_v1_categorical_profile}.",
                f"Leading candidate: {row.leading_candidate} (support {row.leading_support:.3f}); second: {row.second_candidate} (support {row.second_support:.3f}); margin {row.support_margin:.3f}.",
                f"Phenotype distribution: {row.thermal_phenotype_distribution}.",
                f"Interpretation: {'graded evidence narrows the candidate family descriptively' if row.evidence_meaningfully_narrows_mechanism_family else 'the available thermal signals remain insufficient for meaningful mechanism-family narrowing'}.",
                "",
            ]
        )
    lines.append(
        "The unresolved cases are evidence limitations of two overlapping thermal consequences, not software failures.\n"
    )
    return "\n".join(lines)


def monitoring(args: argparse.Namespace) -> int:
    config = load_config()
    paths = artifact_paths(args.artifacts, config)
    output = args.output
    audit = output / AUDIT_NAME
    digest = verify_hashed_freeze(output / FREEZE_NAME)
    freeze = json.loads((output / FREEZE_NAME).read_text(encoding="utf-8"))
    if freeze.get("fuzzy_fmea_v2_freeze") != "PASSED":
        raise RuntimeError("Fuzzy-FMEA v2 freeze did not pass")
    verify_expected_hashes(paths, config)
    if sha256_file(CONFIG_PATH) != freeze["protocol_sha256"]:
        raise RuntimeError("Fuzzy-FMEA v2 protocol changed after freeze")
    if sha256_file(FMEA_PATH) != freeze["fmea_v1"]["sha256"]:
        raise RuntimeError("FMEA-v1 YAML changed after freeze")
    if git_value("rev-parse", "HEAD") != freeze["code_commit"]:
        raise RuntimeError("Code commit changed after the Fuzzy-FMEA v2 freeze")
    if sha256_file(output / REFERENCE_CSV) != freeze["healthy_reference_csv_sha256"]:
        raise RuntimeError("Healthy-reference CSV changed after freeze")
    audit_event(audit, "FUZZY_V2_MONITORING_BARRIER_VALIDATED", freeze_sha256=digest)
    audit_event(
        audit, "MONITORING_ACCESS_GRANTED", scope="stored 2023-2024 EWMA/detection outcomes"
    )

    knowledge_base = FmeaKnowledgeBase.load(FMEA_PATH)
    ewma_frame = pd.read_parquet(paths["ewma_test"])
    detection_frame = pd.read_parquet(paths["detections_test"])
    bounds = {
        target: FuzzyBounds(**payload)
        for target, payload in freeze["thresholds_and_bounds"].items()
    }
    if bounds_payload(bounds) != freeze["thresholds_and_bounds"]:
        raise RuntimeError("Frozen bounds cannot be reconstructed")
    registry = load_registry(paths["registry"])
    streams = ewma_streams(ewma_frame)
    episodes = all_frozen_episodes(
        streams,
        detection_streams(detection_frame),
        {key: float(value) for key, value in freeze["matched_strategy_multipliers"].items()},
    )
    reference = pd.read_csv(output / REFERENCE_CSV)
    references = {
        rule_id: group["support"].to_numpy(dtype=float)
        for rule_id, group in reference.groupby("rule_id", observed=True)
    }
    episode_output, long_output = episode_rows(
        registry,
        episodes,
        wide_ewma(ewma_frame),
        knowledge_base,
        bounds,
        references,
        config,
    )
    write_rows(output / "fuzzy_fmea_v2_episode_results.csv", episode_output)
    write_rows(output / "fuzzy_fmea_v2_episode_rule_support.csv", long_output)
    episode_frame = pd.DataFrame(episode_output)
    case_rows = case_summary_rows(registry, episode_frame, reference, config)
    write_rows(output / "fuzzy_fmea_v2_case_summary.csv", case_rows)
    case_frame = pd.DataFrame(case_rows)
    comparison = comparison_frame(case_frame)
    comparison.to_csv(output / "fuzzy_fmea_v1_vs_v2_master_table.csv", index=False)
    (output / "fuzzy_fmea_v1_vs_v2_master_table.md").write_text(
        "# FMEA-v1 versus exploratory Fuzzy-FMEA v2\n\n" + markdown_table(comparison) + "\n",
        encoding="utf-8",
    )
    (output / "fuzzy_fmea_v2_monitoring_report.md").write_text(
        findings_report(case_frame, comparison), encoding="utf-8"
    )

    monitoring_wide = wide_ewma(ewma_frame)
    write_case_timelines(
        registry,
        monitoring_wide,
        knowledge_base,
        bounds,
        output,
        int(config["scope"]["association_days"]),
    )
    write_heatmap(case_frame, output)
    write_healthy_vs_event(reference, case_frame, output)

    invariant = {
        "V1_UNCHANGED": sha256_file(FMEA_PATH) == config["expected_hashes"]["fmea_v1_yaml"],
        "DETECTOR_UNCHANGED": (
            sha256_file(paths["ewma_test"]) == config["expected_hashes"]["ewma_test"]
            and sha256_file(paths["detections_test"])
            == config["expected_hashes"]["detections_test"]
            and sha256_file(paths["ewma_validation"])
            == config["expected_hashes"]["ewma_validation"]
            and sha256_file(paths["detections_validation"])
            == config["expected_hashes"]["detections_validation"]
        ),
        "fmea_v1_sha256": sha256_file(FMEA_PATH),
        "detector_artifact_sha256": {
            key: sha256_file(paths[key])
            for key in (
                "ewma_validation",
                "detections_validation",
                "ewma_test",
                "detections_test",
            )
        },
        "v2_freeze_sha256": digest,
        "episode_count": len(episode_frame),
        "case_count": len(case_frame),
    }
    json_dump(output / "fuzzy_fmea_v2_invariance.json", invariant)
    audit_event(
        audit,
        "FUZZY_V2_MONITORING_COMPLETE",
        V1_UNCHANGED=invariant["V1_UNCHANGED"],
        DETECTOR_UNCHANGED=invariant["DETECTOR_UNCHANGED"],
        episodes=len(episode_frame),
        cases=len(case_frame),
    )
    passed = bool(invariant["V1_UNCHANGED"] and invariant["DETECTOR_UNCHANGED"])
    print(
        f"FUZZY_FMEA_V2_IMPLEMENTATION: {'PASS' if passed else 'FAIL'}\n"
        f"V1_UNCHANGED: {'YES' if invariant['V1_UNCHANGED'] else 'NO'}\n"
        f"DETECTOR_UNCHANGED: {'YES' if invariant['DETECTOR_UNCHANGED'] else 'NO'}\n"
        f"V2_FREEZE_SHA256: {digest}"
    )
    return 0 if passed else 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prefreeze", "monitoring"))
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=REPO_ROOT / "artifacts" / "kelmarsh_2022_2024_v2",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "outputs" / "kelmarsh_2022_2024" / "fuzzy_fmea_v2",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return prefreeze(args) if args.phase == "prefreeze" else monitoring(args)


if __name__ == "__main__":
    raise SystemExit(main())
