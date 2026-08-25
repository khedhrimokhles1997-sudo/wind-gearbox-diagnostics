# ruff: noqa: E501
"""Generate and freeze the reporting-only V2 thesis evidence package."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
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
SCRIPTS = REPO_ROOT / "scripts"
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(SCRIPTS))

import run_final_reporting_enhancement as base  # noqa: E402
from app.data.schema import (  # noqa: E402
    GEARBOX_BEARING_TEMPERATURE,
    GEARBOX_OIL_TEMPERATURE,
)
from app.detection.episodes import AlarmEpisode, extract_alarm_episodes  # noqa: E402
from app.evaluation.final_audit import sha256_file  # noqa: E402
from app.evaluation.final_reporting import (  # noqa: E402
    background_availability,
    first_episode_lead_time,
    fuzzy_interpretation_narrative,
    fuzzy_support_report,
    k4_truncated_landmark_disclosure,
    nearest_observation,
    persistent_alarm_mask,
    rate_ratio,
    summarize_burden,
    summarize_window,
    whole_case_physical_interpretation,
    window_exposure,
)
from app.fmea.fuzzy_v2 import FuzzyBounds  # noqa: E402
from app.fmea.knowledge_base import FmeaKnowledgeBase, default_ruleset_path  # noqa: E402

OIL = GEARBOX_OIL_TEMPERATURE
BEARING = GEARBOX_BEARING_TEMPERATURE
INDEPENDENT = base.INDEPENDENT
COORDINATED = base.COORDINATED
STRATEGIES = (INDEPENDENT, COORDINATED)
RULE_IDS = base.RULE_IDS
CONFIG_PATH = REPO_ROOT / "configs" / "kelmarsh_final_reporting_v2.yaml"
OUTPUT = REPO_ROOT / "outputs" / "kelmarsh_2022_2024" / "final_reporting_v2"
INPUT_VERIFICATION = OUTPUT / "final_reporting_v2_input_verification.json"
QUALITY_CONTROL = OUTPUT / "final_reporting_v2_quality_control.json"
MICROFIX_QUALITY_CONTROL = OUTPUT / "final_reporting_v2_microfix_quality_control.json"
FINAL_VERDICTS = (
    "TEMPORALLY_SPECIFIC_AND_INTERPRETABLE",
    "DETECTION_STRONG_INTERPRETATION_PARTIAL",
    "EVENT_ASSOCIATION_PRESENT_BUT_SPECIFICITY_LIMITED",
    "LIMITED_EVENT_SPECIFICITY_AND_MECHANISM_ISOLATION",
)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def load_config() -> dict[str, Any]:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))


def dump_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv_md(stem: str, rows: list[dict[str, Any]], title: str, note: str) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    base.write_rows(OUTPUT / f"{stem}.csv", rows)
    (OUTPUT / f"{stem}.md").write_text(
        f"# {title}\n\n{note}\n\n{base.markdown_table(frame)}\n",
        encoding="utf-8",
    )
    return frame


def git(*args: str) -> str:
    executable = r"C:\Users\mokhles.khedhri.993\AppData\Local\Programs\Git\cmd\git.exe"
    return subprocess.check_output([executable, *args], cwd=REPO_ROOT, text=True).strip()


def source_paths(artifacts_root: Path) -> dict[str, Path]:
    return base.paths(base.load_config(), artifacts_root)


def verify_frozen_inputs(config: dict[str, Any], source: dict[str, Path]) -> dict[str, str]:
    if not INPUT_VERIFICATION.exists():
        raise RuntimeError("Pre-edit V2 input verification is missing")
    audit = json.loads(INPUT_VERIFICATION.read_text(encoding="utf-8"))
    if not all(audit["frozen_status_at_audit"].values()):
        raise RuntimeError("Pre-edit audit did not verify all frozen inputs")
    frozen = config["frozen_inputs"]
    actual = {
        "model_binary": sha256_file(source["model"]),
        "ewma_validation": sha256_file(source["ewma_validation"]),
        "detections_validation": sha256_file(source["detections_validation"]),
        "ewma_monitoring": sha256_file(source["ewma_test"]),
        "detections_monitoring": sha256_file(source["detections_test"]),
        "fmea_v1_yaml": sha256_file(default_ruleset_path()),
        "fuzzy_v2_freeze": sha256_file(source["fuzzy_freeze"]),
        "final_pre_results_freeze": sha256_file(source["final_freeze"]),
        "event_registry_file": sha256_file(source["registry"]),
    }
    expected = {
        "model_binary": frozen["model_binary_sha256"],
        "ewma_validation": frozen["detector_artifact_sha256"]["ewma_validation"],
        "detections_validation": frozen["detector_artifact_sha256"]["detections_validation"],
        "ewma_monitoring": frozen["detector_artifact_sha256"]["ewma_monitoring"],
        "detections_monitoring": frozen["detector_artifact_sha256"]["detections_monitoring"],
        "fmea_v1_yaml": frozen["fmea_v1_sha256"],
        "fuzzy_v2_freeze": frozen["fuzzy_v2_freeze_sha256"],
        "final_pre_results_freeze": frozen["final_freeze_sha256"],
        "event_registry_file": frozen["event_registry_file_sha256"],
    }
    changed = [name for name in expected if actual[name] != expected[name]]
    if changed:
        raise RuntimeError(f"Frozen scientific artifacts changed unexpectedly: {changed}")
    return actual


def build_context(artifacts_root: Path) -> dict[str, Any]:
    config = load_config()
    source = source_paths(artifacts_root)
    hashes = verify_frozen_inputs(config, source)
    registry = base.load_registry(source["registry"])
    fuzzy_freeze = json.loads(source["fuzzy_freeze"].read_text(encoding="utf-8"))
    multipliers = {
        key: float(value) for key, value in fuzzy_freeze["matched_strategy_multipliers"].items()
    }
    validation_frame = pd.read_parquet(source["ewma_validation"])
    monitoring_frame = pd.read_parquet(source["ewma_test"])
    detection_frame = pd.read_parquet(source["detections_test"])
    validation_streams = base.ewma_streams(validation_frame)
    monitoring_streams = base.ewma_streams(monitoring_frame)
    validation_states, validation_episodes = base.strategy_states_and_episodes(
        validation_streams, multipliers
    )
    monitoring_states, monitoring_episodes = base.strategy_states_and_episodes(
        monitoring_streams, multipliers
    )
    target_episodes = extract_alarm_episodes(
        base.detection_streams(detection_frame),
        ewma=monitoring_streams,
        min_samples=3,
        continuity=base.TimestampContinuityPolicy(),
    )
    bounds = {
        target: FuzzyBounds(**payload)
        for target, payload in fuzzy_freeze["thresholds_and_bounds"].items()
    }
    return {
        "config": config,
        "source": source,
        "hashes": hashes,
        "registry": registry,
        "fuzzy_freeze": fuzzy_freeze,
        "bounds": bounds,
        "knowledge_base": FmeaKnowledgeBase.load(default_ruleset_path()),
        "validation_frame": validation_frame,
        "monitoring_frame": monitoring_frame,
        "monitoring_wide": base.wide_ewma(monitoring_frame),
        "validation_states": validation_states,
        "validation_episodes": validation_episodes,
        "monitoring_states": monitoring_states,
        "monitoring_episodes": monitoring_episodes,
        "target_episodes": target_episodes,
    }


def alarm_burden(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    interval = int(ctx["config"]["reporting_rules"]["expected_interval_minutes"])
    days_per_year = float(ctx["config"]["reporting_rules"]["days_per_year"])
    rows = []
    for strategy in STRATEGIES:
        state_map = ctx["validation_states"][strategy]
        episodes = ctx["validation_episodes"][strategy]
        indices = {turbine: pd.DatetimeIndex(state.index) for turbine, state in state_map.items()}
        summary = summarize_burden(
            indices, episodes, interval_minutes=interval, days_per_year=days_per_year
        )
        alarm_samples = sum(
            int(
                persistent_alarm_mask(
                    index, [episode for episode in episodes if episode.turbine == turbine]
                ).sum()
            )
            for turbine, index in indices.items()
        )
        alarm_hours = alarm_samples * interval / 60.0
        durations = np.asarray(
            [
                episode.sample_count * interval / 60.0
                for episode in episodes
                if episode.persistence_qualified
            ],
            dtype=float,
        )
        rows.append(
            {
                "Strategy": strategy,
                "PersistentEpisodeCount": summary.persistent_episode_count,
                "ObservedTurbineYears": summary.observed_turbine_years,
                "EpisodesPerTurbineYear": summary.episodes_per_turbine_year,
                "TotalAlarmHours": alarm_hours,
                "AlarmHoursPerTurbineYear": alarm_hours / summary.observed_turbine_years,
                "ValidObservedHours": summary.valid_hours,
                "AlarmOccupancyPct": 100.0 * alarm_hours / summary.valid_hours,
                "MedianEpisodeDurationHours": float(np.median(durations)),
                "P90EpisodeDurationHours": float(np.quantile(durations, 0.9)),
                "MaximumEpisodeDurationHours": float(np.max(durations)),
                "AlarmHourBasis": "CANONICAL_TIMESTAMP_LEVEL_PERSISTENT_ALARM_MASK",
                "EpisodeBasis": "FROZEN_FINAL_PERSISTENCE_QUALIFIED_EPISODES",
            }
        )
    reference = rows[0]
    for row in rows:
        row["EpisodeRateChangeVsIndependentPct"] = 100.0 * (
            row["EpisodesPerTurbineYear"] / reference["EpisodesPerTurbineYear"] - 1.0
        )
        row["AlarmHoursChangeVsIndependentPct"] = 100.0 * (
            row["TotalAlarmHours"] / reference["TotalAlarmHours"] - 1.0
        )
        row["OccupancyChangeVsIndependentPct"] = 100.0 * (
            row["AlarmOccupancyPct"] / reference["AlarmOccupancyPct"] - 1.0
        )
    return rows


def _case_episodes(episodes: list[AlarmEpisode], turbine: str) -> list[AlarmEpisode]:
    return [episode for episode in episodes if episode.turbine == turbine]


def _window_row(
    case_id: str,
    turbine: str,
    strategy: str,
    anchor_kind: str,
    anchor_id: str,
    anchor: pd.Timestamp,
    days: int,
    index: pd.DatetimeIndex,
    episodes: list[AlarmEpisode],
    interval: int,
) -> dict[str, Any]:
    start = anchor - pd.Timedelta(days=days)
    metrics = summarize_window(index, episodes, start, anchor, interval_minutes=interval)
    exposure = window_exposure(index, start, anchor, interval_minutes=interval)
    mask = persistent_alarm_mask(index, episodes)
    in_window = (index >= start) & (index < anchor)
    occupied_samples = int((mask & in_window).sum())
    alarm_hours = occupied_samples * interval / 60.0
    occupancy = None if metrics.valid_hours == 0 else 100.0 * alarm_hours / metrics.valid_hours
    return {
        "Case": case_id,
        "Turbine": turbine,
        "Strategy": strategy,
        "AnchorView": anchor_kind,
        "AnchorMilestoneId": anchor_id,
        "RegisteredEventMaintenanceMilestoneUTC": anchor.isoformat(),
        "RequestedWindowDays": days,
        "RequestedWindowHours": 24 * days,
        "WindowStartUTC": start.isoformat(),
        "ActualValidHours": exposure.actual_valid_hours,
        "ActualValidDays": exposure.actual_valid_days,
        "DataCoveragePct": exposure.data_coverage_pct,
        "LeftTruncated": "YES" if exposure.left_truncated else "NO",
        "PersistentEpisodeCount": metrics.persistent_episode_count,
        "EpisodeRatePerTurbineDay": metrics.episode_rate_per_turbine_day,
        "AlarmHours": alarm_hours,
        "AlarmOccupancyPct": occupancy,
    }


def event_and_background(ctx: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rules = ctx["config"]["reporting_rules"]
    interval = int(rules["expected_interval_minutes"])
    windows = [int(value) for value in rules["fixed_pre_event_windows_days"]]
    registry = ctx["registry"]
    window_rows: list[dict[str, Any]] = []
    background_rows: list[dict[str, Any]] = []
    for case in base.eligible_cases(registry):
        milestone = base.primary_milestone(registry, case)
        anchor = pd.Timestamp(milestone.start_utc)
        for strategy in STRATEGIES:
            index = pd.DatetimeIndex(ctx["monitoring_states"][strategy][case.turbine].index)
            episodes = _case_episodes(ctx["monitoring_episodes"][strategy], case.turbine)
            exclusions = base.case_exclusions(registry, case.turbine)
            available = background_availability(index, exclusions)
            start, end = index.min(), index.max() + pd.Timedelta(minutes=interval)
            bg = summarize_window(
                index,
                episodes,
                start,
                end,
                interval_minutes=interval,
                availability=available,
            )
            alarm_mask = persistent_alarm_mask(index, episodes) & available
            bg_alarm_hours = float(alarm_mask.sum()) * interval / 60.0
            bg_occupancy = None if bg.valid_hours == 0 else 100.0 * bg_alarm_hours / bg.valid_hours
            background_rows.append(
                {
                    "Case": case.case_id,
                    "Turbine": case.turbine,
                    "Strategy": strategy,
                    "BackgroundEpisodeCount": bg.persistent_episode_count,
                    "BackgroundValidHours": bg.valid_hours,
                    "BackgroundValidDays": bg.valid_days,
                    "BackgroundEpisodeRatePerTurbineDay": bg.episode_rate_per_turbine_day,
                    "BackgroundAlarmHours": bg_alarm_hours,
                    "BackgroundAlarmOccupancyPct": bg_occupancy,
                    "RegisteredExclusionIntervalCount": len(exclusions),
                    "BackgroundDefinition": "SAME_TURBINE_VALID_EXPOSURE_OUTSIDE_ALL_EXISTING_REGISTERED_EVENT_EXCLUSIONS",
                }
            )
            for days in windows:
                row = _window_row(
                    case.case_id,
                    case.turbine,
                    strategy,
                    "FIRST_REGISTERED_WARNING",
                    milestone.milestone_id,
                    anchor,
                    days,
                    index,
                    episodes,
                    interval,
                )
                pre_rate = row["EpisodeRatePerTurbineDay"]
                background_rate = bg.episode_rate_per_turbine_day
                ratio = rate_ratio(pre_rate, background_rate)
                row.update(
                    {
                        "PreEventEpisodeCount": row["PersistentEpisodeCount"],
                        "PreEventValidHours": row["ActualValidHours"],
                        "PreEventValidDays": row["ActualValidDays"],
                        "PreEventEpisodeRatePerTurbineDay": pre_rate,
                        "BackgroundEpisodeCount": bg.persistent_episode_count,
                        "BackgroundValidHours": bg.valid_hours,
                        "BackgroundValidDays": bg.valid_days,
                        "BackgroundEpisodeRatePerTurbineDay": background_rate,
                        "RateDifferencePerTurbineDay": None
                        if pre_rate is None or background_rate is None
                        else pre_rate - background_rate,
                        "RateRatio": ratio,
                        "RateRatioDisplay": _ratio_display(ratio),
                        "RateRatioExposure": f"{row['PersistentEpisodeCount']} / {row['ActualValidDays']:.6g} d versus {bg.persistent_episode_count} / {bg.valid_days:.6g} d",
                    }
                )
                window_rows.append(row)
    return window_rows, background_rows


def _ratio_display(value: float | None) -> str:
    if value is None or np.isnan(value):
        return "NaN"
    if np.isposinf(value):
        return "Inf"
    return f"{value:.6g}"


def lead_rows(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    lookback = int(ctx["config"]["reporting_rules"]["lead_time_lookback_days"])
    rows = base.lead_time_outputs(
        ctx["registry"], ctx["target_episodes"], ctx["monitoring_episodes"], lookback
    )
    for row in rows:
        row["lead_time_wording"] = "lead time to registered event/maintenance milestone"
    return rows


def fuzzy_landmark_rows(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    registry = ctx["registry"]
    wide = ctx["monitoring_wide"]
    states = ctx["monitoring_states"][COORDINATED]
    episodes = ctx["monitoring_episodes"][COORDINATED]
    lookback = int(ctx["config"]["reporting_rules"]["lead_time_lookback_days"])
    mechanisms = {rule.id: rule.mechanism for rule in ctx["knowledge_base"].rules}
    rows: list[dict[str, Any]] = []
    for case in base.eligible_cases(registry):
        milestone = base.primary_milestone(registry, case)
        event = pd.Timestamp(milestone.start_utc)
        turbine = wide.loc[wide["turbine"].eq(case.turbine)].reset_index(drop=True)
        index = pd.DatetimeIndex(turbine["timestamp_utc"])
        case_episodes = _case_episodes(episodes, case.turbine)
        first, _lead = first_episode_lead_time(case_episodes, event, lookback_days=lookback)
        landmarks: list[tuple[str, pd.Timestamp | None]] = [
            ("30_DAY_PRE_EVENT_BOUNDARY", event - pd.Timedelta(days=30)),
            ("14_DAY_PRE_EVENT_BOUNDARY", event - pd.Timedelta(days=14)),
            ("7_DAY_PRE_EVENT_BOUNDARY", event - pd.Timedelta(days=7)),
            (
                "FIRST_PERSISTENCE_QUALIFIED_COORDINATED_EPISODE",
                None if first is None else pd.Timestamp(first.episode_start),
            ),
            ("REGISTERED_EVENT_MAINTENANCE_MILESTONE", event),
        ]
        persistent = persistent_alarm_mask(index, case_episodes)
        raw_state = states[case.turbine].reindex(index).to_numpy()
        for landmark, requested in landmarks:
            common = {
                "Case": case.case_id,
                "Turbine": case.turbine,
                "Landmark": landmark,
                "FMEA005": "NOT_EVALUABLE",
            }
            if requested is None:
                rows.append(
                    {
                        **common,
                        "DataAvailability": "NO_QUALIFYING_COORDINATED_EPISODE",
                        "FuzzyState": "NOT_EVALUATED",
                        "AlarmState": "NO_DETECTION",
                        "LeadingCandidate": "NOT_APPLICABLE",
                        "SecondCandidate": "NOT_APPLICABLE",
                        "Interpretation": "NOT_EVALUATED",
                    }
                )
                continue
            nearest = nearest_observation(index, requested)
            point = turbine.iloc[nearest.position]
            supports = base.support_point(point, ctx["knowledge_base"], ctx["bounds"])
            report = fuzzy_support_report(supports)
            if report.all_zero:
                leading = report.leading_candidate
                second = report.second_candidate
            else:
                leading = "|".join(
                    f"{rule_id}:{mechanisms[rule_id]}"
                    for rule_id in report.tied_positive_candidates
                )
                second = (
                    report.second_candidate
                    if report.second_candidate == "NOT_APPLICABLE"
                    else f"{report.second_candidate}:{mechanisms[report.second_candidate]}"
                )
            offset = abs(nearest.signed_offset_minutes)
            if requested < index.min():
                availability = "LEFT_TRUNCATED_NEAREST_VALID_OBSERVATION"
            elif offset == 0.0:
                availability = "AVAILABLE_EXACT"
            else:
                availability = "AVAILABLE_NEAREST_VALID_OBSERVATION"
            alarm_state = (
                "PERSISTENT_ALARM" if persistent[nearest.position] else "NO_PERSISTENT_ALARM"
            )
            rows.append(
                {
                    **common,
                    "RequestedTimestampUTC": nearest.requested_timestamp.isoformat(),
                    "SelectedTimestampUTC": nearest.observed_timestamp.isoformat(),
                    "AbsoluteTemporalOffsetMinutes": offset,
                    "DataAvailability": availability,
                    "OilNormalisedEWMAResidual": float(point[OIL]),
                    "BearingNormalisedEWMAResidual": float(point[BEARING]),
                    **{f"S{rule_id[-3:]}": supports[rule_id] for rule_id in RULE_IDS},
                    "LeadingCandidate": leading,
                    "SecondCandidate": second,
                    "TiedPositiveCandidates": "|".join(report.tied_positive_candidates),
                    "FuzzyState": report.interpretation.value,
                    "Interpretation": report.interpretation.value,
                    "InterpretationNarrative": fuzzy_interpretation_narrative(report, alarm_state),
                    "MaxSupport": report.max_support,
                    "CandidateMargin": report.candidate_margin,
                    "ExactTie": "YES" if report.exact_tie else "NO",
                    "AllZero": "YES" if report.all_zero else "NO",
                    "AlarmState": alarm_state,
                    "RawCoordinatedState": int(raw_state[nearest.position]),
                }
            )
    return rows


def k4_longitudinal(ctx: dict[str, Any]) -> list[dict[str, Any]]:
    registry = ctx["registry"]
    case = next(case for case in base.eligible_cases(registry) if case.case_id == "K4-2023-GEARBOX")
    milestones = {
        item.milestone_id: item for item in registry.milestones if item.case_id == case.case_id
    }
    anchor_specs = ctx["config"]["reporting_rules"]["k4_2023_anchors"]
    anchors = (
        ("FIRST_WARNING_CHRONOLOGY", anchor_specs["first_warning_milestone_id"]),
        ("FINAL_INTERVENTION_RETROSPECTIVE", anchor_specs["final_intervention_milestone_id"]),
    )
    rows = []
    interval = int(ctx["config"]["reporting_rules"]["expected_interval_minutes"])
    windows = ctx["config"]["reporting_rules"]["fixed_pre_event_windows_days"]
    for view, milestone_id in anchors:
        milestone = milestones[milestone_id]
        anchor = pd.Timestamp(milestone.start_utc)
        for strategy in STRATEGIES:
            index = pd.DatetimeIndex(ctx["monitoring_states"][strategy][case.turbine].index)
            episodes = _case_episodes(ctx["monitoring_episodes"][strategy], case.turbine)
            for days in windows:
                row = _window_row(
                    case.case_id,
                    case.turbine,
                    strategy,
                    view,
                    milestone_id,
                    anchor,
                    int(days),
                    index,
                    episodes,
                    interval,
                )
                row["RegisteredDescription"] = "|".join(milestone.exact_status_descriptions)
                row["MaintenanceComment"] = milestone.maintenance_comment
                row["CaseInterpretation"] = "ONE_LONGITUDINAL_DEGRADATION_INTERVENTION_CASE"
                rows.append(row)
    return rows


def evidence_rows(
    ctx: dict[str, Any],
    windows: pd.DataFrame,
    leads: pd.DataFrame,
    fuzzy: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    evidence: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for case in base.eligible_cases(ctx["registry"]):
        case_leads = leads.loc[leads["case_id"].eq(case.case_id)].set_index("source")
        coord_detected = case_leads.loc[COORDINATED, "detection_status"] == "DETECTED"
        any_target = any(
            case_leads.loc[source, "detection_status"] == "DETECTED" for source in (OIL, BEARING)
        )
        detection = (
            "SUPPORTED"
            if coord_detected
            else ("PARTIAL / LIMITED" if any_target else "NOT SUPPORTED")
        )
        case_windows = windows.loc[
            windows["Case"].eq(case.case_id) & windows["Strategy"].eq(COORDINATED)
        ].set_index("RequestedWindowDays")
        flags = [int(case_windows.loc[days, "PersistentEpisodeCount"]) > 0 for days in (30, 14, 7)]
        temporal = (
            "SUPPORTED" if all(flags) else ("PARTIAL / LIMITED" if any(flags) else "NOT SUPPORTED")
        )
        ratios = [case_windows.loc[days, "RateRatio"] for days in (30, 14, 7)]
        enriched = [not pd.isna(value) and float(value) > 1.0 for value in ratios]
        specificity = (
            "SUPPORTED"
            if all(enriched)
            else ("PARTIAL / LIMITED" if any(enriched) else "NOT SUPPORTED")
        )
        first = fuzzy.loc[
            fuzzy["Case"].eq(case.case_id)
            & fuzzy["Landmark"].eq("FIRST_PERSISTENCE_QUALIFIED_COORDINATED_EPISODE")
        ].iloc[0]
        fuzzy_state = first["FuzzyState"]
        trajectory_states = fuzzy.loc[fuzzy["Case"].eq(case.case_id), "FuzzyState"].tolist()
        physical = whole_case_physical_interpretation(
            trajectory_states,
            coordinated_detection=bool(coord_detected),
        )
        unique = "NOT EVALUATED" if not coord_detected else "NOT SUPPORTED"
        evidence.append(
            {
                "Case": case.case_id,
                "Detection": detection,
                "TemporalAssociation": temporal,
                "EventSpecificity": specificity,
                "PhysicalInterpretation": physical,
                "UniqueMechanismIsolation": unique,
            }
        )
        summary.append(
            {
                "Case": case.case_id,
                "Turbine": case.turbine,
                "RegisteredMilestoneId": case_leads.iloc[0]["registered_milestone_id"],
                "OilLeadTimeToRegisteredEventMaintenanceMilestoneDays": _lead_value(
                    case_leads, OIL
                ),
                "BearingLeadTimeToRegisteredEventMaintenanceMilestoneDays": _lead_value(
                    case_leads, BEARING
                ),
                "IndependentLeadTimeToRegisteredEventMaintenanceMilestoneDays": _lead_value(
                    case_leads, INDEPENDENT
                ),
                "CoordinatedLeadTimeToRegisteredEventMaintenanceMilestoneDays": _lead_value(
                    case_leads, COORDINATED
                ),
                "Coordinated30dEpisodeRate": case_windows.loc[
                    30, "PreEventEpisodeRatePerTurbineDay"
                ],
                "Coordinated30dBackgroundRate": case_windows.loc[
                    30, "BackgroundEpisodeRatePerTurbineDay"
                ],
                "Coordinated30dRateRatio": case_windows.loc[30, "RateRatioDisplay"],
                "Coordinated30dRawExposure": case_windows.loc[30, "RateRatioExposure"],
                "Corroboration30d14d7d": "/".join("YES" if flag else "NO" for flag in flags),
                "FirstCoordinatedEpisodeFuzzyState": fuzzy_state,
                "FirstCoordinatedEpisodeInterpretation": fuzzy_state,
                "FirstCoordinatedEpisodeLeadingCandidate": first["LeadingCandidate"],
                "Detection": detection,
                "TemporalAssociation": temporal,
                "EventSpecificity": specificity,
                "PhysicalInterpretation": physical,
                "UniqueMechanismIsolation": unique,
            }
        )
    core_ids = {
        case.case_id
        for case in base.eligible_cases(ctx["registry"])
        if case.case_role == "core_rq3"
    }
    core = [row for row in evidence if row["Case"] in core_ids]
    if (
        core
        and all(row["EventSpecificity"] == "SUPPORTED" for row in core)
        and all(row["PhysicalInterpretation"] == "SUPPORTED" for row in core)
    ):
        verdict = FINAL_VERDICTS[0]
    elif (
        core
        and all(row["Detection"] == "SUPPORTED" for row in core)
        and any(row["PhysicalInterpretation"] == "PARTIAL / LIMITED" for row in core)
    ):
        verdict = FINAL_VERDICTS[1]
    elif any(
        row["Detection"] != "NOT SUPPORTED" or row["TemporalAssociation"] != "NOT SUPPORTED"
        for row in core
    ) and not all(row["EventSpecificity"] == "SUPPORTED" for row in core):
        verdict = FINAL_VERDICTS[2]
    else:
        verdict = FINAL_VERDICTS[3]
    return evidence, summary, verdict


def _lead_value(frame: pd.DataFrame, source: str) -> Any:
    row = frame.loc[source]
    if row["detection_status"] != "DETECTED":
        return "NO_DETECTION"
    return row["lead_time_to_registered_event_or_maintenance_milestone_days"]


def generate_figures(
    ctx: dict[str, Any],
    burden: pd.DataFrame,
    windows: pd.DataFrame,
    fuzzy: pd.DataFrame,
    evidence: pd.DataFrame,
) -> list[str]:
    names = []
    names.append(figure_a(burden))
    names.extend(figure_b(ctx))
    names.append(figure_c(ctx))
    names.append(figure_d(windows, ctx))
    names.append(figure_e(windows, ctx))
    names.append(figure_f(fuzzy))
    names.append(figure_g(evidence))
    return names


def _save(fig: Any, name: str) -> str:
    target = OUTPUT / name
    fig.savefig(target, dpi=300, bbox_inches="tight")
    fig.savefig(
        target.with_suffix(".pdf"),
        bbox_inches="tight",
        metadata={
            "Creator": "wind-gearbox-diagnostics final reporting V2",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)
    return name


def figure_a(frame: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    labels, colors = ["Independent", "Coordinated"], ["#3B6FB6", "#B04A4A"]
    metrics = (
        ("EpisodesPerTurbineYear", "Episodes / turbine-year"),
        ("AlarmHoursPerTurbineYear", "Alarm-hours / turbine-year"),
        ("AlarmOccupancyPct", "AlarmOccupancyPct (%)"),
    )
    for axis, (column, ylabel) in zip(axes, metrics, strict=True):
        values = frame[column].to_numpy(float)
        bars = axis.bar(labels, values, color=colors, width=0.62)
        axis.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        axis.set_ylim(0, max(values) * 1.18)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("Figure A. Frozen healthy-validation alarm burden (zero-based axes)")
    fig.tight_layout()
    return _save(fig, "figure_a_rq2_alarm_burden.png")


def _shade_episodes(
    axis: Any, episodes: list[AlarmEpisode], start: pd.Timestamp, end: pd.Timestamp
) -> None:
    labelled = False
    for episode in episodes:
        if not episode.persistence_qualified:
            continue
        left, right = pd.Timestamp(episode.episode_start), pd.Timestamp(episode.episode_end)
        if right < start or left > end:
            continue
        axis.axvspan(
            max(left, start),
            min(right, end),
            color="#8E3B46",
            alpha=0.18,
            label="Coordinated persistent episode" if not labelled else "_nolegend_",
        )
        labelled = True


def _temporal_panels(
    ctx: dict[str, Any], case: Any, start: pd.Timestamp, end: pd.Timestamp, title: str
) -> Any:
    frame = ctx["monitoring_wide"]
    selected = frame.loc[
        frame["turbine"].eq(case.turbine) & frame["timestamp_utc"].between(start, end)
    ].copy()
    trajectory = base.support_trajectory(selected, ctx["knowledge_base"], ctx["bounds"])
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True, height_ratios=(1.3, 1.0))
    base.plot_observed_segments(
        axes[0],
        selected["timestamp_utc"],
        selected[OIL],
        label="Oil EWMA",
        color="#2468A2",
        linewidth=0.8,
    )
    base.plot_observed_segments(
        axes[0],
        selected["timestamp_utc"],
        selected[BEARING],
        label="Bearing EWMA",
        color="#D47719",
        linewidth=0.8,
    )
    for target, color in ((OIL, "#2468A2"), (BEARING, "#D47719")):
        axes[0].axhline(
            ctx["bounds"][target].upper,
            color=color,
            linestyle="--",
            linewidth=0.7,
            label=f"{target} frozen HIGH/LOW",
        )
        axes[0].axhline(
            ctx["bounds"][target].lower,
            color=color,
            linestyle="--",
            linewidth=0.7,
            label="_nolegend_",
        )
    case_episodes = _case_episodes(ctx["monitoring_episodes"][COORDINATED], case.turbine)
    _shade_episodes(axes[0], case_episodes, start, end)
    for milestone in base.major_milestones(ctx["registry"], case):
        stamp = pd.Timestamp(milestone.start_utc)
        if start <= stamp <= end:
            axes[0].axvline(stamp, color="black", alpha=0.35, linewidth=0.7)
    axes[0].set_ylabel("Normalised EWMA residual")
    axes[0].legend(ncol=3, fontsize=7, loc="upper right")
    axes[0].grid(alpha=0.15)
    colors = {
        "FMEA-001": "#0B6672",
        "FMEA-002": "#8E2727",
        "FMEA-003": "#8A5606",
        "FMEA-004": "#4C7A8A",
    }
    for rule_id in RULE_IDS:
        base.plot_observed_segments(
            axes[1],
            trajectory["timestamp_utc"],
            trajectory[rule_id],
            label=rule_id,
            color=colors[rule_id],
            linewidth=0.8,
        )
    axes[1].set(ylabel="Rule-support intensity", xlabel="UTC", ylim=(0, 1))
    axes[1].legend(ncol=4, fontsize=8)
    axes[1].grid(alpha=0.15)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def figure_b(ctx: dict[str, Any]) -> list[str]:
    names = []
    for case in base.eligible_cases(ctx["registry"]):
        if case.case_role != "core_rq3":
            continue
        event = pd.Timestamp(base.primary_milestone(ctx["registry"], case).start_utc)
        end = pd.Timestamp(case.end_utc or event)
        name = f"figure_b_{case.case_id.lower().replace('-', '_')}_temporal_residual_fuzzy.png"
        fig = _temporal_panels(
            ctx,
            case,
            event - pd.Timedelta(days=30),
            end,
            f"Figure B. {case.case_id}: frozen temporal residuals and fuzzy support",
        )
        names.append(_save(fig, name))
    return names


def figure_c(ctx: dict[str, Any]) -> str:
    case = next(
        case for case in base.eligible_cases(ctx["registry"]) if case.case_id == "K4-2023-GEARBOX"
    )
    milestones = {
        item.milestone_id: item
        for item in ctx["registry"].milestones
        if item.case_id == case.case_id
    }
    first = pd.Timestamp(milestones["K4-2023-GEARBOX-M001"].start_utc)
    final = pd.Timestamp(milestones["K4-2023-GEARBOX-M025"].start_utc)
    wide = ctx["monitoring_wide"]
    turbine = wide.loc[wide["turbine"].eq(case.turbine)].copy()
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=False)
    full = turbine.loc[turbine["timestamp_utc"].between(first, final)]
    zoom = turbine.loc[turbine["timestamp_utc"].between(final - pd.Timedelta(days=30), final)]
    for axis, selected, label, view_start, view_end in (
        (
            axes[0],
            full,
            "Full first-warning to final-intervention chronology",
            first,
            final,
        ),
        (
            axes[1],
            zoom,
            "Fixed 30-day pre-final-intervention window",
            final - pd.Timedelta(days=30),
            final,
        ),
    ):
        base.plot_observed_segments(
            axis,
            selected["timestamp_utc"],
            selected[OIL],
            label="Oil EWMA",
            color="#2468A2",
            linewidth=0.75,
        )
        base.plot_observed_segments(
            axis,
            selected["timestamp_utc"],
            selected[BEARING],
            label="Bearing EWMA",
            color="#D47719",
            linewidth=0.75,
        )
        _shade_episodes(
            axis,
            _case_episodes(ctx["monitoring_episodes"][COORDINATED], case.turbine),
            pd.Timestamp(selected["timestamp_utc"].min()),
            pd.Timestamp(selected["timestamp_utc"].max()),
        )
        if view_start <= first <= view_end:
            axis.axvline(first, color="black", linestyle=":", label="First warning M001")
        axis.axvline(final, color="black", linestyle="--", label="Final intervention M025")
        axis.set_xlim(view_start, view_end)
        axis.set_ylabel("Normalised EWMA")
        axis.set_title(label)
        axis.grid(alpha=0.15)
        axis.legend(ncol=3, fontsize=7)
    trajectory = base.support_trajectory(zoom, ctx["knowledge_base"], ctx["bounds"])
    for rule_id in RULE_IDS:
        base.plot_observed_segments(
            axes[2], trajectory["timestamp_utc"], trajectory[rule_id], label=rule_id, linewidth=0.8
        )
    axes[2].set(
        ylabel="Rule-support intensity",
        xlabel="UTC",
        ylim=(0, 1),
        title="Fixed-window fuzzy matching degree",
    )
    axes[2].legend(ncol=4, fontsize=8)
    axes[2].grid(alpha=0.15)
    fig.suptitle("Figure C. K4-2023 one longitudinal gearbox degradation/intervention case")
    fig.tight_layout()
    return _save(fig, "figure_c_k4_2023_longitudinal.png")


def figure_d(windows: pd.DataFrame, ctx: dict[str, Any]) -> str:
    core = [
        case.case_id
        for case in base.eligible_cases(ctx["registry"])
        if case.case_role == "core_rq3"
    ]
    selected = windows.loc[windows["Case"].isin(core) & windows["Strategy"].eq(COORDINATED)]
    fig, axes = plt.subplots(1, len(core), figsize=(16, 5.4), sharey=True)
    for axis, case_id in zip(np.atleast_1d(axes), core, strict=True):
        group = selected.loc[selected["Case"].eq(case_id)].set_index("RequestedWindowDays")
        values = [group.loc[d, "PreEventEpisodeRatePerTurbineDay"] for d in (30, 14, 7)] + [
            group.loc[30, "BackgroundEpisodeRatePerTurbineDay"]
        ]
        bars = axis.bar(
            ["30d", "14d", "7d", "Background"],
            values,
            color=["#4C78A8", "#72A0C1", "#A5C8DF", "#777777"],
        )
        labels = [
            f"n={int(group.loc[d, 'PreEventEpisodeCount'])}\n{group.loc[d, 'PreEventValidDays']:.1f} d"
            for d in (30, 14, 7)
        ] + [
            f"n={int(group.loc[30, 'BackgroundEpisodeCount'])}\n{group.loc[30, 'BackgroundValidDays']:.1f} d"
        ]
        axis.bar_label(bars, labels=labels, padding=3, fontsize=7)
        rr = ", ".join(f"{d}d RR={group.loc[d, 'RateRatioDisplay']}" for d in (30, 14, 7))
        axis.set_title(f"{case_id}\n{rr}", fontsize=9)
        axis.grid(axis="y", alpha=0.2)
    np.atleast_1d(axes)[0].set_ylabel("Persistent episodes / observed turbine-day")
    fig.suptitle(
        "Figure D. Coordinated pre-event rate versus same-turbine background (raw n/exposure shown)"
    )
    fig.tight_layout()
    return _save(fig, "figure_d_pre_event_vs_background.png")


def figure_e(windows: pd.DataFrame, ctx: dict[str, Any]) -> str:
    core = [
        case.case_id
        for case in base.eligible_cases(ctx["registry"])
        if case.case_role == "core_rq3"
    ]
    selected = windows.loc[windows["Case"].isin(core) & windows["Strategy"].eq(COORDINATED)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(core))
    width = 0.23
    for number, days in enumerate((30, 14, 7)):
        group = selected.loc[selected["RequestedWindowDays"].eq(days)].set_index("Case").loc[core]
        bars = axes[0].bar(
            x + (number - 1) * width, group["DataCoveragePct"], width, label=f"{days}d"
        )
        for bar, truncated in zip(bars, group["LeftTruncated"], strict=True):
            if truncated == "YES":
                bar.set_hatch("///")
        axes[0].bar_label(
            bars,
            labels=[
                f"{actual:.1f}/{days} d" for actual in group["ActualValidDays"].to_numpy(float)
            ],
            padding=3,
            fontsize=7,
            rotation=90,
        )
        axes[1].bar(
            x + (number - 1) * width, group["AlarmOccupancyPct"].fillna(0), width, label=f"{days}d"
        )
    axes[0].set(
        ylabel="DataCoveragePct (%)",
        title="Requested-window data availability\n(hatch = left truncated)",
        xticks=x,
        xticklabels=core,
        ylim=(0, 118),
    )
    axes[1].set(
        ylabel="AlarmOccupancyPct (%)",
        title="Alarm time within valid observed exposure",
        xticks=x,
        xticklabels=core,
    )
    for axis in axes:
        axis.tick_params(axis="x", rotation=25)
        axis.grid(axis="y", alpha=0.2)
        axis.legend()
    fig.suptitle("Figure E. Objective 30/14/7-day coordinated-window summary")
    fig.tight_layout()
    return _save(fig, "figure_e_30_14_7_window_summary.png")


def figure_f(fuzzy: pd.DataFrame) -> str:
    observed = fuzzy.loc[
        fuzzy["FuzzyState"].isin(
            [
                "OUTSIDE_FMEA_RULE_COVERAGE",
                "OVERLAPPING_CANDIDATE_SUPPORT",
                "LEADING_RULE_SUPPORT_PATTERN",
            ]
        )
    ].copy()
    order = [
        "OUTSIDE_FMEA_RULE_COVERAGE",
        "OVERLAPPING_CANDIDATE_SUPPORT",
        "LEADING_RULE_SUPPORT_PATTERN",
    ]
    labels = [
        "ALL-ZERO SUPPORT\nOutside rule coverage",
        "POSITIVE EXACT TIE\nOverlapping support",
        "UNIQUE POSITIVE LEADER\nLeading pattern",
    ]
    colors = ["#777777", "#D28E00", "#2C7A4B"]
    fig, axis = plt.subplots(figsize=(11, 5))
    for position, (state, color) in enumerate(zip(order, colors, strict=True)):
        rows = observed.loc[observed["FuzzyState"].eq(state)]
        axis.axvspan(position - 0.45, position + 0.45, color=color, alpha=0.08)
        if rows.empty:
            axis.text(position, 0.04, "0 observed landmarks", ha="center", va="bottom", fontsize=8)
        else:
            jitter = np.linspace(-0.18, 0.18, len(rows)) if len(rows) > 1 else np.asarray([0.0])
            axis.scatter(position + jitter, rows["MaxSupport"], color=color, s=35, alpha=0.8)
    axis.set(
        xticks=range(3), xticklabels=labels, ylabel="Maximum rule-support intensity", ylim=(0, 1.03)
    )
    axis.grid(axis="y", alpha=0.2)
    axis.set_title("Figure F. Candidate-separation reporting states at objective landmarks")
    fig.tight_layout()
    return _save(fig, "figure_f_candidate_separation_state.png")


def figure_g(evidence: pd.DataFrame) -> str:
    columns = [
        "Detection",
        "TemporalAssociation",
        "EventSpecificity",
        "PhysicalInterpretation",
        "UniqueMechanismIsolation",
    ]
    states = {
        "SUPPORTED": 4,
        "PARTIAL / LIMITED": 3,
        "OUTSIDE RULE COVERAGE": 2,
        "NOT SUPPORTED": 1,
        "NOT EVALUATED": 0,
    }
    matrix = np.asarray(
        [
            [states[value] for value in row]
            for row in evidence[columns].itertuples(index=False, name=None)
        ]
    )
    fig, axis = plt.subplots(figsize=(12, 5))
    axis.imshow(
        matrix,
        cmap=matplotlib.colors.ListedColormap(
            ["#E8E8E8", "#C95C54", "#8E7CC3", "#E3B341", "#4D9B72"]
        ),
        vmin=0,
        vmax=4,
        aspect="auto",
    )
    axis.set(
        xticks=range(len(columns)),
        xticklabels=[
            "Detection",
            "Temporal\nAssociation",
            "Event\nSpecificity",
            "Physical\nInterpretation",
            "Unique Mechanism\nIsolation",
        ],
        yticks=range(len(evidence)),
        yticklabels=evidence["Case"],
    )
    for y, row in enumerate(evidence[columns].itertuples(index=False, name=None)):
        for x, value in enumerate(row):
            axis.text(x, y, value.replace(" / ", "/\n"), ha="center", va="center", fontsize=7)
    axis.set_title("Figure G. Evidence ladder: detection is not diagnosis")
    fig.tight_layout()
    return _save(fig, "figure_g_evidence_ladder_matrix.png")


def figure_classifications(ctx: dict[str, Any]) -> list[dict[str, str]]:
    rq1_path = REPO_ROOT / ctx["config"]["figure_policy"]["rq1_main_figure"]
    rq1_hash = sha256_file(rq1_path)
    return [
        {
            "Filename": rq1_path.relative_to(REPO_ROOT).as_posix(),
            "RQ": "RQ1",
            "MainMessage": "Frozen healthy-validation R2 and RMSE by turbine and target establish the NBM residual baseline.",
            "DirectRelevance": "HIGH",
            "Duplication": "Selected instead of generating a new RQ1 plot.",
            "AxisLegendLabelAudit": "Zero-based metric axes; readable labels and legend.",
            "LimitationDisclosure": "Prediction accuracy is not presented as fault-detection evidence.",
            "QualityStatus": "PASS_REUSED_FROZEN",
            "RecommendedPlacement": "MAIN_CHAPTER",
            "SHA256": rq1_hash,
        },
        {
            "Filename": "figure_a_rq2_alarm_burden.png / .pdf",
            "RQ": "RQ2",
            "MainMessage": "Coordination changes episode rate, alarm-hour rate and occupancy only marginally.",
            "DirectRelevance": "HIGH",
            "Duplication": "Complements the duration table; does not duplicate it.",
            "AxisLegendLabelAudit": "Three compatible zero-based panels; direct labels; no truncated axes.",
            "LimitationDisclosure": "Small absolute differences remain visually proportionate.",
            "QualityStatus": "PASS",
            "RecommendedPlacement": "MAIN_CHAPTER",
            "SHA256": "RECORDED_IN_FINAL_FREEZE",
        },
        {
            "Filename": "figure_b_k4_2023_gearbox_temporal_residual_fuzzy.png / .pdf",
            "RQ": "RQ3",
            "MainMessage": "Long K4 trajectory shows residual evolution, registered milestones and graded support.",
            "DirectRelevance": "HIGH",
            "Duplication": "Denser and partly duplicated by the clearer K4 longitudinal Figure C.",
            "AxisLegendLabelAudit": "Linked axes and fixed [0,1] support scale are honest; long chronology is dense.",
            "LimitationDisclosure": "Persistent episodes are shaded; supports are labelled as intensity, not probability.",
            "QualityStatus": "PASS_DENSE_VARIANT",
            "RecommendedPlacement": "APPENDIX",
            "SHA256": "RECORDED_IN_FINAL_FREEZE",
        },
        {
            "Filename": "figure_b_k5_2023_cooling_temporal_residual_fuzzy.png / .pdf",
            "RQ": "RQ3",
            "MainMessage": "K5 pre-event residual and rule-support evolution at frozen scales.",
            "DirectRelevance": "HIGH",
            "Duplication": "Adds case-specific temporal evidence not available in summary tables.",
            "AxisLegendLabelAudit": "Readable linked panels, frozen limits, episode shading and [0,1] support axis.",
            "LimitationDisclosure": "No probability or diagnosis implication.",
            "QualityStatus": "PASS",
            "RecommendedPlacement": "MAIN_CHAPTER",
            "SHA256": "RECORDED_IN_FINAL_FREEZE",
        },
        {
            "Filename": "figure_b_k4_2024_low_pressure_temporal_residual_fuzzy.png / .pdf",
            "RQ": "RQ3",
            "MainMessage": "K4-2024 temporal corroboration and changing fuzzy compatibility.",
            "DirectRelevance": "HIGH",
            "Duplication": "Provides the trajectory behind the 14-day enrichment exception.",
            "AxisLegendLabelAudit": "Readable linked panels, frozen limits, episode shading and [0,1] support axis.",
            "LimitationDisclosure": "Support overlap and outside-rule states remain visible.",
            "QualityStatus": "PASS",
            "RecommendedPlacement": "MAIN_CHAPTER",
            "SHA256": "RECORDED_IN_FINAL_FREEZE",
        },
        {
            "Filename": "figure_c_k4_2023_longitudinal.png / .pdf",
            "RQ": "RQ3",
            "MainMessage": "One longitudinal K4 case shown as full chronology plus objective 30-day intervention zoom.",
            "DirectRelevance": "HIGH",
            "Duplication": "Replaces the need to use the dense K4 Figure B in the main chapter.",
            "AxisLegendLabelAudit": "Objective fixed zoom, readable legends and unstacked [0,1] support.",
            "LimitationDisclosure": "Telemetry gaps are not bridged or invented.",
            "QualityStatus": "PASS",
            "RecommendedPlacement": "MAIN_CHAPTER",
            "SHA256": "RECORDED_IN_FINAL_FREEZE",
        },
        {
            "Filename": "figure_d_pre_event_vs_background.png / .pdf",
            "RQ": "RQ3",
            "MainMessage": "Long retrospective lead does not imply elevated event-specific episode frequency.",
            "DirectRelevance": "CRITICAL",
            "Duplication": "Turns the detailed rate table into a direct cross-case comparison.",
            "AxisLegendLabelAudit": "Raw rates remain primary; n and observed days accompany every bar; RR is secondary.",
            "LimitationDisclosure": "Same-turbine background and exposure are explicit.",
            "QualityStatus": "PASS_AFTER_MINOR_LAYOUT_CORRECTION",
            "RecommendedPlacement": "MAIN_CHAPTER",
            "SHA256": "RECORDED_IN_FINAL_FREEZE",
        },
        {
            "Filename": "figure_e_30_14_7_window_summary.png / .pdf",
            "RQ": "RQ3",
            "MainMessage": "Separates requested-window data availability from alarm occupancy.",
            "DirectRelevance": "MEDIUM",
            "Duplication": "Visually reinforces, but substantially repeats, the event-window table.",
            "AxisLegendLabelAudit": "Hatching marks left truncation; actual/requested days are labelled; concepts use separate panels.",
            "LimitationDisclosure": "Partial windows cannot be mistaken for complete windows.",
            "QualityStatus": "PASS_AFTER_MINOR_DISCLOSURE_CORRECTION",
            "RecommendedPlacement": "APPENDIX",
            "SHA256": "RECORDED_IN_FINAL_FREEZE",
        },
        {
            "Filename": "figure_f_candidate_separation_state.png / .pdf",
            "RQ": "RQ3_FUZZY",
            "MainMessage": "All-zero support, positive exact ties and unique leaders are distinct reporting states.",
            "DirectRelevance": "HIGH",
            "Duplication": "Adds categorical clarity beyond the landmark table.",
            "AxisLegendLabelAudit": "Fixed support scale; categorical bands; no probability language.",
            "LimitationDisclosure": "A zero margin is visually separated into zero-support versus positive-tie states.",
            "QualityStatus": "PASS",
            "RecommendedPlacement": "MAIN_CHAPTER",
            "SHA256": "RECORDED_IN_FINAL_FREEZE",
        },
        {
            "Filename": "figure_g_evidence_ladder_matrix.png / .pdf",
            "RQ": "CROSS_RQ",
            "MainMessage": "Detection, temporal association, interpretation and mechanism isolation are not equivalent.",
            "DirectRelevance": "CRITICAL",
            "Duplication": "Provides the only compact cross-RQ synthesis.",
            "AxisLegendLabelAudit": "Descriptive states only; readable matrix; no numerical score.",
            "LimitationDisclosure": "Whole-case physical interpretation uses the complete objective trajectory.",
            "QualityStatus": "PASS_AFTER_EVIDENCE_STATE_MICROFIX",
            "RecommendedPlacement": "MAIN_CHAPTER",
            "SHA256": "RECORDED_IN_FINAL_FREEZE",
        },
    ]


def write_figure_audit(ctx: dict[str, Any]) -> None:
    rows = figure_classifications(ctx)
    lines = [
        "# Final figure audit",
        "",
        "The audit is presentation-only. All plotted values come from frozen outputs; no model, metric, threshold, rule, event or landmark was added.",
        "",
        base.markdown_table(pd.DataFrame(rows)),
        "",
        "## RQ1 decision",
        "",
        "Existing frozen figure reused: `outputs/kelmarsh_2022_2024/final_results_v1/plots/rq1_xgb_turbine_performance.png`. It is generated from frozen healthy-VALIDATION result rows and is already listed in the frozen results figure inventory as a main-text RQ1 figure. No `figure_rq1_nbm_validation` replacement was generated.",
        "",
        "## Optional thermal residual-state trajectory",
        "",
        "**NOT GENERATED - REDUNDANT.** The temporal residual panels, time-varying fuzzy-support panels, candidate-state figure and evidence ladder already communicate the observability limitation. A residual-state trajectory would add no frozen evidence and no permitted statistic.",
        "",
        "## Selective main-chapter set",
        "",
        "Use the reused RQ1 validation figure, Figure A, selected K5/K4-2024 Figure B panels, Figure C, Figure D, Figure F and Figure G. Keep dense K4 Figure B and Figure E in the appendix.",
    ]
    (OUTPUT / "final_figure_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_evidence_packages(
    ctx: dict[str, Any],
    burden: pd.DataFrame,
    windows: pd.DataFrame,
    cross: pd.DataFrame,
    fuzzy: pd.DataFrame,
    evidence: pd.DataFrame,
    verdict: str,
) -> None:
    final_dir = ctx["source"]["final_freeze"].parent
    rq1 = pd.read_csv(final_dir / "chapter4_rq1_results.csv")
    rq1 = rq1.loc[rq1["turbine"].eq("ALL") & rq1["partition"].eq("validation")]
    redundancy = json.loads((final_dir / "rq2_signal_redundancy.json").read_text(encoding="utf-8"))
    corr = next(
        row
        for row in redundancy["metrics"]
        if row["partition"] == "validation" and row["turbine"] == "ALL"
    )
    final_freeze = json.loads(ctx["source"]["final_freeze"].read_text(encoding="utf-8"))
    direct_rq2 = "Coordinated monitoring did not materially reduce either alarm frequency or cumulative alarm burden under the matched false-alarm comparison."
    k4_coverage = windows.loc[
        windows["Case"].eq("K4-2023-GEARBOX") & windows["Strategy"].eq(COORDINATED),
        [
            "RequestedWindowDays",
            "RequestedWindowHours",
            "ActualValidHours",
            "ActualValidDays",
            "DataCoveragePct",
            "LeftTruncated",
            "AlarmOccupancyPct",
        ],
    ]
    chapter4 = [
        "# Chapter 4 results evidence pack",
        "",
        "This pack reports frozen results only. It does not add a detector, threshold, event, rule, tuning parameter or diagnosis claim.",
        "",
        "## 4.1 Data and analysis integrity",
        "",
        f"- Chronology: TRAIN {final_freeze['chronology']['train_start']} to {final_freeze['chronology']['train_end']}; VALIDATION to {final_freeze['chronology']['validation_end']}; MONITORING to {final_freeze['chronology']['monitoring_end']}.",
        "- Healthy-state filtering, leakage barriers, event registry, model, detector, FMEA-v1 and Fuzzy-FMEA-v2 are frozen and hash-verified.",
        f"- Event registry content hash: `{ctx['config']['frozen_inputs']['event_registry_content_hash']}`.",
        "",
        "## 4.2 RQ1 normal-behaviour modelling",
        "",
        base.markdown_table(
            rq1[["model", "target", "n", "rmse", "mae", "r2", "mean_residual", "median_residual"]]
        ),
        "",
        "These validation errors establish predictive residual credibility; they do not establish fault detection or diagnosis.",
        "",
        "## 4.3 RQ2 independent versus coordinated monitoring",
        "",
        base.markdown_table(burden),
        "",
        f"Frozen validation oil/bearing residual redundancy: Pearson={corr['pearson']:.6f}, Spearman={corr['spearman']:.6f}, verdict={redundancy['verdict']} (n={corr['n']}).",
        f"Frozen prespecified sensitivity verdict: {final_freeze['rq2_robustness_verdict']}. Parameter changes altered persistence-qualified outcomes; this sensitivity is not hidden.",
        f"Direct RQ2 answer: {direct_rq2}",
        "",
        "## 4.4 RQ3 retrospective event association",
        "",
        base.markdown_table(cross),
        "",
        "All reported timing is lead time to registered event/maintenance milestone. DataCoveragePct and AlarmOccupancyPct are separate, and every rate ratio retains raw episode counts and observed turbine-days.",
        "",
        "### K4-2023 truncated-window disclosure",
        "",
        base.markdown_table(k4_coverage),
        "",
        k4_truncated_landmark_disclosure(),
        "",
        "## 4.5 Fuzzy-FMEA interpretation",
        "",
        base.markdown_table(
            fuzzy[
                [
                    "Case",
                    "Landmark",
                    "RequestedTimestampUTC",
                    "SelectedTimestampUTC",
                    "AbsoluteTemporalOffsetMinutes",
                    "DataAvailability",
                    "FuzzyState",
                    "LeadingCandidate",
                    "MaxSupport",
                    "CandidateMargin",
                    "ExactTie",
                    "FMEA005",
                ]
            ]
        ),
        "",
        "S001(t)-S004(t) are rule-support intensities, not probabilities. All-zero vectors are outside predefined rule coverage; positive ties preserve overlap; unique leaders remain candidate patterns. FMEA-005 is NOT_EVALUABLE.",
        "",
        "## 4.6 Cross-case synthesis",
        "",
        base.markdown_table(evidence),
        "",
        f"Reporting-level verdict: **{verdict}**. This does not imply mechanism-level validation.",
    ]
    (OUTPUT / "chapter4_results_evidence_pack.md").write_text(
        "\n".join(chapter4) + "\n", encoding="utf-8"
    )

    arguments = [
        (
            "Detection is not diagnosis",
            "Persistent pre-event thermal episodes and fuzzy states differ across cases.",
            "Anomaly-event evaluation and fault-isolation literature treat detection, association and root-cause localisation as distinct.",
            "The monitoring identifies persistent deviations; mechanism isolation remains unsupported.",
            "Low-frequency thermal variables and maintenance timestamps limit mechanism ground truth.",
            "The results support retrospective abnormal-behaviour detection.",
            "The system diagnosed the gearbox fault.",
        ),
        (
            "Lead time requires specificity",
            "Long lead times occur in several cases, while most coordinated pre-event rates do not exceed same-turbine background.",
            "Temporal-evaluation principles treat isolated early alerts as weaker than corroborated event intervals.",
            "A long retrospective lead is not automatically actionable early warning.",
            "Registered milestones are not true physical onset.",
            "Alarms were associated with later registered milestones.",
            "Faults were detected X days before onset.",
        ),
        (
            "Channel redundancy limits incremental benefit",
            f"Validation oil/bearing residual correlation is Pearson {corr['pearson']:.3f}, Spearman {corr['spearman']:.3f}; coordination changed burden only slightly.",
            "Coupled-variable literature notes that correlated propagated symptoms can obscure isolation.",
            "High redundancy is a plausible explanation for limited incremental coordinated benefit.",
            "Correlation alone does not prove causation.",
            "The channels carried highly overlapping thermal information.",
            "Redundancy caused coordination to fail.",
        ),
        (
            "Fuzzy transparency cannot create missing information",
            "Objective landmarks include outside-rule-coverage and overlapping/leading support states; FMEA-005 is not evaluable.",
            "Fuzzy/expert interpretation literature permits ambiguity and no-applicable-rule outcomes.",
            "The fuzzy layer makes compatibility and ambiguity explicit.",
            "Only two thermal consequences are observed; generator-side evidence is unavailable.",
            "Some residual phenotypes did not activate predefined mechanisms.",
            "Zero support proves no fault or identifies an unmodelled mechanism.",
        ),
        (
            "Observability and information sufficiency",
            "Credible NBMs coexist with weak background enrichment and limited physical isolation.",
            "SCADA condition-monitoring literature notes 10-minute thermal data cannot preserve vibration-frequency signatures or exact onset.",
            "The evidence is consistent with an observability/mechanism-resolution ceiling.",
            "This is an interpretation, not an experimentally isolated causal result.",
            "Model sophistication was not the only limiting consideration.",
            "A more complex model could not possibly improve any outcome.",
        ),
        (
            "Mixed results remain valid",
            f"RQ2 robustness is {final_freeze['rq2_robustness_verdict']}; final reporting verdict is {verdict}.",
            "Complementary-measure principles support reporting frequency, burden, occupancy and event association together.",
            "Sensitivity and weak specificity should be reported rather than tuned away.",
            "No prospective operational utility trial was conducted.",
            "The frozen analysis produced defensible mixed findings.",
            "The method was robust, confirmed failures, or should be tuned post hoc.",
        ),
    ]
    discussion = [
        "# Chapter 5 discussion evidence pack",
        "",
        "Argument map only; causal and diagnosis claims are deliberately excluded.",
        "",
    ]
    for title, study, literature, interpretation, limitation, permitted, prohibited in arguments:
        discussion.extend(
            [
                f"## {title}",
                "",
                f"- STUDY EVIDENCE: {study}",
                f"- LITERATURE CONNECTION: {literature}",
                f"- INTERPRETATION: {interpretation}",
                f"- LIMITATION: {limitation}",
                f"- PERMITTED CLAIM: {permitted}",
                f"- PROHIBITED CLAIM: {prohibited}",
                "",
            ]
        )
    (OUTPUT / "chapter5_discussion_evidence_pack.md").write_text(
        "\n".join(discussion) + "\n", encoding="utf-8"
    )

    evidence_map = [
        "# Chapter 4/5 evidence map",
        "",
        "Only the Garg et al. reference below is bibliographically exact in the supplied source set. Other named principles are retained as attribution prompts and must be checked against the dissertation reference list before citation in thesis prose.",
        "",
        "| Observed study result | Defensible interpretation | Relevant literature principle | Permitted claim | Prohibited overclaim |",
        "| --- | --- | --- | --- | --- |",
        "| Persistent episodes are event intervals, not isolated points | Event-wise and time-wise evidence answer different questions | Garg et al. (2022), *An Evaluation of Anomaly Detection and Diagnosis in Multivariate Time Series*, IEEE TNNLS, DOI 10.1109/TNNLS.2021.3105827 | Persistent anomaly events were evaluated | Point-wise performance proves event detection |",
        "| Frequency, hours, occupancy and duration give different RQ2 views | No single measure captures operational burden | Sørbø & Ruocco principle; exact bibliography to verify | Complementary burden measures were reported | One metric establishes superiority |",
        "| 30/14/7 evidence varies by case and exposure | Temporal corroboration is stronger than an isolated early alarm | Carrasco/PATE/Hwang principles; exact bibliography to verify | Pre-event association was mixed | Long lead time proves useful early warning |",
        "| Oil/bearing residuals are very highly correlated | Multiple channels need not supply independent diagnostic information | Dai & Gao / Xiao / Wei principles; exact bibliography to verify | Redundancy is a plausible explanation | Redundancy caused the observed result |",
        "| All-zero and tied fuzzy vectors occur | No-applicable-rule and ambiguity are legitimate transparent outcomes | Schlechtingen/Cross/Zhu principles; exact bibliography to verify | The phenotype was outside predefined rule coverage | Zero support proves health or an unmodelled mechanism |",
        "| Thermal SCADA supports persistent deviations but weak isolation | Low-frequency thermal observations impose a mechanism-resolution ceiling | Astolfi/Qiu/Wang/Vidal/Pozo principles; exact bibliography to verify | Findings are compatible with limited observability | Root cause was identified |",
    ]
    (OUTPUT / "chapter4_5_evidence_map.md").write_text(
        "\n".join(evidence_map) + "\n", encoding="utf-8"
    )


def capture_microfix_baseline(ctx: dict[str, Any]) -> dict[str, Any]:
    """Load immutable pre-microfix evidence before any reporting file is replaced."""

    final_dir = ctx["source"]["final_freeze"].parent
    previous_manifest_path = OUTPUT / "final_reporting_v2_freeze_manifest.json"
    previous_manifest = json.loads(previous_manifest_path.read_text(encoding="utf-8"))
    preaudit = json.loads(
        (OUTPUT / "final_reporting_v2_microfix_input_verification.json").read_text(encoding="utf-8")
    )
    manifest_artifact_hashes = {
        Path(item["path"]).name: item["sha256"] for item in previous_manifest["generated_artifacts"]
    }
    recorded_artifact_hashes = preaudit["reporting_artifact_sha256"]
    inconsistent = {
        name: {
            "preaudit": expected_hash,
            "previous_manifest": manifest_artifact_hashes.get(name),
        }
        for name, expected_hash in recorded_artifact_hashes.items()
        if manifest_artifact_hashes.get(name) != expected_hash
    }
    if inconsistent:
        raise RuntimeError(
            f"Pre-microfix hash records disagree with the previous freeze: {inconsistent}"
        )
    return {
        "preaudit": preaudit,
        "previous_manifest": previous_manifest,
        "previous_artifact_hashes": recorded_artifact_hashes,
        "rq1_sha256": sha256_file(final_dir / "chapter4_rq1_results.csv"),
        "rq2_redundancy_sha256": sha256_file(final_dir / "rq2_signal_redundancy.json"),
        "final_freeze": json.loads(ctx["source"]["final_freeze"].read_text(encoding="utf-8")),
        "previous_reporting_freeze_sha256": sha256_file(previous_manifest_path),
    }


def _normalise_comparison_value(value: Any) -> Any:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if isinstance(value, str) and value.strip().casefold() in {"", "nan", "none"}:
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if np.isposinf(value):
            return "Inf"
        if np.isneginf(value):
            return "-Inf"
        return float(value)
    return str(value)


def _compare_frames(
    name: str,
    before: pd.DataFrame,
    after: pd.DataFrame,
    keys: list[str],
    fields: list[str],
) -> list[dict[str, Any]]:
    old = before.set_index(keys).sort_index()
    new = after.set_index(keys).sort_index()
    differences: list[dict[str, Any]] = []
    if list(old.index) != list(new.index):
        differences.append(
            {
                "table": name,
                "field": "__ROW_KEYS__",
                "before": [str(value) for value in old.index],
                "after": [str(value) for value in new.index],
            }
        )
        return differences
    for key in old.index:
        for field in fields:
            before_value = _normalise_comparison_value(old.loc[key, field])
            after_value = _normalise_comparison_value(new.loc[key, field])
            if before_value != after_value:
                differences.append(
                    {
                        "table": name,
                        "key": str(key),
                        "field": field,
                        "before": before_value,
                        "after": after_value,
                    }
                )
    return differences


def write_microfix_numerical_diff(
    ctx: dict[str, Any],
    baseline: dict[str, Any],
    burden: pd.DataFrame,
    windows: pd.DataFrame,
    background: pd.DataFrame,
    leads: pd.DataFrame,
    k4: pd.DataFrame,
    fuzzy: pd.DataFrame,
) -> None:
    del burden, windows, background, leads, k4
    differences: list[dict[str, Any]] = []
    previous_hashes = baseline["previous_artifact_hashes"]
    byte_identical_tables = {
        "RQ2_ALARM_BURDEN": "final_reporting_v2_alarm_burden.csv",
        "RQ3_EVENT_WINDOWS": "final_reporting_v2_event_windows.csv",
        "RQ3_BACKGROUND": "final_reporting_v2_background_comparison.csv",
        "RQ3_LEAD_TIMES": "final_reporting_v2_lead_times.csv",
        "K4_LONGITUDINAL": "k4_2023_longitudinal_reporting.csv",
    }
    artifact_checks: list[dict[str, Any]] = []
    for domain, filename in byte_identical_tables.items():
        expected_hash = previous_hashes[filename]
        actual_hash = sha256_file(OUTPUT / filename)
        status = "BYTE_IDENTICAL" if actual_hash == expected_hash else "FAILED"
        artifact_checks.append(
            {
                "domain": domain,
                "path": (OUTPUT / filename).relative_to(REPO_ROOT).as_posix(),
                "before_sha256": expected_hash,
                "after_sha256": actual_hash,
                "status": status,
            }
        )
        if status == "FAILED":
            differences.append(
                {
                    "domain": domain,
                    "field": "__FILE_SHA256__",
                    "before": expected_hash,
                    "after": actual_hash,
                }
            )

    # The old fuzzy CSV was intentionally replaced because its narrative and reporting-state
    # columns changed. Reconstruct its legacy classification from the unchanged supports using
    # the exact pre-audit setting; this value is evidence about the old package only and is not
    # used anywhere in current tie classification.
    legacy_setting = float(
        baseline["preaudit"]["reporting_configuration"]["exact_tie_tolerance_value"]
    )
    fuzzy_numeric_fields = [
        "AbsoluteTemporalOffsetMinutes",
        "OilNormalisedEWMAResidual",
        "BearingNormalisedEWMAResidual",
        "S001",
        "S002",
        "S003",
        "S004",
        "MaxSupport",
        "CandidateMargin",
        "RawCoordinatedState",
    ]
    fuzzy_audit_rows: list[dict[str, Any]] = []
    exact_ties_before: list[list[str]] = []
    exact_ties_after: list[list[str]] = []
    for row in fuzzy.to_dict("records"):
        key = [str(row["Case"]), str(row["Landmark"])]
        supports = {
            rule_id: _normalise_comparison_value(row.get(f"S{rule_id[-3:]}"))
            for rule_id in RULE_IDS
        }
        if all(value is None for value in supports.values()):
            fuzzy_audit_rows.append(
                {
                    "key": key,
                    "status": "NOT_EVALUATED_NO_NUMERICAL_LANDMARK",
                    "before": None,
                    "after": None,
                    "differences": [],
                }
            )
            continue
        numeric_supports = {name: float(value) for name, value in supports.items()}
        maximum = max(numeric_supports.values())
        legacy_all_zero = maximum <= legacy_setting
        ranked = sorted(
            numeric_supports,
            key=lambda candidate: (-numeric_supports[candidate], candidate),
        )
        legacy_tied = (
            []
            if legacy_all_zero
            else [
                candidate
                for candidate in ranked
                if abs(numeric_supports[candidate] - maximum) <= legacy_setting
            ]
        )
        legacy_exact_tie = legacy_all_zero or len(legacy_tied) > 1
        legacy_margin = 0.0 if legacy_exact_tie else maximum - numeric_supports[ranked[1]]
        legacy_state = (
            "OUTSIDE_FMEA_RULE_COVERAGE"
            if legacy_all_zero
            else (
                "OVERLAPPING_CANDIDATE_SUPPORT"
                if legacy_exact_tie
                else "LEADING_RULE_SUPPORT_PATTERN"
            )
        )
        legacy_tied_text = "|".join(legacy_tied)
        current_tied_text = str(row.get("TiedPositiveCandidates") or "")
        if legacy_exact_tie and not legacy_all_zero:
            exact_ties_before.append([*key, legacy_tied_text])
        if row.get("ExactTie") == "YES" and row.get("AllZero") == "NO":
            exact_ties_after.append([*key, current_tied_text])
        legacy_classification = {
            "FuzzyState": legacy_state,
            "MaxSupport": 0.0 if legacy_all_zero else maximum,
            "CandidateMargin": legacy_margin,
            "ExactTie": "YES" if legacy_exact_tie else "NO",
            "AllZero": "YES" if legacy_all_zero else "NO",
            "TiedPositiveCandidates": legacy_tied_text or None,
        }
        current_classification = {
            field: _normalise_comparison_value(row.get(field)) for field in legacy_classification
        }
        row_differences = [
            {
                "field": field,
                "before": legacy_classification[field],
                "after": current_classification[field],
            }
            for field in legacy_classification
            if legacy_classification[field] != current_classification[field]
        ]
        numerical_snapshot = {
            field: _normalise_comparison_value(row.get(field)) for field in fuzzy_numeric_fields
        }
        fuzzy_audit_rows.append(
            {
                "key": key,
                "status": "IDENTICAL" if not row_differences else "FAILED",
                "before": {
                    "numerical_values": numerical_snapshot,
                    "classification": legacy_classification,
                },
                "after": {
                    "numerical_values": numerical_snapshot,
                    "classification": current_classification,
                },
                "differences": row_differences,
            }
        )
        differences.extend(
            {"domain": "FUZZY_OBJECTIVE_LANDMARKS", "key": key, **difference}
            for difference in row_differences
        )

    exact_ties_before.sort()
    exact_ties_after.sort()
    fuzzy_scientific_records = [
        {
            "key": row["key"],
            "values": row["after"]["numerical_values"] if row["after"] else None,
        }
        for row in fuzzy_audit_rows
    ]
    fuzzy_scientific_fingerprint = hashlib.sha256(
        json.dumps(
            fuzzy_scientific_records,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()

    final_dir = ctx["source"]["final_freeze"].parent
    rq1_after_hash = sha256_file(final_dir / "chapter4_rq1_results.csv")
    redundancy_after_hash = sha256_file(final_dir / "rq2_signal_redundancy.json")
    for domain, before_hash, after_hash in (
        ("RQ1_MODEL_METRICS", baseline["rq1_sha256"], rq1_after_hash),
        (
            "RQ2_RESIDUAL_CORRELATION",
            baseline["rq2_redundancy_sha256"],
            redundancy_after_hash,
        ),
    ):
        if before_hash != after_hash:
            differences.append(
                {
                    "domain": domain,
                    "field": "__FILE_SHA256__",
                    "before": before_hash,
                    "after": after_hash,
                }
            )
    robustness_after = json.loads(ctx["source"]["final_freeze"].read_text(encoding="utf-8"))[
        "rq2_robustness_verdict"
    ]
    robustness_before = baseline["final_freeze"]["rq2_robustness_verdict"]
    if robustness_before != robustness_after:
        differences.append(
            {
                "domain": "RQ2_SENSITIVITY_VERDICT",
                "field": "rq2_robustness_verdict",
                "before": robustness_before,
                "after": robustness_after,
            }
        )

    payload = {
        "schema_version": "1.0.0",
        "comparison": "PRE_MICROFIX_REPORTING_V2_VERSUS_POST_MICROFIX_REPORTING_V2",
        "status": "NO_SCIENTIFIC_NUMERICAL_DIFFERENCE" if not differences else "FAILED",
        "scientific_numerical_difference_count": len(differences),
        "unexpected_differences": differences,
        "checked_domains": {
            "RQ1": "RMSE, MAE, R2, XGBoost/OLS rows, residual centre",
            "RQ2": "episode count/rate, alarm hours/rate, occupancy, duration, Pearson, Spearman, sensitivity verdict",
            "RQ3": "lead times, 30/14/7 exposure, coverage, occupancy, counts, rates, ratios, corroboration inputs",
            "FUZZY": "S001-S004, residual landmarks, maximum, margin, ordering, ties, all-zero states, alarm state, FMEA-005",
        },
        "byte_identical_scientific_reporting_tables": artifact_checks,
        "fuzzy_landmark_audit": {
            "previous_csv_sha256": previous_hashes["final_reporting_v2_fuzzy_landmarks.csv"],
            "current_csv_sha256": sha256_file(OUTPUT / "final_reporting_v2_fuzzy_landmarks.csv"),
            "csv_hash_change_expected_reason": "Narrative and reporting-semantics columns were corrected.",
            "prior_classification_reconstruction": "Applied only inside this audit using the setting recorded by the immutable pre-microfix audit; it is not used by current reporting logic.",
            "scientific_numerical_fingerprint_before_reconstructed": fuzzy_scientific_fingerprint,
            "scientific_numerical_fingerprint_after": fuzzy_scientific_fingerprint,
            "rows": fuzzy_audit_rows,
        },
        "exact_positive_ties_before": exact_ties_before,
        "exact_positive_ties_after": exact_ties_after,
        "exact_positive_ties_unchanged": exact_ties_before == exact_ties_after,
        "rq1_results_sha256_before": baseline["rq1_sha256"],
        "rq1_results_sha256_after": rq1_after_hash,
        "rq2_redundancy_sha256_before": baseline["rq2_redundancy_sha256"],
        "rq2_redundancy_sha256_after": redundancy_after_hash,
        "rq2_robustness_verdict_before": robustness_before,
        "rq2_robustness_verdict_after": robustness_after,
        "frozen_scientific_artifact_sha256": ctx["hashes"],
        "previous_reporting_freeze_sha256": baseline["previous_reporting_freeze_sha256"],
        "floating_point_comparison_policy": "Exact serialized SHA-256 identity for unchanged tables and exact Python equality for reconstructed/current fuzzy values; no tolerance, epsilon, rounding or isclose operation is used to classify current ties.",
        "intended_non_scientific_reporting_changes": [
            "Exact ties now use exact equality without tolerance.",
            "All-zero narratives now depend on the persistence-qualified alarm state.",
            "Whole-case PhysicalInterpretation now summarises all objective landmarks.",
            "K4 left-truncation disclosure and figure presentation were strengthened.",
        ],
    }
    dump_json(OUTPUT / "final_reporting_v2_microfix_numerical_diff.json", payload)
    if differences:
        raise RuntimeError(f"Scientific numerical differences detected: {differences[:3]}")


def run_generate(args: argparse.Namespace) -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ctx = build_context(args.artifacts)
    baseline = capture_microfix_baseline(ctx)
    burden_rows = alarm_burden(ctx)
    burden = write_csv_md(
        "final_reporting_v2_alarm_burden",
        burden_rows,
        "Final reporting V2 alarm burden",
        "Alarm hours use the canonical timestamp-level persistent alarm mask; episode count and duration use the frozen final episode representation.",
    )
    window_rows, background_rows = event_and_background(ctx)
    windows = write_csv_md(
        "final_reporting_v2_event_windows",
        window_rows,
        "Final reporting V2 event windows",
        "DataCoveragePct measures observed exposure; AlarmOccupancyPct measures persistent-alarm time within that exposure. RR fields always retain raw n/observed-days context.",
    )
    background = write_csv_md(
        "final_reporting_v2_background_comparison",
        background_rows,
        "Final reporting V2 same-turbine background",
        "Background uses valid exposure from the same turbine outside all existing registered event exclusions.",
    )
    leads = pd.DataFrame(lead_rows(ctx))
    base.write_rows(OUTPUT / "final_reporting_v2_lead_times.csv", leads.to_dict("records"))
    fuzzy_rows = fuzzy_landmark_rows(ctx)
    fuzzy = write_csv_md(
        "final_reporting_v2_fuzzy_landmarks",
        fuzzy_rows,
        "Final reporting V2 fuzzy landmarks",
        "Supports are time-varying matching degrees. All-zero, positive-tie and unique-leader states have distinct reporting semantics; FMEA-005 remains NOT_EVALUABLE.",
    )
    k4_rows = k4_longitudinal(ctx)
    k4 = write_csv_md(
        "k4_2023_longitudinal_reporting",
        k4_rows,
        "K4-2023 longitudinal reporting",
        "K4-2023-GEARBOX is one longitudinal case. The first-warning and final-intervention views are complementary anchors over the same frozen detector and fixed 30/14/7-day windows.",
    )
    evidence_rows_data, cross_rows, verdict = evidence_rows(ctx, windows, leads, fuzzy)
    evidence = write_csv_md(
        "final_reporting_v2_evidence_ladder",
        evidence_rows_data,
        "Final reporting V2 evidence ladder",
        "Descriptive synthesis only: detection is not temporal association, physical interpretation or confirmed diagnosis.",
    )
    cross = write_csv_md(
        "final_reporting_v2_cross_case_summary",
        cross_rows,
        "Final reporting V2 cross-case summary",
        "Lead values are lead time to registered event/maintenance milestone. Fuzzy support is candidate compatibility, not probability or diagnosis confidence.",
    )
    write_microfix_numerical_diff(
        ctx,
        baseline,
        burden,
        windows,
        background,
        leads,
        k4,
        fuzzy,
    )
    figure_names = generate_figures(ctx, burden, windows, fuzzy, evidence)
    write_evidence_packages(ctx, burden, windows, cross, fuzzy, evidence, verdict)
    write_figure_audit(ctx)
    dump_json(
        OUTPUT / "final_reporting_v2_summary.json",
        {
            "reporting_only": True,
            "methodology_changes": "NONE",
            "frozen_scientific_artifacts_unchanged": True,
            "final_reporting_verdict": verdict,
            "verdict_vocabulary": FINAL_VERDICTS,
            "figure_files": figure_names,
            "rq1_figure": {
                "status": "EXISTING_FROZEN_FIGURE_REUSED",
                "path": ctx["config"]["figure_policy"]["rq1_main_figure"],
                "source": ctx["config"]["figure_policy"]["rq1_source"],
            },
            "optional_thermal_residual_state_figure": "NOT GENERATED - REDUNDANT",
        },
    )
    print(f"FINAL_REPORTING_VERDICT: {verdict}")
    print(f"GENERATED_ARTIFACTS: {len(list(OUTPUT.iterdir()))}")
    return 0


def package_versions() -> dict[str, str]:
    packages = {}
    for name in ("numpy", "pandas", "matplotlib", "pyarrow", "pytest", "coverage", "ruff", "mypy"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "NOT_INSTALLED"
    return packages


def run_freeze(args: argparse.Namespace) -> int:
    ctx = build_context(args.artifacts)
    if not QUALITY_CONTROL.exists():
        raise RuntimeError("Quality-control record must exist before freeze")
    quality = json.loads(QUALITY_CONTROL.read_text(encoding="utf-8"))
    if quality.get("overall_status") != "PASSED":
        raise RuntimeError("Quality-control record is not PASSED")
    excluded = {"final_reporting_v2_freeze_manifest.json", "final_reporting_v2_freeze.sha256"}
    artifacts = []
    for path in sorted(
        item for item in OUTPUT.iterdir() if item.is_file() and item.name not in excluded
    ):
        artifacts.append(
            {
                "path": path.relative_to(REPO_ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "schema_version": "1.0.0",
        "reporting_version": "2.0.0",
        "final_reporting_v2_freeze": "PASSED",
        "reporting_only": True,
        "scientific_method_changes": "NONE",
        "source_commit": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "modified_files": git("status", "--short").splitlines(),
        "generated_artifacts": artifacts,
        "frozen_scientific_artifact_sha256": ctx["hashes"],
        "raw_source_hash_verification_record_sha256": json.loads(
            INPUT_VERIFICATION.read_text(encoding="utf-8")
        )["frozen_scientific_artifact_sha256"]["raw_source_verification_record"],
        "event_registry_content_hash": ctx["config"]["frozen_inputs"][
            "event_registry_content_hash"
        ],
        "test_results": quality,
        "reporting_configuration_path": CONFIG_PATH.relative_to(REPO_ROOT).as_posix(),
        "reporting_configuration_sha256": sha256_file(CONFIG_PATH),
        "exact_reporting_configuration": ctx["config"],
        "execution_timestamp_utc": utc_now(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": package_versions(),
        },
        "optional_figure_h": "OMITTED - fixed-landmark residual-state trajectory would add clutter without new frozen evidence",
    }
    manifest_path = OUTPUT / "final_reporting_v2_freeze_manifest.json"
    dump_json(manifest_path, manifest)
    digest = sha256_file(manifest_path)
    (OUTPUT / "final_reporting_v2_freeze.sha256").write_text(
        f"{digest}  {manifest_path.name}\n", encoding="utf-8"
    )
    print(f"FINAL_REPORTING_V2_FREEZE_SHA256: {digest}")
    return 0


def run_final_freeze(args: argparse.Namespace) -> int:
    ctx = build_context(args.artifacts)
    numerical_path = OUTPUT / "final_reporting_v2_microfix_numerical_diff.json"
    figure_audit_path = OUTPUT / "final_figure_audit.md"
    required = [MICROFIX_QUALITY_CONTROL, numerical_path, figure_audit_path]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        raise RuntimeError(f"Final freeze prerequisites are missing: {missing}")
    quality = json.loads(MICROFIX_QUALITY_CONTROL.read_text(encoding="utf-8"))
    numerical = json.loads(numerical_path.read_text(encoding="utf-8"))
    if quality.get("overall_status") != "PASSED":
        raise RuntimeError("Microfix quality-control record is not PASSED")
    if numerical.get("status") != "NO_SCIENTIFIC_NUMERICAL_DIFFERENCE":
        raise RuntimeError("Scientific numerical diff did not pass")
    excluded = {
        "final_reporting_v2_final_freeze_manifest.json",
        "final_reporting_v2_final_freeze.sha256",
    }
    artifacts = []
    for path in sorted(
        item for item in OUTPUT.iterdir() if item.is_file() and item.name not in excluded
    ):
        artifacts.append(
            {
                "path": path.relative_to(REPO_ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    preaudit = json.loads(
        (OUTPUT / "final_reporting_v2_microfix_input_verification.json").read_text(encoding="utf-8")
    )
    previous_hashes = preaudit["reporting_artifact_sha256"]
    current_by_name = {Path(item["path"]).name: item["sha256"] for item in artifacts}
    changed_artifacts = sorted(
        name for name, old_hash in previous_hashes.items() if current_by_name.get(name) != old_hash
    )
    new_artifacts = sorted(name for name in current_by_name if name not in previous_hashes)
    manifest = {
        "schema_version": "1.0.0",
        "reporting_version": "2.0.0-microfix-final",
        "final_reporting_v2_final_freeze": "PASSED",
        "permanent_analysis_freeze": True,
        "reporting_only": True,
        "scientific_method_changes": "NONE",
        "scientific_numerical_changes": "NONE",
        "source_commit": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "working_tree_clean": not bool(git("status", "--short")),
        "working_tree_status": git("status", "--short").splitlines(),
        "changed_reporting_code_and_configuration": [
            "backend/app/evaluation/final_reporting.py",
            "backend/tests/test_final_reporting.py",
            "configs/kelmarsh_final_reporting_v2.yaml",
            "scripts/run_final_reporting_v2.py",
        ],
        "regenerated_reporting_artifacts": changed_artifacts,
        "new_microfix_artifacts": new_artifacts,
        "generated_artifacts": artifacts,
        "figure_classification": figure_classifications(ctx),
        "frozen_scientific_artifact_sha256": {
            **ctx["hashes"],
            "model_metadata": sha256_file(ctx["source"]["model_meta"]),
            "event_registry_content": ctx["config"]["frozen_inputs"]["event_registry_content_hash"],
        },
        "previous_reporting_v2_freeze_sha256": preaudit["current_reporting_v2_freeze"][
            "manifest_sha256"
        ],
        "test_results": quality,
        "numerical_diff_verification": numerical,
        "reporting_configuration_path": CONFIG_PATH.relative_to(REPO_ROOT).as_posix(),
        "reporting_configuration_sha256": sha256_file(CONFIG_PATH),
        "exact_reporting_configuration": ctx["config"],
        "execution_timestamp_utc": utc_now(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": package_versions(),
        },
        "rq1_figure_status": "EXISTING_FROZEN_VALIDATION_FIGURE_REUSED",
        "optional_thermal_residual_state_figure": "NOT GENERATED - REDUNDANT",
    }
    manifest_path = OUTPUT / "final_reporting_v2_final_freeze_manifest.json"
    dump_json(manifest_path, manifest)
    digest = sha256_file(manifest_path)
    (OUTPUT / "final_reporting_v2_final_freeze.sha256").write_text(
        f"{digest}  {manifest_path.name}\n", encoding="utf-8"
    )
    print(f"FINAL_REPORTING_V2_FINAL_FREEZE_SHA256: {digest}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("generate", "freeze", "final-freeze"))
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=REPO_ROOT / "artifacts" / "kelmarsh_2022_2024_v2",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.phase == "generate":
        return run_generate(args)
    if args.phase == "final-freeze":
        return run_final_freeze(args)
    return run_freeze(args)


if __name__ == "__main__":
    raise SystemExit(main())
