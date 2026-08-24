"""Registry-led retrospective evaluation across independent event cases.

The evaluator is deliberately downstream of model fitting and threshold
calibration.  It consumes the frozen event registry, normalized monitoring
residuals and canonical alarm episodes; event outcomes therefore cannot feed
back into training or operating-point selection.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.data.schema import GEARBOX_BEARING_TEMPERATURE, GEARBOX_OIL_TEMPERATURE
from app.detection.episodes import AlarmEpisode
from app.evaluation.event_registry import EventRegistry, RegistryEntry
from app.residuals.engine import NORMALIZED_RESIDUAL_COLUMN

OIL_TARGET = GEARBOX_OIL_TEMPERATURE
BEARING_TARGET = GEARBOX_BEARING_TEMPERATURE
COORDINATED_STRATEGY = "coordinated_same_direction"


def _utc(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        return stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC")


@dataclass(frozen=True)
class CaseSummary:
    case_id: str
    turbine: str
    event_onset_utc: str
    event_end_utc: str
    event_category: str
    evidence_level: str
    confidence: str
    case_role: str
    milestone_count: int
    eligible_for_detection: bool
    eligible_for_rq3: bool
    context_only: bool
    inclusion_rationale: str


@dataclass(frozen=True)
class EventDetectionResult:
    case_id: str
    turbine: str
    event_onset_utc: str
    event_category: str
    evidence_level: str
    scada_coverage_fraction: float
    observed_timestamps: int
    expected_timestamps: int
    first_oil_detection_utc: str | None
    first_bearing_detection_utc: str | None
    first_coordinated_detection_utc: str | None
    direction: str
    lead_lag_days: float | None
    associated_pre_event_7d: bool
    associated_pre_event_14d: bool
    associated_pre_event_30d: bool
    event_period_residual_behaviour: str
    missing_data_caveats: str
    interpretability_status: str
    terminology: str = "temporally associated pre-event detection"


@dataclass(frozen=True)
class MultiEventEvaluation:
    case_summary: tuple[CaseSummary, ...]
    detection_results: tuple[EventDetectionResult, ...]


def _first_episode(
    episodes: list[AlarmEpisode],
    *,
    case: RegistryEntry,
    stream: str,
    lookback_days: int,
) -> AlarmEpisode | None:
    onset = _utc(case.start_utc)
    end = _utc(case.end_utc or case.start_utc)
    lower = onset - pd.Timedelta(days=lookback_days)
    candidates = [
        episode
        for episode in episodes
        if episode.persistence_qualified
        and episode.turbine == case.turbine
        and episode.target_or_strategy == stream
        and lower <= _utc(episode.episode_start) <= end
    ]
    return min(candidates, key=lambda item: _utc(item.episode_start), default=None)


def _residual_behaviour(frame: pd.DataFrame, case: RegistryEntry) -> str:
    onset = _utc(case.start_utc)
    end = _utc(case.end_utc or case.start_utc)
    stamps = pd.to_datetime(frame["timestamp"], utc=True)
    subset = frame.loc[
        (frame["turbine_id"] == case.turbine) & stamps.between(onset, end, inclusive="both")
    ]
    behaviour: dict[str, dict[str, float | int | None]] = {}
    for target in (OIL_TARGET, BEARING_TARGET):
        values = subset.loc[subset["target"] == target, NORMALIZED_RESIDUAL_COLUMN].dropna()
        behaviour[target] = {
            "count": len(values),
            "mean": None if values.empty else float(values.mean()),
            "median": None if values.empty else float(values.median()),
            "maximum_absolute": (
                None if values.empty else float(np.abs(values.to_numpy(dtype=float)).max())
            ),
        }
    return json.dumps(behaviour, sort_keys=True)


def _coverage(
    frame: pd.DataFrame,
    case: RegistryEntry,
    *,
    lookback_days: int,
    expected_interval_minutes: int,
) -> tuple[float, int, int]:
    onset = _utc(case.start_utc)
    end = _utc(case.end_utc or case.start_utc)
    lower = onset - pd.Timedelta(days=lookback_days)
    stamps = pd.to_datetime(frame["timestamp"], utc=True)
    observed = int(
        stamps.loc[
            (frame["turbine_id"] == case.turbine) & stamps.between(lower, end, inclusive="both")
        ].nunique()
    )
    expected = max(
        1,
        int((end - lower).total_seconds() // (expected_interval_minutes * 60)) + 1,
    )
    return min(1.0, observed / expected), observed, expected


def _association(
    episodes: list[AlarmEpisode], case: RegistryEntry, onset: pd.Timestamp, days: int
) -> bool:
    lower = onset - pd.Timedelta(days=days)
    streams = {OIL_TARGET, BEARING_TARGET, COORDINATED_STRATEGY}
    return any(
        episode.persistence_qualified
        and episode.turbine == case.turbine
        and episode.target_or_strategy in streams
        and lower <= _utc(episode.episode_start) <= onset
        for episode in episodes
    )


def evaluate_multi_event_cases(
    registry: EventRegistry,
    monitoring_residuals: pd.DataFrame,
    episodes: list[AlarmEpisode],
    *,
    headline_window_days: int = 14,
    sensitivity_window_days: tuple[int, int] = (7, 30),
    expected_interval_minutes: int = 10,
) -> MultiEventEvaluation:
    """Evaluate predeclared cases without modifying their eligibility."""

    required = {"timestamp", "turbine_id", "target", NORMALIZED_RESIDUAL_COLUMN}
    missing = sorted(required - set(monitoring_residuals.columns))
    if missing:
        raise ValueError(f"Monitoring residual frame is missing columns: {missing}")
    if headline_window_days != 14 or tuple(sorted(sensitivity_window_days)) != (7, 30):
        raise ValueError("The frozen V2 event windows are headline=14 and sensitivity=(7, 30)")

    milestones_by_case = {
        case.case_id: sum(1 for item in registry.milestones if item.case_id == case.case_id)
        for case in registry.cases
    }
    summaries = tuple(
        CaseSummary(
            case_id=case.case_id,
            turbine=case.turbine,
            event_onset_utc=_utc(case.start_utc).isoformat(),
            event_end_utc=_utc(case.end_utc or case.start_utc).isoformat(),
            event_category=case.event_category,
            evidence_level=case.evidence_level,
            confidence=case.confidence,
            case_role=case.case_role,
            milestone_count=milestones_by_case[case.case_id],
            eligible_for_detection=case.eligible_for_detection,
            eligible_for_rq3=case.eligible_for_RQ3,
            context_only=case.context_only,
            inclusion_rationale=case.inclusion_rationale,
        )
        for case in registry.cases
    )

    results: list[EventDetectionResult] = []
    for case in registry.cases:
        if not case.eligible_for_detection:
            continue
        oil = _first_episode(
            episodes, case=case, stream=OIL_TARGET, lookback_days=max(sensitivity_window_days)
        )
        bearing = _first_episode(
            episodes,
            case=case,
            stream=BEARING_TARGET,
            lookback_days=max(sensitivity_window_days),
        )
        coordinated = _first_episode(
            episodes,
            case=case,
            stream=COORDINATED_STRATEGY,
            lookback_days=max(sensitivity_window_days),
        )
        first = coordinated or min(
            (item for item in (oil, bearing) if item is not None),
            key=lambda item: _utc(item.episode_start),
            default=None,
        )
        onset = _utc(case.start_utc)
        lead_lag = (
            None
            if first is None
            else (_utc(first.episode_start) - onset).total_seconds() / 86_400.0
        )
        coverage, observed, expected = _coverage(
            monitoring_residuals,
            case,
            lookback_days=max(sensitivity_window_days),
            expected_interval_minutes=expected_interval_minutes,
        )
        if observed == 0:
            caveat = "No monitoring SCADA in the case analysis window."
            status = "NOT_EVALUABLE_MISSING_SCADA"
        elif coverage < 0.9:
            caveat = f"SCADA coverage is incomplete ({coverage:.1%}); detections may be missed."
            status = "INTERPRETABLE_WITH_MISSING_DATA_CAVEAT"
        else:
            caveat = "No material timestamp-coverage caveat."
            status = "INTERPRETABLE_TEMPORAL_ASSOCIATION_ONLY"
        if first is None:
            direction = "none"
        elif coordinated is not None:
            direction = "high" if coordinated.direction > 0 else "low"
        else:
            direction = "high" if first.direction > 0 else "low"
        results.append(
            EventDetectionResult(
                case_id=case.case_id,
                turbine=case.turbine,
                event_onset_utc=onset.isoformat(),
                event_category=case.event_category,
                evidence_level=case.evidence_level,
                scada_coverage_fraction=coverage,
                observed_timestamps=observed,
                expected_timestamps=expected,
                first_oil_detection_utc=(
                    None if oil is None else _utc(oil.episode_start).isoformat()
                ),
                first_bearing_detection_utc=(
                    None if bearing is None else _utc(bearing.episode_start).isoformat()
                ),
                first_coordinated_detection_utc=(
                    None if coordinated is None else _utc(coordinated.episode_start).isoformat()
                ),
                direction=direction,
                lead_lag_days=lead_lag,
                associated_pre_event_7d=_association(episodes, case, onset, 7),
                associated_pre_event_14d=_association(episodes, case, onset, headline_window_days),
                associated_pre_event_30d=_association(episodes, case, onset, 30),
                event_period_residual_behaviour=_residual_behaviour(monitoring_residuals, case),
                missing_data_caveats=caveat,
                interpretability_status=status,
            )
        )
    return MultiEventEvaluation(summaries, tuple(results))


def _write_rows(rows: list[dict[str, Any]], csv_path: Path, json_path: Path) -> None:
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if not rows:
        csv_path.write_text("", encoding="utf-8")
        return
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_multi_event_evaluation(
    evaluation: MultiEventEvaluation, directory: Path
) -> tuple[Path, Path, Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    case_csv = directory / "case_summary.csv"
    case_json = directory / "case_summary.json"
    detection_csv = directory / "event_detection_results.csv"
    detection_json = directory / "event_detection_results.json"
    _write_rows([asdict(item) for item in evaluation.case_summary], case_csv, case_json)
    _write_rows(
        [asdict(item) for item in evaluation.detection_results],
        detection_csv,
        detection_json,
    )
    return case_csv, case_json, detection_csv, detection_json
