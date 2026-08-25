"""Pure reporting helpers for frozen episode and temporal FMEA outputs.

Nothing in this module detects an anomaly or changes an episode. It only
summarises already persistence-qualified episodes against observed timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

from app.core.errors import ConfigError
from app.detection.episodes import AlarmEpisode


class CoverageTrend(StrEnum):
    INCREASES = "INCREASES"
    DECREASES = "DECREASES"
    APPROXIMATELY_SIMILAR = "APPROXIMATELY_SIMILAR"
    NON_MONOTONIC = "NON_MONOTONIC"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class CandidateBehaviour(StrEnum):
    EARLY_SEPARATION_THEN_CONVERGENCE = "EARLY_SEPARATION_THEN_CONVERGENCE"
    PERSISTENT_SEPARATION = "PERSISTENT_SEPARATION"
    PERSISTENT_OVERLAP = "PERSISTENT_OVERLAP"
    VARIABLE_OR_UNSTABLE = "VARIABLE_OR_UNSTABLE"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class FuzzyReportingState(StrEnum):
    OUTSIDE_FMEA_RULE_COVERAGE = "OUTSIDE_FMEA_RULE_COVERAGE"
    OVERLAPPING_CANDIDATE_SUPPORT = "OVERLAPPING_CANDIDATE_SUPPORT"
    LEADING_RULE_SUPPORT_PATTERN = "LEADING_RULE_SUPPORT_PATTERN"


@dataclass(frozen=True)
class BurdenMetrics:
    persistent_episode_count: int
    valid_hours: float
    observed_turbine_years: float
    episodes_per_turbine_year: float
    persistent_alarm_hours: float
    alarm_hours_per_turbine_year: float
    alarm_occupancy_fraction: float
    median_episode_duration_hours: float | None
    p90_episode_duration_hours: float | None
    maximum_episode_duration_hours: float | None


@dataclass(frozen=True)
class WindowMetrics:
    valid_samples: int
    valid_hours: float
    valid_days: float
    persistent_episode_count: int
    episode_rate_per_turbine_day: float | None
    occupied_samples: int
    occupied_hours: float
    occupancy_fraction: float | None


@dataclass(frozen=True)
class NearestObservation:
    requested_timestamp: pd.Timestamp
    observed_timestamp: pd.Timestamp
    signed_offset_minutes: float
    position: int


@dataclass(frozen=True)
class WindowExposure:
    requested_window_days: float
    requested_window_hours: float
    actual_valid_hours: float
    actual_valid_days: float
    data_coverage_pct: float
    left_truncated: bool


@dataclass(frozen=True)
class FuzzySupportReport:
    leading_candidate: str
    second_candidate: str
    interpretation: FuzzyReportingState
    tied_positive_candidates: tuple[str, ...]
    max_support: float
    candidate_margin: float
    exact_tie: bool
    all_zero: bool


def summarize_burden(
    valid_index_by_turbine: dict[str, pd.DatetimeIndex],
    episodes: list[AlarmEpisode],
    *,
    interval_minutes: int = 10,
    days_per_year: float = 365.25,
) -> BurdenMetrics:
    """Summarise persistent burden using observed row-time only."""

    if interval_minutes <= 0 or days_per_year <= 0:
        raise ConfigError("Reporting time constants must be positive")
    persistent = [episode for episode in episodes if episode.persistence_qualified]
    valid_samples = sum(len(index) for index in valid_index_by_turbine.values())
    valid_hours = valid_samples * interval_minutes / 60.0
    years = valid_hours / (24.0 * days_per_year)
    durations = np.asarray(
        [episode.sample_count * interval_minutes / 60.0 for episode in persistent],
        dtype=float,
    )
    alarm_hours = float(durations.sum())
    return BurdenMetrics(
        persistent_episode_count=len(persistent),
        valid_hours=valid_hours,
        observed_turbine_years=years,
        episodes_per_turbine_year=(len(persistent) / years if years else 0.0),
        persistent_alarm_hours=alarm_hours,
        alarm_hours_per_turbine_year=(alarm_hours / years if years else 0.0),
        alarm_occupancy_fraction=(alarm_hours / valid_hours if valid_hours else 0.0),
        median_episode_duration_hours=(None if not len(durations) else float(np.median(durations))),
        p90_episode_duration_hours=(
            None if not len(durations) else float(np.quantile(durations, 0.90))
        ),
        maximum_episode_duration_hours=(None if not len(durations) else float(np.max(durations))),
    )


def summarize_window(
    valid_index: pd.DatetimeIndex,
    episodes: list[AlarmEpisode],
    start: Any,
    end: Any,
    *,
    interval_minutes: int = 10,
    availability: np.ndarray | None = None,
) -> WindowMetrics:
    """Clip original persistent episodes to a half-open reporting window."""

    if interval_minutes <= 0:
        raise ConfigError("Reporting interval must be positive")
    index = pd.DatetimeIndex(pd.to_datetime(valid_index, utc=True)).sort_values()
    lower, upper = _utc(start), _utc(end)
    if upper <= lower:
        raise ConfigError("Reporting window must have positive duration")
    available = np.ones(len(index), dtype=bool) if availability is None else availability.copy()
    if len(available) != len(index):
        raise ConfigError("Availability mask and valid index are misaligned")
    window = (index >= lower) & (index < upper) & available
    occupied = np.zeros(len(index), dtype=bool)
    count = 0
    for episode in episodes:
        if not episode.persistence_qualified:
            continue
        samples = (
            (index >= _utc(episode.episode_start)) & (index <= _utc(episode.episode_end)) & window
        )
        if samples.any():
            count += 1
            occupied |= samples
    valid_samples = int(window.sum())
    occupied_samples = int(occupied.sum())
    valid_hours = valid_samples * interval_minutes / 60.0
    valid_days = valid_hours / 24.0
    occupied_hours = occupied_samples * interval_minutes / 60.0
    return WindowMetrics(
        valid_samples=valid_samples,
        valid_hours=valid_hours,
        valid_days=valid_days,
        persistent_episode_count=count,
        episode_rate_per_turbine_day=(count / valid_days if valid_days else None),
        occupied_samples=occupied_samples,
        occupied_hours=occupied_hours,
        occupancy_fraction=(occupied_hours / valid_hours if valid_hours else None),
    )


def background_availability(
    valid_index: pd.DatetimeIndex,
    exclusions: list[tuple[Any, Any]],
) -> np.ndarray:
    """Observed monitoring timestamps outside every registered exclusion."""

    index = pd.DatetimeIndex(pd.to_datetime(valid_index, utc=True)).sort_values()
    available = np.ones(len(index), dtype=bool)
    for start, end in exclusions:
        lower, upper = _utc(start), _utc(end)
        if upper < lower:
            raise ConfigError("Background exclusion ends before it starts")
        available &= ~((index >= lower) & (index <= upper))
    return available


def first_episode_lead_time(
    episodes: list[AlarmEpisode],
    milestone: Any,
    *,
    lookback_days: int,
) -> tuple[AlarmEpisode | None, float | None]:
    """Earliest qualifying onset in the fixed lookback and its lead days."""

    if lookback_days <= 0:
        raise ConfigError("Lead-time lookback must be positive")
    event = _utc(milestone)
    lower = event - pd.Timedelta(days=lookback_days)
    candidates = sorted(
        (
            episode
            for episode in episodes
            if episode.persistence_qualified and lower <= _utc(episode.episode_start) <= event
        ),
        key=lambda episode: _utc(episode.episode_start),
    )
    if not candidates:
        return None, None
    first = candidates[0]
    lead_days = float((event - _utc(first.episode_start)) / pd.Timedelta(days=1))
    return first, lead_days


def rate_ratio(numerator: float | None, denominator: float | None) -> float | None:
    """Descriptive ratio with explicit zero-denominator semantics and no epsilon."""

    if numerator is None or denominator is None:
        return None
    if denominator == 0.0:
        return float("inf") if numerator > 0.0 else float("nan")
    return numerator / denominator


def window_exposure(
    valid_index: pd.DatetimeIndex,
    start: Any,
    end: Any,
    *,
    interval_minutes: int = 10,
) -> WindowExposure:
    """Report requested and observed exposure without treating occupancy as coverage."""

    if interval_minutes <= 0:
        raise ConfigError("Reporting interval must be positive")
    index = pd.DatetimeIndex(pd.to_datetime(valid_index, utc=True)).sort_values()
    lower, upper = _utc(start), _utc(end)
    if upper <= lower:
        raise ConfigError("Reporting window must have positive duration")
    requested_hours = float((upper - lower) / pd.Timedelta(hours=1))
    valid_samples = int(((index >= lower) & (index < upper)).sum())
    valid_hours = valid_samples * interval_minutes / 60.0
    left_truncated = bool(index.empty or lower < index.min())
    return WindowExposure(
        requested_window_days=requested_hours / 24.0,
        requested_window_hours=requested_hours,
        actual_valid_hours=valid_hours,
        actual_valid_days=valid_hours / 24.0,
        data_coverage_pct=100.0 * valid_hours / requested_hours,
        left_truncated=left_truncated,
    )


def persistent_alarm_mask(
    valid_index: pd.DatetimeIndex,
    episodes: list[AlarmEpisode],
) -> np.ndarray:
    """Canonical timestamp mask formed by the union of persistent final episodes."""

    index = pd.DatetimeIndex(pd.to_datetime(valid_index, utc=True)).sort_values()
    occupied = np.zeros(len(index), dtype=bool)
    for episode in episodes:
        if episode.persistence_qualified:
            occupied |= (index >= _utc(episode.episode_start)) & (
                index <= _utc(episode.episode_end)
            )
    return occupied


def fuzzy_support_report(
    support_by_candidate: dict[str, float],
) -> FuzzySupportReport:
    """Translate unchanged fuzzy supports into non-misleading reporting semantics."""

    if not support_by_candidate:
        raise ConfigError("At least one evaluable fuzzy candidate is required")
    values = {str(candidate): float(value) for candidate, value in support_by_candidate.items()}
    maximum = max(values.values())
    if maximum == 0.0:
        return FuzzySupportReport(
            leading_candidate="NO_POSITIVE_RULE_SUPPORT",
            second_candidate="NOT_APPLICABLE",
            interpretation=FuzzyReportingState.OUTSIDE_FMEA_RULE_COVERAGE,
            tied_positive_candidates=(),
            max_support=0.0,
            candidate_margin=0.0,
            exact_tie=True,
            all_zero=True,
        )
    ranked = sorted(values, key=lambda candidate: (-values[candidate], candidate))
    tied = tuple(candidate for candidate in ranked if values[candidate] == maximum)
    if len(tied) > 1:
        return FuzzySupportReport(
            leading_candidate="|".join(tied),
            second_candidate="NOT_APPLICABLE",
            interpretation=FuzzyReportingState.OVERLAPPING_CANDIDATE_SUPPORT,
            tied_positive_candidates=tied,
            max_support=maximum,
            candidate_margin=0.0,
            exact_tie=True,
            all_zero=False,
        )
    second = ranked[1] if len(ranked) > 1 else "NOT_APPLICABLE"
    second_support = values.get(second, 0.0)
    return FuzzySupportReport(
        leading_candidate=ranked[0],
        second_candidate=second,
        interpretation=FuzzyReportingState.LEADING_RULE_SUPPORT_PATTERN,
        tied_positive_candidates=(ranked[0],),
        max_support=maximum,
        candidate_margin=maximum - second_support,
        exact_tie=False,
        all_zero=False,
    )


def fuzzy_interpretation_narrative(
    report: FuzzySupportReport,
    alarm_state: str,
) -> str:
    """Return an alarm-state-aware narrative without changing fuzzy support."""

    if report.all_zero and alarm_state == "PERSISTENT_ALARM":
        return (
            "Persistent thermal deviation was detected, but the observed residual phenotype "
            "did not activate any predefined FMEA mechanism."
        )
    if report.all_zero and alarm_state == "NO_PERSISTENT_ALARM":
        return (
            "At this objective landmark, the residual phenotype did not activate any "
            "predefined FMEA mechanism; no persistence-qualified coordinated alarm was active."
        )
    if report.interpretation is FuzzyReportingState.OVERLAPPING_CANDIDATE_SUPPORT:
        return "Multiple predefined candidates have overlapping positive rule-support intensity."
    return "One candidate has the leading rule-support pattern at this objective landmark."


def whole_case_physical_interpretation(
    fuzzy_states: list[str],
    *,
    coordinated_detection: bool,
) -> str:
    """Summarise the complete objective trajectory without a numerical score."""

    if not coordinated_detection:
        return "NOT EVALUATED"
    observed = set(fuzzy_states) - {"", "NOT_EVALUATED"}
    positive = {
        FuzzyReportingState.OVERLAPPING_CANDIDATE_SUPPORT.value,
        FuzzyReportingState.LEADING_RULE_SUPPORT_PATTERN.value,
    }
    if observed & positive:
        return "PARTIAL / LIMITED"
    if observed == {FuzzyReportingState.OUTSIDE_FMEA_RULE_COVERAGE.value}:
        return "OUTSIDE RULE COVERAGE"
    return "NOT EVALUATED"


def k4_truncated_landmark_disclosure() -> str:
    """Locked wording for the K4 nominal-boundary observability limitation."""

    return (
        "K4-2023 nominal 30-day and 14-day landmark states use the nearest available "
        "observation after the start of MONITORING and are therefore left-truncated; "
        "they must not be interpreted as observations at the exact requested boundaries."
    )


def nearest_observation(valid_index: pd.DatetimeIndex, requested: Any) -> NearestObservation:
    """Absolute nearest timestamp; an exact-distance tie chooses the earlier row."""

    index = pd.DatetimeIndex(pd.to_datetime(valid_index, utc=True)).sort_values()
    if index.empty:
        raise ConfigError("No valid observation is available")
    target = _utc(requested)
    distances = np.asarray(
        [abs(pd.Timestamp(timestamp) - target).value for timestamp in index],
        dtype=np.int64,
    )
    position = int(np.flatnonzero(distances == distances.min())[0])
    observed = pd.Timestamp(index[position])
    offset = float((observed - target) / pd.Timedelta(minutes=1))
    return NearestObservation(target, observed, offset, position)


def classify_coverage_trend(values: list[float | None]) -> CoverageTrend:
    if len(values) != 3 or any(value is None for value in values):
        return CoverageTrend.INSUFFICIENT_DATA
    observed = [float(value) for value in values if value is not None]
    if observed[0] == observed[1] == observed[2]:
        return CoverageTrend.APPROXIMATELY_SIMILAR
    if observed[0] <= observed[1] <= observed[2]:
        return CoverageTrend.INCREASES
    if observed[0] >= observed[1] >= observed[2]:
        return CoverageTrend.DECREASES
    return CoverageTrend.NON_MONOTONIC


def classify_candidate_behaviour(
    landmarks: list[tuple[Any, str, float]],
    *,
    tie_tolerance: float = 1.0e-12,
) -> CandidateBehaviour:
    """Classify candidate separation at chronological objective landmarks."""

    if tie_tolerance < 0:
        raise ConfigError("Tie tolerance cannot be negative")
    ordered = sorted(
        ((_utc(stamp), rule_id, float(margin)) for stamp, rule_id, margin in landmarks),
        key=lambda item: item[0],
    )
    deduplicated: list[tuple[pd.Timestamp, str, float]] = []
    for item in ordered:
        if deduplicated and item[0] == deduplicated[-1][0]:
            continue
        deduplicated.append(item)
    if len(deduplicated) < 2:
        return CandidateBehaviour.INSUFFICIENT_DATA
    margins = [item[2] for item in deduplicated]
    leaders = [item[1] for item in deduplicated]
    tied = [abs(margin) <= tie_tolerance for margin in margins]
    if all(tied):
        return CandidateBehaviour.PERSISTENT_OVERLAP
    if not any(tied) and len(set(leaders)) == 1:
        return CandidateBehaviour.PERSISTENT_SEPARATION
    if not tied[0] and (tied[-1] or margins[-1] < margins[0]):
        return CandidateBehaviour.EARLY_SEPARATION_THEN_CONVERGENCE
    return CandidateBehaviour.VARIABLE_OR_UNSTABLE


def _utc(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        return stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC")
