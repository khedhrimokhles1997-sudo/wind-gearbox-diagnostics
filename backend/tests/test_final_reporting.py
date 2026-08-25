from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from app.core.errors import ConfigError
from app.detection.episodes import AlarmEpisode
from app.evaluation.final_reporting import (
    CandidateBehaviour,
    CoverageTrend,
    FuzzyReportingState,
    background_availability,
    classify_candidate_behaviour,
    classify_coverage_trend,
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


def test_burden_uses_observed_row_time_and_persistent_episode_samples() -> None:
    indices = {
        "T1": pd.date_range("2024-01-01", periods=6, freq="10min", tz="UTC"),
        "T2": pd.date_range("2024-01-01", periods=6, freq="10min", tz="UTC"),
    }
    episodes = [_episode("T1", "00:00", "00:20", 3), _episode("T2", "00:00", "00:00", 1)]
    result = summarize_burden(indices, episodes, days_per_year=1.0)
    assert result.persistent_episode_count == 1
    assert result.valid_hours == pytest.approx(2.0)
    assert result.observed_turbine_years == pytest.approx(2.0 / 24.0)
    assert result.episodes_per_turbine_year == pytest.approx(12.0)
    assert result.persistent_alarm_hours == pytest.approx(0.5)
    assert result.alarm_hours_per_turbine_year == pytest.approx(6.0)
    assert result.alarm_occupancy_fraction == pytest.approx(0.25)
    assert result.median_episode_duration_hours == pytest.approx(0.5)
    assert result.p90_episode_duration_hours == pytest.approx(0.5)
    assert result.maximum_episode_duration_hours == pytest.approx(0.5)


def test_empty_burden_and_invalid_constants() -> None:
    result = summarize_burden({}, [])
    assert result.persistent_episode_count == 0
    assert result.median_episode_duration_hours is None
    assert result.p90_episode_duration_hours is None
    assert result.maximum_episode_duration_hours is None
    with pytest.raises(ConfigError, match="positive"):
        summarize_burden({}, [], interval_minutes=0)


def test_window_clips_original_episode_to_valid_observed_time() -> None:
    index = pd.date_range("2024-01-01", periods=5, freq="10min", tz="UTC")
    episode = _episode("T1", "00:10", "00:30", 3)
    result = summarize_window(
        index,
        [episode],
        pd.Timestamp("2024-01-01 00:20Z"),
        pd.Timestamp("2024-01-01 00:40Z"),
    )
    assert result.valid_samples == 2
    assert result.persistent_episode_count == 1
    assert result.occupied_samples == 2
    assert result.occupancy_fraction == 1.0
    assert result.episode_rate_per_turbine_day == pytest.approx(72.0)

    availability = np.asarray([True, True, True, False, True])
    masked = summarize_window(
        index,
        [episode],
        "2024-01-01 00:20Z",
        "2024-01-01 00:40Z",
        availability=availability,
    )
    assert masked.valid_samples == 1
    assert masked.occupied_samples == 1
    with pytest.raises(ConfigError, match="misaligned"):
        summarize_window(index, [episode], index[0], index[-1], availability=np.ones(2))
    with pytest.raises(ConfigError, match="positive duration"):
        summarize_window(index, [episode], index[1], index[0])
    with pytest.raises(ConfigError, match="positive"):
        summarize_window(index, [episode], index[0], index[-1], interval_minutes=0)


def test_zero_valid_window_reports_undefined_rates_and_occupancy() -> None:
    index = pd.date_range("2024-01-01", periods=2, freq="10min", tz="UTC")
    result = summarize_window(index, [], "2025-01-01", "2025-01-02")
    assert result.valid_samples == 0
    assert result.episode_rate_per_turbine_day is None
    assert result.occupancy_fraction is None


def test_background_exclusions_are_inclusive_and_validated() -> None:
    index = pd.date_range("2024-01-01", periods=5, freq="10min", tz="UTC")
    mask = background_availability(index, [(index[1], index[2])])
    assert mask.tolist() == [True, False, False, True, True]
    with pytest.raises(ConfigError, match="ends before"):
        background_availability(index, [(index[2], index[1])])


def test_first_episode_lead_time_uses_fixed_lookback_and_no_detection() -> None:
    milestone = pd.Timestamp("2024-01-31 00:00Z")
    outside = _episode("T1", "00:00", "00:20", 3, date="2023-12-01")
    later = _episode("T1", "00:00", "00:20", 3, date="2024-01-30")
    first = _episode("T1", "00:00", "00:20", 3, date="2024-01-15")
    episode, lead = first_episode_lead_time([later, outside, first], milestone, lookback_days=30)
    assert episode == first
    assert lead == pytest.approx(16.0)
    assert first_episode_lead_time([outside], milestone, lookback_days=30) == (None, None)
    with pytest.raises(ConfigError, match="positive"):
        first_episode_lead_time([], milestone, lookback_days=0)


def test_rate_ratio_has_no_zero_denominator_correction() -> None:
    assert rate_ratio(4.0, 2.0) == 2.0
    assert np.isposinf(rate_ratio(4.0, 0.0))
    assert np.isnan(rate_ratio(0.0, 0.0))
    assert rate_ratio(None, 2.0) is None


def test_window_exposure_keeps_data_coverage_separate_and_marks_left_truncation() -> None:
    index = pd.date_range("2024-01-02", periods=24, freq="1h", tz="UTC")
    result = window_exposure(index, "2024-01-01", "2024-01-03", interval_minutes=60)
    assert result.requested_window_days == 2.0
    assert result.requested_window_hours == 48.0
    assert result.actual_valid_hours == 24.0
    assert result.actual_valid_days == 1.0
    assert result.data_coverage_pct == 50.0
    assert result.left_truncated


def test_persistent_alarm_mask_unions_overlapping_episode_timestamps() -> None:
    index = pd.date_range("2024-01-01", periods=5, freq="10min", tz="UTC")
    episodes = [
        _episode("T1", "00:00", "00:20", 3),
        _episode("T1", "00:10", "00:30", 3),
    ]
    assert persistent_alarm_mask(index, episodes).tolist() == [True, True, True, True, False]


def test_fuzzy_support_report_distinguishes_zero_tie_and_unique_leader() -> None:
    zero = fuzzy_support_report({"FMEA-001": 0.0, "FMEA-002": 0.0})
    assert zero.leading_candidate == "NO_POSITIVE_RULE_SUPPORT"
    assert zero.second_candidate == "NOT_APPLICABLE"
    assert zero.interpretation is FuzzyReportingState.OUTSIDE_FMEA_RULE_COVERAGE
    assert zero.max_support == 0.0
    assert zero.candidate_margin == 0.0
    assert zero.exact_tie and zero.all_zero

    tie = fuzzy_support_report({"FMEA-001": 0.4, "FMEA-002": 0.4, "FMEA-003": 0.1})
    assert tie.leading_candidate == "FMEA-001|FMEA-002"
    assert tie.interpretation is FuzzyReportingState.OVERLAPPING_CANDIDATE_SUPPORT
    assert tie.tied_positive_candidates == ("FMEA-001", "FMEA-002")
    assert tie.exact_tie and not tie.all_zero
    assert fuzzy_interpretation_narrative(tie, "NO_PERSISTENT_ALARM") == (
        "Multiple predefined candidates have overlapping positive rule-support intensity."
    )

    unique = fuzzy_support_report({"FMEA-001": 0.6, "FMEA-002": 0.2})
    assert unique.leading_candidate == "FMEA-001"
    assert unique.second_candidate == "FMEA-002"
    assert unique.interpretation is FuzzyReportingState.LEADING_RULE_SUPPORT_PATTERN
    assert unique.candidate_margin == pytest.approx(0.4)
    assert not unique.exact_tie and not unique.all_zero
    assert fuzzy_interpretation_narrative(unique, "PERSISTENT_ALARM") == (
        "One candidate has the leading rule-support pattern at this objective landmark."
    )


def test_all_zero_narrative_depends_on_persistent_alarm_state() -> None:
    report = fuzzy_support_report({"FMEA-001": 0.0, "FMEA-002": 0.0})
    assert fuzzy_interpretation_narrative(report, "PERSISTENT_ALARM") == (
        "Persistent thermal deviation was detected, but the observed residual phenotype "
        "did not activate any predefined FMEA mechanism."
    )
    assert fuzzy_interpretation_narrative(report, "NO_PERSISTENT_ALARM") == (
        "At this objective landmark, the residual phenotype did not activate any predefined "
        "FMEA mechanism; no persistence-qualified coordinated alarm was active."
    )


def test_exact_tie_uses_equality_not_tolerance() -> None:
    exact = fuzzy_support_report({"FMEA-001": 0.4, "FMEA-002": 0.4})
    assert exact.interpretation is FuzzyReportingState.OVERLAPPING_CANDIDATE_SUPPORT
    close = fuzzy_support_report({"FMEA-001": 0.4, "FMEA-002": 0.4 - 1.0e-15})
    assert close.interpretation is FuzzyReportingState.LEADING_RULE_SUPPORT_PATTERN
    assert not close.exact_tie
    assert close.candidate_margin > 0.0


def test_whole_case_interpretation_uses_complete_trajectory() -> None:
    mixed = [
        FuzzyReportingState.OUTSIDE_FMEA_RULE_COVERAGE.value,
        FuzzyReportingState.OVERLAPPING_CANDIDATE_SUPPORT.value,
        FuzzyReportingState.LEADING_RULE_SUPPORT_PATTERN.value,
    ]
    assert (
        whole_case_physical_interpretation(mixed, coordinated_detection=True) == "PARTIAL / LIMITED"
    )
    assert whole_case_physical_interpretation(mixed, coordinated_detection=False) == "NOT EVALUATED"
    assert (
        whole_case_physical_interpretation(
            [FuzzyReportingState.OUTSIDE_FMEA_RULE_COVERAGE.value],
            coordinated_detection=True,
        )
        == "OUTSIDE RULE COVERAGE"
    )
    assert whole_case_physical_interpretation([], coordinated_detection=True) == "NOT EVALUATED"


def test_k4_truncated_landmark_disclosure_is_locked() -> None:
    assert k4_truncated_landmark_disclosure() == (
        "K4-2023 nominal 30-day and 14-day landmark states use the nearest available "
        "observation after the start of MONITORING and are therefore left-truncated; "
        "they must not be interpreted as observations at the exact requested boundaries."
    )


def test_rq1_figure_reuses_only_frozen_validation_output() -> None:
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load(
        (root / "configs" / "kelmarsh_final_reporting_v2.yaml").read_text(encoding="utf-8")
    )
    policy = config["figure_policy"]
    assert policy["rq1_source"] == "frozen_healthy_validation_results_only"
    assert policy["rq1_new_figure_generated"] is False
    figure = root / policy["rq1_main_figure"]
    assert figure.name == "rq1_xgb_turbine_performance.png"
    assert figure.is_file()
    inventory = pd.read_csv(
        root
        / "outputs"
        / "kelmarsh_2022_2024"
        / "final_results_v1"
        / "results_figure_inventory.csv"
    )
    row = inventory.loc[inventory["filename"].eq(figure.name)].iloc[0]
    assert row["RQ"] == "RQ1"
    assert row["recommendation"] == "main text"


def test_optional_trajectory_is_redundant_and_introduces_no_statistic() -> None:
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load(
        (root / "configs" / "kelmarsh_final_reporting_v2.yaml").read_text(encoding="utf-8")
    )
    policy = config["figure_policy"]
    assert policy["optional_thermal_residual_state_figure"] == "NOT_GENERATED_REDUNDANT"
    assert policy["optional_trajectory_new_statistics"] == "NONE"
    assert policy["optional_trajectory_allowed_fields"] == [
        "oil_normalised_ewma",
        "bearing_normalised_ewma",
        "objective_landmark",
    ]


def test_nearest_observation_uses_earlier_timestamp_on_exact_tie() -> None:
    index = pd.DatetimeIndex(pd.to_datetime(["2024-01-01 00:20Z", "2024-01-01 00:00Z"]))
    result = nearest_observation(index, "2024-01-01 00:10Z")
    assert result.observed_timestamp == pd.Timestamp("2024-01-01 00:00Z")
    assert result.signed_offset_minutes == -10.0
    with pytest.raises(ConfigError, match="No valid"):
        nearest_observation(pd.DatetimeIndex([]), "2024-01-01")


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([0.1, 0.2, 0.3], CoverageTrend.INCREASES),
        ([0.3, 0.2, 0.1], CoverageTrend.DECREASES),
        ([0.2, 0.2, 0.2], CoverageTrend.APPROXIMATELY_SIMILAR),
        ([0.1, 0.3, 0.2], CoverageTrend.NON_MONOTONIC),
        ([0.1, None, 0.2], CoverageTrend.INSUFFICIENT_DATA),
        ([0.1, 0.2], CoverageTrend.INSUFFICIENT_DATA),
    ],
)
def test_coverage_trend(values: list[float | None], expected: CoverageTrend) -> None:
    assert classify_coverage_trend(values) is expected


@pytest.mark.parametrize(
    ("landmarks", "expected"),
    [
        ([], CandidateBehaviour.INSUFFICIENT_DATA),
        (
            [("2024-01-01", "FMEA-001", 0.0), ("2024-01-02", "FMEA-002", 0.0)],
            CandidateBehaviour.PERSISTENT_OVERLAP,
        ),
        (
            [("2024-01-01", "FMEA-001", 0.2), ("2024-01-02", "FMEA-001", 0.4)],
            CandidateBehaviour.PERSISTENT_SEPARATION,
        ),
        (
            [("2024-01-01", "FMEA-001", 0.4), ("2024-01-02", "FMEA-002", 0.0)],
            CandidateBehaviour.EARLY_SEPARATION_THEN_CONVERGENCE,
        ),
        (
            [("2024-01-01", "FMEA-001", 0.1), ("2024-01-02", "FMEA-002", 0.2)],
            CandidateBehaviour.VARIABLE_OR_UNSTABLE,
        ),
    ],
)
def test_candidate_behaviour(
    landmarks: list[tuple[str, str, float]], expected: CandidateBehaviour
) -> None:
    assert classify_candidate_behaviour(landmarks) is expected


def test_candidate_behaviour_deduplicates_timestamps_and_validates_tolerance() -> None:
    duplicated = [
        ("2024-01-01", "FMEA-001", 0.2),
        ("2024-01-01", "FMEA-002", 0.0),
        ("2024-01-02", "FMEA-001", 0.1),
    ]
    assert classify_candidate_behaviour(duplicated) is CandidateBehaviour.PERSISTENT_SEPARATION
    with pytest.raises(ConfigError, match="cannot be negative"):
        classify_candidate_behaviour(duplicated, tie_tolerance=-1.0)


def _episode(
    turbine: str,
    start: str,
    end: str,
    samples: int,
    *,
    date: str = "2024-01-01",
) -> AlarmEpisode:
    return AlarmEpisode(
        turbine=turbine,
        target_or_strategy="strategy",
        direction=1,
        episode_start=pd.Timestamp(f"{date} {start}Z"),
        episode_end=pd.Timestamp(f"{date} {end}Z"),
        sample_count=samples,
        duration_minutes=float(samples * 10),
        maximum_ewma=1.0,
        mean_ewma=1.0,
        persistence_qualified=samples >= 3,
        gap_terminated=False,
        direction_terminated=False,
    )
