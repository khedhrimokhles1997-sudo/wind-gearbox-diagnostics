"""Shared continuity, canonical episodes and frozen V2 strategies."""

import numpy as np
import pandas as pd
import pytest

from app.data.continuity import TimestampContinuityPolicy
from app.detection.episodes import extract_state_episodes
from app.detection.matched_fpr import (
    DAYS_PER_YEAR,
    ObservationBasis,
    SingleSignalPipeline,
    TwoTargetMonitoringPipeline,
    TwoTargetStrategy,
    sweep,
    turbine_years,
)
from app.evaluation.false_alarm import (
    TOTAL_EPISODE_MATCH_METRIC,
    evaluate_common_burden_false_alarms,
    evaluate_matched_false_alarms,
    write_false_alarm_summary,
)
from app.residuals.ewma import ControlLimitSpec, EwmaSeries

OIL = "gearbox_oil_temperature"
BEARING = "gearbox_bearing_temperature"
CONTINUITY = TimestampContinuityPolicy(expected_interval_minutes=10)


def _series(
    turbine: str,
    target: str,
    values: list[float],
    timestamps: pd.DatetimeIndex | None = None,
) -> EwmaSeries:
    stamps = (
        timestamps
        if timestamps is not None
        else pd.date_range("2024-01-01", periods=len(values), freq="10min", tz="UTC")
    )
    return EwmaSeries(
        turbine=turbine,
        target=target,
        timestamps=pd.Series(stamps),
        values=pd.Series(values),
        upper=pd.Series(np.ones(len(values))),
        lower=pd.Series(-np.ones(len(values))),
        lam=0.2,
        spec=ControlLimitSpec(sigma_multiplier=3.0),
    )


def test_timestamp_gap_interrupts_persistence_and_episodes() -> None:
    stamps = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 00:10", "2024-01-01 00:40"], utc=True)
    episodes = extract_state_episodes(
        turbine="K1",
        target_or_strategy=OIL,
        timestamps=stamps,
        states=pd.Series([1, 1, 1]),
        min_samples=3,
        continuity=CONTINUITY,
    )

    assert [episode.sample_count for episode in episodes] == [2, 1]
    assert not any(episode.persistence_qualified for episode in episodes)
    assert episodes[0].gap_terminated


def test_three_contiguous_samples_qualify_and_two_are_isolated() -> None:
    stamps = pd.date_range("2024-01-01", periods=6, freq="10min", tz="UTC")
    episodes = extract_state_episodes(
        turbine="K1",
        target_or_strategy=OIL,
        timestamps=stamps,
        states=pd.Series([1, 1, 0, -1, -1, -1]),
        ewma_values=pd.Series([2.0, 3.0, 0.0, -2.0, -3.0, -4.0]),
        min_samples=3,
        continuity=CONTINUITY,
    )

    assert episodes[0].classification == "isolated_excursion"
    assert episodes[1].classification == "sustained"
    assert episodes[1].sample_count == 3
    assert episodes[1].duration_minutes == 30.0
    assert episodes[1].maximum_ewma == -4.0


def test_direction_reversal_closes_directional_episode() -> None:
    stamps = pd.date_range("2024-01-01", periods=5, freq="10min", tz="UTC")
    episodes = extract_state_episodes(
        turbine="K1",
        target_or_strategy=OIL,
        timestamps=stamps,
        states=pd.Series([1, 1, -1, -1, -1]),
        min_samples=3,
        continuity=CONTINUITY,
    )

    assert [episode.direction for episode in episodes] == [1, -1]
    assert episodes[0].direction_terminated
    assert episodes[1].persistence_qualified


def test_v2_independent_union_is_explicit_one_of_two() -> None:
    pipeline = TwoTargetMonitoringPipeline(
        [_series("K1", OIL, [2.0, 0.0, -2.0]), _series("K1", BEARING, [0.0, 2.0, -2.0])],
        strategy=TwoTargetStrategy.INDEPENDENT_UNION,
        targets=(OIL, BEARING),
    )

    assert list(pipeline.alarm_flags(3.0)["K1"]) == [True, True, True]
    assert pipeline.policy_metadata["label"] == "1 of 2"


def test_v2_coordinated_requires_two_of_two_in_same_direction() -> None:
    pipeline = TwoTargetMonitoringPipeline(
        [_series("K1", OIL, [2.0, 2.0, -2.0]), _series("K1", BEARING, [2.0, -2.0, -2.0])],
        strategy=TwoTargetStrategy.COORDINATED_SAME_DIRECTION,
        targets=(OIL, BEARING),
    )

    assert list(pipeline.alarm_states(3.0)["K1"]) == [1, 0, -1]
    assert pipeline.policy_metadata["label"] == "2 of 2 same direction"


def test_false_alarm_summary_counts_total_and_persistent_gap_aware_episodes() -> None:
    stamps = pd.DatetimeIndex(
        [
            "2024-01-01 00:00Z",
            "2024-01-01 00:10Z",
            "2024-01-01 00:40Z",
            "2024-01-01 00:50Z",
            "2024-01-01 01:00Z",
        ]
    )
    pipeline = SingleSignalPipeline("independent", [_series("K1", OIL, [2.0] * 5, stamps)], OIL)
    point = sweep(
        pipeline,
        [3.0],
        persistence_min_samples=3,
        continuity=CONTINUITY,
    ).points[0]

    assert point.n_alarm_events == 2
    assert point.n_persistence_qualified_events == 1
    assert point.n_isolated_events == 1
    expected_years = 5 * 10 / (DAYS_PER_YEAR * 24 * 60)
    assert point.false_alarms_per_turbine_year == pytest.approx(2 / expected_years)
    assert point.persistence_qualified_false_alarms_per_turbine_year == pytest.approx(
        1 / expected_years
    )


def test_turbine_year_denominator_is_observed_row_time_across_turbines() -> None:
    flags = {
        "K1": pd.Series(False, index=pd.date_range("2024-01-01", periods=3, freq="10min")),
        "K2": pd.Series(False, index=pd.date_range("2024-01-01", periods=6, freq="10min")),
    }
    expected = 9 * 10 / (DAYS_PER_YEAR * 24 * 60)
    assert turbine_years(flags, ObservationBasis.ROW_TIME, CONTINUITY) == pytest.approx(expected)


def test_threshold_matching_is_explicitly_on_total_episode_burden(tmp_path) -> None:
    values = [2.0, 2.0, 0.0, 2.0, 2.0, 2.0, 0.0]
    series = [_series("K1", OIL, values)]
    first = SingleSignalPipeline("independent_union", series, OIL)
    second = SingleSignalPipeline("coordinated_same_direction", series, OIL)
    target = sweep(first, [3.0], continuity=CONTINUITY).points[0].false_alarms_per_turbine_year

    report = evaluate_matched_false_alarms(
        (first, second),
        multiplier_grid=(3.0,),
        target_total_episodes_per_turbine_year=target,
        continuity=CONTINUITY,
    )

    assert report.threshold_match_metric == TOTAL_EPISODE_MATCH_METRIC
    assert all(outcome.within_tolerance for outcome in report.matched_outcomes)
    assert all(outcome.point is not None for outcome in report.matched_outcomes)
    assert report.matched_outcomes[0].point.n_persistence_qualified_events == 1
    csv_path, json_path = write_false_alarm_summary(report, tmp_path)
    assert "total_alarm_episodes" in pd.read_csv(csv_path).columns
    assert json_path.is_file()


def test_common_burden_matching_uses_total_not_persistent_counts() -> None:
    first = SingleSignalPipeline(
        "independent_union", [_series("K1", OIL, [2.0, 2.0, 0.0, 2.0])], OIL
    )
    second = SingleSignalPipeline(
        "coordinated_same_direction",
        [_series("K1", OIL, [2.0, 2.0, 0.0, 2.0])],
        OIL,
    )

    report = evaluate_common_burden_false_alarms(
        (first, second),
        multiplier_grid=(3.0,),
        continuity=CONTINUITY,
    )

    assert report.selection_mode == "lowest_nonzero_common_total_episode_burden"
    assert {outcome.point.n_alarm_events for outcome in report.matched_outcomes} == {2}
    persistent_counts = {
        outcome.point.n_persistence_qualified_events for outcome in report.matched_outcomes
    }
    assert persistent_counts == {0}
