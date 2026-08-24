"""Matched total-episode false-alarm comparison with sustained counts retained."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.errors import ConfigError
from app.data.continuity import TimestampContinuityPolicy
from app.detection.matched_fpr import (
    ComparisonReport,
    DetectionPipeline,
    MatchedPoint,
    ObservationBasis,
    OperatingCurve,
    OperatingPoint,
    compare_at,
    sweep,
)

TOTAL_EPISODE_MATCH_METRIC = "total_alarm_episodes_per_turbine_year"


@dataclass(frozen=True)
class MatchedFalseAlarmOutcome:
    strategy: str
    target_total_episodes_per_turbine_year: float
    multiplier: float | None
    reachable: bool
    within_tolerance: bool
    relative_total_burden_error: float | None
    point: OperatingPoint | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "target_total_episodes_per_turbine_year": (self.target_total_episodes_per_turbine_year),
            "multiplier": self.multiplier,
            "reachable": self.reachable,
            "within_tolerance": self.within_tolerance,
            "relative_total_burden_error": self.relative_total_burden_error,
            "point": None if self.point is None else self.point.as_dict(),
        }


@dataclass(frozen=True)
class FalseAlarmSummary:
    selection_mode: str
    threshold_match_metric: str
    target_total_episodes_per_turbine_year: float
    threshold_matching_tolerance_fraction: float
    observation_basis: str
    persistence_min_samples: int
    continuity_policy: dict[str, Any]
    full_comparison: ComparisonReport
    matched_outcomes: tuple[MatchedFalseAlarmOutcome, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "selection_mode": self.selection_mode,
            "threshold_match_metric": self.threshold_match_metric,
            "target_total_episodes_per_turbine_year": (self.target_total_episodes_per_turbine_year),
            "threshold_matching_tolerance_fraction": (self.threshold_matching_tolerance_fraction),
            "observation_basis": self.observation_basis,
            "persistence_min_samples": self.persistence_min_samples,
            "continuity_policy": dict(self.continuity_policy),
            "full_comparison": self.full_comparison.as_dict(),
            "matched_outcomes": [outcome.as_dict() for outcome in self.matched_outcomes],
        }


def evaluate_matched_false_alarms(
    pipelines: tuple[DetectionPipeline, ...],
    *,
    multiplier_grid: tuple[float, ...],
    target_total_episodes_per_turbine_year: float,
    tolerance_fraction: float = 0.05,
    persistence_min_samples: int = 3,
    continuity: TimestampContinuityPolicy | None = None,
    observation_basis: ObservationBasis = ObservationBasis.ROW_TIME,
) -> FalseAlarmSummary:
    """Match strategies on TOTAL episode burden, then report both episode types."""

    if not pipelines:
        raise ConfigError("False-alarm comparison requires at least one pipeline")
    names = [pipeline.name for pipeline in pipelines]
    if len(names) != len(set(names)):
        raise ConfigError("False-alarm strategy names must be unique", names=names)
    if target_total_episodes_per_turbine_year < 0:
        raise ConfigError("Target false-alarm burden cannot be negative")
    if not 0 <= tolerance_fraction <= 1:
        raise ConfigError("Threshold matching tolerance must be between zero and one")

    policy = continuity or TimestampContinuityPolicy()
    curves: dict[str, OperatingCurve] = {
        pipeline.name: sweep(
            pipeline,
            multiplier_grid,
            observation_basis,
            persistence_min_samples=persistence_min_samples,
            continuity=policy,
        )
        for pipeline in pipelines
    }
    comparison = compare_at(curves, [target_total_episodes_per_turbine_year])
    pipeline_by_name = {pipeline.name: pipeline for pipeline in pipelines}
    outcomes: list[MatchedFalseAlarmOutcome] = []
    for matched in comparison.matched:
        point: OperatingPoint | None = None
        relative_error: float | None = None
        within = False
        if matched.reachable and matched.multiplier is not None:
            point = sweep(
                pipeline_by_name[matched.pipeline],
                [matched.multiplier],
                observation_basis,
                persistence_min_samples=persistence_min_samples,
                continuity=policy,
            ).points[0]
            denominator = max(target_total_episodes_per_turbine_year, 1e-12)
            relative_error = (
                abs(point.false_alarms_per_turbine_year - target_total_episodes_per_turbine_year)
                / denominator
            )
            within = relative_error <= tolerance_fraction
        outcomes.append(
            MatchedFalseAlarmOutcome(
                strategy=matched.pipeline,
                target_total_episodes_per_turbine_year=(target_total_episodes_per_turbine_year),
                multiplier=matched.multiplier,
                reachable=matched.reachable,
                within_tolerance=within,
                relative_total_burden_error=relative_error,
                point=point,
            )
        )
    return FalseAlarmSummary(
        selection_mode="explicit_total_episode_rate",
        threshold_match_metric=TOTAL_EPISODE_MATCH_METRIC,
        target_total_episodes_per_turbine_year=target_total_episodes_per_turbine_year,
        threshold_matching_tolerance_fraction=tolerance_fraction,
        observation_basis=observation_basis.value,
        persistence_min_samples=persistence_min_samples,
        continuity_policy=policy.model_dump(mode="json"),
        full_comparison=comparison,
        matched_outcomes=tuple(outcomes),
    )


def evaluate_common_burden_false_alarms(
    pipelines: tuple[DetectionPipeline, DetectionPipeline],
    *,
    multiplier_grid: tuple[float, ...],
    tolerance_fraction: float = 0.05,
    persistence_min_samples: int = 3,
    continuity: TimestampContinuityPolicy | None = None,
    observation_basis: ObservationBasis = ObservationBasis.ROW_TIME,
) -> FalseAlarmSummary:
    """Select the lowest non-zero common TOTAL empirical episode burden.

    Selection uses healthy-validation operating curves only. Event outcomes
    are not inputs. The two strategies may use different multipliers.
    """

    if not 0 <= tolerance_fraction <= 1:
        raise ConfigError("Threshold matching tolerance must be between zero and one")
    if pipelines[0].name == pipelines[1].name:
        raise ConfigError("False-alarm strategy names must be unique")
    policy = continuity or TimestampContinuityPolicy()
    curves = {
        pipeline.name: sweep(
            pipeline,
            multiplier_grid,
            observation_basis,
            persistence_min_samples=persistence_min_samples,
            continuity=policy,
        )
        for pipeline in pipelines
    }
    left, right = (curves[pipeline.name] for pipeline in pipelines)
    candidates: list[tuple[float, float, float, OperatingPoint, OperatingPoint]] = []
    for left_point in left.points:
        for right_point in right.points:
            left_rate = left_point.false_alarms_per_turbine_year
            right_rate = right_point.false_alarms_per_turbine_year
            if left_rate <= 0 or right_rate <= 0:
                continue
            mean_rate = (left_rate + right_rate) / 2.0
            relative_difference = abs(left_rate - right_rate) / mean_rate
            if relative_difference <= tolerance_fraction:
                candidates.append(
                    (
                        mean_rate,
                        relative_difference,
                        -(left_point.multiplier + right_point.multiplier),
                        left_point,
                        right_point,
                    )
                )
    if not candidates:
        raise ConfigError(
            "No non-zero common total-episode burden exists within tolerance",
            tolerance_fraction=tolerance_fraction,
        )
    mean_rate, _, _, left_point, right_point = min(candidates, key=lambda item: item[:3])
    selected = ((pipelines[0].name, left_point), (pipelines[1].name, right_point))
    outcomes = tuple(
        MatchedFalseAlarmOutcome(
            strategy=name,
            target_total_episodes_per_turbine_year=mean_rate,
            multiplier=point.multiplier,
            reachable=True,
            within_tolerance=True,
            relative_total_burden_error=(
                abs(point.false_alarms_per_turbine_year - mean_rate) / mean_rate
            ),
            point=point,
        )
        for name, point in selected
    )
    comparison = ComparisonReport(
        fpr_targets=(mean_rate,),
        matched=tuple(
            MatchedPoint(
                pipeline=name,
                fpr_target=mean_rate,
                multiplier=point.multiplier,
                reachable=True,
            )
            for name, point in selected
        ),
        curves=curves,
    )
    return FalseAlarmSummary(
        selection_mode="lowest_nonzero_common_total_episode_burden",
        threshold_match_metric=TOTAL_EPISODE_MATCH_METRIC,
        target_total_episodes_per_turbine_year=mean_rate,
        threshold_matching_tolerance_fraction=tolerance_fraction,
        observation_basis=observation_basis.value,
        persistence_min_samples=persistence_min_samples,
        continuity_policy=policy.model_dump(mode="json"),
        full_comparison=comparison,
        matched_outcomes=outcomes,
    )


def write_false_alarm_summary(report: FalseAlarmSummary, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "false_alarm_summary.json"
    csv_path = directory / "false_alarm_summary.csv"
    json_path.write_text(json.dumps(report.as_dict(), indent=2), encoding="utf-8")

    rows: list[dict[str, Any]] = []
    matched_by_strategy = {outcome.strategy: outcome for outcome in report.matched_outcomes}
    for strategy, curve in report.full_comparison.curves.items():
        matched = matched_by_strategy[strategy]
        for point in curve.points:
            rows.append(
                {
                    "row_type": "operating_curve",
                    "strategy": strategy,
                    "multiplier": point.multiplier,
                    "total_alarm_episodes": point.n_alarm_events,
                    "persistence_qualified_alarm_episodes": (point.n_persistence_qualified_events),
                    "isolated_alarm_episodes": point.n_isolated_events,
                    "observed_turbine_years": point.observed_turbine_years,
                    "total_episodes_per_turbine_year": (point.false_alarms_per_turbine_year),
                    "persistence_episodes_per_turbine_year": (
                        point.persistence_qualified_false_alarms_per_turbine_year
                    ),
                    "matched_multiplier": matched.multiplier,
                    "matched_reachable": matched.reachable,
                    "matched_within_tolerance": matched.within_tolerance,
                    "threshold_match_metric": report.threshold_match_metric,
                }
            )
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return csv_path, json_path
