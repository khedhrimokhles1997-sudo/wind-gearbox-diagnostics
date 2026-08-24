"""Pre-event verification of gearbox-pressure sign semantics.

Representation decisions in this module consume 2022 TRAIN/VALIDATION
evidence only.  Monitoring/event outcomes are deliberately absent from every
public decision function so they cannot influence RAW/ABS/POSITIVE_ONLY
selection.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.core.config import TuningConfig, TuningSelection
from app.core.errors import ConfigError
from app.data.continuity import TimestampContinuityPolicy
from app.data.guards import FeatureConfig
from app.data.schema import (
    ACTIVE_POWER,
    CanonicalSchema,
    CanonicalVariable,
    GENERATOR_SPEED,
    ROTOR_SPEED,
    VariableRole,
    kelmarsh_v2_schema,
)
from app.data.splitting import inner_chronological_holdout
from app.detection.episodes import extract_alarm_episodes
from app.models.base import (
    NormalBehaviourModel,
    adopt_tuned_iteration_count,
    fit_model,
    tune_model,
)
from app.models.baselines import LinearRegressionNBM
from app.models.metrics import compute_metrics
from app.models.xgboost_nbm import XGBoostNBM
from app.residuals.engine import (
    ACTUAL_COLUMN,
    NORMALIZED_RESIDUAL_COLUMN,
    PREDICTION_COLUMN,
    RAW_RESIDUAL_COLUMN,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    TURBINE_COLUMN,
    ResidualFrame,
)
from app.residuals.ewma import (
    ControlLimitFormulation,
    ControlLimitSpec,
    EwmaDetector,
    GapHandling,
)
from app.residuals.normalization import MadNormalizer, PartitionRef

DAYS_PER_YEAR = 365.25


class PressureRepresentation(StrEnum):
    RAW = "RAW"
    ABS = "ABS"
    POSITIVE_ONLY = "POSITIVE_ONLY"
    NONE = "NONE"


class RepresentationVerdict(StrEnum):
    ABS_SUPPORTED = "ABS_SUPPORTED"
    NEGATIVES_INVALID = "NEGATIVES_INVALID"
    RAW_SUPPORTED = "RAW_SUPPORTED"
    UNRESOLVED = "UNRESOLVED"


@dataclass(frozen=True)
class RepresentationModelResult:
    channel: str
    representation: PressureRepresentation
    target_column: str
    training_rows: int
    validation_rows: int
    training_missing_cost: int
    validation_missing_cost: int
    selected_hyperparameters: dict[str, Any]
    tuning_trials: tuple[dict[str, Any], ...]
    xgboost_metrics: dict[str, dict[str, float]]
    ols_metrics: dict[str, dict[str, float]]
    residual_statistics: dict[str, dict[str, Any]]
    ewma_validation: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PressureModelBundle:
    result: RepresentationModelResult
    model: NormalBehaviourModel
    normalizer: MadNormalizer
    detector: EwmaDetector


@dataclass(frozen=True)
class PressureRepresentationDecision:
    channel: str
    verdict: RepresentationVerdict
    selected_representation: PressureRepresentation
    criteria: dict[str, bool]
    evidence: dict[str, Any]
    rationale: str
    monitoring_outcomes_used: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def representation_column(internal_name: str, representation: PressureRepresentation) -> str:
    if representation is PressureRepresentation.NONE:
        raise ConfigError("NONE has no derived pressure column")
    return f"{internal_name}__{representation.value.lower()}"


def derive_representations(
    frame: pd.DataFrame, channels: dict[str, tuple[str, str]]
) -> pd.DataFrame:
    """Return a copy carrying RAW/ABS/POSITIVE_ONLY; never mutate source data."""

    derived = frame.copy()
    for _, (raw_name, internal_name) in channels.items():
        if raw_name not in frame.columns:
            raise ConfigError("Pressure channel missing", channel=raw_name)
        raw = pd.to_numeric(frame[raw_name], errors="coerce")
        derived[representation_column(internal_name, PressureRepresentation.RAW)] = raw
        derived[representation_column(internal_name, PressureRepresentation.ABS)] = raw.abs()
        derived[representation_column(internal_name, PressureRepresentation.POSITIVE_ONLY)] = (
            raw.where(raw.ge(0))
        )
    return derived


def add_chronology(
    frame: pd.DataFrame, *, train_end: pd.Timestamp, validation_end: pd.Timestamp
) -> pd.DataFrame:
    output = frame.copy()
    stamps = pd.to_datetime(output[TIMESTAMP_COLUMN], utc=True)
    labels = pd.Series("OUTSIDE_2022_PROTOCOL", index=output.index, dtype="object")
    labels.loc[stamps.lt(train_end)] = "TRAIN"
    labels.loc[stamps.ge(train_end) & stamps.lt(validation_end)] = "VALIDATION"
    output["partition"] = labels
    return output


def _correlation(
    left: pd.Series,
    right: pd.Series,
    method: Literal["pearson", "kendall", "spearman"] = "pearson",
) -> float | None:
    valid = left.notna() & right.notna()
    if int(valid.sum()) < 3:
        return None
    a = left.loc[valid]
    b = right.loc[valid]
    if a.nunique() < 2 or b.nunique() < 2:
        return None
    return float(a.corr(b, method=method))


def _quantiles(values: pd.Series) -> dict[str, float]:
    valid = values.dropna()
    if valid.empty:
        return {}
    return {
        str(key): float(value)
        for key, value in valid.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).items()
    }


def negative_runs(
    frame: pd.DataFrame,
    channel: str,
    *,
    continuity: TimestampContinuityPolicy,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for turbine, source in frame.groupby(TURBINE_COLUMN, observed=True):
        group = source.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)
        values = pd.to_numeric(group[channel], errors="coerce")
        negative = values.lt(0)
        starts = pd.Series(False, index=group.index)
        for index in range(len(group)):
            starts.iloc[index] = bool(
                negative.iloc[index]
                and (
                    index == 0
                    or not negative.iloc[index - 1]
                    or not continuity.is_contiguous(
                        group.loc[index - 1, TIMESTAMP_COLUMN],
                        group.loc[index, TIMESTAMP_COLUMN],
                    )
                )
            )
        run_ids = starts.cumsum()
        for _, indices in group.loc[negative].groupby(run_ids.loc[negative]).groups.items():
            start = int(min(indices))
            end = int(max(indices))
            segment = values.iloc[start : end + 1]
            count = len(segment)
            rows.append(
                {
                    "channel": channel,
                    "turbine": str(turbine),
                    "start_utc": pd.Timestamp(str(group.loc[start, TIMESTAMP_COLUMN])),
                    "end_utc": pd.Timestamp(str(group.loc[end, TIMESTAMP_COLUMN])),
                    "sample_count": count,
                    "duration_minutes": count * continuity.expected_interval_minutes,
                    "minimum": float(segment.min()),
                    "maximum": float(segment.max()),
                    "median": float(segment.median()),
                }
            )
    return pd.DataFrame(rows)


def _sentinel_evidence(
    values: pd.Series,
    *,
    rounding_resolution: float,
    tolerance: float,
    minimum_absolute_magnitude: float,
    cluster_fraction: float,
) -> dict[str, Any]:
    negative = values.loc[values.lt(0)].dropna()
    if negative.empty:
        return {
            "mode": None,
            "cluster_fraction": None,
            "sentinel_candidate": False,
        }
    rounded = (negative / rounding_resolution).round() * rounding_resolution
    mode = float(rounded.mode().iloc[0])
    fraction = float(negative.sub(mode).abs().le(tolerance).mean())
    return {
        "mode": mode,
        "cluster_fraction": fraction,
        "sentinel_candidate": (
            abs(mode) >= minimum_absolute_magnitude and fraction >= cluster_fraction
        ),
    }


def sign_transition_analysis(
    frame: pd.DataFrame,
    channel: str,
    *,
    context_samples: int,
    continuity: TimestampContinuityPolicy,
    substantial_reduction_fraction: float,
    sentinel_rounding_resolution: float,
    sentinel_tolerance: float,
    sentinel_minimum_absolute_magnitude: float,
    sentinel_cluster_fraction: float,
    context_columns: tuple[str, ...],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Extract every contiguous sign crossing and its symmetric local context."""

    if context_samples < 1:
        raise ConfigError("Sign-transition context must contain at least one sample")
    sentinel = _sentinel_evidence(
        pd.to_numeric(frame[channel], errors="coerce"),
        rounding_resolution=sentinel_rounding_resolution,
        tolerance=sentinel_tolerance,
        minimum_absolute_magnitude=sentinel_minimum_absolute_magnitude,
        cluster_fraction=sentinel_cluster_fraction,
    )
    transitions: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    transition_id = 0
    for turbine, source in frame.groupby(TURBINE_COLUMN, observed=True):
        group = source.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)
        values = pd.to_numeric(group[channel], errors="coerce")
        power_values = pd.to_numeric(group[ACTIVE_POWER], errors="coerce")
        for index in range(1, len(group)):
            previous = values.iloc[index - 1]
            current = values.iloc[index]
            if pd.isna(previous) or pd.isna(current) or previous == 0 or current == 0:
                continue
            if np.sign(previous) == np.sign(current) or not continuity.is_contiguous(
                group.loc[index - 1, TIMESTAMP_COLUMN], group.loc[index, TIMESTAMP_COLUMN]
            ):
                continue
            transition_id += 1
            raw_jump = abs(float(current - previous))
            abs_jump = abs(abs(float(current)) - abs(float(previous)))
            restored = raw_jump > 0 and abs_jump <= substantial_reduction_fraction * raw_jump
            previous_operating = bool(power_values.iloc[index - 1] >= 50)
            current_operating = bool(power_values.iloc[index] >= 50)
            previous_status = bool(group.loc[index - 1, "stop_warning_active"])
            current_status = bool(group.loc[index, "stop_warning_active"])
            operating_transition = (
                previous_operating != current_operating or previous_status != current_status
            )
            negative_value = float(current if current < 0 else previous)
            sentinel_transition = (
                bool(sentinel["sentinel_candidate"])
                and abs(negative_value - float(sentinel["mode"])) <= sentinel_tolerance
            )
            if sentinel_transition:
                classification = "B_DISCRETE_INVALID_OR_SENTINEL"
            elif operating_transition:
                classification = "C_OPERATING_REGIME_TRANSITION"
            elif restored:
                classification = "A_CONTINUOUS_MAGNITUDE_SIGN_CHANGE"
            else:
                classification = "D_UNRESOLVED"
            direction = "positive_to_negative" if previous > 0 else "negative_to_positive"
            transitions.append(
                {
                    "transition_id": transition_id,
                    "channel": channel,
                    "turbine": str(turbine),
                    "timestamp_utc": pd.Timestamp(str(group.loc[index, TIMESTAMP_COLUMN])),
                    "direction": direction,
                    "previous_raw": float(previous),
                    "transition_raw": float(current),
                    "raw_absolute_jump": raw_jump,
                    "abs_absolute_jump": abs_jump,
                    "abs_restores_continuity": restored,
                    "operating_state_changed": operating_transition,
                    "classification": classification,
                }
            )
            lo = max(0, index - context_samples)
            hi = min(len(group) - 1, index + context_samples)
            for position in range(lo, hi + 1):
                item: dict[str, Any] = {
                    "transition_id": transition_id,
                    "channel": channel,
                    "turbine": str(turbine),
                    "direction": direction,
                    "classification": classification,
                    "offset_samples": position - index,
                    "timestamp_utc": pd.Timestamp(str(group.loc[position, TIMESTAMP_COLUMN])),
                    "transition_channel_raw": (
                        None if pd.isna(values.iloc[position]) else float(values.iloc[position])
                    ),
                    "transition_channel_abs": (
                        None
                        if pd.isna(values.iloc[position])
                        else abs(float(values.iloc[position]))
                    ),
                }
                for name in context_columns:
                    if name in group.columns:
                        item[name] = group.loc[position, name]
                windows.append(item)
    transition_frame = pd.DataFrame(transitions)
    counts = (
        {}
        if transition_frame.empty
        else {
            str(key): int(value)
            for key, value in transition_frame["classification"].value_counts().items()
        }
    )
    summary = {
        "channel": channel,
        "transition_count": len(transition_frame),
        "positive_to_negative": (
            0
            if transition_frame.empty
            else int(transition_frame["direction"].eq("positive_to_negative").sum())
        ),
        "negative_to_positive": (
            0
            if transition_frame.empty
            else int(transition_frame["direction"].eq("negative_to_positive").sum())
        ),
        "median_raw_absolute_jump": (
            None
            if transition_frame.empty
            else float(transition_frame["raw_absolute_jump"].median())
        ),
        "median_abs_absolute_jump": (
            None
            if transition_frame.empty
            else float(transition_frame["abs_absolute_jump"].median())
        ),
        "abs_continuity_restoration_fraction": (
            None
            if transition_frame.empty
            else float(transition_frame["abs_restores_continuity"].mean())
        ),
        "classification_counts": counts,
        "sentinel_evidence": sentinel,
    }
    return summary, transition_frame, pd.DataFrame(windows)


def negative_state_summary(
    frame: pd.DataFrame,
    channel: str,
    runs: pd.DataFrame,
    *,
    companion_columns: tuple[str, ...],
) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for turbine, group in frame.groupby(TURBINE_COLUMN, observed=True):
        values = pd.to_numeric(group[channel], errors="coerce")
        valid = values.notna()
        negative_mask = values.lt(0)
        negative = values.loc[negative_mask]
        negative_rows = group.loc[negative_mask]
        turbine_runs = runs.loc[runs["turbine"].eq(str(turbine))] if not runs.empty else runs
        power = pd.to_numeric(negative_rows[ACTIVE_POWER], errors="coerce")
        rotor = pd.to_numeric(negative_rows[ROTOR_SPEED], errors="coerce")
        generator = pd.to_numeric(negative_rows[GENERATOR_SPEED], errors="coerce")
        companions = [name for name in companion_columns if name in negative_rows.columns]
        missing_overlap = (
            None
            if negative_rows.empty or not companions
            else float(negative_rows[companions].isna().any(axis=1).mean())
        )
        rows.append(
            {
                "channel": channel,
                "turbine": str(turbine),
                "valid_count": int(valid.sum()),
                "negative_count": len(negative),
                "negative_fraction": (
                    None if int(valid.sum()) == 0 else float(len(negative) / int(valid.sum()))
                ),
                "minimum": None if negative.empty else float(negative.min()),
                "maximum": None if negative.empty else float(negative.max()),
                "median": None if negative.empty else float(negative.median()),
                "quantiles": _quantiles(negative),
                "unique_negative_values": int(negative.nunique()),
                "negative_run_count": len(turbine_runs),
                "negative_run_duration_minutes": _quantiles(
                    turbine_runs.get("duration_minutes", pd.Series(dtype=float))
                ),
                "operating_fraction": (
                    None if power.notna().sum() == 0 else float(power.ge(50).mean())
                ),
                "non_operating_fraction": (
                    None if power.notna().sum() == 0 else float(power.lt(50).mean())
                ),
                "active_power_quantiles": _quantiles(power),
                "rotor_speed_quantiles": _quantiles(rotor),
                "generator_speed_quantiles": _quantiles(generator),
                "stop_warning_overlap_fraction": (
                    None
                    if negative_rows.empty
                    else float(negative_rows["stop_warning_active"].astype(bool).mean())
                ),
                "missing_data_overlap_fraction": missing_overlap,
            }
        )
    return tuple(rows)


def _lagged_correlation(
    frame: pd.DataFrame, left: str, right: str, lag: int, expected_minutes: int
) -> float | None:
    if frame.empty:
        return None
    pairs: list[pd.DataFrame] = []
    for _, source in frame.groupby(TURBINE_COLUMN, observed=True):
        group = source.sort_values(TIMESTAMP_COLUMN)
        shifted = pd.to_numeric(group[right], errors="coerce").shift(lag)
        shifted_time = pd.to_datetime(group[TIMESTAMP_COLUMN], utc=True).shift(lag)
        expected = pd.Timedelta(minutes=expected_minutes * abs(lag))
        if lag == 0:
            contiguous = pd.Series(True, index=group.index)
        else:
            delta = (pd.to_datetime(group[TIMESTAMP_COLUMN], utc=True) - shifted_time).abs()
            contiguous = delta.eq(expected)
        pairs.append(
            pd.DataFrame(
                {
                    "left": pd.to_numeric(group[left], errors="coerce"),
                    "right": shifted.where(contiguous),
                }
            )
        )
    if not pairs:
        return None
    joined = pd.concat(pairs, ignore_index=True)
    return _correlation(joined["left"], joined["right"])


def pressure_relationships(
    frame: pd.DataFrame,
    channels: dict[str, tuple[str, str]],
    *,
    expected_interval_minutes: int,
) -> pd.DataFrame:
    inlet = channels["inlet"][1]
    pump = channels["pump"][1]
    rows: list[dict[str, Any]] = []
    for representation in PressureRepresentation:
        if representation is PressureRepresentation.NONE:
            continue
        left = representation_column(inlet, representation)
        right = representation_column(pump, representation)
        for partition in ("TRAIN", "VALIDATION"):
            period = frame.loc[frame["partition"].eq(partition)]
            scopes: list[tuple[str, pd.DataFrame]] = [("FLEET", period)]
            scopes.extend(
                (str(turbine), group)
                for turbine, group in period.groupby(TURBINE_COLUMN, observed=True)
            )
            for turbine, scope in scopes:
                for operating_state, subset in (
                    ("ALL", scope),
                    ("OPERATING", scope.loc[scope[ACTIVE_POWER].ge(50)]),
                    ("NON_OPERATING", scope.loc[scope[ACTIVE_POWER].lt(50)]),
                ):
                    valid = subset[left].notna() & subset[right].notna()
                    paired = subset.loc[valid]
                    rows.append(
                        {
                            "representation": representation.value,
                            "partition": partition,
                            "turbine": turbine,
                            "operating_state": operating_state,
                            "paired_count": len(paired),
                            "pearson": _correlation(paired[left], paired[right]),
                            "spearman": _correlation(
                                paired[left], paired[right], method="spearman"
                            ),
                            "lag_minus_1": _lagged_correlation(
                                paired, left, right, -1, expected_interval_minutes
                            ),
                            "lag_0": _lagged_correlation(
                                paired, left, right, 0, expected_interval_minutes
                            ),
                            "lag_plus_1": _lagged_correlation(
                                paired, left, right, 1, expected_interval_minutes
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def operating_relationships(
    frame: pd.DataFrame,
    channels: dict[str, tuple[str, str]],
    *,
    condition_columns: tuple[str, ...],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for channel, (raw_name, internal_name) in channels.items():
        raw = pd.to_numeric(frame[raw_name], errors="coerce")
        for representation in PressureRepresentation:
            if representation is PressureRepresentation.NONE:
                continue
            represented = pd.to_numeric(
                frame[representation_column(internal_name, representation)], errors="coerce"
            )
            for partition in ("TRAIN", "VALIDATION"):
                period_mask = frame["partition"].eq(partition)
                scopes: list[tuple[str, pd.Series]] = [("FLEET", period_mask)]
                scopes.extend(
                    (str(turbine), period_mask & frame[TURBINE_COLUMN].eq(turbine))
                    for turbine in sorted(frame[TURBINE_COLUMN].dropna().unique())
                )
                for turbine, scope in scopes:
                    cohorts = {
                        "ALL_REPRESENTATION": scope & represented.notna(),
                        "POSITIVE_RAW": scope & raw.gt(0),
                        "NEGATIVE_MAGNITUDE": scope & raw.lt(0),
                    }
                    for cohort, mask in cohorts.items():
                        pressure = represented if cohort == "ALL_REPRESENTATION" else raw.abs()
                        for condition in condition_columns:
                            other = pd.to_numeric(frame[condition], errors="coerce")
                            selected = mask & pressure.notna() & other.notna()
                            rows.append(
                                {
                                    "channel": channel,
                                    "representation": representation.value,
                                    "partition": partition,
                                    "turbine": turbine,
                                    "cohort": cohort,
                                    "condition": condition,
                                    "count": int(selected.sum()),
                                    "pearson": _correlation(
                                        pressure.loc[selected], other.loc[selected]
                                    ),
                                    "spearman": _correlation(
                                        pressure.loc[selected], other.loc[selected], "spearman"
                                    ),
                                }
                            )
    return pd.DataFrame(rows)


def operating_manifolds(
    frame: pd.DataFrame,
    channels: dict[str, tuple[str, str]],
    *,
    minimum_bin_correlation: float,
    maximum_normalized_mae: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for channel, (raw_name, _) in channels.items():
        raw = pd.to_numeric(frame[raw_name], errors="coerce")
        for partition in ("TRAIN", "VALIDATION"):
            period = frame.loc[frame["partition"].eq(partition)].copy()
            scopes: list[tuple[str, pd.DataFrame]] = [("FLEET", period)]
            scopes.extend(
                (str(turbine), group)
                for turbine, group in period.groupby(TURBINE_COLUMN, observed=True)
            )
            for turbine, scope in scopes:
                pressure = raw.loc[scope.index]
                power = pd.to_numeric(scope[ACTIVE_POWER], errors="coerce")
                valid = pressure.notna() & power.notna()
                positive_count = int((valid & pressure.gt(0)).sum())
                negative_count = int((valid & pressure.lt(0)).sum())
                eligible = positive_count >= 20 and negative_count >= 20
                bin_correlation: float | None = None
                normalized_mae: float | None = None
                bins_compared = 0
                if eligible:
                    bins = pd.qcut(power.loc[valid], q=6, labels=False, duplicates="drop")
                    table = pd.DataFrame(
                        {
                            "bin": bins,
                            "magnitude": pressure.loc[valid].abs(),
                            "sign": np.where(pressure.loc[valid].gt(0), "positive", "negative"),
                        }
                    )
                    medians = table.pivot_table(
                        index="bin", columns="sign", values="magnitude", aggfunc="median"
                    ).dropna()
                    bins_compared = len(medians)
                    if bins_compared >= 2:
                        bin_correlation = _correlation(medians["positive"], medians["negative"])
                        scale = float(pressure.loc[valid & pressure.gt(0)].quantile(0.75)) - float(
                            pressure.loc[valid & pressure.gt(0)].quantile(0.25)
                        )
                        if scale > 0:
                            normalized_mae = float(
                                (medians["positive"] - medians["negative"]).abs().mean() / scale
                            )
                stable = bool(
                    eligible
                    and bin_correlation is not None
                    and normalized_mae is not None
                    and bin_correlation >= minimum_bin_correlation
                    and normalized_mae <= maximum_normalized_mae
                )
                rows.append(
                    {
                        "channel": channel,
                        "partition": partition,
                        "turbine": turbine,
                        "positive_count": positive_count,
                        "negative_count": negative_count,
                        "eligible": eligible,
                        "bins_compared": bins_compared,
                        "bin_median_correlation": bin_correlation,
                        "normalized_median_mae": normalized_mae,
                        "stable_same_manifold": stable,
                    }
                )
    return pd.DataFrame(rows)


def pressure_audit_schema(channels: dict[str, tuple[str, str]]) -> CanonicalSchema:
    extras = tuple(
        CanonicalVariable(
            name=representation_column(internal, representation),
            role=VariableRole.TARGET,
            unit="raw_export_scale",
            description="Derived pressure representation for pre-event sign-semantics audit",
        )
        for _, internal in channels.values()
        for representation in PressureRepresentation
        if representation is not PressureRepresentation.NONE
    )
    return kelmarsh_v2_schema().extended("2.1.0", extras)


def _residual_frame(frame: pd.DataFrame, predictions: pd.DataFrame, target: str) -> ResidualFrame:
    actual = pd.to_numeric(frame[target], errors="coerce")
    predicted = pd.to_numeric(predictions[target], errors="coerce")
    residual = actual - predicted
    return ResidualFrame(
        pd.DataFrame(
            {
                TIMESTAMP_COLUMN: frame[TIMESTAMP_COLUMN],
                TURBINE_COLUMN: frame[TURBINE_COLUMN],
                TARGET_COLUMN: target,
                ACTUAL_COLUMN: actual,
                PREDICTION_COLUMN: predicted,
                RAW_RESIDUAL_COLUMN: residual,
                NORMALIZED_RESIDUAL_COLUMN: np.nan,
            }
        ).reset_index(drop=True)
    )


def _contiguous_autocorrelation(frame: pd.DataFrame, expected_minutes: int) -> float | None:
    pairs: list[pd.DataFrame] = []
    for _, source in frame.groupby(TURBINE_COLUMN, observed=True):
        group = source.sort_values(TIMESTAMP_COLUMN)
        previous = group[RAW_RESIDUAL_COLUMN].shift()
        contiguous = (
            pd.to_datetime(group[TIMESTAMP_COLUMN], utc=True)
            .diff()
            .eq(pd.Timedelta(minutes=expected_minutes))
        )
        pairs.append(
            pd.DataFrame(
                {"current": group[RAW_RESIDUAL_COLUMN], "previous": previous.where(contiguous)}
            )
        )
    joined = pd.concat(pairs, ignore_index=True)
    return _correlation(joined["current"], joined["previous"])


def _residual_statistics(
    residuals: ResidualFrame, *, expected_minutes: int, extreme_threshold: float
) -> dict[str, Any]:
    frame = residuals.data
    raw = pd.to_numeric(frame[RAW_RESIDUAL_COLUMN], errors="coerce")
    normalized = pd.to_numeric(frame[NORMALIZED_RESIDUAL_COLUMN], errors="coerce")
    median = float(raw.median())
    return {
        "median": median,
        "mad": float((raw - median).abs().median()),
        "quantiles": _quantiles(raw),
        "contiguous_lag1_autocorrelation": _contiguous_autocorrelation(frame, expected_minutes),
        "extreme_normalized_residual_frequency": float(
            normalized.abs().gt(extreme_threshold).mean()
        ),
    }


def fit_pressure_models(
    training_base: pd.DataFrame,
    validation_base: pd.DataFrame,
    channels: dict[str, tuple[str, str]],
    *,
    predictors: tuple[str, ...],
    tuning: TuningConfig,
    seed: int,
    ewma_lambda: float,
    control_limit_sigma: float,
    control_limit_formulation: ControlLimitFormulation,
    gap_handling: GapHandling,
    persistence_min_samples: int,
    continuity: TimestampContinuityPolicy,
    extreme_threshold: float,
    progress: Callable[[str], None] | None = None,
) -> tuple[PressureModelBundle, ...]:
    """Fit six identical 2022-only XGBoost audits through the guarded chokepoints."""

    schema = pressure_audit_schema(channels)
    bundles: list[PressureModelBundle] = []
    for channel, (_, internal_name) in channels.items():
        for representation in PressureRepresentation:
            if representation is PressureRepresentation.NONE:
                continue
            if progress is not None:
                progress(f"Fitting {channel} {representation.value}")
            target = representation_column(internal_name, representation)
            needed = [*predictors, target]
            training = training_base.dropna(subset=needed).copy()
            validation = validation_base.dropna(subset=needed).copy()
            if training.empty or validation.empty:
                raise ConfigError(
                    "Pressure representation has no complete TRAIN/VALIDATION rows",
                    target=target,
                )
            feature = FeatureConfig(predictors=predictors, targets=(target,))
            baseline = LinearRegressionNBM()
            fit_model(baseline, training, feature, schema, seed=seed)
            inner_fit_index, inner_score_index = inner_chronological_holdout(
                training, TIMESTAMP_COLUMN, tuning.inner_holdout_fraction
            )
            inner_fit = training.loc[inner_fit_index]
            inner_score = training.loc[inner_score_index]
            baseline_inner = baseline.predict(inner_score[list(predictors)])[target]
            baseline_rmse = compute_metrics(inner_score[target], baseline_inner).rmse
            model = XGBoostNBM(
                {
                    "n_estimators": tuning.n_estimators,
                    "colsample_bytree": tuning.colsample_bytree,
                },
                multi_output=True,
            )
            tune_model(
                model,
                inner_fit,
                inner_score,
                feature,
                schema,
                candidates=tuning.candidates(),
                seed=seed,
                selection=TuningSelection.BASELINE_NORMALIZED_MEAN_RMSE.value,
                baseline_validation_rmse={target: baseline_rmse},
                early_stopping_rounds=tuning.early_stopping_rounds,
            )
            adopt_tuned_iteration_count(model)
            fit_report = fit_model(model, training, feature, schema, seed=seed)
            model_predictions = {
                "TRAIN": model.predict(training[list(predictors)]),
                "VALIDATION": model.predict(validation[list(predictors)]),
            }
            baseline_predictions = {
                "TRAIN": baseline.predict(training[list(predictors)]),
                "VALIDATION": baseline.predict(validation[list(predictors)]),
            }
            raw_residuals = {
                "TRAIN": _residual_frame(training, model_predictions["TRAIN"], target),
                "VALIDATION": _residual_frame(validation, model_predictions["VALIDATION"], target),
            }
            normalizer = MadNormalizer()
            normalizer.fit(raw_residuals["TRAIN"], PartitionRef.HEALTHY_TRAINING)
            normalized = {key: normalizer.transform(value) for key, value in raw_residuals.items()}
            detector = EwmaDetector(
                ewma_lambda,
                ControlLimitSpec(
                    sigma_multiplier=control_limit_sigma,
                    formulation=control_limit_formulation,
                ),
                gap_handling=gap_handling,
                continuity=continuity,
            )
            detector.fit_control_limits(normalized["TRAIN"], PartitionRef.HEALTHY_TRAINING)
            ewma, detections = detector.detect(normalized["VALIDATION"])
            episodes = extract_alarm_episodes(
                detections,
                ewma=ewma,
                min_samples=persistence_min_samples,
                continuity=continuity,
            )
            n_points = sum(len(item.states) for item in detections)
            turbine_years = (
                n_points * continuity.expected_interval_minutes / (DAYS_PER_YEAR * 24 * 60)
            )
            turbine_contribution = {
                turbine: {
                    "total": sum(item.turbine == turbine for item in episodes),
                    "persistence_qualified": sum(
                        item.turbine == turbine and item.persistence_qualified for item in episodes
                    ),
                }
                for turbine in sorted({item.turbine for item in episodes})
            }
            xgboost_metrics = {
                partition: compute_metrics(
                    source[target], model_predictions[partition][target]
                ).as_dict()
                for partition, source in (("TRAIN", training), ("VALIDATION", validation))
            }
            ols_metrics = {
                partition: compute_metrics(
                    source[target], baseline_predictions[partition][target]
                ).as_dict()
                for partition, source in (("TRAIN", training), ("VALIDATION", validation))
            }
            result = RepresentationModelResult(
                channel=channel,
                representation=representation,
                target_column=target,
                training_rows=len(training),
                validation_rows=len(validation),
                training_missing_cost=len(training_base) - len(training),
                validation_missing_cost=len(validation_base) - len(validation),
                selected_hyperparameters=dict(fit_report.hyperparameters),
                tuning_trials=fit_report.tuning_trials,
                xgboost_metrics=xgboost_metrics,
                ols_metrics=ols_metrics,
                residual_statistics={
                    partition: _residual_statistics(
                        residual,
                        expected_minutes=continuity.expected_interval_minutes,
                        extreme_threshold=extreme_threshold,
                    )
                    for partition, residual in normalized.items()
                },
                ewma_validation={
                    "control_limit_sigma": control_limit_sigma,
                    "total_empirical_alarm_episodes": len(episodes),
                    "persistence_qualified_episodes": sum(
                        item.persistence_qualified for item in episodes
                    ),
                    "isolated_excursions": sum(not item.persistence_qualified for item in episodes),
                    "observed_turbine_years": turbine_years,
                    "episodes_per_turbine_year": (
                        len(episodes) / turbine_years if turbine_years else None
                    ),
                    "turbine_contribution": turbine_contribution,
                },
            )
            bundles.append(PressureModelBundle(result, model, normalizer, detector))
            if progress is not None:
                progress(f"Completed {channel} {representation.value}")
    return tuple(bundles)


def decide_representation(
    channel: str,
    transition_summary: dict[str, Any],
    negative_summary: tuple[dict[str, Any], ...],
    relationships: pd.DataFrame,
    manifolds: pd.DataFrame,
    model_results: tuple[RepresentationModelResult, ...],
    *,
    criteria: dict[str, float | int],
) -> PressureRepresentationDecision:
    """Issue a 2022-only verdict; no event/monitoring argument exists by design."""

    results = {item.representation: item for item in model_results if item.channel == channel}
    raw = results[PressureRepresentation.RAW]
    absolute = results[PressureRepresentation.ABS]
    negative_count = sum(int(row["negative_count"]) for row in negative_summary)
    turbines_with_negatives = sum(int(row["negative_count"]) > 0 for row in negative_summary)
    restoration = transition_summary["abs_continuity_restoration_fraction"]
    sentinel = bool(transition_summary["sentinel_evidence"]["sentinel_candidate"])
    invalid_weight = sum(int(row["negative_count"]) for row in negative_summary) or 1
    invalid_overlap = (
        sum(
            int(row["negative_count"])
            * max(
                float(row["stop_warning_overlap_fraction"] or 0.0),
                float(row["missing_data_overlap_fraction"] or 0.0),
            )
            for row in negative_summary
        )
        / invalid_weight
    )
    turbine_manifolds = manifolds.loc[
        manifolds["channel"].eq(channel) & manifolds["turbine"].ne("FLEET") & manifolds["eligible"]
    ]
    eligible_manifolds = len(turbine_manifolds)
    stable_fraction = (
        None if turbine_manifolds.empty else float(turbine_manifolds["stable_same_manifold"].mean())
    )

    def fleet_corr(representation: PressureRepresentation) -> float | None:
        selected = relationships.loc[
            relationships["representation"].eq(representation.value)
            & relationships["turbine"].eq("FLEET")
            & relationships["operating_state"].eq("ALL")
        ]
        valid = pd.to_numeric(selected["pearson"], errors="coerce").dropna()
        return None if valid.empty else float(valid.mean())

    raw_corr = fleet_corr(PressureRepresentation.RAW)
    abs_corr = fleet_corr(PressureRepresentation.ABS)
    raw_extreme = float(
        raw.residual_statistics["VALIDATION"]["extreme_normalized_residual_frequency"]
    )
    abs_extreme = float(
        absolute.residual_statistics["VALIDATION"]["extreme_normalized_residual_frequency"]
    )
    extreme_ratio = abs_extreme / raw_extreme if raw_extreme > 0 else float("inf")
    checks = {
        "enough_negative_observations": negative_count
        >= int(criteria["minimum_negative_observations"]),
        "negative_evidence_spans_turbines": turbines_with_negatives
        >= int(criteria["minimum_turbines_with_negatives"]),
        "abs_restores_temporal_continuity": restoration is not None
        and float(restoration) >= float(criteria["minimum_abs_continuity_restoration_fraction"]),
        "enough_turbine_manifolds": eligible_manifolds
        >= int(criteria["minimum_eligible_turbine_manifolds"]),
        "negative_magnitudes_share_operating_manifold": stable_fraction is not None
        and stable_fraction >= float(criteria["minimum_stable_manifold_fraction"]),
        "abs_preserves_companion_relationship": raw_corr is not None
        and abs_corr is not None
        and abs_corr >= raw_corr - float(criteria["maximum_companion_correlation_loss"]),
        "abs_model_is_stable": float(absolute.xgboost_metrics["VALIDATION"]["r2"])
        >= float(criteria["minimum_validation_r2"]),
        "abs_does_not_inflate_extremes": extreme_ratio
        <= float(criteria["maximum_extreme_frequency_ratio_vs_raw"]),
        "no_sentinel_evidence": not sentinel,
    }
    abs_supported = all(checks.values())
    invalid_state = bool(
        negative_count >= int(criteria["minimum_negative_observations"])
        and (sentinel or invalid_overlap >= float(criteria["invalid_state_overlap_fraction"]))
        and not checks["abs_restores_temporal_continuity"]
    )
    if abs_supported:
        verdict = RepresentationVerdict.ABS_SUPPORTED
        representation = PressureRepresentation.ABS
        rationale = "All preregistered 2022 ABS support criteria passed."
    elif invalid_state:
        verdict = RepresentationVerdict.NEGATIVES_INVALID
        representation = PressureRepresentation.POSITIVE_ONLY
        rationale = (
            "Negative observations behave as a distinct invalid/sentinel state and ABS "
            "does not restore continuity under the frozen 2022 rule."
        )
    else:
        verdict = RepresentationVerdict.UNRESOLVED
        representation = PressureRepresentation.NONE
        rationale = (
            "The 2022 evidence does not satisfy every ABS criterion and does not establish "
            "either invalid-negative or physically meaningful RAW sign semantics."
        )
    evidence = {
        "negative_observations": negative_count,
        "turbines_with_negatives": turbines_with_negatives,
        "transition_count": transition_summary["transition_count"],
        "abs_continuity_restoration_fraction": restoration,
        "sentinel_evidence": transition_summary["sentinel_evidence"],
        "invalid_or_status_overlap_fraction": invalid_overlap,
        "eligible_turbine_partition_manifolds": eligible_manifolds,
        "stable_manifold_fraction": stable_fraction,
        "raw_companion_pearson_mean": raw_corr,
        "abs_companion_pearson_mean": abs_corr,
        "raw_validation_r2": raw.xgboost_metrics["VALIDATION"]["r2"],
        "abs_validation_r2": absolute.xgboost_metrics["VALIDATION"]["r2"],
        "raw_validation_extreme_frequency": raw_extreme,
        "abs_validation_extreme_frequency": abs_extreme,
        "abs_to_raw_extreme_frequency_ratio": extreme_ratio,
        "raw_signed_physical_semantics_verified": False,
    }
    return PressureRepresentationDecision(
        channel=channel,
        verdict=verdict,
        selected_representation=representation,
        criteria=checks,
        evidence=evidence,
        rationale=rationale,
    )


def freeze_decisions(
    decisions: tuple[PressureRepresentationDecision, ...],
    *,
    audit_version: str,
    config_sha256: str,
    source_hashes: dict[str, str],
    selected_channel: str = "NONE",
    selected_representation: PressureRepresentation = PressureRepresentation.NONE,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "audit_version": audit_version,
        "selection_population": "2022 TRAIN/VALIDATION only",
        "monitoring_outcomes_used": False,
        "config_sha256": config_sha256,
        "source_hashes": dict(sorted(source_hashes.items())),
        "decisions": [item.as_dict() for item in decisions],
        "selected_channel_pre_monitoring": selected_channel,
        "selected_representation_pre_monitoring": selected_representation.value,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    payload["decision_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload
