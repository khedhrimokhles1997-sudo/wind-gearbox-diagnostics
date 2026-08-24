"""Exploratory graded matching for the frozen FMEA-v1 rule base.

The functions in this module interpret continuous EWMA values only. They do
not detect anomalies, qualify persistence, modify rules, or emit probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from typing import Any

import numpy as np
import pandas as pd

from app.core.errors import ConfigError
from app.data.continuity import TimestampContinuityPolicy
from app.fmea.knowledge_base import FmeaKnowledgeBase, FmeaRule, PatternState


class FuzzyEvaluationState(StrEnum):
    """Whether a v1 rule can be graded from the supplied channels."""

    EVALUABLE = "EVALUABLE"
    NOT_EVALUABLE = "NOT_EVALUABLE"


@dataclass(frozen=True)
class FuzzyBounds:
    """Frozen v1 lower and upper state boundaries for one signal."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        if not isfinite(self.lower) or not isfinite(self.upper):
            raise ConfigError("Fuzzy boundaries must be finite")
        if not self.lower < 0.0 < self.upper:
            raise ConfigError(
                "Fuzzy boundaries must satisfy lower < 0 < upper",
                lower=self.lower,
                upper=self.upper,
            )


@dataclass(frozen=True)
class FuzzyMemberships:
    """LOW/NORMAL/HIGH membership degrees for one value."""

    low: float
    normal: float
    high: float

    def for_state(self, state: PatternState) -> float:
        if state is PatternState.LOW:
            return self.low
        if state is PatternState.NORMAL:
            return self.normal
        if state is PatternState.HIGH:
            return self.high
        return 1.0


@dataclass(frozen=True)
class FuzzyRuleMatch:
    """One rule's matching degree at one timestamp."""

    rule_id: str
    mechanism: str
    evaluation_state: FuzzyEvaluationState
    support: float | None
    antecedent_degrees: dict[str, float]
    missing_signals: tuple[str, ...]


@dataclass(frozen=True)
class FuzzyEpisodeRuleSummary:
    """Prespecified support summaries for one rule across one episode."""

    rule_id: str
    mechanism: str
    evaluation_state: FuzzyEvaluationState
    support_at_onset: float | None
    maximum_support: float | None
    median_support: float | None
    maximum_support_timestamp_utc: str | None


def fuzzy_memberships(value: float, bounds: FuzzyBounds) -> FuzzyMemberships:
    """Return the prespecified piecewise-linear memberships."""

    x = float(value)
    if not isfinite(x):
        raise ConfigError("Fuzzy membership input must be finite", value=x)

    high = 0.0 if x <= 0.0 else min(x / bounds.upper, 1.0)
    low = 0.0 if x >= 0.0 else min((-x) / (-bounds.lower), 1.0)
    if x <= bounds.lower or x >= bounds.upper:
        normal = 0.0
    elif x < 0.0:
        normal = (x - bounds.lower) / (-bounds.lower)
    else:
        normal = (bounds.upper - x) / bounds.upper
    return FuzzyMemberships(
        low=float(np.clip(low, 0.0, 1.0)),
        normal=float(np.clip(normal, 0.0, 1.0)),
        high=float(np.clip(high, 0.0, 1.0)),
    )


def categorical_state(value: float, bounds: FuzzyBounds) -> int:
    """Reproduce the frozen v1 strict-boundary state semantics."""

    x = float(value)
    if not isfinite(x):
        raise ConfigError("Categorical state input must be finite", value=x)
    if x > bounds.upper:
        return 1
    if x < bounds.lower:
        return -1
    return 0


def evaluate_fuzzy_rule(
    rule: FmeaRule,
    values: dict[str, float | None],
    bounds_by_signal: dict[str, FuzzyBounds],
) -> FuzzyRuleMatch:
    """Translate one unchanged categorical rule and apply minimum conjunction."""

    missing = tuple(
        sorted(
            signal
            for signal, requirement in rule.residual_pattern.items()
            if values.get(signal) is None
            or (requirement.state is not PatternState.ANY and signal not in bounds_by_signal)
        )
    )
    if missing:
        return FuzzyRuleMatch(
            rule_id=rule.id,
            mechanism=rule.mechanism,
            evaluation_state=FuzzyEvaluationState.NOT_EVALUABLE,
            support=None,
            antecedent_degrees={},
            missing_signals=missing,
        )

    degrees: dict[str, float] = {}
    for signal, requirement in rule.residual_pattern.items():
        if requirement.state is PatternState.ANY:
            degrees[signal] = 1.0
            continue
        value = values[signal]
        assert value is not None
        memberships = fuzzy_memberships(value, bounds_by_signal[signal])
        degrees[signal] = memberships.for_state(requirement.state)
    return FuzzyRuleMatch(
        rule_id=rule.id,
        mechanism=rule.mechanism,
        evaluation_state=FuzzyEvaluationState.EVALUABLE,
        support=min(degrees.values(), default=1.0),
        antecedent_degrees=degrees,
        missing_signals=(),
    )


def evaluate_fuzzy_rules(
    knowledge_base: FmeaKnowledgeBase,
    values: dict[str, float | None],
    bounds_by_signal: dict[str, FuzzyBounds],
) -> tuple[FuzzyRuleMatch, ...]:
    """Evaluate every unchanged v1 rule in deterministic YAML order."""

    return tuple(
        evaluate_fuzzy_rule(rule, values, bounds_by_signal) for rule in knowledge_base.rules
    )


def summarize_episode_rule(
    rule: FmeaRule,
    timestamps: pd.Series,
    values_by_signal: dict[str, pd.Series],
    bounds_by_signal: dict[str, FuzzyBounds],
    *,
    continuity: TimestampContinuityPolicy | None = None,
) -> FuzzyEpisodeRuleSummary:
    """Summarize one rule without bridging a gap or unavailable input."""

    stamps = pd.Series(timestamps).reset_index(drop=True)
    if stamps.empty:
        raise ConfigError("Cannot summarize an empty fuzzy episode")
    lengths = {signal: len(values) for signal, values in values_by_signal.items()}
    if any(length != len(stamps) for length in lengths.values()):
        raise ConfigError(
            "Fuzzy episode timestamps and values are misaligned",
            timestamps=len(stamps),
            values=lengths,
        )
    policy = continuity or TimestampContinuityPolicy()
    for index in range(1, len(stamps)):
        if not policy.is_contiguous(stamps.iloc[index - 1], stamps.iloc[index]):
            raise ConfigError(
                "Fuzzy episode contains a continuity gap",
                previous=str(stamps.iloc[index - 1]),
                current=str(stamps.iloc[index]),
            )

    matches = []
    for index in range(len(stamps)):
        point = {
            signal: _optional_float(series.iloc[index])
            for signal, series in values_by_signal.items()
        }
        matches.append(evaluate_fuzzy_rule(rule, point, bounds_by_signal))
    if any(match.evaluation_state is FuzzyEvaluationState.NOT_EVALUABLE for match in matches):
        return FuzzyEpisodeRuleSummary(
            rule_id=rule.id,
            mechanism=rule.mechanism,
            evaluation_state=FuzzyEvaluationState.NOT_EVALUABLE,
            support_at_onset=None,
            maximum_support=None,
            median_support=None,
            maximum_support_timestamp_utc=None,
        )

    supports = np.asarray([match.support for match in matches], dtype=float)
    maximum_index = int(np.argmax(supports))
    return FuzzyEpisodeRuleSummary(
        rule_id=rule.id,
        mechanism=rule.mechanism,
        evaluation_state=FuzzyEvaluationState.EVALUABLE,
        support_at_onset=float(supports[0]),
        maximum_support=float(supports[maximum_index]),
        median_support=float(np.median(supports)),
        maximum_support_timestamp_utc=pd.Timestamp(stamps.iloc[maximum_index]).isoformat(),
    )


def empirical_percentile(reference: Any, event_support: float) -> float:
    """Proportion of finite healthy-reference support values <= event support."""

    values = np.asarray(reference, dtype=float)
    finite = values[np.isfinite(values)]
    if not len(finite):
        raise ConfigError("Healthy-reference support distribution is empty")
    if not isfinite(float(event_support)):
        raise ConfigError("Event support must be finite", value=event_support)
    return float(np.mean(finite <= float(event_support)))


def thermal_phenotype(oil_states: Any, bearing_states: Any) -> str:
    """Return the deterministic modal two-channel categorical phenotype."""

    oil = list(oil_states)
    bearing = list(bearing_states)
    if not oil or len(oil) != len(bearing):
        return "not_evaluable"
    pairs = [(o, b) for o, b in zip(oil, bearing, strict=True) if o is not None and b is not None]
    if not pairs:
        return "not_evaluable"
    counts: dict[tuple[int, int], int] = {}
    for pair in pairs:
        counts[pair] = counts.get(pair, 0) + 1
    pair = sorted(counts, key=lambda item: (-counts[item], item))[0]
    if pair == (1, 1):
        return "both_high"
    if pair == (1, 0):
        return "oil_high_bearing_normal"
    if pair[0] == 1:
        return "oil_led_or_bearing_unavailable"
    if pair[1] == 1:
        return "bearing_led_or_oil_unavailable"
    if pair == (-1, -1):
        return "both_low"
    return "mixed_or_other"


def _optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)
