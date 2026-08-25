from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd
import pytest

from app.core.errors import ConfigError
from app.data.schema import GEARBOX_BEARING_TEMPERATURE, GEARBOX_OIL_TEMPERATURE
from app.fmea.fuzzy_v2 import (
    FuzzyBounds,
    FuzzyEvaluationState,
    categorical_state,
    empirical_percentile,
    evaluate_fuzzy_rule,
    evaluate_fuzzy_rules,
    fuzzy_memberships,
    summarize_episode_rule,
    thermal_phenotype,
)
from app.fmea.knowledge_base import (
    OVERLAP_CAVEAT_KEY,
    FmeaKnowledgeBase,
    FmeaRule,
    default_ruleset_path,
)

OIL = GEARBOX_OIL_TEMPERATURE
BEARING = GEARBOX_BEARING_TEMPERATURE
BOUNDS = {OIL: FuzzyBounds(-2.0, 3.0), BEARING: FuzzyBounds(-4.0, 5.0)}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (-2.0, (1.0, 0.0, 0.0)),
        (0.0, (0.0, 1.0, 0.0)),
        (3.0, (0.0, 0.0, 1.0)),
        (-20.0, (1.0, 0.0, 0.0)),
        (30.0, (0.0, 0.0, 1.0)),
        (-1.0, (0.5, 0.5, 0.0)),
        (1.5, (0.0, 0.5, 0.5)),
    ],
)
def test_membership_boundaries_extremes_and_interior(
    value: float, expected: tuple[float, float, float]
) -> None:
    result = fuzzy_memberships(value, BOUNDS[OIL])
    assert (result.low, result.normal, result.high) == pytest.approx(expected)


def test_memberships_immediately_either_side_of_boundaries_are_continuous() -> None:
    bounds = BOUNDS[OIL]
    points = [
        math.nextafter(bounds.lower, -math.inf),
        math.nextafter(bounds.lower, math.inf),
        math.nextafter(0.0, -math.inf),
        math.nextafter(0.0, math.inf),
        math.nextafter(bounds.upper, -math.inf),
        math.nextafter(bounds.upper, math.inf),
    ]
    values = [fuzzy_memberships(point, bounds) for point in points]
    assert values[0].low == pytest.approx(values[1].low)
    assert values[2].normal == pytest.approx(values[3].normal)
    assert values[4].high == pytest.approx(values[5].high)


def test_memberships_are_bounded_and_partition_the_frozen_interval() -> None:
    for value in np.linspace(-2.0, 3.0, 1001):
        result = fuzzy_memberships(float(value), BOUNDS[OIL])
        degrees = (result.low, result.normal, result.high)
        assert all(0.0 <= degree <= 1.0 for degree in degrees)
        assert sum(degrees) == pytest.approx(1.0)


def test_membership_and_bounds_reject_nonfinite_or_invalid_values() -> None:
    with pytest.raises(ConfigError, match="lower < 0 < upper"):
        FuzzyBounds(0.0, 1.0)
    with pytest.raises(ConfigError, match="finite"):
        FuzzyBounds(-1.0, math.inf)
    with pytest.raises(ConfigError, match="finite"):
        fuzzy_memberships(math.nan, BOUNDS[OIL])


def test_categorical_state_retains_v1_strict_boundary_semantics() -> None:
    bounds = BOUNDS[OIL]
    assert categorical_state(bounds.lower, bounds) == 0
    assert categorical_state(bounds.upper, bounds) == 0
    assert categorical_state(math.nextafter(bounds.lower, -math.inf), bounds) == -1
    assert categorical_state(math.nextafter(bounds.upper, math.inf), bounds) == 1
    with pytest.raises(ConfigError, match="finite"):
        categorical_state(math.inf, bounds)


def test_any_and_single_informative_antecedent_translate_without_weighting() -> None:
    rule = _rule("FMEA-T01", {OIL: "high", BEARING: "any"})
    result = evaluate_fuzzy_rule(rule, {OIL: 1.5, BEARING: -99.0}, BOUNDS)
    assert result.evaluation_state is FuzzyEvaluationState.EVALUABLE
    assert result.antecedent_degrees[BEARING] == 1.0
    assert result.support == pytest.approx(0.5)


def test_minimum_and_inference_uses_weakest_antecedent() -> None:
    rule = _rule("FMEA-T02", {OIL: "high", BEARING: "normal"})
    result = evaluate_fuzzy_rule(rule, {OIL: 2.4, BEARING: 1.25}, BOUNDS)
    assert result.antecedent_degrees == pytest.approx({OIL: 0.8, BEARING: 0.75})
    assert result.support == pytest.approx(0.75)


def test_unavailable_required_input_is_not_evaluable_without_substitution() -> None:
    rule = _rule("FMEA-T03", {OIL: "normal", "unmodelled": "high"})
    result = evaluate_fuzzy_rule(rule, {OIL: 0.0}, BOUNDS)
    assert result.evaluation_state is FuzzyEvaluationState.NOT_EVALUABLE
    assert result.support is None
    assert result.missing_signals == ("unmodelled",)


def test_default_rule_evaluation_is_deterministic_and_retains_fmea_005_gap() -> None:
    knowledge_base = FmeaKnowledgeBase.load(default_ruleset_path())
    values = {OIL: 1.5, BEARING: 0.5}
    first = evaluate_fuzzy_rules(knowledge_base, values, BOUNDS)
    second = evaluate_fuzzy_rules(knowledge_base, values, BOUNDS)
    assert first == second
    assert [item.rule_id for item in first] == [f"FMEA-{index:03d}" for index in range(1, 6)]
    assert first[-1].evaluation_state is FuzzyEvaluationState.NOT_EVALUABLE


def test_episode_summary_reports_onset_maximum_median_and_first_maximum_time() -> None:
    rule = _rule("FMEA-T04", {OIL: "high"})
    stamps = pd.Series(pd.date_range("2024-01-01", periods=3, freq="10min", tz="UTC"))
    result = summarize_episode_rule(
        rule,
        stamps,
        {OIL: pd.Series([0.3, 1.5, 0.9])},
        BOUNDS,
    )
    assert result.evaluation_state is FuzzyEvaluationState.EVALUABLE
    assert result.support_at_onset == pytest.approx(0.1)
    assert result.maximum_support == pytest.approx(0.5)
    assert result.median_support == pytest.approx(0.3)
    assert result.maximum_support_timestamp_utc == stamps.iloc[1].isoformat()


def test_episode_summary_never_bridges_gaps_or_missing_required_values() -> None:
    rule = _rule("FMEA-T05", {OIL: "high"})
    gap = pd.Series(pd.to_datetime(["2024-01-01 00:00Z", "2024-01-01 00:20Z"]))
    with pytest.raises(ConfigError, match="continuity gap"):
        summarize_episode_rule(rule, gap, {OIL: pd.Series([1.0, 2.0])}, BOUNDS)

    stamps = pd.Series(pd.date_range("2024-01-01", periods=2, freq="10min", tz="UTC"))
    missing = summarize_episode_rule(rule, stamps, {OIL: pd.Series([1.0, np.nan])}, BOUNDS)
    assert missing.evaluation_state is FuzzyEvaluationState.NOT_EVALUABLE
    with pytest.raises(ConfigError, match="empty"):
        summarize_episode_rule(rule, pd.Series(dtype="datetime64[ns]"), {}, BOUNDS)
    with pytest.raises(ConfigError, match="misaligned"):
        summarize_episode_rule(rule, stamps, {OIL: pd.Series([1.0])}, BOUNDS)


def test_empirical_percentile_uses_less_than_or_equal_definition() -> None:
    assert empirical_percentile([0.0, 0.2, 0.2, 1.0, np.nan], 0.2) == pytest.approx(0.75)
    with pytest.raises(ConfigError, match="empty"):
        empirical_percentile([np.nan], 0.2)
    with pytest.raises(ConfigError, match="finite"):
        empirical_percentile([0.0], math.nan)


@pytest.mark.parametrize(
    ("oil", "bearing", "expected"),
    [
        ([1], [1], "both_high"),
        ([1], [0], "oil_high_bearing_normal"),
        ([1], [-1], "oil_led_or_bearing_unavailable"),
        ([0], [1], "bearing_led_or_oil_unavailable"),
        ([-1], [-1], "both_low"),
        ([0], [-1], "mixed_or_other"),
        ([], [], "not_evaluable"),
        ([None], [None], "not_evaluable"),
        ([1], [], "not_evaluable"),
    ],
)
def test_thermal_phenotype(oil: list[int | None], bearing: list[int | None], expected: str) -> None:
    assert thermal_phenotype(oil, bearing) == expected


def test_fuzzy_evaluation_does_not_mutate_inputs_or_fmea_v1_yaml() -> None:
    path = default_ruleset_path()
    before = path.read_bytes()
    digest = hashlib.sha256(before).hexdigest()
    values = {OIL: 1.0, BEARING: 2.0}
    bounds = dict(BOUNDS)
    evaluate_fuzzy_rules(FmeaKnowledgeBase.load(path), values, bounds)
    assert values == {OIL: 1.0, BEARING: 2.0}
    assert bounds == BOUNDS
    assert path.read_bytes() == before
    assert digest == "1222ed0f342578012fb8cdb0921eea556bc9a676cacd1539304ddfb096164740"


def _rule(rule_id: str, pattern: dict[str, str]) -> FmeaRule:
    return FmeaRule.model_validate(
        {
            "id": rule_id,
            "mechanism": "test_mechanism",
            "residual_pattern": {signal: {"state": state} for signal, state in pattern.items()},
            "rationale": f"Test rationale with {OVERLAP_CAVEAT_KEY} overlap caveat.",
            "source": "test",
            "validated": False,
        }
    )
