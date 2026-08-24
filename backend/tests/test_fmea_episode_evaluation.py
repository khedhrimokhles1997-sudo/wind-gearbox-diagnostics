import pandas as pd

from app.fmea.episode_evaluation import (
    EvidenceState,
    FmeaEpisodeEvidence,
    evaluate_fmea_episode,
)
from app.fmea.knowledge_base import FmeaKnowledgeBase, default_ruleset_path


def _evidence(oil, bearing, *, persistent=True):
    return FmeaEpisodeEvidence(
        case_id="CASE-1",
        turbine="Kelmarsh 4",
        episode_start=pd.Timestamp("2023-02-17", tz="UTC"),
        episode_end=pd.Timestamp("2023-02-17 00:20", tz="UTC"),
        oil_residual_direction=oil,
        bearing_residual_direction=bearing,
        persistence_samples=3 if persistent else 2,
        persistence_qualified=persistent,
        representative_magnitude=3.5,
        peak_magnitude=4.0,
        relative_timing="same timestamp",
        load_context="descriptive only",
        simultaneous=True,
    )


def _result(oil, bearing, *, persistent=True):
    kb = FmeaKnowledgeBase.load(default_ruleset_path())
    return evaluate_fmea_episode(kb, _evidence(oil, bearing, persistent=persistent))


def test_exact_support_is_explicit():
    result = _result(1, 1)
    by_id = {item.rule_id: item for item in result.rule_results}
    assert by_id["FMEA-004"].evidence_state is EvidenceState.EXACT_SUPPORT
    assert result.headline_outcome is EvidenceState.EXACT_SUPPORT
    assert "FMEA-004" in result.matched_rule_ids


def test_partial_support_is_not_an_exact_match():
    result = _result(1, -1)
    by_id = {item.rule_id: item for item in result.rule_results}
    assert by_id["FMEA-004"].evidence_state is EvidenceState.PARTIAL_SUPPORT
    assert "FMEA-004" not in result.matched_rule_ids


def test_contradicted_and_not_evaluable_are_explicit():
    result = _result(-1, -1)
    by_id = {item.rule_id: item for item in result.rule_results}
    assert by_id["FMEA-004"].evidence_state is EvidenceState.CONTRADICTED
    assert by_id["FMEA-005"].evidence_state is EvidenceState.NOT_EVALUABLE


def test_abstention_is_distinct_from_fmea_005():
    result = _result(-1, -1)
    assert result.headline_outcome is EvidenceState.ABSTAIN
    assert "R5" not in str(result)
    assert any(item.rule_id == "FMEA-005" for item in result.rule_results)


def test_only_persistence_qualified_episode_reaches_headline_rq3():
    result = _result(1, 1, persistent=False)
    assert not result.headline_rq3_eligible
    assert result.headline_outcome is EvidenceState.NOT_EVALUABLE
    assert result.rule_results == ()
