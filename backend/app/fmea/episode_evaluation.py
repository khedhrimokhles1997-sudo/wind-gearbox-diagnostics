"""Frozen FMEA-v1 execution contract for persistence-qualified episodes.

This module changes no rules.  It makes the evidence state of each existing
rule explicit and keeps an absence of exact support as ``ABSTAIN`` rather than
promoting a partial match into a diagnosis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

import pandas as pd

from app.data.schema import GEARBOX_BEARING_TEMPERATURE, GEARBOX_OIL_TEMPERATURE
from app.fmea.knowledge_base import FmeaKnowledgeBase, PatternState

OIL_TARGET = GEARBOX_OIL_TEMPERATURE
BEARING_TARGET = GEARBOX_BEARING_TEMPERATURE


class EvidenceState(StrEnum):
    EXACT_SUPPORT = "EXACT_SUPPORT"
    PARTIAL_SUPPORT = "PARTIAL_SUPPORT"
    CONTRADICTED = "CONTRADICTED"
    NOT_EVALUABLE = "NOT_EVALUABLE"
    ABSTAIN = "ABSTAIN"


@dataclass(frozen=True)
class FmeaEpisodeEvidence:
    case_id: str
    turbine: str
    episode_start: pd.Timestamp
    episode_end: pd.Timestamp
    oil_residual_direction: int | None
    bearing_residual_direction: int | None
    persistence_samples: int
    persistence_qualified: bool
    representative_magnitude: float | None
    peak_magnitude: float | None
    relative_timing: str
    load_context: str
    simultaneous: bool


@dataclass(frozen=True)
class RuleEvidenceResult:
    rule_id: str
    mechanism: str
    evidence_state: EvidenceState
    supporting_signals: tuple[str, ...]
    contradictory_signals: tuple[str, ...]
    missing_signals: tuple[str, ...]
    evidential_ceiling: str


@dataclass(frozen=True)
class FmeaCaseResult:
    case_id: str
    turbine: str
    headline_rq3_eligible: bool
    headline_outcome: EvidenceState
    best_support_state: EvidenceState
    qualifying_episode_start_utc: str | None
    matched_rule_ids: tuple[str, ...]
    ruleset_version: str
    rule_results: tuple[RuleEvidenceResult, ...]
    episode_evidence: dict[str, Any] | None
    interpretation_caveat: str


_ACCEPTED = {
    PatternState.HIGH: {1},
    PatternState.LOW: {-1},
    PatternState.NORMAL: {0},
    PatternState.ANY: {-1, 0, 1},
}


def _assess_rules(
    knowledge_base: FmeaKnowledgeBase, evidence: FmeaEpisodeEvidence
) -> tuple[RuleEvidenceResult, ...]:
    vector = {
        OIL_TARGET: evidence.oil_residual_direction,
        BEARING_TARGET: evidence.bearing_residual_direction,
    }
    results: list[RuleEvidenceResult] = []
    for rule in knowledge_base.rules:
        missing = tuple(sorted(signal for signal in rule.signals if vector.get(signal) is None))
        if missing:
            state = EvidenceState.NOT_EVALUABLE
            supporting: tuple[str, ...] = ()
            contradicted: tuple[str, ...] = ()
        else:
            support_items: list[str] = []
            contradiction_items: list[str] = []
            for signal, requirement in rule.residual_pattern.items():
                observed = vector[signal]
                assert observed is not None
                if observed in _ACCEPTED[requirement.state]:
                    if requirement.state is not PatternState.ANY:
                        support_items.append(signal)
                else:
                    contradiction_items.append(signal)
            supporting = tuple(sorted(support_items))
            contradicted = tuple(sorted(contradiction_items))
            if not contradicted:
                state = EvidenceState.EXACT_SUPPORT
            elif supporting:
                state = EvidenceState.PARTIAL_SUPPORT
            else:
                state = EvidenceState.CONTRADICTED
        results.append(
            RuleEvidenceResult(
                rule_id=rule.id,
                mechanism=rule.mechanism,
                evidence_state=state,
                supporting_signals=supporting,
                contradictory_signals=contradicted,
                missing_signals=missing,
                evidential_ceiling=(
                    "preliminary candidate mechanism; temporal association is not causation"
                ),
            )
        )
    return tuple(results)


def evaluate_fmea_episode(
    knowledge_base: FmeaKnowledgeBase,
    evidence: FmeaEpisodeEvidence,
    *,
    case_rq3_eligible: bool = True,
) -> FmeaCaseResult:
    """Evaluate one episode, enforcing the headline persistence gate."""

    headline_eligible = case_rq3_eligible and evidence.persistence_qualified
    if not headline_eligible:
        return FmeaCaseResult(
            case_id=evidence.case_id,
            turbine=evidence.turbine,
            headline_rq3_eligible=False,
            headline_outcome=EvidenceState.NOT_EVALUABLE,
            best_support_state=EvidenceState.NOT_EVALUABLE,
            qualifying_episode_start_utc=None,
            matched_rule_ids=(),
            ruleset_version=knowledge_base.ruleset_version,
            rule_results=(),
            episode_evidence=None,
            interpretation_caveat=(
                "Excluded from headline RQ3: no persistence-qualified episode or case is "
                "not predeclared RQ3-eligible."
            ),
        )

    rules = _assess_rules(knowledge_base, evidence)
    exact = tuple(
        item.rule_id for item in rules if item.evidence_state is EvidenceState.EXACT_SUPPORT
    )
    if exact:
        best = EvidenceState.EXACT_SUPPORT
        headline = EvidenceState.EXACT_SUPPORT
    elif any(item.evidence_state is EvidenceState.PARTIAL_SUPPORT for item in rules):
        best = EvidenceState.PARTIAL_SUPPORT
        headline = EvidenceState.ABSTAIN
    elif any(item.evidence_state is EvidenceState.CONTRADICTED for item in rules):
        best = EvidenceState.CONTRADICTED
        headline = EvidenceState.ABSTAIN
    else:
        best = EvidenceState.NOT_EVALUABLE
        headline = EvidenceState.ABSTAIN
    evidence_payload = asdict(evidence)
    evidence_payload["episode_start"] = evidence.episode_start.isoformat()
    evidence_payload["episode_end"] = evidence.episode_end.isoformat()
    return FmeaCaseResult(
        case_id=evidence.case_id,
        turbine=evidence.turbine,
        headline_rq3_eligible=True,
        headline_outcome=headline,
        best_support_state=best,
        qualifying_episode_start_utc=evidence.episode_start.isoformat(),
        matched_rule_ids=exact,
        ruleset_version=knowledge_base.ruleset_version,
        rule_results=rules,
        episode_evidence=evidence_payload,
        interpretation_caveat=(
            "FMEA v1 interprets thermal consequences only. Status evidence establishes the "
            "event context; matched rules are preliminary candidates, not diagnoses."
        ),
    )
