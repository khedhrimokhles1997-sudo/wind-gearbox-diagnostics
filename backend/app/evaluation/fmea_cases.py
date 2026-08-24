"""Case-series orchestration for the frozen FMEA-v1 episode contract."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from app.detection.episodes import AlarmEpisode
from app.evaluation.event_registry import EventRegistry, RegistryEntry
from app.fmea.episode_evaluation import (
    BEARING_TARGET,
    OIL_TARGET,
    FmeaCaseResult,
    FmeaEpisodeEvidence,
    evaluate_fmea_episode,
)
from app.fmea.knowledge_base import FmeaKnowledgeBase

COORDINATED_STRATEGY = "coordinated_same_direction"


def _utc(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        return stamp.tz_localize("UTC")
    return stamp.tz_convert("UTC")


def _candidate_episodes(
    case: RegistryEntry,
    episodes: list[AlarmEpisode],
    *,
    association_days: int,
) -> list[AlarmEpisode]:
    onset = _utc(case.start_utc)
    end = _utc(case.end_utc or case.start_utc)
    lower = onset - pd.Timedelta(days=association_days)
    return sorted(
        (
            item
            for item in episodes
            if item.persistence_qualified
            and item.turbine == case.turbine
            and lower <= _utc(item.episode_start) <= end
            and item.target_or_strategy in {OIL_TARGET, BEARING_TARGET, COORDINATED_STRATEGY}
        ),
        key=lambda item: (
            item.target_or_strategy != COORDINATED_STRATEGY,
            _utc(item.episode_start),
        ),
    )


def evaluate_fmea_cases(
    registry: EventRegistry,
    episodes: list[AlarmEpisode],
    knowledge_base: FmeaKnowledgeBase,
    *,
    association_days: int = 14,
) -> tuple[FmeaCaseResult, ...]:
    """Produce one conservative FMEA-v1 result for every registry case."""

    results: list[FmeaCaseResult] = []
    for case in registry.cases:
        candidates = _candidate_episodes(case, episodes, association_days=association_days)
        episode = candidates[0] if candidates else None
        if episode is None:
            evidence = FmeaEpisodeEvidence(
                case_id=case.case_id,
                turbine=case.turbine,
                episode_start=_utc(case.start_utc),
                episode_end=_utc(case.start_utc),
                oil_residual_direction=None,
                bearing_residual_direction=None,
                persistence_samples=0,
                persistence_qualified=False,
                representative_magnitude=None,
                peak_magnitude=None,
                relative_timing="no qualifying episode",
                load_context="not available",
                simultaneous=False,
            )
        else:
            coordinated = episode.target_or_strategy == COORDINATED_STRATEGY
            oil_direction = (
                episode.direction
                if coordinated or episode.target_or_strategy == OIL_TARGET
                else None
            )
            bearing_direction = (
                episode.direction
                if coordinated or episode.target_or_strategy == BEARING_TARGET
                else None
            )
            evidence = FmeaEpisodeEvidence(
                case_id=case.case_id,
                turbine=case.turbine,
                episode_start=_utc(episode.episode_start),
                episode_end=_utc(episode.episode_end),
                oil_residual_direction=oil_direction,
                bearing_residual_direction=bearing_direction,
                persistence_samples=episode.sample_count,
                persistence_qualified=episode.persistence_qualified,
                representative_magnitude=episode.mean_ewma,
                peak_magnitude=episode.maximum_ewma,
                relative_timing=(
                    "same-timestamp same-direction thermal alarm"
                    if coordinated
                    else "single-channel episode; counterpart timing not assumed"
                ),
                load_context=(
                    "reported descriptively only; FMEA v1 defines no mechanical load threshold"
                ),
                simultaneous=coordinated,
            )
        results.append(
            evaluate_fmea_episode(
                knowledge_base,
                evidence,
                case_rq3_eligible=case.eligible_for_RQ3,
            )
        )
    return tuple(results)


def write_fmea_case_results(
    results: tuple[FmeaCaseResult, ...], directory: Path
) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "fmea_case_results.json"
    csv_path = directory / "fmea_case_results.csv"
    payload = [asdict(item) for item in results]
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    rows = [
        {
            "case_id": item.case_id,
            "turbine": item.turbine,
            "headline_rq3_eligible": item.headline_rq3_eligible,
            "headline_outcome": item.headline_outcome.value,
            "best_support_state": item.best_support_state.value,
            "qualifying_episode_start_utc": item.qualifying_episode_start_utc or "",
            "matched_rule_ids": "|".join(item.matched_rule_ids),
            "ruleset_version": item.ruleset_version,
            "rule_results": json.dumps([asdict(rule) for rule in item.rule_results], default=str),
            "episode_evidence": json.dumps(item.episode_evidence, default=str),
            "interpretation_caveat": item.interpretation_caveat,
        }
        for item in results
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return csv_path, json_path
