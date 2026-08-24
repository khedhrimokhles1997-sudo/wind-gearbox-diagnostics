from datetime import UTC, datetime

import pandas as pd

from app.detection.episodes import AlarmEpisode
from app.evaluation.event_registry import (
    EventRegistry,
    RegistryEntry,
    RegistryLevel,
    SourceEvidence,
)
from app.evaluation.multi_event import evaluate_multi_event_cases


def _entry(level, *, eligible=True, milestone_id=None):
    return RegistryEntry(
        level=level,
        case_id="CASE-1",
        milestone_id=milestone_id,
        turbine="Kelmarsh 4",
        start_utc=datetime(2023, 2, 17, tzinfo=UTC),
        end_utc=datetime(2023, 2, 18, tzinfo=UTC),
        status_codes=("1922",),
        exact_status_descriptions=("Particle warning",),
        maintenance_comment="inspection",
        event_category="gearbox",
        evidence_level="maintenance_corroborated_status",
        confidence="high",
        case_role="core_rq3",
        source_provenance=(
            SourceEvidence(source_filename="s.csv", source_row=1, source_sha256="a"),
        ),
        eligible_for_detection=eligible,
        eligible_for_RQ3=eligible,
        context_only=False,
        healthy_reference_exclusion=True,
        inclusion_rationale="status evidence",
    )


def _registry(eligible=True):
    return EventRegistry(
        registry_version="1.0.0",
        study_id="test",
        created_at_utc=datetime(2023, 1, 1, tzinfo=UTC),
        inclusion_basis="status only",
        raw_status_record_count=1,
        rejected_status_record_count=0,
        source_hashes={"s.csv": "a"},
        entries=(
            _entry(RegistryLevel.CASE, eligible=eligible),
            _entry(RegistryLevel.MILESTONE, eligible=eligible, milestone_id="CASE-1-M001"),
        ),
    )


def _episode(stream, stamp, direction=1):
    start = pd.Timestamp(stamp, tz="UTC")
    return AlarmEpisode(
        turbine="Kelmarsh 4",
        target_or_strategy=stream,
        direction=direction,
        episode_start=start,
        episode_end=start + pd.Timedelta(minutes=20),
        sample_count=3,
        duration_minutes=30.0,
        maximum_ewma=4.0,
        mean_ewma=3.5,
        persistence_qualified=True,
        gap_terminated=False,
        direction_terminated=False,
    )


def _residuals():
    stamps = pd.date_range("2023-01-18", "2023-02-18", freq="10min", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": list(stamps) * 2,
            "turbine_id": "Kelmarsh 4",
            "target": ["gearbox_oil_temperature"] * len(stamps)
            + ["gearbox_bearing_temperature"] * len(stamps),
            "normalized_residual": [1.0] * len(stamps) + [2.0] * len(stamps),
        }
    )


def test_multi_event_evaluation_reports_case_and_pre_event_association():
    episodes = [
        _episode("gearbox_oil_temperature", "2023-02-10"),
        _episode("gearbox_bearing_temperature", "2023-02-10"),
        _episode("coordinated_same_direction", "2023-02-10"),
    ]
    result = evaluate_multi_event_cases(_registry(), _residuals(), episodes)
    assert len(result.case_summary) == 1
    assert result.case_summary[0].milestone_count == 1
    detection = result.detection_results[0]
    assert detection.associated_pre_event_7d
    assert detection.associated_pre_event_14d
    assert detection.associated_pre_event_30d
    assert detection.direction == "high"
    assert detection.terminology == "temporally associated pre-event detection"


def test_ineligible_case_is_retained_but_not_evaluated():
    result = evaluate_multi_event_cases(_registry(eligible=False), _residuals(), [])
    assert len(result.case_summary) == 1
    assert result.detection_results == ()


def test_narrow_association_uses_any_qualifying_episode_not_earliest_30_day_episode():
    episodes = [
        _episode("coordinated_same_direction", "2023-01-20"),
        _episode("coordinated_same_direction", "2023-02-15"),
    ]
    result = evaluate_multi_event_cases(_registry(), _residuals(), episodes)
    detection = result.detection_results[0]
    assert detection.first_coordinated_detection_utc == "2023-01-20T00:00:00+00:00"
    assert detection.associated_pre_event_7d
    assert detection.associated_pre_event_14d
    assert detection.associated_pre_event_30d


def test_lead_lag_uses_earliest_qualifying_stream_not_coordinated_priority():
    episodes = [
        _episode("gearbox_oil_temperature", "2023-02-10", direction=1),
        _episode("coordinated_same_direction", "2023-02-15", direction=-1),
    ]
    result = evaluate_multi_event_cases(_registry(), _residuals(), episodes)
    detection = result.detection_results[0]
    assert detection.lead_lag_days == -7.0
    assert detection.direction == "high"
