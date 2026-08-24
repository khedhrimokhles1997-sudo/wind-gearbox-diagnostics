"""Versioned CASE/MILESTONE registry tests."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from app.core.errors import ConfigError
from app.evaluation.event_registry import (
    CaseSelectionRule,
    EventRegistry,
    EventSelectionProfile,
    RegistryEntry,
    RegistryLevel,
    RegistrySelector,
    SourceEvidence,
    build_event_registry,
    write_event_registry,
)


def _write_status(path: Path) -> None:
    banner = "\n".join(["# metadata"] * 9)
    frame = pd.DataFrame(
        {
            "Timestamp start": ["2023-01-10 12:00:00", "2023-02-17 10:00:00"],
            "Timestamp end": ["2023-01-10 12:10:00", "2023-02-17 13:00:00"],
            "Duration": ["00:10:00", "03:00:00"],
            "Status": ["Warning", "Stop"],
            "Code": ["1922", "20"],
            "Message": ["Particle Gear Alarm 10min", "Manual stop - on site"],
            "Comment": ["", "Gearbox inspection"],
            "Service contract category": ["Mechanical", "Maintenance"],
            "IEC category": ["Forced outage", "Scheduled Maintenance"],
            "Global contract category": ["Fault", "Maintenance"],
            "Custom contract category": ["", "Inspection"],
        }
    )
    csv_text = frame.to_csv(index=False)
    path.write_text(banner + "\n" + csv_text, encoding="utf-8")


def _profile() -> EventSelectionProfile:
    return EventSelectionProfile(
        registry_version="1.0.0",
        study_id="synthetic-test",
        inclusion_basis="status evidence only",
        cases=(
            CaseSelectionRule(
                case_id="K4-2023-GEARBOX",
                turbine="Kelmarsh 4",
                period_start=datetime(2023, 1, 1).date(),
                period_end=datetime(2023, 12, 31).date(),
                selectors=(
                    RegistrySelector(status_codes=("1922",)),
                    RegistrySelector(comment_contains=("gearbox inspection",)),
                ),
                event_category="gearbox_history",
                evidence_level="maintenance_corroborated_status",
                confidence="high",
                case_role="core_rq3",
                eligible_for_detection=True,
                eligible_for_RQ3=True,
                context_only=False,
                healthy_reference_exclusion=True,
                inclusion_rationale="Frozen synthetic selection",
            ),
        ),
    )


def test_case_and_milestones_are_structurally_distinct(tmp_path: Path) -> None:
    status = tmp_path / "Status_Kelmarsh_4_2023.csv"
    _write_status(status)

    registry = build_event_registry(
        _profile(),
        (status,),
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )

    assert len(registry.cases) == 1
    assert len(registry.milestones) == 2
    assert registry.cases[0].milestone_id is None
    assert {item.case_id for item in registry.milestones} == {registry.cases[0].case_id}
    assert registry.cases[0].start_utc == datetime(2023, 1, 10, 12, tzinfo=UTC)


def test_registry_serialization_is_versioned_and_hashed(tmp_path: Path) -> None:
    status = tmp_path / "Status_Kelmarsh_4_2023.csv"
    _write_status(status)
    registry = build_event_registry(
        _profile(),
        (status,),
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )

    csv_path, json_path, md_path = write_event_registry(registry, tmp_path / "out")
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    assert payload["registry_version"] == "1.0.0"
    assert payload["registry_hash"] == registry.registry_hash
    assert payload["case_count"] == 1
    assert payload["milestone_count"] == 2
    assert set(pd.read_csv(csv_path)["level"]) == {"CASE", "MILESTONE"}
    assert "Milestones are not independent failures" in md_path.read_text(encoding="utf-8")


def test_orphan_milestone_is_rejected() -> None:
    entry = RegistryEntry(
        level=RegistryLevel.MILESTONE,
        case_id="MISSING",
        milestone_id="MISSING-M001",
        turbine="Kelmarsh 1",
        start_utc=datetime(2023, 1, 1, tzinfo=UTC),
        end_utc=None,
        status_codes=("1",),
        exact_status_descriptions=("Synthetic",),
        maintenance_comment="",
        event_category="synthetic",
        evidence_level="status_only",
        confidence="low",
        case_role="context",
        source_provenance=(
            SourceEvidence(source_filename="source.csv", source_row=2, source_sha256="0" * 64),
        ),
        eligible_for_detection=False,
        eligible_for_RQ3=False,
        context_only=True,
        healthy_reference_exclusion=False,
        inclusion_rationale="Synthetic",
    )
    with pytest.raises(ConfigError, match="missing CASE"):
        EventRegistry(
            registry_version="1.0.0",
            study_id="synthetic",
            created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
            inclusion_basis="test",
            raw_status_record_count=1,
            rejected_status_record_count=0,
            source_hashes={"source.csv": "0" * 64},
            entries=(entry,),
        )
