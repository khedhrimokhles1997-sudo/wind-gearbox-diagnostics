"""Versioned CASE/MILESTONE registry built independently of residual outcomes."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import UTC, date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

from app.core.errors import ConfigError
from app.data.provenance import sha256_of_file
from app.evaluation.events import AlarmLevelEvent, parse_status_csv


class RegistryLevel(StrEnum):
    CASE = "CASE"
    MILESTONE = "MILESTONE"


class RegistrySelector(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status_codes: tuple[str, ...] = ()
    exact_status_descriptions: tuple[str, ...] = ()
    comment_contains: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _has_criterion(self) -> RegistrySelector:
        if not (self.status_codes or self.exact_status_descriptions or self.comment_contains):
            raise ConfigError("Event selector must define at least one evidence criterion")
        return self

    def matches(self, event: AlarmLevelEvent) -> bool:
        if self.status_codes and (event.code or "") not in self.status_codes:
            return False
        if (
            self.exact_status_descriptions
            and event.description not in self.exact_status_descriptions
        ):
            return False
        if self.comment_contains:
            lowered = event.comment.casefold()
            if not any(fragment.casefold() in lowered for fragment in self.comment_contains):
                return False
        return True


class CaseSelectionRule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    turbine: str
    period_start: date
    period_end: date
    selectors: tuple[RegistrySelector, ...]
    event_category: str
    evidence_level: str
    confidence: str
    case_role: str
    eligible_for_detection: bool
    eligible_for_RQ3: bool
    context_only: bool
    healthy_reference_exclusion: bool
    inclusion_rationale: str

    @model_validator(mode="after")
    def _valid(self) -> CaseSelectionRule:
        if self.period_end < self.period_start:
            raise ConfigError("Event selection period ends before it starts", case_id=self.case_id)
        if self.context_only and self.eligible_for_RQ3:
            raise ConfigError("A context-only case cannot be RQ3 eligible", case_id=self.case_id)
        return self

    def matches(self, event: AlarmLevelEvent) -> bool:
        event_date = event.start_utc.date()
        return (
            event.turbine == self.turbine
            and self.period_start <= event_date <= self.period_end
            and any(selector.matches(event) for selector in self.selectors)
        )


class EventSelectionProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    registry_version: str
    study_id: str
    inclusion_basis: str
    cases: tuple[CaseSelectionRule, ...]

    @model_validator(mode="after")
    def _unique_cases(self) -> EventSelectionProfile:
        ids = [case.case_id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ConfigError("Event-selection case IDs must be unique")
        return self


class SourceEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_filename: str
    source_row: int
    source_sha256: str


class RegistryEntry(BaseModel):
    """One case or one occurrence within a case.

    A milestone always references a case. A case deliberately has no
    ``milestone_id``; this structural distinction prevents alarm-row counts
    from being reported as independent failure counts.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    level: RegistryLevel
    case_id: str
    milestone_id: str | None
    turbine: str
    start_utc: datetime
    end_utc: datetime | None
    status_codes: tuple[str, ...]
    exact_status_descriptions: tuple[str, ...]
    maintenance_comment: str
    event_category: str
    evidence_level: str
    confidence: str
    case_role: str
    source_provenance: tuple[SourceEvidence, ...]
    eligible_for_detection: bool
    eligible_for_RQ3: bool
    context_only: bool
    healthy_reference_exclusion: bool
    inclusion_rationale: str

    @model_validator(mode="after")
    def _level_contract(self) -> RegistryEntry:
        if self.level is RegistryLevel.CASE and self.milestone_id is not None:
            raise ConfigError("CASE entries cannot carry a milestone_id", case_id=self.case_id)
        if self.level is RegistryLevel.MILESTONE and not self.milestone_id:
            raise ConfigError("MILESTONE entries require a milestone_id", case_id=self.case_id)
        return self


class EventRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    registry_version: str
    study_id: str
    created_at_utc: datetime
    inclusion_basis: str
    raw_status_record_count: int
    rejected_status_record_count: int
    source_hashes: dict[str, str]
    entries: tuple[RegistryEntry, ...]

    @model_validator(mode="after")
    def _registry_contract(self) -> EventRegistry:
        cases = [entry for entry in self.entries if entry.level is RegistryLevel.CASE]
        case_ids = [entry.case_id for entry in cases]
        if len(case_ids) != len(set(case_ids)):
            raise ConfigError("Registry CASE IDs must be unique")
        milestone_ids = [
            entry.milestone_id for entry in self.entries if entry.level is RegistryLevel.MILESTONE
        ]
        if len(milestone_ids) != len(set(milestone_ids)):
            raise ConfigError("Registry milestone IDs must be unique")
        unknown = sorted(
            {
                entry.case_id
                for entry in self.entries
                if entry.level is RegistryLevel.MILESTONE and entry.case_id not in case_ids
            }
        )
        if unknown:
            raise ConfigError("Milestones reference missing CASE entries", case_ids=unknown)
        return self

    @property
    def cases(self) -> tuple[RegistryEntry, ...]:
        return tuple(entry for entry in self.entries if entry.level is RegistryLevel.CASE)

    @property
    def milestones(self) -> tuple[RegistryEntry, ...]:
        return tuple(entry for entry in self.entries if entry.level is RegistryLevel.MILESTONE)

    @property
    def registry_hash(self) -> str:
        """Stable content hash; creation time is metadata, not event selection."""

        payload = self.model_dump(mode="json", exclude={"created_at_utc"})
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["registry_hash"] = self.registry_hash
        payload["case_count"] = len(self.cases)
        payload["milestone_count"] = len(self.milestones)
        payload["turbines_represented"] = sorted({entry.turbine for entry in self.cases})
        return payload


def load_event_selection_profile(path: Path) -> EventSelectionProfile:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError("Cannot load event-selection profile", path=str(path)) from exc
    return EventSelectionProfile.model_validate(raw)


def _turbine_from_filename(path: Path) -> str:
    match = re.search(r"Status_Kelmarsh_(\d+)_", path.name)
    if match is None:
        raise ConfigError("Cannot identify turbine from status filename", path=str(path))
    return f"Kelmarsh {match.group(1)}"


def _milestone_entry(
    event: AlarmLevelEvent,
    rule: CaseSelectionRule,
    milestone_number: int,
    source_hash: str,
) -> RegistryEntry:
    return RegistryEntry(
        level=RegistryLevel.MILESTONE,
        case_id=rule.case_id,
        milestone_id=f"{rule.case_id}-M{milestone_number:03d}",
        turbine=event.turbine,
        start_utc=event.start_utc.to_pydatetime(),
        end_utc=None if event.end_utc is None else event.end_utc.to_pydatetime(),
        status_codes=(() if event.code is None else (event.code,)),
        exact_status_descriptions=(event.description,),
        maintenance_comment=event.comment,
        event_category=rule.event_category,
        evidence_level=rule.evidence_level,
        confidence=rule.confidence,
        case_role=rule.case_role,
        source_provenance=(
            SourceEvidence(
                source_filename=event.source_filename,
                source_row=event.source_row or 0,
                source_sha256=source_hash,
            ),
        ),
        eligible_for_detection=rule.eligible_for_detection,
        eligible_for_RQ3=rule.eligible_for_RQ3,
        context_only=rule.context_only,
        healthy_reference_exclusion=rule.healthy_reference_exclusion,
        inclusion_rationale=rule.inclusion_rationale,
    )


def _case_entry(rule: CaseSelectionRule, milestones: list[RegistryEntry]) -> RegistryEntry:
    if not milestones:
        raise ConfigError("Frozen case selector matched no status evidence", case_id=rule.case_id)
    ends = [entry.end_utc or entry.start_utc for entry in milestones]
    comments = tuple(
        dict.fromkeys(
            entry.maintenance_comment for entry in milestones if entry.maintenance_comment
        )
    )
    return RegistryEntry(
        level=RegistryLevel.CASE,
        case_id=rule.case_id,
        milestone_id=None,
        turbine=rule.turbine,
        start_utc=min(entry.start_utc for entry in milestones),
        end_utc=max(ends),
        status_codes=tuple(sorted({code for entry in milestones for code in entry.status_codes})),
        exact_status_descriptions=tuple(
            sorted(
                {
                    description
                    for entry in milestones
                    for description in entry.exact_status_descriptions
                }
            )
        ),
        maintenance_comment=" | ".join(comments),
        event_category=rule.event_category,
        evidence_level=rule.evidence_level,
        confidence=rule.confidence,
        case_role=rule.case_role,
        source_provenance=tuple(
            evidence for entry in milestones for evidence in entry.source_provenance
        ),
        eligible_for_detection=rule.eligible_for_detection,
        eligible_for_RQ3=rule.eligible_for_RQ3,
        context_only=rule.context_only,
        healthy_reference_exclusion=rule.healthy_reference_exclusion,
        inclusion_rationale=rule.inclusion_rationale,
    )


def build_event_registry(
    profile: EventSelectionProfile,
    status_paths: tuple[Path, ...],
    *,
    status_skip_lines: int = 9,
    created_at_utc: datetime | None = None,
) -> EventRegistry:
    """Build the frozen registry from status rows, never residual responses."""

    if not status_paths:
        raise ConfigError("No status files supplied for event registry")
    all_events: list[AlarmLevelEvent] = []
    rejected: list[dict[str, str]] = []
    source_hashes: dict[str, str] = {}
    for path in status_paths:
        events, _ = parse_status_csv(
            path,
            turbine=_turbine_from_filename(path),
            skip_lines=status_skip_lines,
            schema_version="2.0.0",
            rejected=rejected,
        )
        all_events.extend(events)
        source_hashes[path.name] = sha256_of_file(path)

    entries: list[RegistryEntry] = []
    for rule in profile.cases:
        selected = sorted(
            (event for event in all_events if rule.matches(event)),
            key=lambda event: event.start_utc,
        )
        milestones = [
            _milestone_entry(
                event,
                rule,
                number,
                source_hashes[event.source_filename],
            )
            for number, event in enumerate(selected, start=1)
        ]
        entries.append(_case_entry(rule, milestones))
        entries.extend(milestones)

    return EventRegistry(
        registry_version=profile.registry_version,
        study_id=profile.study_id,
        created_at_utc=created_at_utc or datetime.now(UTC),
        inclusion_basis=profile.inclusion_basis,
        raw_status_record_count=len(all_events) + len(rejected),
        rejected_status_record_count=len(rejected),
        source_hashes=source_hashes,
        entries=tuple(entries),
    )


def _entry_row(entry: RegistryEntry, registry: EventRegistry) -> dict[str, Any]:
    return {
        "registry_version": registry.registry_version,
        "registry_hash": registry.registry_hash,
        "level": entry.level.value,
        "case_id": entry.case_id,
        "milestone_id": entry.milestone_id or "",
        "turbine": entry.turbine,
        "start_utc": entry.start_utc.isoformat(),
        "end_utc": "" if entry.end_utc is None else entry.end_utc.isoformat(),
        "status_codes": "|".join(entry.status_codes),
        "exact_status_descriptions": "|".join(entry.exact_status_descriptions),
        "maintenance_comment": entry.maintenance_comment,
        "event_category": entry.event_category,
        "evidence_level": entry.evidence_level,
        "confidence": entry.confidence,
        "case_role": entry.case_role,
        "eligible_for_detection": entry.eligible_for_detection,
        "eligible_for_RQ3": entry.eligible_for_RQ3,
        "context_only": entry.context_only,
        "healthy_reference_exclusion": entry.healthy_reference_exclusion,
        "inclusion_rationale": entry.inclusion_rationale,
        "source_provenance": json.dumps(
            [source.model_dump(mode="json") for source in entry.source_provenance],
            sort_keys=True,
        ),
    }


def write_event_registry(registry: EventRegistry, directory: Path) -> tuple[Path, Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "event_registry.json"
    csv_path = directory / "event_registry.csv"
    md_path = directory / "event_registry.md"
    json_path.write_text(json.dumps(registry.as_dict(), indent=2), encoding="utf-8")

    rows = [_entry_row(entry, registry) for entry in registry.entries]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Kelmarsh 2022-2024 event registry",
        "",
        f"Registry version: `{registry.registry_version}`  ",
        f"Registry hash: `{registry.registry_hash}`  ",
        f"Raw status records: {registry.raw_status_record_count:,}  ",
        f"Independent cases: {len(registry.cases)}  ",
        f"Milestones: {len(registry.milestones)}",
        "",
        "| Case | Turbine | Onset (UTC) | Role | Evidence | Milestones |",
        "|---|---|---|---|---|---:|",
    ]
    for case in registry.cases:
        count = sum(1 for item in registry.milestones if item.case_id == case.case_id)
        lines.append(
            f"| {case.case_id} | {case.turbine} | {case.start_utc.isoformat()} | "
            f"{case.case_role} | {case.evidence_level} | {count} |"
        )
    lines.extend(
        [
            "",
            "Cases were selected from status descriptions, codes, comments, timing and "
            "source provenance before residual evaluation. Milestones are not "
            "independent failures.",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, json_path, md_path
