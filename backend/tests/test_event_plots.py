from datetime import UTC, datetime

import pandas as pd

from app.detection.episodes import AlarmEpisode
from app.evaluation.event_plots import write_multi_event_figures
from app.evaluation.event_registry import (
    EventRegistry,
    RegistryEntry,
    RegistryLevel,
    SourceEvidence,
)
from app.residuals.ewma import ControlLimitSpec, EwmaSeries


def _entry(level, milestone_id=None):
    return RegistryEntry(
        level=level,
        case_id="CORE-1",
        milestone_id=milestone_id,
        turbine="Kelmarsh 4",
        start_utc=datetime(2023, 2, 17, tzinfo=UTC),
        end_utc=datetime(2023, 2, 18, tzinfo=UTC),
        status_codes=("1922",),
        exact_status_descriptions=("Gearbox inspection",),
        maintenance_comment="gearbox exchange",
        event_category="gearbox",
        evidence_level="maintenance_corroborated_status",
        confidence="high",
        case_role="core_rq3",
        source_provenance=(
            SourceEvidence(source_filename="status.csv", source_row=1, source_sha256="a"),
        ),
        eligible_for_detection=True,
        eligible_for_RQ3=True,
        context_only=False,
        healthy_reference_exclusion=True,
        inclusion_rationale="status evidence",
    )


def test_core_case_figure_contains_residual_ewma_episode_and_milestone_layers(tmp_path):
    registry = EventRegistry(
        registry_version="1.0.0",
        study_id="test",
        created_at_utc=datetime(2023, 1, 1, tzinfo=UTC),
        inclusion_basis="status",
        raw_status_record_count=1,
        rejected_status_record_count=0,
        source_hashes={"status.csv": "a"},
        entries=(
            _entry(RegistryLevel.CASE),
            _entry(RegistryLevel.MILESTONE, "CORE-1-M001"),
        ),
    )
    stamps = pd.Series(pd.date_range("2023-02-16", periods=12, freq="10min", tz="UTC"))
    residuals = pd.DataFrame(
        {
            "timestamp": list(stamps) * 2,
            "turbine_id": "Kelmarsh 4",
            "target": ["gearbox_oil_temperature"] * len(stamps)
            + ["gearbox_bearing_temperature"] * len(stamps),
            "normalized_residual": list(range(len(stamps))) * 2,
        }
    )
    streams = tuple(
        EwmaSeries(
            turbine="Kelmarsh 4",
            target=target,
            timestamps=stamps,
            values=pd.Series([0.3] * len(stamps)),
            upper=pd.Series([0.2] * len(stamps)),
            lower=pd.Series([-0.2] * len(stamps)),
            lam=0.2,
            spec=ControlLimitSpec(),
        )
        for target in ("gearbox_oil_temperature", "gearbox_bearing_temperature")
    )
    episode = AlarmEpisode(
        turbine="Kelmarsh 4",
        target_or_strategy="gearbox_oil_temperature",
        direction=1,
        episode_start=stamps.iloc[0],
        episode_end=stamps.iloc[2],
        sample_count=3,
        duration_minutes=30.0,
        maximum_ewma=0.3,
        mean_ewma=0.3,
        persistence_qualified=True,
        gap_terminated=False,
        direction_terminated=False,
    )
    paths = write_multi_event_figures(registry, residuals, streams, [episode], tmp_path)
    assert len(paths) == 1
    assert paths[0].is_file()
    assert paths[0].stat().st_size > 10_000
