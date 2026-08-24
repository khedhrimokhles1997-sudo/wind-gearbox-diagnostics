from datetime import UTC, datetime

import pandas as pd

from app.data.reconstruction import SparseRowReconstructionConfig
from app.evaluation.event_registry import EventRegistry
from app.evaluation.signal_feasibility import (
    AUDIT_CHANNELS,
    PRESSURE_CHANNELS,
    PressureVerdict,
    audit_pressure_channels,
    load_audit_signals,
)


def _registry():
    return EventRegistry(
        registry_version="1.0.0",
        study_id="test",
        created_at_utc=datetime(2023, 1, 1, tzinfo=UTC),
        inclusion_basis="status",
        raw_status_record_count=0,
        rejected_status_record_count=0,
        source_hashes={},
        entries=(),
    )


def test_pressure_feasibility_pipeline_reconstructs_and_compares_both_channels(tmp_path):
    path = tmp_path / "Turbine_Data_Kelmarsh_1_test.csv"
    metadata = "\n".join(["# metadata"] * 9)
    rows = pd.DataFrame(
        {
            "# Date and time": ["2023-01-01", "2023-01-01", "2023-01-01 00:10"],
            **{
                channel.replace("°", "�"): (
                    [1.0, None, 1.1] if channel == PRESSURE_CHANNELS[0] else [None, 4.0, 4.1]
                )
                for channel in AUDIT_CHANNELS
            },
            "Power (kW)": [100.0, None, 120.0],
            "Rotor speed (RPM)": [10.0, None, 11.0],
            "Generator RPM (RPM)": [1_000.0, None, 1_100.0],
            "Gear oil temperature (�C)": [50.0, None, 51.0],
            "Rear bearing temperature (�C)": [55.0, None, 56.0],
        }
    )
    path.write_text(metadata + "\n" + rows.to_csv(index=False), encoding="utf-8")
    dataset = load_audit_signals(
        (path,),
        reconstruction=SparseRowReconstructionConfig(chunk_rows=1_000),
    )
    assert len(dataset.frame) == 2
    report = audit_pressure_channels(dataset, _registry())
    assert {item.exact_raw_name for item in report.channels} == set(PRESSURE_CHANNELS)
    assert report.cross_channel_comparison["paired_count"] == 2
    assert report.verdict is PressureVerdict.CONTEXT_ONLY


def test_implausible_pressure_scale_is_not_interpreted():
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-01-01", periods=3, freq="10min", tz="UTC"),
            "turbine_id": "Kelmarsh 1",
            "year": 2023,
            **{channel: [1.0, -400.0, 1257.0] for channel in AUDIT_CHANNELS},
        }
    )
    from app.evaluation.signal_feasibility import SignalAuditDataset

    report = audit_pressure_channels(SignalAuditDataset(frame, ()), _registry())
    assert report.selected_channel == "NONE"
    assert report.verdict is PressureVerdict.NOT_INTERPRETABLE


def test_channel_absent_from_one_export_is_preserved_as_missing(tmp_path):
    path = tmp_path / "Turbine_Data_Kelmarsh_1_missing_aux.csv"
    metadata = "\n".join(["# metadata"] * 9)
    present = [channel for channel in AUDIT_CHANNELS if not channel.startswith("Drive train")]
    rows = pd.DataFrame(
        {
            "# Date and time": ["2023-01-01"],
            **{channel: [1.0] for channel in present},
            "Power (kW)": [100.0],
            "Rotor speed (RPM)": [10.0],
            "Generator RPM (RPM)": [1_000.0],
            "Gear oil temperature (�C)": [50.0],
            "Rear bearing temperature (�C)": [55.0],
        }
    )
    path.write_text(metadata + "\n" + rows.to_csv(index=False), encoding="utf-8")
    dataset = load_audit_signals(
        (path,), reconstruction=SparseRowReconstructionConfig(chunk_rows=1_000)
    )
    assert dataset.frame["Drive train acceleration (mm/ss)"].isna().all()
