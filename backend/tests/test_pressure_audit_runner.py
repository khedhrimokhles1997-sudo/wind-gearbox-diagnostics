import sys
from pathlib import Path

import pandas as pd

from app.evaluation.events import AlarmLevelEvent, EventType, StatusValue

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_pressure_sign_semantics_audit as runner  # noqa: E402


def test_status_annotation_compares_utc_timestamps_as_nanoseconds(monkeypatch):
    event = AlarmLevelEvent(
        turbine="Kelmarsh 1",
        start_utc=pd.Timestamp("2022-01-01 00:10", tz="UTC"),
        end_utc=pd.Timestamp("2022-01-01 00:20", tz="UTC"),
        event_type=EventType.ALARM,
        code="1",
        description="test",
        status=StatusValue.STOP,
    )
    monkeypatch.setattr(
        runner,
        "parse_status_csv",
        lambda *args, **kwargs: ([event], object()),
    )
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2022-01-01", periods=4, freq="10min", tz="UTC"),
            "turbine_id": "Kelmarsh 1",
            "active_power": [100.0, 100.0, 0.0, 100.0],
        }
    )
    annotated, summary = runner._annotate_status(
        frame,
        (Path("Status_Kelmarsh_1_2022.csv"),),
    )
    assert annotated["stop_warning_active"].tolist() == [False, True, True, False]
    assert annotated["operating_status_state"].tolist() == [
        "OPERATING",
        "STOP_WARNING",
        "STOP_WARNING",
        "OPERATING",
    ]
    assert summary["scada_rows_overlapping_stop_or_warning"] == 2
