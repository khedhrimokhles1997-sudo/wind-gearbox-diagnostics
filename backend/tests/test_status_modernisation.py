"""2022-2024 status parsing contract."""

from pathlib import Path

import pandas as pd

from app.evaluation.events import StatusValue, parse_status_csv, parse_status_frame


def _status_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Timestamp start": ["2023-02-17 08:00:00"],
            "Timestamp end": ["2023-02-17 09:00:00"],
            "Status": ["Curtailment"],
            "Code": ["9001"],
            "Message": ["Operational restriction"],
            "Comment": ["SGRE attendance; inspect gearbox"],
            "Service contract category": ["Maintenance"],
            "IEC category": ["Other"],
            "Global contract category": ["Custom stop"],
            "Custom contract category": ["Inspection"],
        }
    )


def test_curtailment_is_supported_without_failure_interpretation() -> None:
    event = parse_status_frame(_status_frame(), turbine="Kelmarsh 4")[0]
    assert event.status is StatusValue.CURTAILMENT
    assert event.description == "Operational restriction"
    assert event.event_type.value == "alarm"


def test_comment_categories_and_row_provenance_are_preserved(tmp_path: Path) -> None:
    path = tmp_path / "Status_Kelmarsh_4_2023.csv"
    _status_frame().to_csv(path, index=False)

    events, provenance = parse_status_csv(path, turbine="Kelmarsh 4")
    event = events[0]

    assert event.comment == "SGRE attendance; inspect gearbox"
    assert event.service_contract_category == "Maintenance"
    assert event.iec_category == "Other"
    assert event.global_contract_category == "Custom stop"
    assert event.custom_contract_category == "Inspection"
    assert event.source_filename == path.name
    assert event.source_row == 2
    assert provenance.source_filename == path.name
