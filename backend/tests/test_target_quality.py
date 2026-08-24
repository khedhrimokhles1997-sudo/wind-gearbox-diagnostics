"""Auditable target-plausibility reporting."""

import json

import pandas as pd

from app.data.schema import default_schema
from app.data.target_quality import assess_target_quality, write_target_quality_reports


def test_target_quality_groups_by_year_turbine_target_and_reason(tmp_path) -> None:
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2022-01-01", "2022-02-01", "2023-01-01"], utc=True),
            "turbine_id": ["K1", "K1", "K2"],
            "gearbox_oil_temperature": [999.0, -999.0, 50.0],
            "gearbox_bearing_temperature": [60.0, 60.0, 999.0],
        }
    )

    report = assess_target_quality(frame, default_schema())

    assert report.values_nullified == 3
    assert {row["violation_reason"] for row in report.summary} == {
        "below_plausible_minimum",
        "above_plausible_maximum",
    }
    assert report.violations[0]["raw_value"] == 999.0

    csv_path, json_path = write_target_quality_reports(report, tmp_path)
    assert len(pd.read_csv(csv_path)) == 3
    assert json.loads(json_path.read_text(encoding="utf-8"))["values_nullified"] == 3
