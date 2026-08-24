"""Thermal-target plausibility assessment and auditable report export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from app.data.schema import CanonicalSchema, VariableRole


@dataclass(frozen=True)
class TargetQualityReport:
    summary: tuple[dict[str, Any], ...]
    violations: tuple[dict[str, Any], ...]

    @property
    def values_nullified(self) -> int:
        return len(self.violations)

    def as_dict(self) -> dict[str, Any]:
        return {
            "values_nullified": self.values_nullified,
            "summary": list(self.summary),
            # The original impossible observation is retained here with its
            # canonical timestamp and turbine; raw source files remain hashed
            # and immutable in the normal provenance chain.
            "violations": list(self.violations),
        }


def assess_target_quality(frame: pd.DataFrame, schema: CanonicalSchema) -> TargetQualityReport:
    timestamp_column = schema.timestamp_name
    turbine_column = schema.turbine_id_name
    summaries: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []

    for variable in schema.by_role(VariableRole.TARGET):
        if variable.name not in frame.columns or variable.plausible_range is None:
            continue
        low, high = variable.plausible_range
        values = pd.to_numeric(frame[variable.name], errors="coerce")
        masks = {
            "below_plausible_minimum": values < low,
            "above_plausible_maximum": values > high,
        }
        for reason, mask in masks.items():
            affected = frame.loc[mask, [timestamp_column, turbine_column]].copy()
            if affected.empty:
                continue
            affected["raw_value"] = values.loc[mask].astype(float)
            affected["year"] = pd.to_datetime(affected[timestamp_column], utc=True).dt.year
            affected["target"] = variable.name
            affected["reason"] = reason
            affected["plausible_minimum"] = low
            affected["plausible_maximum"] = high
            for _, row in affected.iterrows():
                violations.append(
                    {
                        "timestamp_utc": pd.Timestamp(row[timestamp_column]).isoformat(),
                        "turbine": str(row[turbine_column]),
                        "year": int(row["year"]),
                        "target": variable.name,
                        "raw_value": float(row["raw_value"]),
                        "reason": reason,
                        "plausible_minimum": low,
                        "plausible_maximum": high,
                    }
                )
            grouped = affected.groupby(["year", turbine_column], observed=True)
            for (year, turbine), group in grouped:
                summaries.append(
                    {
                        "year": int(str(year)),
                        "turbine": str(turbine),
                        "target": variable.name,
                        "violation_reason": reason,
                        "count": len(group),
                        "minimum_observed": float(group["raw_value"].min()),
                        "maximum_observed": float(group["raw_value"].max()),
                        "plausible_minimum": low,
                        "plausible_maximum": high,
                    }
                )
    return TargetQualityReport(
        summary=tuple(
            sorted(
                summaries,
                key=lambda row: (
                    row["year"],
                    row["turbine"],
                    row["target"],
                    row["violation_reason"],
                ),
            )
        ),
        violations=tuple(
            sorted(
                violations,
                key=lambda row: (row["timestamp_utc"], row["turbine"], row["target"]),
            )
        ),
    )


def write_target_quality_reports(report: TargetQualityReport, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    csv_path = directory / "target_quality_report.csv"
    json_path = directory / "target_quality_report.json"
    columns = [
        "year",
        "turbine",
        "target",
        "violation_reason",
        "count",
        "minimum_observed",
        "maximum_observed",
        "plausible_minimum",
        "plausible_maximum",
    ]
    pd.DataFrame(report.summary, columns=columns).to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(report.as_dict(), indent=2), encoding="utf-8")
    return csv_path, json_path
