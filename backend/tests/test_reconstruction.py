"""V2 sparse-row reconstruction and conflict-quarantine contracts."""

from pathlib import Path

import pytest

from app.core.errors import ProvenanceError
from app.data.reconstruction import (
    CONFLICTING_FIELDS_COLUMN,
    FIELDS_COALESCED_COLUMN,
    RAW_ROW_COUNT_COLUMN,
    SOURCE_ROW_FIRST_COLUMN,
    SOURCE_ROW_LAST_COLUMN,
    SPARSE_COALESCING_COLUMN,
    SparseRowReconstructionConfig,
    reconstruct_sparse_csv,
)


def _source(path: Path, rows: list[str]) -> Path:
    path.write_text("# Date and time,A,B\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


def _reconstruct(path: Path, *, tolerance: float = 0.0, core=("A", "B")):
    return reconstruct_sparse_csv(
        path,
        timestamp_column="Date and time",
        selected_columns=("A", "B"),
        core_columns=core,
        encoding="utf-8",
        skip_lines=0,
        header_comment_prefix="#",
        missing_value_tokens=("NaN",),
        config=SparseRowReconstructionConfig(
            chunk_rows=1_000,
            max_unresolved_core_conflict_fraction=tolerance,
        ),
    )


def test_sparse_rows_are_coalesced_without_source_order_selection(tmp_path: Path):
    source = _source(
        tmp_path / "sparse.csv",
        [
            "2023-01-01 00:00:00,1,NaN",
            "2023-01-01 00:00:00,NaN,2",
            "2023-01-01 00:00:00,1,NaN",
        ],
    )
    result = _reconstruct(source)
    row = result.frame.iloc[0]
    assert row["A"] == 1 and row["B"] == 2
    assert row[RAW_ROW_COUNT_COLUMN] == 3
    assert bool(row[SPARSE_COALESCING_COLUMN]) is False  # no entirely empty selected row
    assert bool(row[FIELDS_COALESCED_COLUMN]) is True
    assert row[SOURCE_ROW_FIRST_COLUMN] == 2
    assert row[SOURCE_ROW_LAST_COLUMN] == 4
    assert result.report.repeated_raw_rows_represented == 2


def test_repeated_identical_non_null_values_are_safe(tmp_path: Path):
    source = _source(
        tmp_path / "identical.csv",
        [
            "2023-01-01 00:00:00,1,2",
            "2023-01-01 00:00:00,1,2",
            "2023-01-01 00:00:00,NaN,NaN",
        ],
    )
    result = _reconstruct(source)
    assert len(result.frame) == 1
    assert bool(result.frame.iloc[0][SPARSE_COALESCING_COLUMN]) is True
    assert result.frame.iloc[0][CONFLICTING_FIELDS_COLUMN] == ""


def test_core_conflict_is_quarantined_when_within_tolerance(tmp_path: Path):
    source = _source(
        tmp_path / "conflict.csv",
        [
            "2023-01-01 00:00:00,1,2",
            "2023-01-01 00:00:00,9,2",
        ],
    )
    result = _reconstruct(source, tolerance=1.0)
    assert result.frame.empty
    assert result.report.unresolved_core_conflicts == 1
    assert result.report.conflict_samples[0]["conflicting_fields"] == "A"


def test_core_conflict_above_tolerance_fails_experiment(tmp_path: Path):
    source = _source(
        tmp_path / "conflict.csv",
        [
            "2023-01-01 00:00:00,1,2",
            "2023-01-01 00:00:00,9,2",
        ],
    )
    with pytest.raises(ProvenanceError, match="exceed reconstruction tolerance"):
        _reconstruct(source, tolerance=0.0)


def test_non_core_conflict_is_retained_and_flagged(tmp_path: Path):
    source = _source(
        tmp_path / "context-conflict.csv",
        [
            "2023-01-01 00:00:00,1,2",
            "2023-01-01 00:00:00,1,8",
        ],
    )
    result = _reconstruct(source, core=("A",))
    assert len(result.frame) == 1
    assert result.frame.iloc[0][CONFLICTING_FIELDS_COLUMN] == "B"
    assert result.report.non_core_conflicts == 1
