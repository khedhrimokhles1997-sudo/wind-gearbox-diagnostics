"""Chunked reconstruction of repeated sparse SCADA timestamp rows.

The 2023-2024 Greenbyte exports contain many physical CSV rows for one
``turbine + timestamp`` observation.  The rows are frequently sparse, so
ordinary duplicate removal is both scientifically unsafe and memory hungry.
This module coalesces only uniquely supported non-null field values and
quarantines timestamps carrying conflicting core modelling values.

Raw files remain read-only.  Source hashes are still captured by the normal
ingestion provenance chain; the columns prefixed ``__reconstruction_`` carry
row-level reconstruction provenance into the canonical dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from app.core.errors import ProvenanceError, SchemaError

RECONSTRUCTION_PREFIX = "__reconstruction_"
SOURCE_FILE_COLUMN = f"{RECONSTRUCTION_PREFIX}source_file"
RAW_ROW_COUNT_COLUMN = f"{RECONSTRUCTION_PREFIX}raw_row_count"
SOURCE_ROW_FIRST_COLUMN = f"{RECONSTRUCTION_PREFIX}source_row_first"
SOURCE_ROW_LAST_COLUMN = f"{RECONSTRUCTION_PREFIX}source_row_last"
SPARSE_COALESCING_COLUMN = f"{RECONSTRUCTION_PREFIX}sparse_rows_coalesced"
FIELDS_COALESCED_COLUMN = f"{RECONSTRUCTION_PREFIX}fields_coalesced_across_rows"
CONFLICT_COLUMN = f"{RECONSTRUCTION_PREFIX}conflict"
CONFLICTING_FIELDS_COLUMN = f"{RECONSTRUCTION_PREFIX}conflicting_fields"


class SparseRowReconstructionConfig(BaseModel):
    """Versioned, serializable reconstruction policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    chunk_rows: int = Field(default=100_000, ge=1_000)
    max_unresolved_core_conflict_fraction: float = Field(default=0.001, ge=0.0, le=1.0)
    fail_when_tolerance_exceeded: bool = True


@dataclass(frozen=True)
class FileReconstructionReport:
    source_file: str
    raw_rows: int
    canonical_timestamps_before_quarantine: int
    canonical_timestamps_after_quarantine: int
    repeated_raw_rows_represented: int
    repeated_timestamp_groups: int
    sparse_row_groups: int
    fields_coalesced_groups: int
    unresolved_core_conflicts: int
    non_core_conflicts: int
    unresolved_core_conflict_fraction: float
    conflict_samples: tuple[dict[str, Any], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_file": self.source_file,
            "raw_rows": self.raw_rows,
            "canonical_timestamps_before_quarantine": self.canonical_timestamps_before_quarantine,
            "canonical_timestamps_after_quarantine": self.canonical_timestamps_after_quarantine,
            "repeated_raw_rows_represented": self.repeated_raw_rows_represented,
            "repeated_timestamp_groups": self.repeated_timestamp_groups,
            "sparse_row_groups": self.sparse_row_groups,
            "fields_coalesced_groups": self.fields_coalesced_groups,
            "unresolved_core_conflicts": self.unresolved_core_conflicts,
            "non_core_conflicts": self.non_core_conflicts,
            "unresolved_core_conflict_fraction": self.unresolved_core_conflict_fraction,
            "conflict_samples": list(self.conflict_samples),
        }


@dataclass(frozen=True)
class ReconstructionReport:
    policy: dict[str, Any]
    files: tuple[FileReconstructionReport, ...]

    @property
    def raw_rows(self) -> int:
        return sum(item.raw_rows for item in self.files)

    @property
    def canonical_rows(self) -> int:
        return sum(item.canonical_timestamps_after_quarantine for item in self.files)

    @property
    def unresolved_core_conflicts(self) -> int:
        return sum(item.unresolved_core_conflicts for item in self.files)

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy": dict(self.policy),
            "raw_rows": self.raw_rows,
            "canonical_rows": self.canonical_rows,
            "unresolved_core_conflicts": self.unresolved_core_conflicts,
            "files": [item.as_dict() for item in self.files],
        }


@dataclass(frozen=True)
class ReconstructedFrame:
    frame: pd.DataFrame
    report: FileReconstructionReport


def _partial_summary(
    chunk: pd.DataFrame,
    *,
    timestamp_column: str,
    selected_columns: tuple[str, ...],
    source_row_offset: int,
) -> pd.DataFrame:
    """Reduce one chunk without discarding cross-chunk conflict evidence."""

    working = chunk.copy()
    working["__source_row__"] = working.index.to_numpy(dtype=int) + source_row_offset
    non_null_per_row = working[list(selected_columns)].notna().sum(axis=1)
    working["__selected_non_null__"] = non_null_per_row
    working["__all_selected_null__"] = non_null_per_row.eq(0).astype(int)
    grouped = working.groupby(timestamp_column, sort=False, dropna=False, observed=True)

    summary = pd.DataFrame(index=grouped.size().index)
    summary[RAW_ROW_COUNT_COLUMN] = grouped.size().astype(int)
    summary[SOURCE_ROW_FIRST_COLUMN] = grouped["__source_row__"].min().astype(int)
    summary[SOURCE_ROW_LAST_COLUMN] = grouped["__source_row__"].max().astype(int)
    summary["__max_selected_non_null__"] = grouped["__selected_non_null__"].max().astype(int)
    summary["__all_selected_null_rows__"] = grouped["__all_selected_null__"].sum().astype(int)

    for column in selected_columns:
        summary[f"{column}__value"] = grouped[column].first()
        summary[f"{column}__conflict"] = grouped[column].nunique(dropna=True).gt(1)
    return summary.reset_index()


def _combine_partials(
    partials: list[pd.DataFrame],
    *,
    timestamp_column: str,
    selected_columns: tuple[str, ...],
) -> pd.DataFrame:
    combined = pd.concat(partials, ignore_index=True)
    grouped = combined.groupby(timestamp_column, sort=False, dropna=False, observed=True)
    final = pd.DataFrame(index=grouped.size().index)
    final[RAW_ROW_COUNT_COLUMN] = grouped[RAW_ROW_COUNT_COLUMN].sum().astype(int)
    final[SOURCE_ROW_FIRST_COLUMN] = grouped[SOURCE_ROW_FIRST_COLUMN].min().astype(int)
    final[SOURCE_ROW_LAST_COLUMN] = grouped[SOURCE_ROW_LAST_COLUMN].max().astype(int)
    final["__max_selected_non_null__"] = grouped["__max_selected_non_null__"].max().astype(int)
    final["__all_selected_null_rows__"] = grouped["__all_selected_null_rows__"].sum().astype(int)

    conflict_masks: dict[str, pd.Series] = {}
    for column in selected_columns:
        value_column = f"{column}__value"
        conflict_column = f"{column}__conflict"
        final[column] = grouped[value_column].first()
        across_chunks = grouped[value_column].nunique(dropna=True).gt(1)
        within_chunks = grouped[conflict_column].any()
        conflict_masks[column] = across_chunks | within_chunks

    final[CONFLICTING_FIELDS_COLUMN] = [
        "|".join(column for column in selected_columns if bool(conflict_masks[column].loc[index]))
        for index in final.index
    ]
    final[CONFLICT_COLUMN] = final[CONFLICTING_FIELDS_COLUMN].ne("")
    final[SPARSE_COALESCING_COLUMN] = final[RAW_ROW_COUNT_COLUMN].gt(1) & final[
        "__all_selected_null_rows__"
    ].gt(0)
    canonical_non_null = final[list(selected_columns)].notna().sum(axis=1)
    final[FIELDS_COALESCED_COLUMN] = canonical_non_null.gt(final["__max_selected_non_null__"])
    return final.drop(
        columns=["__max_selected_non_null__", "__all_selected_null_rows__"]
    ).reset_index()


def reconstruct_sparse_csv(
    path: Path,
    *,
    timestamp_column: str,
    selected_columns: tuple[str, ...],
    core_columns: tuple[str, ...],
    encoding: str,
    skip_lines: int,
    header_comment_prefix: str | None,
    missing_value_tokens: tuple[str, ...],
    config: SparseRowReconstructionConfig,
) -> ReconstructedFrame:
    """Return one canonical raw row per timestamp plus an audit report.

    A selected field is retained only when its non-null values have one unique
    value. Conflicts in core columns quarantine the whole timestamp. Conflicts
    are never resolved by source order.
    """

    usecols = (timestamp_column, *selected_columns)
    wanted = set(usecols)

    def _selected_header(raw_name: str) -> bool:
        cleaned = (
            str(raw_name).removeprefix(header_comment_prefix).lstrip()
            if header_comment_prefix
            else str(raw_name)
        )
        return cleaned in wanted

    read_kwargs: dict[str, Any] = {
        "encoding": encoding,
        "low_memory": False,
        "na_values": list(missing_value_tokens),
        "skiprows": skip_lines,
        "usecols": _selected_header,
        "chunksize": config.chunk_rows,
    }
    try:
        reader = pd.read_csv(path, header=0, **read_kwargs)
    except (OSError, ValueError) as exc:
        raise SchemaError(
            "Cannot open SCADA file for sparse-row reconstruction", path=str(path)
        ) from exc

    partials: list[pd.DataFrame] = []
    raw_rows = 0
    for chunk in reader:
        if header_comment_prefix:
            first = str(chunk.columns[0])
            clean = first.removeprefix(header_comment_prefix).lstrip()
            if clean != first:
                chunk = chunk.rename(columns={first: clean})
        missing = [column for column in usecols if column not in chunk.columns]
        if missing:
            raise SchemaError(
                "Sparse reconstruction input lacks selected columns",
                path=str(path),
                missing=missing,
            )
        raw_rows += len(chunk)
        partials.append(
            _partial_summary(
                chunk,
                timestamp_column=timestamp_column,
                selected_columns=selected_columns,
                source_row_offset=skip_lines + 2,
            )
        )
    if not partials:
        raise SchemaError("Sparse reconstruction input is empty", path=str(path))

    reconstructed = _combine_partials(
        partials,
        timestamp_column=timestamp_column,
        selected_columns=selected_columns,
    )
    conflicting = reconstructed[CONFLICTING_FIELDS_COLUMN].str.split("|")
    core_set = set(core_columns)
    core_conflict = conflicting.map(lambda fields: bool(core_set.intersection(fields)))
    any_conflict = reconstructed[CONFLICT_COLUMN]
    before = len(reconstructed)
    n_core_conflicts = int(core_conflict.sum())
    fraction = n_core_conflicts / before if before else 0.0

    samples = tuple(
        {
            "timestamp": str(row[timestamp_column]),
            "conflicting_fields": str(row[CONFLICTING_FIELDS_COLUMN]),
            "source_row_first": int(row[SOURCE_ROW_FIRST_COLUMN]),
            "source_row_last": int(row[SOURCE_ROW_LAST_COLUMN]),
        }
        for _, row in reconstructed.loc[any_conflict].head(20).iterrows()
    )
    if (
        config.fail_when_tolerance_exceeded
        and fraction > config.max_unresolved_core_conflict_fraction
    ):
        raise ProvenanceError(
            "Unresolved core-signal conflicts exceed reconstruction tolerance",
            path=str(path),
            conflicts=n_core_conflicts,
            canonical_timestamps=before,
            conflict_fraction=fraction,
            tolerance=config.max_unresolved_core_conflict_fraction,
            samples=list(samples),
        )

    reconstructed = reconstructed.loc[~core_conflict].copy()
    reconstructed[SOURCE_FILE_COLUMN] = path.name
    report = FileReconstructionReport(
        source_file=path.name,
        raw_rows=raw_rows,
        canonical_timestamps_before_quarantine=before,
        canonical_timestamps_after_quarantine=len(reconstructed),
        repeated_raw_rows_represented=max(raw_rows - before, 0),
        repeated_timestamp_groups=int(reconstructed[RAW_ROW_COUNT_COLUMN].gt(1).sum()),
        sparse_row_groups=int(reconstructed[SPARSE_COALESCING_COLUMN].sum()),
        fields_coalesced_groups=int(reconstructed[FIELDS_COALESCED_COLUMN].sum()),
        unresolved_core_conflicts=n_core_conflicts,
        non_core_conflicts=int((any_conflict & ~core_conflict).sum()),
        unresolved_core_conflict_fraction=fraction,
        conflict_samples=samples,
    )
    return ReconstructedFrame(frame=reconstructed, report=report)


def combine_reconstruction_reports(
    config: SparseRowReconstructionConfig,
    reports: list[FileReconstructionReport],
) -> ReconstructionReport:
    return ReconstructionReport(policy=config.model_dump(mode="json"), files=tuple(reports))
