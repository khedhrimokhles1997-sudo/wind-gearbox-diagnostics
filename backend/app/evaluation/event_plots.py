"""Multi-event diagnostic figures using the canonical V2 artifacts."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from app.data.schema import GEARBOX_BEARING_TEMPERATURE, GEARBOX_OIL_TEMPERATURE
from app.detection.episodes import AlarmEpisode
from app.evaluation.event_registry import EventRegistry, RegistryEntry
from app.residuals.ewma import EwmaSeries

OIL_TARGET = GEARBOX_OIL_TEMPERATURE
BEARING_TARGET = GEARBOX_BEARING_TEMPERATURE


def _utc(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _window(case: RegistryEntry) -> tuple[pd.Timestamp, pd.Timestamp]:
    onset = _utc(case.start_utc)
    end = _utc(case.end_utc or case.start_utc)
    return onset - pd.Timedelta(days=30), end + pd.Timedelta(days=7)


def _stream(streams: tuple[EwmaSeries, ...], turbine: str, target: str) -> EwmaSeries | None:
    return next(
        (item for item in streams if item.turbine == turbine and item.target == target),
        None,
    )


def _milestone_label(entry: RegistryEntry) -> str:
    description = (
        entry.exact_status_descriptions[0] if entry.exact_status_descriptions else "status"
    )
    return description[:45]


def _plot_case(
    case: RegistryEntry,
    registry: EventRegistry,
    residuals: pd.DataFrame,
    ewma_streams: tuple[EwmaSeries, ...],
    episodes: list[AlarmEpisode],
    path: Path,
) -> None:
    lower, upper = _window(case)
    milestones = [item for item in registry.milestones if item.case_id == case.case_id]
    case_residuals = residuals.loc[
        (residuals["turbine_id"] == case.turbine)
        & pd.to_datetime(residuals["timestamp"], utc=True).between(lower, upper)
    ]
    figure, axes = plt.subplots(5, 1, figsize=(16, 13), sharex=True)
    timeline, oil_residual, bearing_residual, oil_ewma, bearing_ewma = axes

    timeline.scatter(
        [_utc(item.start_utc) for item in milestones],
        [1] * len(milestones),
        marker="|",
        s=250,
        color="black",
    )
    for index, milestone in enumerate(milestones):
        timeline.annotate(
            _milestone_label(milestone),
            (_utc(milestone.start_utc), 1),
            xytext=(0, 10 + 13 * (index % 3)),
            textcoords="offset points",
            rotation=30,
            fontsize=7,
        )
    timeline.set_ylim(0.8, 1.45)
    timeline.set_yticks([])
    timeline.set_ylabel("Status timeline")

    target_axes = {
        OIL_TARGET: (oil_residual, oil_ewma, "Oil"),
        BEARING_TARGET: (bearing_residual, bearing_ewma, "Rear bearing"),
    }
    for target, (residual_axis, ewma_axis, label) in target_axes.items():
        target_frame = case_residuals.loc[case_residuals["target"] == target]
        residual_axis.plot(
            target_frame["timestamp"],
            target_frame["normalized_residual"],
            linewidth=0.55,
            color="tab:blue",
        )
        residual_axis.axhline(0, color="grey", linewidth=0.6)
        residual_axis.set_ylabel(f"{label}\nnormalised residual")
        stream = _stream(ewma_streams, case.turbine, target)
        if stream is not None:
            stamps = pd.to_datetime(stream.timestamps, utc=True)
            mask = (stamps >= lower) & (stamps <= upper)
            ewma_axis.plot(stamps[mask], stream.values.loc[mask], linewidth=0.8)
            ewma_axis.plot(stamps[mask], stream.upper.loc[mask], "r--", linewidth=0.7)
            ewma_axis.plot(stamps[mask], stream.lower.loc[mask], "r--", linewidth=0.7)
        for episode in episodes:
            if (
                episode.persistence_qualified
                and episode.turbine == case.turbine
                and episode.target_or_strategy == target
                and lower <= _utc(episode.episode_start) <= upper
            ):
                ewma_axis.axvspan(
                    _utc(episode.episode_start),
                    _utc(episode.episode_end),
                    alpha=0.16,
                    color="tab:orange",
                )
        ewma_axis.set_ylabel(f"{label}\nEWMA")

    onset = _utc(case.start_utc)
    for axis in axes:
        axis.axvline(onset, color="purple", linestyle=":", linewidth=1.2)
        axis.grid(alpha=0.15)
    bearing_ewma.set_xlabel("UTC (purple dotted line = registered event onset)")
    figure.suptitle(
        f"{case.case_id}: retrospective thermal response and registered milestones\n"
        "Temporal alignment is not evidence of causation; milestones form one case history.",
        fontsize=12,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path, dpi=160)
    plt.close(figure)


def write_multi_event_figures(
    registry: EventRegistry,
    residuals: pd.DataFrame,
    ewma_streams: tuple[EwmaSeries, ...],
    episodes: list[AlarmEpisode],
    directory: Path,
    *,
    include_secondary_detection: bool = False,
) -> tuple[Path, ...]:
    """Write consistent figures for core cases and, when locked, all eligible cases."""

    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for case in registry.cases:
        selected = (
            case.eligible_for_detection
            if include_secondary_detection
            else (case.case_role == "core_rq3")
        )
        if not selected:
            continue
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", case.case_id)
        path = directory / f"{safe_id}_thermal_timeline.png"
        _plot_case(case, registry, residuals, ewma_streams, episodes, path)
        paths.append(path)
    return tuple(paths)
