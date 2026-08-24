"""Canonical, gap-aware directional alarm-episode extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.core.errors import ConfigError
from app.data.continuity import TimestampContinuityPolicy
from app.residuals.ewma import DetectionSeries, EwmaSeries


@dataclass(frozen=True)
class AlarmEpisode:
    turbine: str
    target_or_strategy: str
    direction: int
    episode_start: pd.Timestamp
    episode_end: pd.Timestamp
    sample_count: int
    duration_minutes: float
    maximum_ewma: float | None
    mean_ewma: float | None
    persistence_qualified: bool
    gap_terminated: bool
    direction_terminated: bool

    @property
    def classification(self) -> str:
        return "sustained" if self.persistence_qualified else "isolated_excursion"

    def as_dict(self) -> dict[str, Any]:
        return {
            "turbine": self.turbine,
            "target/strategy": self.target_or_strategy,
            "direction": self.direction,
            "episode_start": self.episode_start.isoformat(),
            "episode_end": self.episode_end.isoformat(),
            "sample_count": self.sample_count,
            "duration_minutes": self.duration_minutes,
            "maximum_EWMA": self.maximum_ewma,
            "mean_EWMA": self.mean_ewma,
            "persistence_qualified": self.persistence_qualified,
            "gap_terminated": self.gap_terminated,
            "direction_terminated": self.direction_terminated,
            "classification": self.classification,
        }


def extract_state_episodes(
    *,
    turbine: str,
    target_or_strategy: str,
    timestamps: pd.Series | pd.Index,
    states: pd.Series | np.ndarray,
    ewma_values: pd.Series | np.ndarray | None = None,
    min_samples: int = 3,
    continuity: TimestampContinuityPolicy | None = None,
) -> list[AlarmEpisode]:
    """Split non-zero states on normal points, gaps and direction changes."""

    if min_samples < 2:
        raise ConfigError(
            "Persistence requires min_samples >= 2; isolated samples do not qualify (ADR-017)",
            min_samples=min_samples,
        )
    policy = continuity or TimestampContinuityPolicy()
    stamps = pd.Series(timestamps).reset_index(drop=True)
    state_values = pd.Series(states).reset_index(drop=True).to_numpy(dtype=int)
    if len(stamps) != len(state_values):
        raise ConfigError("Episode timestamps and states are misaligned")
    continuous_values: np.ndarray | None = None
    if ewma_values is not None:
        continuous_values = pd.Series(ewma_values).reset_index(drop=True).to_numpy(dtype=float)
        if len(continuous_values) != len(state_values):
            raise ConfigError("Episode states and EWMA values are misaligned")

    episodes: list[AlarmEpisode] = []
    start: int | None = None
    direction = 0

    def close(end: int, *, gap: bool = False, reversal: bool = False) -> None:
        nonlocal start, direction
        if start is None:
            return
        count = end - start + 1
        values = None if continuous_values is None else continuous_values[start : end + 1]
        maximum: float | None = None
        mean: float | None = None
        if values is not None and not np.isnan(values).all():
            valid = values[~np.isnan(values)]
            maximum = float(valid[np.argmax(np.abs(valid))])
            mean = float(np.mean(valid))
        episodes.append(
            AlarmEpisode(
                turbine=turbine,
                target_or_strategy=target_or_strategy,
                direction=direction,
                episode_start=pd.Timestamp(stamps.iloc[start]),
                episode_end=pd.Timestamp(stamps.iloc[end]),
                sample_count=count,
                duration_minutes=float(count * policy.expected_interval_minutes),
                maximum_ewma=maximum,
                mean_ewma=mean,
                persistence_qualified=count >= min_samples,
                gap_terminated=gap,
                direction_terminated=reversal,
            )
        )
        start = None
        direction = 0

    for index, state in enumerate(state_values):
        if start is not None and not policy.is_contiguous(
            stamps.iloc[index - 1], stamps.iloc[index]
        ):
            close(index - 1, gap=True)
        if state == 0:
            close(index - 1)
            continue
        if start is None:
            start = index
            direction = int(state)
            continue
        if state != direction:
            close(index - 1, reversal=True)
            start = index
            direction = int(state)
    close(len(state_values) - 1)
    return episodes


def extract_alarm_episodes(
    detections: list[DetectionSeries],
    *,
    ewma: list[EwmaSeries] | None = None,
    min_samples: int = 3,
    continuity: TimestampContinuityPolicy | None = None,
) -> list[AlarmEpisode]:
    """Extract episodes for per-target streams through the canonical engine."""

    ewma_by_key = {} if ewma is None else {(item.turbine, item.target): item for item in ewma}
    episodes: list[AlarmEpisode] = []
    for stream in detections:
        values = None
        if ewma is not None:
            matching = ewma_by_key.get((stream.turbine, stream.target))
            if matching is None:
                raise ConfigError(
                    "Detection stream lacks matching EWMA values",
                    turbine=stream.turbine,
                    target=stream.target,
                )
            if (
                not pd.Series(stream.timestamps)
                .reset_index(drop=True)
                .equals(pd.Series(matching.timestamps).reset_index(drop=True))
            ):
                raise ConfigError("Detection and EWMA timestamps are misaligned")
            values = matching.values
        episodes.extend(
            extract_state_episodes(
                turbine=stream.turbine,
                target_or_strategy=stream.target,
                timestamps=stream.timestamps,
                states=stream.states,
                ewma_values=values,
                min_samples=min_samples,
                continuity=continuity,
            )
        )
    return sorted(
        episodes,
        key=lambda item: (item.turbine, item.target_or_strategy, item.episode_start),
    )


def extract_flag_episodes(
    flags: pd.Series,
    *,
    turbine: str,
    strategy: str,
    min_samples: int = 3,
    continuity: TimestampContinuityPolicy | None = None,
) -> list[AlarmEpisode]:
    """Boolean strategy alarms through the same directional episode engine."""

    return extract_state_episodes(
        turbine=turbine,
        target_or_strategy=strategy,
        timestamps=flags.index,
        states=flags.astype(int),
        min_samples=min_samples,
        continuity=continuity,
    )
