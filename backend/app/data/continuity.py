"""One timestamp-continuity rule shared by detection and evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class TimestampContinuityPolicy(BaseModel):
    """Expected SCADA cadence and optional timestamp tolerance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    expected_interval_minutes: int = Field(default=10, ge=1)
    tolerance_seconds: int = Field(default=0, ge=0)

    @property
    def expected_interval(self) -> pd.Timedelta:
        return pd.Timedelta(minutes=self.expected_interval_minutes)

    @property
    def tolerance(self) -> pd.Timedelta:
        return pd.Timedelta(seconds=self.tolerance_seconds)

    def is_contiguous(self, previous: Any, current: Any) -> bool:
        previous_stamp = pd.Timestamp(previous)
        current_stamp = pd.Timestamp(current)
        if pd.isna(previous_stamp) or pd.isna(current_stamp):
            return False
        delta = current_stamp - previous_stamp
        return delta > pd.Timedelta(0) and abs(delta - self.expected_interval) <= self.tolerance


def continuity_breaks(
    timestamps: pd.Series | pd.Index,
    policy: TimestampContinuityPolicy,
) -> np.ndarray:
    """Boolean mask whose true samples begin new temporal segments."""

    stamps = pd.Series(timestamps).reset_index(drop=True)
    breaks = np.zeros(len(stamps), dtype=bool)
    if len(stamps) == 0:
        return breaks
    breaks[0] = True
    for index in range(1, len(stamps)):
        breaks[index] = not policy.is_contiguous(stamps.iloc[index - 1], stamps.iloc[index])
    return breaks
