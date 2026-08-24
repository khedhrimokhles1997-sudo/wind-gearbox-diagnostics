"""Pure helpers for the gated final-results audit and methodology freeze."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.data.continuity import TimestampContinuityPolicy


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 of a file without loading it into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Stable JSON representation used for the freeze sidecar hash."""

    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()


def write_hashed_freeze(payload: Mapping[str, Any], path: Path) -> str:
    """Atomically enough for a local audit: write the freeze and its hash sidecar."""

    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    path.write_text(rendered, encoding="utf-8")
    digest = sha256_file(path)
    path.with_suffix(path.suffix + ".sha256").write_text(
        f"{digest}  {path.name}\n", encoding="utf-8"
    )
    return digest


def verify_hashed_freeze(path: Path) -> str:
    """Validate the hard barrier and return the trusted freeze digest."""

    sidecar = path.with_suffix(path.suffix + ".sha256")
    if not path.is_file() or not sidecar.is_file():
        raise RuntimeError("Monitoring barrier closed: freeze or hash sidecar is missing")
    expected = sidecar.read_text(encoding="utf-8").split()[0]
    actual = sha256_file(path)
    if expected != actual:
        raise RuntimeError("Monitoring barrier closed: freeze SHA-256 mismatch")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("pre_results_freeze") != "PASSED":
        raise RuntimeError("Monitoring barrier closed: pre-results freeze did not pass")
    return actual


def contiguous_runs(
    timestamps: pd.Series, policy: TimestampContinuityPolicy
) -> list[dict[str, Any]]:
    """Summarise genuinely contiguous timestamp runs."""

    ordered = (
        pd.Series(pd.to_datetime(timestamps, utc=True)).dropna().sort_values().drop_duplicates()
    )
    if ordered.empty:
        return []
    run_ids = ordered.diff().ne(policy.expected_interval).cumsum()
    rows: list[dict[str, Any]] = []
    for _, run in ordered.groupby(run_ids):
        rows.append(
            {
                "start_utc": run.iloc[0].isoformat(),
                "end_utc": run.iloc[-1].isoformat(),
                "sample_count": len(run),
                "duration_hours_inclusive": float(
                    (run.iloc[-1] - run.iloc[0] + policy.expected_interval) / pd.Timedelta(hours=1)
                ),
            }
        )
    return rows


def expected_samples(start: Any, end: Any, *, interval_minutes: int = 10) -> int:
    """Inclusive number of regular samples in a closed timestamp interval."""

    delta = pd.Timestamp(end) - pd.Timestamp(start)
    return max(int(delta / pd.Timedelta(minutes=interval_minutes)) + 1, 0)


def regression_metrics(actual: pd.Series, prediction: pd.Series) -> dict[str, float | int]:
    """Common RQ1 metrics with missingness made explicit."""

    paired = pd.DataFrame({"actual": actual, "prediction": prediction})
    missing = paired.isna().any(axis=1)
    valid = paired.loc[~missing]
    if valid.empty:
        return {"n": 0, "missing": int(missing.sum()), "rmse": np.nan, "mae": np.nan, "r2": np.nan}
    residual = valid["actual"] - valid["prediction"]
    denominator = ((valid["actual"] - valid["actual"].mean()) ** 2).sum()
    r2 = np.nan if denominator == 0 else 1.0 - float((residual**2).sum() / denominator)
    return {
        "n": len(valid),
        "missing": int(missing.sum()),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": r2,
    }


def residual_metrics(
    frame: pd.DataFrame, *, extreme_absolute: float = 3.0
) -> dict[str, float | int]:
    """Distribution diagnostics used consistently overall and by turbine."""

    raw = pd.to_numeric(frame["raw_residual"], errors="coerce")
    normalized = pd.to_numeric(frame["normalized_residual"], errors="coerce")
    valid = raw.dropna()
    quantiles = valid.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {
        "rows": len(frame),
        "missing_residuals": int(raw.isna().sum()),
        "mean_residual": float(valid.mean()),
        "median_residual": float(valid.median()),
        "mad_residual": float((valid - valid.median()).abs().median()),
        "q01": float(quantiles.loc[0.01]),
        "q05": float(quantiles.loc[0.05]),
        "q25": float(quantiles.loc[0.25]),
        "q50": float(quantiles.loc[0.50]),
        "q75": float(quantiles.loc[0.75]),
        "q95": float(quantiles.loc[0.95]),
        "q99": float(quantiles.loc[0.99]),
        "positive_fraction": float(raw.gt(0).mean()),
        "negative_fraction": float(raw.lt(0).mean()),
        "zero_fraction": float(raw.eq(0).mean()),
        "extreme_normalized_fraction": float(normalized.abs().gt(extreme_absolute).mean()),
    }


def gap_aware_autocorrelation(
    timestamps: pd.Series,
    values: pd.Series,
    lags: Sequence[int],
    policy: TimestampContinuityPolicy,
) -> dict[int, float]:
    """Autocorrelation using only pairs separated by exact SCADA cadence."""

    ordered = pd.DataFrame({"timestamp": pd.to_datetime(timestamps, utc=True), "value": values})
    ordered = ordered.dropna().sort_values("timestamp").reset_index(drop=True)
    result: dict[int, float] = {}
    for lag in lags:
        prior_t = ordered["timestamp"].shift(lag)
        valid = (ordered["timestamp"] - prior_t).eq(policy.expected_interval * lag)
        result[int(lag)] = float(
            ordered.loc[valid, "value"].corr(ordered["value"].shift(lag)[valid])
        )
    return result


def nbm_adequacy_verdict(
    *,
    validation_r2: float,
    xgb_rmse_improvement_fraction: float,
    validation_train_rmse_ratio: float,
    minimum_turbine_r2: float,
    positive_turbines: int,
    extreme_frequency: float,
    rubric: Mapping[str, float | int],
) -> str:
    """Apply the pre-results interpretive rubric without tuning the model."""

    strong = (
        validation_r2 >= float(rubric["strong_validation_r2"])
        and xgb_rmse_improvement_fraction >= float(rubric["strong_xgb_rmse_improvement_fraction"])
        and validation_train_rmse_ratio <= float(rubric["strong_validation_train_rmse_ratio_max"])
        and minimum_turbine_r2 >= float(rubric["strong_minimum_turbine_r2"])
        and extreme_frequency <= float(rubric["strong_extreme_frequency_max"])
    )
    if strong:
        return "STRONG"
    acceptable = (
        validation_r2 >= float(rubric["acceptable_validation_r2"])
        and xgb_rmse_improvement_fraction > 0
        and validation_train_rmse_ratio
        <= float(rubric["acceptable_validation_train_rmse_ratio_max"])
        and positive_turbines >= int(rubric["acceptable_positive_turbines_required"])
    )
    return "ACCEPTABLE_WITH_LIMITATIONS" if acceptable else "WEAK"


def redundancy_verdict(correlation: float, rubric: Mapping[str, float]) -> str:
    """Classify absolute residual correlation using the frozen rubric."""

    value = abs(correlation)
    if value >= rubric["very_high_absolute_correlation"]:
        return "VERY_HIGH"
    if value >= rubric["high_absolute_correlation"]:
        return "HIGH"
    if value >= rubric["moderate_absolute_correlation"]:
        return "MODERATE"
    return "LOW"


def robustness_verdict(labels: Sequence[str]) -> str:
    """Summarise prespecified sensitivity conclusions."""

    if not labels:
        return "UNSTABLE"
    headline = labels[0]
    agreement = sum(label == headline for label in labels) / len(labels)
    if agreement == 1.0:
        return "ROBUST"
    if agreement >= 0.75:
        return "MOSTLY_ROBUST"
    if agreement >= 0.5:
        return "SENSITIVE"
    return "UNSTABLE"
