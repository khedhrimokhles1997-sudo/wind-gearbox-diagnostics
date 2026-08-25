from __future__ import annotations

import json

import pandas as pd
import pytest

from app.data.continuity import TimestampContinuityPolicy
from app.evaluation.final_audit import (
    contiguous_runs,
    expected_samples,
    nbm_adequacy_verdict,
    redundancy_verdict,
    regression_metrics,
    robustness_verdict,
    verify_hashed_freeze,
    write_hashed_freeze,
)


def test_freeze_hash_barrier_round_trip_and_tamper(tmp_path) -> None:
    path = tmp_path / "final_pre_results_freeze.json"
    digest = write_hashed_freeze({"pre_results_freeze": "PASSED", "value": 1}, path)
    assert verify_hashed_freeze(path) == digest
    path.write_text(json.dumps({"pre_results_freeze": "PASSED", "value": 2}))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        verify_hashed_freeze(path)


def test_freeze_barrier_rejects_failed_status(tmp_path) -> None:
    path = tmp_path / "final_pre_results_freeze.json"
    write_hashed_freeze({"pre_results_freeze": "BLOCKED"}, path)
    with pytest.raises(RuntimeError, match="did not pass"):
        verify_hashed_freeze(path)


def test_contiguous_runs_and_expected_samples() -> None:
    stamps = pd.Series(
        pd.to_datetime(["2023-01-01 00:00Z", "2023-01-01 00:10Z", "2023-01-01 01:00Z"])
    )
    runs = contiguous_runs(stamps, TimestampContinuityPolicy())
    assert [row["sample_count"] for row in runs] == [2, 1]
    assert expected_samples(stamps.iloc[0], stamps.iloc[1]) == 2


def test_regression_and_interpretive_verdict_helpers() -> None:
    metrics = regression_metrics(pd.Series([1.0, 2.0]), pd.Series([1.0, 2.0]))
    assert metrics["rmse"] == 0.0
    rubric = {
        "strong_validation_r2": 0.8,
        "strong_xgb_rmse_improvement_fraction": 0.05,
        "strong_validation_train_rmse_ratio_max": 1.5,
        "strong_minimum_turbine_r2": 0.3,
        "strong_extreme_frequency_max": 0.1,
        "acceptable_validation_r2": 0.5,
        "acceptable_validation_train_rmse_ratio_max": 2.5,
        "acceptable_positive_turbines_required": 4,
    }
    assert (
        nbm_adequacy_verdict(
            validation_r2=0.9,
            xgb_rmse_improvement_fraction=0.1,
            validation_train_rmse_ratio=1.2,
            minimum_turbine_r2=0.5,
            positive_turbines=6,
            extreme_frequency=0.05,
            rubric=rubric,
        )
        == "STRONG"
    )
    assert (
        redundancy_verdict(
            0.8,
            {
                "very_high_absolute_correlation": 0.9,
                "high_absolute_correlation": 0.75,
                "moderate_absolute_correlation": 0.5,
            },
        )
        == "HIGH"
    )
    assert robustness_verdict(["MET", "MET", "MET", "NOT_MET"]) == "MOSTLY_ROBUST"
