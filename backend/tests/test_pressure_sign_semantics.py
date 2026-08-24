import pandas as pd
import pytest

from app.core.config import TuningConfig
from app.core.errors import ConfigError
from app.data.continuity import TimestampContinuityPolicy
from app.data.schema import (
    ACTIVE_POWER,
    AMBIENT_TEMPERATURE,
    GENERATOR_SPEED,
    NACELLE_TEMPERATURE,
    PITCH_ANGLE,
    ROTOR_SPEED,
    WIND_SPEED,
)
from app.evaluation.pressure_sign_semantics import (
    PressureRepresentation,
    RepresentationModelResult,
    RepresentationVerdict,
    add_chronology,
    decide_representation,
    derive_representations,
    fit_pressure_models,
    freeze_decisions,
    negative_runs,
    negative_state_summary,
    operating_manifolds,
    operating_relationships,
    pressure_relationships,
    representation_column,
    sign_transition_analysis,
)
from app.residuals.ewma import ControlLimitFormulation, GapHandling

CHANNELS = {
    "inlet": ("inlet_raw", "gear_oil_inlet_pressure"),
    "pump": ("pump_raw", "gear_oil_pump_pressure"),
}
PREDICTORS = (
    ACTIVE_POWER,
    AMBIENT_TEMPERATURE,
    GENERATOR_SPEED,
    NACELLE_TEMPERATURE,
    PITCH_ANGLE,
    ROTOR_SPEED,
    WIND_SPEED,
)
CONTINUITY = TimestampContinuityPolicy(expected_interval_minutes=10)


def _base_frame(periods=12):
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2022-01-01", periods=periods, freq="10min", tz="UTC"),
            "turbine_id": "Kelmarsh 1",
            ACTIVE_POWER: [100.0] * periods,
            AMBIENT_TEMPERATURE: [10.0 + index / 100 for index in range(periods)],
            GENERATOR_SPEED: [1_000.0 + index for index in range(periods)],
            NACELLE_TEMPERATURE: [20.0 + index / 100 for index in range(periods)],
            PITCH_ANGLE: [2.0] * periods,
            ROTOR_SPEED: [10.0 + index / 100 for index in range(periods)],
            WIND_SPEED: [8.0 + index / 100 for index in range(periods)],
            "inlet_raw": [5.0, -5.0, -4.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0][
                :periods
            ],
            "pump_raw": [value * 2 for value in range(1, periods + 1)],
            "stop_warning_active": False,
        }
    )


def _transition(frame, channel="inlet_raw"):
    return sign_transition_analysis(
        frame,
        channel,
        context_samples=1,
        continuity=CONTINUITY,
        substantial_reduction_fraction=0.5,
        sentinel_rounding_resolution=1.0,
        sentinel_tolerance=2.0,
        sentinel_minimum_absolute_magnitude=10.0,
        sentinel_cluster_fraction=0.5,
        context_columns=(ACTIVE_POWER, "stop_warning_active", "inlet_raw", "pump_raw"),
    )


def test_representations_are_derived_without_mutating_raw_data():
    frame = _base_frame()
    original = frame.copy(deep=True)
    derived = derive_representations(frame, CHANNELS)
    pd.testing.assert_frame_equal(frame, original)
    assert (
        derived[representation_column("gear_oil_inlet_pressure", PressureRepresentation.ABS)][1]
        == 5.0
    )
    assert pd.isna(
        derived[
            representation_column("gear_oil_inlet_pressure", PressureRepresentation.POSITIVE_ONLY)
        ][1]
    )
    with pytest.raises(ConfigError, match="NONE"):
        representation_column("pressure", PressureRepresentation.NONE)
    with pytest.raises(ConfigError, match="missing"):
        derive_representations(frame.drop(columns="pump_raw"), CHANNELS)


def test_sign_transitions_and_negative_runs_are_gap_aware():
    frame = _base_frame()
    summary, transitions, windows = _transition(frame)
    assert summary["transition_count"] == 2
    assert summary["abs_continuity_restoration_fraction"] == 1.0
    assert set(transitions["classification"]) == {"A_CONTINUOUS_MAGNITUDE_SIGN_CHANGE"}
    assert set(windows["offset_samples"]) == {-1, 0, 1}

    gapped = frame.iloc[:5].copy()
    gapped.loc[2:, "timestamp"] += pd.Timedelta(minutes=10)
    runs = negative_runs(gapped, "inlet_raw", continuity=CONTINUITY)
    assert runs["sample_count"].tolist() == [1, 1]
    with pytest.raises(ConfigError, match="at least one"):
        sign_transition_analysis(
            frame,
            "inlet_raw",
            context_samples=0,
            continuity=CONTINUITY,
            substantial_reduction_fraction=0.5,
            sentinel_rounding_resolution=1.0,
            sentinel_tolerance=2.0,
            sentinel_minimum_absolute_magnitude=10.0,
            sentinel_cluster_fraction=0.5,
            context_columns=(),
        )


def test_transition_classification_covers_sentinel_regime_and_unresolved_states():
    sentinel = _base_frame(4)
    sentinel["inlet_raw"] = [5.0, -400.0, -400.0, 6.0]
    sentinel_summary, sentinel_transitions, _ = _transition(sentinel)
    assert sentinel_summary["sentinel_evidence"]["sentinel_candidate"]
    assert set(sentinel_transitions["classification"]) == {"B_DISCRETE_INVALID_OR_SENTINEL"}

    regime = _base_frame(3)
    regime["inlet_raw"] = [5.0, -5.0, -4.0]
    regime.loc[1:, ACTIVE_POWER] = 0.0
    _, regime_transitions, _ = _transition(regime)
    assert regime_transitions.iloc[0]["classification"] == "C_OPERATING_REGIME_TRANSITION"

    unresolved = _base_frame(3)
    unresolved["inlet_raw"] = [5.0, -1.0, -1.0]
    _, unresolved_transitions, _ = _transition(unresolved)
    assert unresolved_transitions.iloc[0]["classification"] == "D_UNRESOLVED"

    empty_summary, empty_transitions, empty_windows = _transition(_base_frame(), "pump_raw")
    assert empty_summary["transition_count"] == 0
    assert empty_summary["sentinel_evidence"]["mode"] is None
    assert empty_transitions.empty and empty_windows.empty

    no_runs = negative_runs(_base_frame(), "pump_raw", continuity=CONTINUITY)
    empty_negative = negative_state_summary(
        _base_frame(),
        "pump_raw",
        no_runs,
        companion_columns=("inlet_raw",),
    )
    assert empty_negative[0]["quantiles"] == {}
    assert empty_negative[0]["stop_warning_overlap_fraction"] is None


def test_negative_state_and_relationship_tables_retain_required_slices():
    rows = []
    for turbine in ("Kelmarsh 1", "Kelmarsh 2"):
        for index in range(120):
            power = float(index % 60)
            magnitude = 10.0 + power
            sign = 1.0 if index < 60 else -1.0
            rows.append(
                {
                    "timestamp": pd.Timestamp("2022-01-01", tz="UTC")
                    + pd.Timedelta(minutes=10 * index),
                    "turbine_id": turbine,
                    ACTIVE_POWER: power,
                    AMBIENT_TEMPERATURE: 10.0,
                    GENERATOR_SPEED: power * 20,
                    NACELLE_TEMPERATURE: 20.0,
                    PITCH_ANGLE: 2.0,
                    ROTOR_SPEED: power / 4,
                    WIND_SPEED: power / 5,
                    "gearbox_oil_temperature": 50.0,
                    "gearbox_bearing_temperature": 55.0,
                    "inlet_raw": sign * magnitude,
                    "pump_raw": sign * magnitude * 2,
                    "stop_warning_active": index == 60,
                }
            )
    frame = derive_representations(pd.DataFrame(rows), CHANNELS)
    frame = add_chronology(
        frame,
        train_end=pd.Timestamp("2022-10-01", tz="UTC"),
        validation_end=pd.Timestamp("2023-01-01", tz="UTC"),
    )
    runs = negative_runs(frame, "inlet_raw", continuity=CONTINUITY)
    negative = negative_state_summary(
        frame,
        "inlet_raw",
        runs,
        companion_columns=("pump_raw", ACTIVE_POWER),
    )
    assert sum(item["negative_count"] for item in negative) == 120
    assert all(item["negative_run_count"] == 1 for item in negative)

    paired = pressure_relationships(frame, CHANNELS, expected_interval_minutes=10)
    raw_fleet = paired.loc[
        paired["representation"].eq("RAW")
        & paired["turbine"].eq("FLEET")
        & paired["operating_state"].eq("ALL")
    ].iloc[0]
    assert raw_fleet["pearson"] == pytest.approx(1.0)
    operating = operating_relationships(
        frame,
        CHANNELS,
        condition_columns=(ACTIVE_POWER, ROTOR_SPEED),
    )
    assert {"ALL_REPRESENTATION", "POSITIVE_RAW", "NEGATIVE_MAGNITUDE"}.issubset(
        set(operating["cohort"])
    )
    manifolds = operating_manifolds(
        frame,
        CHANNELS,
        minimum_bin_correlation=0.8,
        maximum_normalized_mae=0.25,
    )
    inlet_fleet = manifolds.loc[
        manifolds["channel"].eq("inlet") & manifolds["turbine"].eq("FLEET")
    ].iloc[0]
    assert bool(inlet_fleet["stable_same_manifold"])


def _model_frame(start, periods):
    rows = []
    for index in range(periods):
        power = 100.0 + index % 40
        noise = ((index % 7) - 3) * 0.03
        rows.append(
            {
                "timestamp": pd.Timestamp(start, tz="UTC") + pd.Timedelta(minutes=10 * index),
                "turbine_id": f"Kelmarsh {index % 2 + 1}",
                ACTIVE_POWER: power,
                AMBIENT_TEMPERATURE: 8.0 + index % 5,
                GENERATOR_SPEED: power * 10,
                NACELLE_TEMPERATURE: 20.0 + index % 3,
                PITCH_ANGLE: 1.0 + index % 2,
                ROTOR_SPEED: power / 10,
                WIND_SPEED: 6.0 + index % 4,
                "inlet_raw": (20.0 + 0.5 * power + noise) * (-1 if index % 17 == 0 else 1),
                "pump_raw": (40.0 + power + noise) * (-1 if index % 19 == 0 else 1),
                "stop_warning_active": False,
            }
        )
    return derive_representations(pd.DataFrame(rows), CHANNELS)


def test_six_pressure_models_share_the_guarded_2022_procedure():
    training = _model_frame("2022-01-01", 100)
    validation = _model_frame("2022-10-01", 50)
    bundles = fit_pressure_models(
        training,
        validation,
        CHANNELS,
        predictors=PREDICTORS,
        tuning=TuningConfig(
            max_depth_grid=(2,),
            learning_rate_grid=(0.1,),
            subsample_grid=(1.0,),
            n_estimators=8,
            early_stopping_rounds=2,
            inner_holdout_fraction=0.2,
        ),
        seed=42,
        ewma_lambda=0.2,
        control_limit_sigma=3.0,
        control_limit_formulation=ControlLimitFormulation.STEADY_STATE,
        gap_handling=GapHandling.RESET,
        persistence_min_samples=3,
        continuity=CONTINUITY,
        extreme_threshold=3.0,
    )
    assert len(bundles) == 6
    assert all(len(bundle.result.tuning_trials) == 1 for bundle in bundles)
    positive_only = next(
        bundle.result
        for bundle in bundles
        if bundle.result.channel == "inlet"
        and bundle.result.representation is PressureRepresentation.POSITIVE_ONLY
    )
    assert positive_only.training_missing_cost > 0
    assert "episodes_per_turbine_year" in positive_only.ewma_validation


def _result(channel, representation, r2=0.8, extreme=0.05):
    return RepresentationModelResult(
        channel=channel,
        representation=representation,
        target_column=f"{channel}_{representation.value}",
        training_rows=100,
        validation_rows=50,
        training_missing_cost=0,
        validation_missing_cost=0,
        selected_hyperparameters={},
        tuning_trials=(),
        xgboost_metrics={"VALIDATION": {"rmse": 1.0, "mae": 0.8, "r2": r2, "bias": 0.0}},
        ols_metrics={"VALIDATION": {"rmse": 2.0, "mae": 1.8, "r2": 0.4, "bias": 0.0}},
        residual_statistics={"VALIDATION": {"extreme_normalized_residual_frequency": extreme}},
        ewma_validation={},
    )


def _criteria():
    return {
        "minimum_negative_observations": 50,
        "minimum_turbines_with_negatives": 2,
        "minimum_abs_continuity_restoration_fraction": 0.6,
        "minimum_eligible_turbine_manifolds": 2,
        "minimum_stable_manifold_fraction": 0.67,
        "maximum_companion_correlation_loss": 0.05,
        "minimum_validation_r2": 0.3,
        "maximum_extreme_frequency_ratio_vs_raw": 1.25,
        "invalid_state_overlap_fraction": 0.8,
    }


def test_decision_is_2022_only_and_hashes_the_frozen_selection():
    results = tuple(_result("inlet", item) for item in PressureRepresentation if item != "NONE")
    relationships = pd.DataFrame(
        [
            {
                "representation": representation,
                "partition": partition,
                "turbine": "FLEET",
                "operating_state": "ALL",
                "pearson": correlation,
            }
            for representation, correlation in (("RAW", 0.90), ("ABS", 0.91))
            for partition in ("TRAIN", "VALIDATION")
        ]
    )
    manifolds = pd.DataFrame(
        [
            {
                "channel": "inlet",
                "turbine": turbine,
                "eligible": True,
                "stable_same_manifold": True,
            }
            for turbine in ("Kelmarsh 1", "Kelmarsh 2")
        ]
    )
    negatives = tuple(
        {
            "negative_count": 50,
            "stop_warning_overlap_fraction": 0.0,
            "missing_data_overlap_fraction": 0.0,
        }
        for _ in range(2)
    )
    decision = decide_representation(
        "inlet",
        {
            "transition_count": 20,
            "abs_continuity_restoration_fraction": 0.9,
            "sentinel_evidence": {"sentinel_candidate": False},
        },
        negatives,
        relationships,
        manifolds,
        results,
        criteria=_criteria(),
    )
    assert decision.verdict is RepresentationVerdict.ABS_SUPPORTED
    assert decision.selected_representation is PressureRepresentation.ABS
    assert not decision.monitoring_outcomes_used
    first = freeze_decisions(
        (decision,),
        audit_version="1.0.0",
        config_sha256="config",
        source_hashes={"b": "2", "a": "1"},
        selected_channel="inlet",
        selected_representation=PressureRepresentation.ABS,
    )
    second = freeze_decisions(
        (decision,),
        audit_version="1.0.0",
        config_sha256="config",
        source_hashes={"a": "1", "b": "2"},
        selected_channel="inlet",
        selected_representation=PressureRepresentation.ABS,
    )
    assert first["decision_hash"] == second["decision_hash"]
    assert first["monitoring_outcomes_used"] is False
    assert results[0].as_dict()["channel"] == "inlet"


def test_sentinel_negative_state_selects_positive_only():
    results = tuple(_result("inlet", item) for item in PressureRepresentation if item != "NONE")
    relationships = pd.DataFrame(
        [
            {
                "representation": representation,
                "partition": "TRAIN",
                "turbine": "FLEET",
                "operating_state": "ALL",
                "pearson": 0.9,
            }
            for representation in ("RAW", "ABS")
        ]
    )
    decision = decide_representation(
        "inlet",
        {
            "transition_count": 20,
            "abs_continuity_restoration_fraction": 0.1,
            "sentinel_evidence": {"sentinel_candidate": True},
        },
        (
            {
                "negative_count": 50,
                "stop_warning_overlap_fraction": 0.0,
                "missing_data_overlap_fraction": 0.0,
            },
        ),
        relationships,
        pd.DataFrame(columns=["channel", "turbine", "eligible", "stable_same_manifold"]),
        results,
        criteria=_criteria(),
    )
    assert decision.verdict is RepresentationVerdict.NEGATIVES_INVALID
    assert decision.selected_representation is PressureRepresentation.POSITIVE_ONLY


def test_no_negative_sign_evidence_abstains():
    results = tuple(_result("pump", item) for item in PressureRepresentation if item != "NONE")
    relationships = pd.DataFrame(
        [
            {
                "representation": representation,
                "partition": "TRAIN",
                "turbine": "FLEET",
                "operating_state": "ALL",
                "pearson": 0.9,
            }
            for representation in ("RAW", "ABS")
        ]
    )
    decision = decide_representation(
        "pump",
        {
            "transition_count": 0,
            "abs_continuity_restoration_fraction": None,
            "sentinel_evidence": {"sentinel_candidate": False},
        },
        (
            {
                "negative_count": 0,
                "stop_warning_overlap_fraction": None,
                "missing_data_overlap_fraction": None,
            },
        ),
        relationships,
        pd.DataFrame(columns=["channel", "turbine", "eligible", "stable_same_manifold"]),
        results,
        criteria=_criteria(),
    )
    assert decision.verdict is RepresentationVerdict.UNRESOLVED
    assert decision.selected_representation is PressureRepresentation.NONE
