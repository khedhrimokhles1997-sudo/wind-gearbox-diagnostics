"""Synthetic 2022-2024 V2 end-to-end smoke test (not thesis evidence)."""

from pathlib import Path

import pandas as pd

from app.core.config import AppConfig
from app.data.guards import FeatureConfig
from app.data.mapping import load_mapping
from app.data.reconstruction import SparseRowReconstructionConfig
from app.data.schema import kelmarsh_v2_schema
from app.data.splitting import ExperimentFlags, SplitSpec, SplitStrategy
from app.experiments.runner import PipelineInputs, run_pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]
PREDICTORS = (
    "active_power",
    "ambient_temperature",
    "generator_speed",
    "nacelle_temperature",
    "pitch_angle",
    "rotor_speed",
    "wind_speed",
)
TARGETS = ("gearbox_bearing_temperature", "gearbox_oil_temperature")


def _write_v2_file(path: Path, turbine: int, raw: dict[str, str]) -> None:
    blocks = (
        pd.date_range("2022-06-01", periods=70, freq="10min"),
        pd.date_range("2022-11-01", periods=35, freq="10min"),
        pd.date_range("2023-02-01", periods=35, freq="10min"),
        pd.date_range("2024-02-01", periods=35, freq="10min"),
    )
    stamps = blocks[0].append(blocks[1:])
    rows = []
    for index, stamp in enumerate(stamps):
        cycle = index % 30
        noise = ((index * (turbine + 3)) % 13) * 0.04
        rows.append(
            {
                "# Date and time": stamp.strftime("%Y-%m-%d %H:%M:%S"),
                raw["wind_speed"]: 4.0 + cycle * 0.2,
                raw["active_power"]: 250.0 + cycle * 35.0,
                raw["rotor_speed"]: 8.0 + cycle * 0.15,
                raw["generator_speed"]: 700.0 + cycle * 25.0,
                raw["pitch_angle"]: 2.0 + cycle * 0.05,
                raw["ambient_temperature"]: 7.0 + cycle * 0.25,
                raw["nacelle_temperature"]: 18.0 + cycle * 0.3,
                raw["gearbox_oil_temperature"]: 40.0 + cycle * 0.35 + noise,
                raw["gearbox_bearing_temperature"]: 48.0 + cycle * 0.3 + noise,
            }
        )
    metadata = "\n".join(["# synthetic metadata"] * 9)
    path.write_text(
        metadata + "\n" + pd.DataFrame(rows).to_csv(index=False),
        encoding="utf-8",
    )


def _inputs(tmp_path: Path) -> PipelineInputs:
    schema = kelmarsh_v2_schema()
    mapping = load_mapping(REPO_ROOT / "configs" / "kelmarsh_scada_2022_2024_v2.yaml", schema)
    raw = {spec.canonical: name for name, spec in mapping.columns.items()}
    paths = []
    for turbine in range(1, 7):
        path = tmp_path / f"Turbine_Data_Kelmarsh_{turbine}_synthetic.csv"
        _write_v2_file(path, turbine, raw)
        paths.append(path)

    return PipelineInputs(
        schema=schema,
        mapping=mapping,
        source_paths=tuple(paths),
        feature=FeatureConfig(predictors=PREDICTORS, targets=TARGETS),
        split_spec=SplitSpec(
            strategy=SplitStrategy.EXPLICIT_DATES,
            train_end=pd.Timestamp("2022-10-01").date(),
            validation_end=pd.Timestamp("2023-01-01").date(),
        ),
        flags=ExperimentFlags(thesis_official=True),
        cleaning_operations=(
            "nullify_impossible_target_values",
            "drop_missing_any_target",
            "nullify_impossible_predictor_values",
            "drop_missing_any_predictor",
        ),
        reconstruction=SparseRowReconstructionConfig(chunk_rows=1_000),
    )


def _config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "model": {
                "hyperparameters": {"n_estimators": 5, "max_depth": 2},
                "tuning": {"enabled": False},
            },
            "detection": {"expected_interval_minutes": 10},
        }
    )


def test_kelmarsh_2022_2024_v2_end_to_end_smoke(tmp_path):
    result = run_pipeline(_config(), _inputs(tmp_path))
    assert result.metrics["split"]["test_is_unfiltered_monitoring"] is True
    assert set(result.residuals) == {"training", "validation", "test"}
    assert result.residuals["test"].targets == TARGETS
    assert len(result.ewma_series["test"]) == 12
    assert result.cleaned.reconstruction is not None
    assert result.cleaned.reconstruction.unresolved_core_conflicts == 0


def test_monitoring_cannot_change_fit_mad_or_control_limits(tmp_path):
    inputs = _inputs(tmp_path)
    original = run_pipeline(_config(), inputs)
    raw_by_canonical = {spec.canonical: name for name, spec in inputs.mapping.columns.items()}
    metadata = "\n".join(["# synthetic metadata"] * 9)
    for path in inputs.source_paths:
        frame = pd.read_csv(path, skiprows=9)
        stamps = pd.to_datetime(frame["# Date and time"])
        monitoring = stamps >= pd.Timestamp("2023-01-01")
        for target in TARGETS:
            frame.loc[monitoring, raw_by_canonical[target]] += 30.0
        path.write_text(metadata + "\n" + frame.to_csv(index=False), encoding="utf-8")

    perturbed = run_pipeline(_config(), inputs)
    pd.testing.assert_frame_equal(
        original.predictions["thesis_training"], perturbed.predictions["thesis_training"]
    )
    pd.testing.assert_frame_equal(
        original.predictions["thesis_validation"], perturbed.predictions["thesis_validation"]
    )
    assert original.normalizer_stats == perturbed.normalizer_stats
    for original_stream, perturbed_stream in zip(
        original.ewma_series["validation"],
        perturbed.ewma_series["validation"],
        strict=True,
    ):
        pd.testing.assert_series_equal(original_stream.upper, perturbed_stream.upper)
        pd.testing.assert_series_equal(original_stream.lower, perturbed_stream.lower)
