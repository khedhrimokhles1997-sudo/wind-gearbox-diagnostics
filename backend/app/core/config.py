"""Typed configuration loading, resolution, and hashing (M-03; PROJECT.md §10 arch).

Principles (ARCHITECTURE.md §10):

- One resolved config per experiment: YAML is validated into Pydantic models,
  every default is materialized, and the resolved form is standalone —
  re-loading it reproduces an identical object and hash.
- The resolved-config SHA-256 hash identifies the experiment configuration.
- Provisional values (PROJECT.md §13, §23) are marked in the *schema* via
  field metadata; the resolved output carries a ``provisional_parameters``
  list so the sensitivity analyzer (M-27) can discover them automatically.
- Open ADRs surface as config enums (``threshold_stats_source``) so both
  branches exist in code while the thesis decision is recorded in
  docs/DECISIONS.md, never silently in code.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.core.errors import ConfigError

PROVISIONAL_MARKER = "provisional"


def provisional_field(default: Any, description: str, **field_kwargs: Any) -> Any:
    """A config field whose value is provisional pending sensitivity analysis
    (PROJECT.md §27.3). The marker is discoverable via
    :func:`iter_provisional_parameters`."""
    return Field(
        default=default,
        description=description,
        json_schema_extra={PROVISIONAL_MARKER: True},
        **field_kwargs,
    )


class StrictModel(BaseModel):
    """Base for all config models: unknown keys rejected, immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ThresholdStatsSource(StrEnum):
    """Healthy partition from which normalization/threshold statistics derive.

    OPEN ADR (PROJECT.md §22, risk R6): training block (v1.0 default) vs.
    validation block (reviewer-recommended). Both branches exist as
    configuration; the thesis choice is closed in docs/DECISIONS.md (ADR-001).
    """

    TRAINING = "training"
    VALIDATION = "validation"


class NormalizationMethod(StrEnum):
    """Residual normalization families (PROJECT.md §22)."""

    SIGMA = "sigma"
    MAD = "mad"
    PERCENTILE = "percentile"
    CONDITION_BINNED = "condition_binned"


class LoggingConfig(StrictModel):
    """Structured logging options (M-04)."""

    level: str = "INFO"
    json_console: bool = False


class ValidationConfig(StrictModel):
    """Data-validation parameters (PROJECT.md §11).

    The step-change detector parameters were unmarked tunables until the
    EXP-20260812-001 review: the detector drove the dominant healthy-state
    exclusion (39.8% of train/validation rows, LIM-014), so its parameters
    are provisional pending sensitivity analysis, like every other
    healthy-state lever.
    """

    step_change_window_samples: int = provisional_field(
        144, "Rolling-median window for step-change detection (samples)", ge=2
    )
    step_change_min_magnitude_c: float = provisional_field(
        5.0, "Minimum sustained level shift flagged as a step change (°C)", gt=0.0
    )


class ManualExclusionWindow(StrictModel):
    """An author-designated exclusion window, cited to the ADR that ruled it.

    Declares a dataset-specific period the author excluded from the healthy
    population by explicit ruling — never derived by a detector. Applied by
    the HealthyStateBuilder under the declared ``reason`` and recorded
    verbatim in every experiment's resolved config. ``author_designated_
    event_span`` (ADR-024) marks a designated event's full episode span,
    whose clearance gaps are not healthy operation.
    """

    label: str
    turbine: str
    start_utc: AwareDatetime
    end_utc: AwareDatetime
    citation: str
    reason: Literal["author_designated_artefact", "author_designated_event_span"] = (
        "author_designated_artefact"
    )

    @model_validator(mode="after")
    def _window_is_ordered(self) -> ManualExclusionWindow:
        if self.end_utc <= self.start_utc:
            raise ValueError(f"Exclusion window {self.label!r} ends before it starts")
        return self


class HealthyStateConfig(StrictModel):
    """Healthy-state exclusion parameters (PROJECT.md §13).

    Provisional values become defended choices only through the sensitivity
    analysis phase (§27.3) and Chapter 3 justification.
    """

    exclude_alarm_periods: bool = True
    #: ADR-018: step-change detections REPORT but do not exclude — the
    #: EXP-20260812-001 review showed the detector firing on load-driven
    #: thermal transitions, not recalibrations. Swept enabled/disabled so
    #: the sensitivity suite tests the conclusion, not only the parameters.
    exclude_step_changes: bool = provisional_field(
        False, "Whether detected step changes exclude healthy-state rows (ADR-018: disabled)"
    )
    fault_pre_exclusion_days: int = provisional_field(
        30, "Days excluded before a known fault", ge=0
    )
    maintenance_post_exclusion_days: int = provisional_field(
        2, "Days excluded after maintenance", ge=0
    )
    minimum_active_power_kw: float = provisional_field(
        50.0, "Operating-state floor on active power (kW)"
    )
    step_change_exclusion_days: float = provisional_field(
        1.0, "Half-window excluded around each detected step change (days)", ge=0.0
    )
    manual_exclusion_windows: tuple[ManualExclusionWindow, ...] = ()


class TuningSelection(StrEnum):
    """Candidate-selection metric for the tuning search (ADR-021).

    POOLED_RMSE stacks both targets' errors, so targets are weighted by
    their error scale (oil would dominate bearing). ADR-021 selects
    BASELINE_NORMALIZED_MEAN_RMSE: the mean of per-target RMSE, each
    normalised by the baseline's validation RMSE for that target — equal
    target weight, interpretable as mean improvement over baseline.
    """

    POOLED_RMSE = "pooled_rmse"
    BASELINE_NORMALIZED_MEAN_RMSE = "baseline_normalized_mean_rmse"


class TuningConfig(StrictModel):
    """ADR-021 pre-registered XGBoost tuning grid (PROJECT.md §18).

    Deliberately small — risk R9 is silent multiple comparison on a single
    validation block, and a 12-candidate budget is defensible where a
    200-candidate search would not be. The grid lives in config so every
    experiment's resolved config carries the exact search it ran.
    """

    enabled: bool = True
    max_depth_grid: tuple[int, ...] = Field(default=(4, 6, 8), min_length=1)
    learning_rate_grid: tuple[float, ...] = Field(default=(0.03, 0.05), min_length=1)
    subsample_grid: tuple[float, ...] = Field(default=(0.8, 1.0), min_length=1)
    #: Ceiling; the effective count is chosen by early stopping on the
    #: healthy validation block.
    n_estimators: int = Field(default=600, ge=1)
    early_stopping_rounds: int = Field(default=50, ge=1)
    colsample_bytree: float = Field(default=0.8, gt=0.0, le=1.0)
    selection: TuningSelection = TuningSelection.BASELINE_NORMALIZED_MEAN_RMSE
    #: ADR-030: candidates are scored on an inner holdout carved from the
    #: END of TRAIN, not on the healthy VALIDATION block. VALIDATION also
    #: supplies the M-20 in-control characterisation and (under one ADR-001
    #: branch) the threshold statistics; scoring there would calibrate
    #: detection thresholds on data the model was selected to fit.
    inner_holdout_fraction: float = Field(default=0.2, gt=0.0, lt=1.0)

    def candidates(self) -> tuple[dict[str, Any], ...]:
        """Full factorial over the swept axes (12 at ADR-021 defaults)."""
        return tuple(
            {"max_depth": depth, "learning_rate": rate, "subsample": subsample}
            for depth in self.max_depth_grid
            for rate in self.learning_rate_grid
            for subsample in self.subsample_grid
        )


class ElasticNetTuningConfig(StrictModel):
    """ADR-032(a) pre-registered grid for the second BASELINE.

    Nine candidates spanning regularisation strength and the ridge-to-lasso
    axis. Deliberately smaller than the thesis model's 12 so the reference
    cannot dominate the multiple-comparison budget it exists to contextualise.
    The grid lives in config, so every experiment's resolved configuration
    carries the exact search it ran.
    """

    enabled: bool = True
    alpha_grid: tuple[float, ...] = Field(default=(0.01, 0.1, 1.0), min_length=1)
    l1_ratio_grid: tuple[float, ...] = Field(default=(0.15, 0.5, 0.85), min_length=1)

    def candidates(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            {"alpha": alpha, "l1_ratio": ratio}
            for alpha in self.alpha_grid
            for ratio in self.l1_ratio_grid
        )


class ModelConfig(StrictModel):
    """NBM configuration (PROJECT.md §18).

    The thesis model is fixed (LOCKED-01): ``name`` resolves through the
    model registry, which contains exactly the ADR-002 two-model set. The
    baseline has nothing to configure — ``include_baseline`` only controls
    whether it is fitted alongside the thesis model for RQ1 context.
    """

    name: str = "xgboost_multi_target"
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    multi_output: bool = True
    include_baseline: bool = True
    #: Seed for every stochastic model component; recorded per PROJECT.md §15.
    seed: int = 42
    tuning: TuningConfig = TuningConfig()
    #: ADR-032: OLS is the fixed zero-hyperparameter reference and normalises
    #: every tuned model's selection score; Elastic Net is the regularised
    #: comparator that separates non-linearity from regularisation.
    baselines: tuple[str, ...] = ("linear_regression", "elastic_net")
    elastic_net_tuning: ElasticNetTuningConfig = ElasticNetTuningConfig()


class ResidualConfig(StrictModel):
    """Residual normalization configuration (PROJECT.md §22)."""

    #: PROJECT.md §27.3 names the normalization method among the parameters
    #: the sensitivity phase MUST vary ("sigma / MAD / percentile"). It was not
    #: provisional-marked, and the grid-coverage guard refuses grids naming
    #: non-provisional parameters — so the mandated sweep could not be run.
    normalization: NormalizationMethod = provisional_field(
        NormalizationMethod.MAD, "Residual normalization family (PROJECT.md §22, §27.3)"
    )
    #: The open ADR-001 branch (PROJECT.md §22): training block as specified in
    #: v1.0, or validation block per the panel-review recommendation against
    #: in-sample optimism. Marked provisional so the comparison §22 names as
    #: its closure evidence can actually be produced.
    threshold_stats_source: ThresholdStatsSource = provisional_field(
        ThresholdStatsSource.TRAINING, "Healthy partition supplying threshold statistics (ADR-001)"
    )
    #: ADR-029 ABLATION ARM, default off. Subtracts the leave-one-out fleet
    #: median before normalization, removing farm-common behaviour (weather,
    #: icing, grid events) and leaving turbine-idiosyncratic behaviour. Uses
    #: contemporaneous cross-turbine information: valid for single-machine
    #: faults, INVALID for farm-wide fault modes. Never the headline default —
    #: adopting it after observing the LIM-023 case study fail would be
    #: post-hoc pipeline selection.
    fleet_relative: bool = False


class DetectionConfig(StrictModel):
    """Detection configuration (PROJECT.md §23).

    EWMA is the PRIMARY persistence/anomaly treatment (LOCKED-02): it is the
    only value ``method`` currently admits. Comparator methods (consecutive
    exceedance, rolling rules) will be added as explicitly-labelled opt-ins
    with M-21 — they can never become the default.
    """

    method: Literal["ewma"] = "ewma"
    ewma_lambda: float = provisional_field(0.2, "EWMA smoothing constant λ", gt=0.0, le=1.0)
    control_limit_sigma: float = provisional_field(3.0, "Control-limit multiplier", gt=0.0)
    #: D-10 keeps the formulation open; both branches exist as configuration.
    control_limit_formulation: Literal["steady_state", "time_varying"] = "steady_state"
    #: ADR-017(b): a detection qualifies only when sustained; isolated
    #: single-sample crossings never count.
    persistence_min_samples: int = provisional_field(
        3, "Consecutive exceedance samples for a persistent detection", ge=2
    )
    #: Shared continuity contract for EWMA reset, persistence, episodes and
    #: false-alarm counting. Kelmarsh headline exports are ten-minute SCADA.
    expected_interval_minutes: int = Field(default=10, ge=1)
    timestamp_tolerance_seconds: int = Field(default=0, ge=0)
    #: ADR-042 (PROPOSED): whether the EWMA recursion carries its memory
    #: across discontinuities. ``continuous`` reproduces every stored result
    #: and stays the default until the author rules; ``reset`` restarts the
    #: recursion at each gap. The healthy partitions supplying the in-control
    #: characterisation and the control limits are gap-filled by exclusion, so
    #: this is a live question about those numbers specifically. Provisional-
    #: marked so the sensitivity suite measures it rather than assuming it.
    gap_handling: Literal["continuous", "reset"] = provisional_field(
        "continuous", "EWMA behaviour at stream discontinuities (ADR-042)"
    )


class EvaluationConfig(StrictModel):
    """Event-evaluation configuration (PROJECT.md §27; ADR-017)."""

    #: ADR-017(a): a detection matches an event when its first persistent
    #: exceedance falls within [event_start - window, event_start].
    event_match_window_days: int = provisional_field(
        14, "Pre-event matching window in days (ADR-017; sweep 7/14/30)", ge=1
    )
    #: The pre-committed Phase 0.5 decision rule threshold (PROJECT.md §7.5).
    #: NOT provisional: the rule is fixed; the census count selects the branch.
    min_events_for_inferential: int = 2
    #: ADR-044. PROJECT.md §15 requires a recorded seed for EVERY stochastic
    #: component and states that one global seed is insufficient. The bootstrap
    #: seed and replicate count lived as module constants in the run script —
    #: outside the config universe, so invisible to the resolved config, to the
    #: experiment metadata, and to the provisional-parameter checklist. That is
    #: exactly the structural gap LIM-015/ADR-019 records; these are two of the
    #: three instances it names.
    bootstrap_seed: int = 42
    bootstrap_replicates: int = Field(default=1000, ge=100)


class AppConfig(StrictModel):
    """Root configuration. Sections mirror pipeline stages and grow as the
    corresponding modules are implemented (ARCHITECTURE.md §10)."""

    logging: LoggingConfig = LoggingConfig()
    validation: ValidationConfig = ValidationConfig()
    healthy_state: HealthyStateConfig = HealthyStateConfig()
    model: ModelConfig = ModelConfig()
    residual: ResidualConfig = ResidualConfig()
    detection: DetectionConfig = DetectionConfig()
    evaluation: EvaluationConfig = EvaluationConfig()


# Key carried in resolved output only; regenerated on every resolution.
_RESOLVED_ANNOTATION_KEY = "provisional_parameters"


def load_config(path: Path | None = None) -> AppConfig:
    """Load and validate configuration from YAML; no file → all defaults.

    A previously resolved config file (containing the
    ``provisional_parameters`` annotation) loads back to an identical object.
    """
    raw: dict[str, Any] = {}
    if path is not None:
        try:
            text = Path(path).read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError("Configuration file unreadable", path=str(path)) from exc
        loaded = yaml.safe_load(text)
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ConfigError("Configuration root must be a mapping", path=str(path))
        raw = loaded
    raw.pop(_RESOLVED_ANNOTATION_KEY, None)
    try:
        return AppConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError("Invalid configuration", detail=str(exc)) from exc


def iter_provisional_parameters(
    model: type[BaseModel] = AppConfig, _prefix: str = ""
) -> Iterator[str]:
    """Yield dotted paths of every provisional-marked parameter in the schema."""
    for name, field in model.model_fields.items():
        extra = field.json_schema_extra
        if isinstance(extra, dict) and extra.get(PROVISIONAL_MARKER):
            yield f"{_prefix}{name}"
        annotation = field.annotation
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            yield from iter_provisional_parameters(annotation, f"{_prefix}{name}.")


def resolved_dict(config: AppConfig) -> dict[str, Any]:
    """Fully materialized configuration: every default present, plus the
    ``provisional_parameters`` discovery list."""
    data: dict[str, Any] = config.model_dump(mode="json")
    data[_RESOLVED_ANNOTATION_KEY] = sorted(iter_provisional_parameters())
    return data


def config_hash(config: AppConfig) -> str:
    """SHA-256 of the canonical (sorted, compact) JSON serialization of the
    resolved configuration. Stable across YAML key order and formatting."""
    canonical = json.dumps(resolved_dict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def to_resolved_yaml(config: AppConfig) -> str:
    """Canonical YAML serialization of the resolved configuration."""
    return yaml.safe_dump(resolved_dict(config), sort_keys=True)


def write_resolved(config: AppConfig, path: Path) -> None:
    """Write the standalone resolved ``config.yaml`` for an artifact directory."""
    path.write_text(to_resolved_yaml(config), encoding="utf-8")
