"""Pydantic v2 configuration schemas and YAML loaders for frozen DGP benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


PowertrainType = Literal["ICE", "PHEV", "BEV"]
ConfigTier = Literal["dev", "main", "fallback_mid"]
ScenarioId = Literal["S1", "S2", "S3", "S4"]
ConfoundingMode = Literal["randomized", "weak_linear", "strong_nonlinear"]


class PanelConfig(BaseModel):
    """Panel dimensions and chronological split boundaries."""

    n_products: int = Field(gt=0)
    n_markets: int = Field(gt=0)
    n_segments: int = Field(gt=0)
    t_hist: int = Field(gt=0)
    t_train: int = Field(gt=0)
    t_val: int = Field(gt=0)
    t_plan: int = Field(gt=0)
    replications: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_dimensions(self) -> "PanelConfig":
        if self.n_products % self.n_segments != 0:
            raise ValueError("n_products must be divisible by n_segments")
        if self.t_train + self.t_val != self.t_hist:
            raise ValueError("t_train + t_val must equal t_hist")
        return self


class SegmentSpec(BaseModel):
    """Pre-registered economic and powertrain specification for one segment."""

    segment_id: int = Field(ge=1)
    name: str
    price_min: float = Field(gt=0.0)
    price_max: float = Field(gt=0.0)
    margin_min: float = Field(gt=0.0, lt=1.0)
    margin_max: float = Field(gt=0.0, lt=1.0)
    mean_elasticity: float = Field(lt=0.0)
    powertrains: List[PowertrainType]

    @model_validator(mode="after")
    def validate_ranges(self) -> "SegmentSpec":
        if self.price_max <= self.price_min:
            raise ValueError("price_max must exceed price_min")
        if self.margin_max <= self.margin_min:
            raise ValueError("margin_max must exceed margin_min")
        return self


class DGPParams(BaseModel):
    """Frozen numerical parameters for the weekly panel DGP."""

    alpha_0: float
    sigma_prod_het: float = Field(ge=0.0)
    sigma_mkt_het: float = Field(ge=0.0)
    beta_max_clip: float = Field(lt=0.0)
    dx_macro: float
    dx_ev: float
    sigma_u_shock: float = Field(ge=0.0)
    sigma_nu_shock: float = Field(ge=0.0)
    rho_nu_shock: float = Field(ge=0.0, lt=1.0)
    sigma_xi_shock: float = Field(ge=0.0)
    rho_macro: float = Field(ge=0.0, lt=1.0)
    rho_comp: float = Field(ge=0.0, lt=1.0)
    rho_inv: float = Field(ge=0.0, lt=1.0)
    ar_burn_in: int = Field(ge=1)
    sigma_tau: float = Field(gt=0.0)
    d_clip_min: float = Field(ge=0.0, lt=1.0)
    d_clip_max: float = Field(gt=0.0, lt=1.0)
    tau_0: float = Field(le=0.0)
    high_trim_price_mult: float = Field(gt=1.0)
    high_trim_margin_add: float = Field(ge=0.0)
    price_gap_min_mult: float = Field(gt=0.0)
    price_gap_max_mult: float = Field(gt=0.0)
    phev_co2_min: float = Field(ge=0.0)
    phev_co2_max: float = Field(ge=0.0)
    ice_co2_min: float = Field(gt=0.0)
    ice_co2_max: float = Field(gt=0.0)
    mkt_gdp_min: float = Field(gt=0.0)
    mkt_gdp_max: float = Field(gt=0.0)
    mkt_size_lognorm_sigma: float = Field(gt=0.0)
    mkt_size_clip_min: float = Field(gt=0.0)
    mkt_size_clip_max: float = Field(gt=0.0)
    mkt_idx_clip: float = Field(gt=0.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> "DGPParams":
        if self.d_clip_max <= self.d_clip_min:
            raise ValueError("d_clip_max must exceed d_clip_min")
        if self.price_gap_max_mult <= self.price_gap_min_mult:
            raise ValueError("price_gap_max_mult must exceed price_gap_min_mult")
        if self.mkt_size_clip_max <= self.mkt_size_clip_min:
            raise ValueError("mkt_size_clip_max must exceed mkt_size_clip_min")
        return self

    @property
    def total_error_variance(self) -> float:
        return (
            self.sigma_u_shock**2
            + self.sigma_nu_shock**2
            + self.sigma_xi_shock**2
        )


class ScenarioConfig(BaseModel):
    """Scenario-specific confounding and unobserved shock parameters."""

    nonlinear_outcome: bool
    confounding_mode: ConfoundingMode
    psi_y: float
    psi_d: float


class DGPConfig(BaseModel):
    """Top-level validated DGP benchmark configuration."""

    config_tier: ConfigTier
    root_seed: int = Field(gt=0)
    panel: PanelConfig
    discount_grid: List[float]
    segments: List[SegmentSpec]
    dgp_params: DGPParams
    scenarios: Dict[ScenarioId, ScenarioConfig]

    @field_validator("discount_grid")
    @classmethod
    def validate_discount_grid(cls, grid: List[float]) -> List[float]:
        if not grid or grid[0] != 0.0:
            raise ValueError("discount_grid must be non-empty and start at 0.0")
        if any(d < 0.0 or d >= 1.0 for d in grid):
            raise ValueError("discount_grid entries must lie in [0.0, 1.0)")
        if sorted(set(grid)) != grid:
            raise ValueError("discount_grid must be strictly increasing")
        return grid

    @model_validator(mode="after")
    def validate_segments(self) -> "DGPConfig":
        if len(self.segments) != self.panel.n_segments:
            raise ValueError("Number of segments must match panel.n_segments")
        per_seg = self.panel.n_products // self.panel.n_segments
        for seg in self.segments:
            if len(seg.powertrains) != per_seg:
                raise ValueError(
                    f"Segment {seg.segment_id} has {len(seg.powertrains)} powertrains, expected {per_seg}"
                )
        return self


def load_dgp_config(path: str | Path) -> DGPConfig:
    """Load and validate a pre-registered DGP YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return DGPConfig.model_validate(raw)


class CrossFittingConfig(BaseModel):
    """Market-grouped repeated cross-fitting settings."""

    n_folds: int = Field(ge=2)
    n_rep: int = Field(ge=1)
    cluster_col: Literal["market_id"] = "market_id"


class InferenceConfig(BaseModel):
    """Finite-cluster statistical inference settings."""

    alpha: float = Field(gt=0.0, lt=1.0)
    min_clusters: int = Field(ge=2)
    min_resid_treat_var: float = Field(gt=0.0)


class EconomicBoundsConfig(BaseModel):
    """Separate downstream economic domain bounds (never applied to statistical CIs)."""

    min_elasticity: float = Field(lt=0.0)
    max_elasticity: float = Field(lt=0.0)

    @model_validator(mode="after")
    def validate_order(self) -> "EconomicBoundsConfig":
        if self.max_elasticity <= self.min_elasticity:
            raise ValueError("max_elasticity must exceed min_elasticity")
        return self


class HGBNuisanceConfig(BaseModel):
    """Pre-registered HistGradientBoostingRegressor hyperparameters."""

    max_iter: int = Field(gt=0)
    max_depth: int = Field(gt=0)
    learning_rate: float = Field(gt=0.0)
    min_samples_leaf: int = Field(ge=1)
    l2_regularization: float = Field(ge=0.0)
    max_bins: int = Field(ge=2, le=255)
    early_stopping: bool = False


class EstimatorsConfig(BaseModel):
    """Top-level pre-registered causal estimation configuration."""

    seed_offset: int = Field(gt=0)
    estimation_window: Literal["hist", "train"] = "hist"
    cross_fitting: CrossFittingConfig
    inference: InferenceConfig
    economic_bounds: EconomicBoundsConfig
    hgb_params: HGBNuisanceConfig


def load_estimators_config(path: str | Path) -> EstimatorsConfig:
    """Load and validate a pre-registered estimators YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return EstimatorsConfig.model_validate(raw)


class ForecastFeaturesConfig(BaseModel):
    """Registered feature-engineering windows and lag offsets for forecasting."""

    min_origin_week: int = Field(ge=52)
    target_lags: List[int]
    trailing_mean_window: int = Field(ge=1)
    seasonal_period_weeks: int = Field(ge=2)

    @field_validator("target_lags")
    @classmethod
    def validate_lags(cls, lags: List[int]) -> List[int]:
        expected = [0, 1, 3, 51]
        if sorted(set(lags)) != expected:
            raise ValueError(f"target_lags must match registered {expected}")
        return lags


class RidgeForecasterConfig(BaseModel):
    """Pre-registered Ridge regression hyperparameters for F2."""

    alpha: float = Field(gt=0.0)


class HGBForecasterConfig(BaseModel):
    """Pre-registered HistGradientBoostingRegressor hyperparameters for F3."""

    max_iter: int = Field(gt=0)
    max_depth: int = Field(gt=0)
    learning_rate: float = Field(gt=0.0)
    min_samples_leaf: int = Field(ge=1)
    l2_regularization: float = Field(ge=0.0)
    max_bins: int = Field(ge=2, le=255)
    early_stopping: bool = False


class ForecastModelsConfig(BaseModel):
    """Candidate baseline model configurations for F2 and F3."""

    ridge: RidgeForecasterConfig
    hgb: HGBForecasterConfig


class SmearingConfig(BaseModel):
    """Horizon-specific Duan (1983) smearing and numerical stability settings."""

    min_calibration_samples: int = Field(ge=2)
    max_abs_log_residual: float = Field(gt=0.0)
    max_log_prediction: float = Field(gt=0.0)
    min_log_prediction: float

    @model_validator(mode="after")
    def validate_prediction_bounds(self) -> "SmearingConfig":
        if self.max_log_prediction <= self.min_log_prediction:
            raise ValueError("max_log_prediction must exceed min_log_prediction")
        return self


class ForecastingConfig(BaseModel):
    """Top-level pre-registered baseline demand forecasting configuration."""

    seed_offset: int = Field(gt=0)
    horizon_weeks: int = Field(ge=1)
    rolling_origin_offsets: List[int]
    features: ForecastFeaturesConfig
    models: ForecastModelsConfig
    smearing: SmearingConfig

    @field_validator("rolling_origin_offsets")
    @classmethod
    def validate_offsets(cls, offsets: List[int]) -> List[int]:
        if not offsets or offsets[0] != 0 or any(o < 0 for o in offsets):
            raise ValueError("rolling_origin_offsets must be non-negative and start with 0")
        if sorted(set(offsets)) != offsets:
            raise ValueError("rolling_origin_offsets must be strictly increasing")
        return offsets


def load_forecasting_config(path: str | Path) -> ForecastingConfig:
    """Load and validate a pre-registered forecasting YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return ForecastingConfig.model_validate(raw)


RegimeId = Literal["L", "M", "T"]
FormulationId = Literal["Basic", "Coupled"]
PolicyModeId = Literal["P1", "P2", "P3"]


class RegimeMultipliersConfig(BaseModel):
    """Accessible calibration scaling multipliers for one constraint tightness regime."""

    global_budget_mult: float = Field(gt=0.0)
    market_budget_mult: float = Field(gt=0.0)
    segment_budget_mult: float = Field(gt=0.0)
    inventory_mult: float = Field(gt=0.0)
    bev_share_mult: float = Field(gt=0.0)
    co2_cap_mult: float = Field(gt=0.0)


class MILPScalingConfig(BaseModel):
    """Matrix coefficient and RHS scaling factors prior to SciPy/HiGHS solve."""

    monetary_scale: float = Field(gt=0.0)
    unit_scale: float = Field(gt=0.0)
    price_gap_scale: float = Field(gt=0.0)


class MILPSolverConfig(BaseModel):
    """SciPy/HiGHS MILP solver stopping and presolve options."""

    time_limit: float = Field(gt=0.0)
    mip_rel_gap: float = Field(ge=0.0)
    presolve: bool = True


class VerificationTolerancesConfig(BaseModel):
    """Unscaled primal feasibility and binary integrality verification tolerances."""

    rel_tol: float = Field(gt=0.0)
    abs_tol_eur: float = Field(gt=0.0)
    abs_tol_units: float = Field(gt=0.0)
    integrality_tol: float = Field(gt=0.0)
    one_hot_tol: float = Field(gt=0.0)


class OptimizationConfig(BaseModel):
    """Top-level pre-registered MILP optimisation configuration."""

    seed_offset: int = Field(gt=0)
    discount_grid: List[float]
    unit_margin_min_ratio: float = Field(gt=0.0, lt=1.0)
    portfolio_margin_floor: float = Field(gt=0.0, lt=1.0)
    p2_conservative_mode: Literal["upper_econ_endpoint"] = "upper_econ_endpoint"
    regimes: Dict[RegimeId, RegimeMultipliersConfig]
    scaling: MILPScalingConfig
    solver: MILPSolverConfig
    tolerances: VerificationTolerancesConfig

    @field_validator("discount_grid")
    @classmethod
    def validate_opt_discount_grid(cls, grid: List[float]) -> List[float]:
        if not grid or grid[0] != 0.0:
            raise ValueError("discount_grid must start with 0.0")
        if any(d < 0.0 or d >= 1.0 for d in grid):
            raise ValueError("discount_grid values must lie in [0.0, 1.0)")
        if sorted(set(grid)) != grid:
            raise ValueError("discount_grid must be strictly increasing")
        return grid

    @model_validator(mode="after")
    def validate_regimes(self) -> "OptimizationConfig":
        if set(self.regimes.keys()) != {"L", "M", "T"}:
            raise ValueError("regimes must define exactly {'L', 'M', 'T'}")
        return self


def load_optimization_config(path: str | Path) -> OptimizationConfig:
    """Load and validate a pre-registered optimization YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return OptimizationConfig.model_validate(raw)


class ScalabilityTierConfig(BaseModel):
    """Registered computational scalability tier from research_protocol.md Section 6."""

    scale_tier: str
    n_products: int = Field(gt=0)
    n_markets: int = Field(gt=0)
    n_tiers: int = Field(gt=0)
    expected_vars: int = Field(gt=0)
    expected_trim_pairs: int = Field(gt=0)
    expected_coupling_rows: int = Field(gt=0)
    time_limits: List[float]
    mip_rel_gaps: List[float]
    instances: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_tier_counts(self) -> "ScalabilityTierConfig":
        if self.n_products % 2 != 0:
            raise ValueError(f"{self.scale_tier}: n_products must be even for base/high trim pairs")
        if self.n_products * self.n_markets * self.n_tiers != self.expected_vars:
            raise ValueError(f"{self.scale_tier}: expected_vars mismatch")
        if self.n_products // 2 != self.expected_trim_pairs:
            raise ValueError(f"{self.scale_tier}: expected_trim_pairs mismatch")
        if self.expected_trim_pairs * self.n_markets != self.expected_coupling_rows:
            raise ValueError(f"{self.scale_tier}: expected_coupling_rows mismatch")
        if any(tl <= 0.0 for tl in self.time_limits) or not self.time_limits:
            raise ValueError(f"{self.scale_tier}: time_limits must be non-empty positive")
        if any(g < 0.0 for g in self.mip_rel_gaps) or not self.mip_rel_gaps:
            raise ValueError(f"{self.scale_tier}: mip_rel_gaps must be non-empty non-negative")
        return self


class ScalabilityConfig(BaseModel):
    """Top-level pre-registered Stage 6 computational scalability benchmark config."""

    root_seed: int = Field(gt=0)
    seed_offset: int = Field(gt=0)
    regime: RegimeId = "M"
    policy_mode: PolicyModeId = "P1"
    formulations: List[FormulationId]
    tiers: List[ScalabilityTierConfig]


def load_scalability_config(path: str | Path) -> ScalabilityConfig:
    """Load and validate the Stage 6 scalability YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return ScalabilityConfig.model_validate(raw)


