# Causal Estimator Feature Allowlist & Information Boundaries (Stage 2A)

**Project:** `causal-pricing-optimization`  
**Module:** `src/causal_pricing/estimation/boundaries.py`  
**Date:** 2026-12-06  

---

## 1. Purpose and Enforcement

`prepare_segment_estimation_frame()` constructs a validated `SegmentEstimationFrame` strictly inside the registered historical estimation window ($w \in [1, T_{\text{hist}}]$ for primary estimation; $w \in [1, T_{\text{train}}]$ for validation forecasting). Any truth-only column, future planning column, outcome-derived variable, or treatment-derived proxy outside the allowlist is stripped or rejected with a `ValueError`.

---

## 2. Explicit Allowlist & Variable Roles

| Column | Role | M1 (Naive OLS) | M2 (Adjusted OLS) | M3 (`DoubleMLPLR` / Manual DML) | Notes |
|---|---|---|---|---|---|
| `log_sales` | Outcome $y_{imw}$ | Target | Target | Target | $\ln Y_{imw}$ |
| `log_discount_treat` | Treatment $\tau_{imw}$ | Regressor | Regressor | Treatment | $\ln(1 - d_{imw}) \le 0$ |
| `market_id` | Cluster ID | CR1 cluster | CR1 cluster | `cluster_cols` & CR variance | **Excluded** from $X$; never one-hot encoded |
| `segment_id` | Stratification key | Segment filter | Segment filter | Segment filter | Constant within segment estimation |
| `product_id` | Product FE / ID | Excluded | Within-segment FE (`drop_first=True`) | Fold-local `OneHotEncoder` | Safe under market-grouped CV (all products appear in all markets) |
| `mkt_gdp`, `mkt_log_size`, `mkt_ev_ready`, `mkt_tax` | Persistent market covariates $W_m^{\text{mkt}}$ | Excluded | Control | Nuisance feature | Enables generalization to held-out markets |
| `prod_log_price`, `prod_ev_score`, `prod_co2_std` | Persistent product attributes $W_i^{\text{prod}}$ | Excluded | Excluded (spanned by `product_id` FEs) | Nuisance feature | Prevents rank deficiency in M2 while aiding tree splits in M3 |
| `x_macro`, `x_comp`, `x_inv`, `x_age` | Time-varying covariates $X_{imw}^{\text{tv}}$ | Excluded | Control | Nuisance feature | Pre-treatment / predetermined at $w$ |
| `sin_annual`, `cos_annual`, `sin_semi`, `cos_semi`, `week_scaled` | Deterministic calendar $X_w^{\text{time}}$ | Excluded | Control | Nuisance feature | Deterministic weekly trend & seasonality |

---

## 3. Explicitly Forbidden Columns (`FORBIDDEN_ESTIMATOR_COLUMNS`)

1. **Ground-Truth Variables:** `true_mu0`, `beta_imw`, `latent_tau`, `u_unobserved`, `eps_u`, `eps_nu`, `eps_xi`, `epsilon_total`, `m0_lat`, `m0_obs`, `var_tau_cond`, `cov_u_tau_cond`, `expected_demand_obs`, `mean_elasticity`, `delta_prod`, `delta_mkt`, `delta_x`, `realized_q_factor`, `q_true_expected`, `q_realized_stochastic`.
2. **Outcome/Treatment-Derived Proxies:** `unit_sales` (exponential of outcome), `discount_rate` (nonlinear transform of treatment).
3. **Future-Window Variables:** `horizon`, `x_macro_origin`, `x_inv_origin`, and any row with $w > T_{\text{hist}}$ (or $w > T_{\text{train}}$ in `"train"` mode).
