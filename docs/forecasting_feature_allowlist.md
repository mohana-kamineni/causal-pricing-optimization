# Baseline Demand Forecasting Feature Allowlist & Boundary Specification (Stage 3A)

**Project:** `causal-pricing-optimization`  
**Modules:** `src/causal_pricing/forecasting/boundaries.py`, `features.py`, `models.py`  
**Date:** 2026-12-06

---

## 1. Chronological Panel Boundaries & Ambiguity Resolution

`resolve_forecast_boundaries()` reads `t_hist`, `t_train`, and `t_plan` dynamically from `HistoricalAccessiblePanel` and `FuturePlanningFeatures`—never hard-coding `Main` week cutoffs (`182`, `208`, `209..221`) into `Dev` or `Fallback-Mid`.

- **Registered Configuration Mapping:**

| Tier | $N_p \times N_m$ | Hist Window | Train Window ($\hat{\varepsilon}^{\text{val}}$, Model Fit) | Rolling Validation Origins $w_0$ | Val Target Window ($V_h$, WAPE, Duan Smearing) | Full Refit Window ($\hat{\varepsilon}^{\text{full}}$, $F^*$ Refit) | Planning Origin | Planning Horizon $Q^*$ |
|---|---:|---|---|---|---|---|---|---|
| **`Dev`** | `18 × 10` | `1..104` | `1..78` | `{78, 85, 91}` (`+0, +7, +13`) | `79..104` | `1..104` | `104` | `105..117` (`h=1..13`) |
| **`Fallback-Mid`** | `36 × 20` | `1..104` | `1..78` | `{78, 85, 91}` (`+0, +7, +13`) | `79..104` | `1..104` | `104` | `105..117` (`h=1..13`) |
| **`Main`** | `36 × 20` | `1..208` | `1..182` | `{182, 189, 195}` (`+0, +7, +13`) | `183..208` | `1..208` | `208` | `209..221` (`h=1..13`) |

- **Resolved Stage 0 Underspecification (`Fallback-Mid` / `Dev` Rolling Origins & Hyperparameters):**
  `docs/mathematical_specification.md` §4 literally wrote `Main` origins `{182, 189, 195}` without writing the `T_hist = 104` formula or F1–F3 regularization values (`configs/forecasting.yaml`). Without altering any frozen Stage 0 document, `configs/forecasting.yaml` resolves both minimally:
  1. Rolling validation origins are defined relative to `t_train` using `rolling_origin_offsets: [0, 7, 13]` $\implies$ `{78, 85, 91}` for `Dev`/`Fallback-Mid` (all `w_0 >= 52`, `w_0 + h in 79..104`) and `{182, 189, 195}` for `Main`.
  2. Candidate hyperparameters (`F1` 13-week trailing mean + 52-week centered seasonal anomaly; `F2` `Ridge(alpha=10.0)` with `StandardScaler` + product/segment `OneHotEncoder`; `F3` `HistGradientBoostingRegressor(max_iter=150, max_depth=6, learning_rate=0.05, min_samples_leaf=30, l2_regularization=1.0, max_bins=255)`) and smearing safety caps (`min_calibration_samples=10`, `max_abs_log_residual=5.0`) are frozen in `configs/forecasting.yaml`.

---

## 2. Explicit Forecasting Feature Allowlist (`FORECAST_FEATURE_ALLOWLIST`)

All supervised inputs for `F2_Panel_Ridge` and `F3_HGB_Direct` must match `FORECAST_FEATURE_ALLOWLIST` **exactly** (`validate_forecast_feature_matrix()`):

| Group | Columns | Availability / Origin Rule |
|---|---|---|
| **Shifted Target Lags** | `y_tilde_lag0`, `y_tilde_lag1`, `y_tilde_lag3`, `y_tilde_lag51`, `y_tilde_roll13_mean` | Computed solely from $\tilde{y}^0_{imw} = y_{imw} - \hat{\varepsilon}_{s(i)}^{\text{econ}}\tau_{imw}$ at $w \le w_0$ (`lag0` at $w_0$, `roll13_mean` over $[w_0-12, w_0]$; requires $w_0 \ge 52$). |
| **Origin-Frozen Covariates** | `x_macro_origin`, `x_inv_origin` | Dynamic macro and inventory states frozen at $w_0$: $x^{(1)}_{m, w_0}$, $x^{(3)}_{im, w_0}$. |
| **Persistent Catalog / Market** | `mkt_gdp`, `mkt_log_size`, `mkt_ev_ready`, `mkt_tax`, `prod_log_price`, `prod_ev_score`, `prod_co2_std` | Time-invariant structural features ($W_m^{\text{mkt}}$, $W_i^{\text{prod}}$). |
| **Deterministic Target-Week** | `x_age`, `sin_annual`, `cos_annual`, `sin_semi`, `cos_semi`, `week_scaled` | Known deterministic calendar/lifecycle schedule evaluated at $w_{\text{target}} = w_0 + h$. |
| **Indexing / Categoricals** | `horizon`, `product_id`, `segment_id` | Direct horizon $h \in \{1,\dots,13\}$ and product/segment identifiers (`market_id` excluded from regressors). |

---

## 3. Explicitly Forbidden Variables (`FORBIDDEN_FORECAST_INPUT_FEATURES`)

Any presence of these columns raises `ValueError`:
- All `TRUTH_ONLY_COLUMNS` (`true_mu0`, `beta_imw`, `latent_tau`, `u_unobserved`, `eps_u`, `eps_nu`, `eps_xi`, `epsilon_total`, `m0_lat`, `m0_obs`, `var_tau_cond`, `cov_u_tau_cond`, `expected_demand_obs`, `mean_elasticity`, `delta_prod`, `delta_mkt`, `delta_x`, `realized_q_factor`, `q_true_expected`, `q_realized_stochastic`).
- Stochastic target-week or post-origin covariates: `x_macro`, `x_comp`, `x_inv`.
- Target/treatment realizations or proxies: `discount_rate`, `log_discount_treat`, `unit_sales`, `log_sales`, `y_tilde_0`.
- Static structural keys/leak-prone columns excluded from direct features: `market_id`, `list_price`, `unit_cost`, `baseline_margin_ratio`, `co2_g_km`, `powertrain`, `origin_week`, `target_week`.

---

## 4. Information Boundaries & Duan Smearing Rules

1. **Discount-Stripping Target Boundary:** Validation examples (`w_tgt <= t_train` and validation window `t_train+1..t_hist`) strictly use $\hat{\varepsilon}^{\text{val}}_s$ fitted on $w \in \{1, \dots, t_{\text{train}}\}$. Full planning refit uses $\hat{\varepsilon}^{\text{full}}_s$ fitted on $w \in \{1, \dots, t_{\text{hist}}\}$. Deployment inputs use $\hat{\varepsilon}_s^{\text{econ}} \in [-10.0, -0.05]$, kept distinct from unmodified statistical $\hat{\theta}_s$.
2. **No Training-Into-Validation Leakage:** Validation training rows require `origin_week + horizon <= t_train`; rolling validation features at origin `w0` strictly slice the panel to `week <= w0`.
3. **Horizon-Specific Winsorised Duan (1983) Smearing:** Computed **globally across `(i, m, w0)` per horizon `h = 1..13`** strictly from out-of-sample rolling validation residuals (`r = y_tilde^0 - y_hat^0` on `w in [t_train+1, t_hist]`): $\hat{\phi}_h = \frac{1}{|V_h|}\sum_{V_h}\exp(\text{clip}(r, -5, 5))$. Because extreme residuals outside `[-5, +5]` are winsorised prior to exponentiation, this implements **winsorised Duan smearing**. Non-finite residuals are excluded and counted; horizons with `< min_calibration_samples (10)` fall back cleanly to `1.0` with an explicit warning. Final refit uses only `t_hist` data and never alters $\hat{\phi}_h$.
4. **Track Isolation:**
   - **Controlled True (`EvaluationGroundTruth` only):** Known `sum_{w in Q*} true_mu0`; never imported inside `src/causal_pricing/forecasting/`.
   - **Shared-Baseline Operational (`shared_baseline`):** Single common forecast driven by `M3_DoubleML_PLR` (`shared_reference_estimator`), bit-identical across competing policy runs.
   - **Estimator-Specific Operational (`estimator_specific`):** Independent runs per estimator (`M1`, `M2`, `M3`).
