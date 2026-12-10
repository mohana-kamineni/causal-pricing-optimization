# Data Dictionary: Model-Accessible vs. Truth-Only Variables

**Project:** `causal-pricing-optimization`  
**Stage:** Gate 1B — Explicit Schema & Access Boundary Specification  
**Date:** 2026-12-06  

---

## 1. Historical Model-Accessible Panel (`HistoricalAccessiblePanel`)
Strictly restricted to historical weeks $w \in \{1, \dots, T_{\text{hist}}\}$ (`train_view`: $w \le T_{\text{train}}$; `validation_view`: $T_{\text{train}} < w \le T_{\text{hist}}$).

| Column | Type | Domain / Description | Access Boundary |
|---|---|---|---|
| `product_id` | `int` | Synthetic vehicle index ($0 \dots N_p - 1$) | Accessible |
| `market_id` | `int` | Synthetic market index ($0 \dots N_m - 1$) | Accessible (cluster ID only; excluded from DML $X$ one-hots) |
| `segment_id` | `int` | Segment identifier ($1 \dots 6$) | Accessible |
| `week` | `int` | Historical week index ($1 \dots T_{\text{hist}}$) | Accessible |
| `list_price` | `float` | Exogenous MSRP $P_i^0$ (EUR) | Accessible |
| `unit_cost` | `float` | Unit variable cost $C_i$ (EUR) | Accessible |
| `baseline_margin_ratio` | `float` | List margin ratio $m_i^0 = (P_i^0 - C_i)/P_i^0$ | Accessible |
| `co2_g_km` | `float` | Simulated tailpipe $\text{CO}_2$ rating ($\text{g/km}$) | Accessible |
| `powertrain` | `str` | `ICE`, `PHEV`, or `BEV` | Accessible |
| `mkt_gdp` | `float` | Standardized market purchasing-power index $w_{m,1}$ | Accessible |
| `mkt_log_size` | `float` | Market log size multiplier $w_{m,2} = \ln A_m$ | Accessible |
| `mkt_ev_ready` | `float` | Market EV readiness index $w_{m,3}$ | Accessible |
| `mkt_tax` | `float` | Market structural tax/incentive index $w_{m,4}$ | Accessible |
| `prod_log_price` | `float` | Standardized catalog $\ln P_i^0$ ($w_{i,1}$) | Accessible |
| `prod_ev_score` | `float` | Numeric EV score $w_{i,2} \in \{0.0, 0.5, 1.0\}$ | Accessible |
| `prod_co2_std` | `float` | Standardized catalog $\text{CO}_2$ rating ($w_{i,3}$) | Accessible |
| `x_macro` | `float` | Market weekly macro AR(1) index $x^{(1)}_{mw}$ ($\rho=0.88$) | Accessible |
| `x_comp` | `float` | Weekly competitor promo AR(1) index $x^{(2)}_{imw}$ ($\rho=0.60$) | Accessible |
| `x_inv` | `float` | Weekly inventory pressure AR(1) index $x^{(3)}_{imw}$ ($\rho=0.70$) | Accessible |
| `x_age` | `float` | Staggered model lifecycle age $x^{(4)}_{iw} \in [0, 1]$ | Accessible |
| `sin_annual`, `cos_annual` | `float` | Annual seasonality harmonics ($\sin/\cos(2\pi w/52)$) | Accessible |
| `sin_semi`, `cos_semi` | `float` | Semi-annual harmonics ($\sin/\cos(4\pi w/52)$) | Accessible |
| `week_scaled` | `float` | Scaled week index $w / T_{\text{hist}}$ | Accessible |
| `discount_rate` | `float` | Observed weekly discount $d_{imw} \in [0.00, 0.20]$ | Accessible |
| `log_discount_treat` | `float` | Observed log-price treatment $\tau_{imw} = \ln(1 - d_{imw})$ | Accessible |
| `unit_sales` | `float` | Realized weekly unit demand $Y_{imw} = \exp(y_{imw}) > 0$ | Accessible |
| `log_sales` | `float` | Realized log weekly demand $y_{imw}$ | Accessible |

---

## 2. Catalog & Market Info (`CatalogAndMarketInfo`)
Static structural tables exposed to forecasting, constraint calibration, and MILP builders:
- `products`: `product_id`, `segment_id`, `segment_name`, `list_price`, `unit_cost`, `baseline_margin_ratio`, `powertrain`, `prod_ev_score`, `co2_g_km`, `prod_log_price`, `prod_co2_std`.
- `markets`: `market_id`, `mkt_gdp_raw`, `mkt_size_factor`, `mkt_gdp`, `mkt_log_size`, `mkt_ev_ready`, `mkt_tax`.
- `related_pairs`: `pair_id`, `segment_id`, `base_product_id`, `high_product_id`, `list_price_gap`, `delta_min`, `delta_max`.
- `discount_grid`: `(0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15)`.

---

## 3. Future Planning Features (`FuturePlanningFeatures`)
Strictly restricted to planning horizon $w \in \{T_{\text{hist}}+1, \dots, T_{\text{hist}}+13\}$ (`horizon` $h \in \{1, \dots, 13\}$) using **only information known at forecast origin $w_0 = T_{\text{hist}}$**:
- Identifiers & static attributes: `product_id`, `market_id`, `segment_id`, `week`, `horizon`, `list_price`, `unit_cost`, `baseline_margin_ratio`, `co2_g_km`, `powertrain`, `mkt_*`, `prod_*`.
- Origin-frozen covariates: `x_macro_origin` ($x^{(1)}_{m, w_0}$), `x_inv_origin` ($x^{(3)}_{im, w_0}$).
- Deterministic target-week features: `x_age`, `sin_annual`, `cos_annual`, `sin_semi`, `cos_semi`, `week_scaled`.
- **Explicitly Excluded:** Future `x_macro`, `x_comp`, `x_inv` ($w > T_{\text{hist}}$), future `discount_rate`, `log_discount_treat`, `unit_sales`, `log_sales`, and all truth-only variables.

---

## 4. Evaluation-Only Ground Truth (`EvaluationGroundTruth`)
Inaccessible to all estimators, forecasters, and MILP policy builders (except Controlled Mode passing `true_mu0` via benchmark harness):

| Table / Field | Truth-Only Variables | Purpose |
|---|---|---|
| `historical_truth` | `true_mu0`, `beta_imw`, `latent_tau`, `u_unobserved`, `eps_u`, `eps_nu`, `eps_xi`, `epsilon_total`, `m0_lat`, `m0_obs`, `var_tau_cond`, `cov_u_tau_cond`, `expected_demand_obs` | Historical DGP audit & confounding diagnostics |
| `future_weekly_truth` | `true_mu0`, `beta_imw`, `u_unobserved`, `eps_u`, `eps_nu`, `eps_xi`, `epsilon_total` | Weekly structural demand over $Q^*$ |
| `future_quarterly_counterfactuals` | `q_true_expected` ($\sum_{w \in Q^*} \mu^0_{imw}(1-d_k)^{\beta_{imw}}$), `q_realized_stochastic`, `true_profit_expected`, `true_discount_spend_expected`, `true_emissions_mass_expected` | Heterogeneous Oracle & independent policy evaluation |
| `segment_estimands` | `theta_nominal_bar`, `theta_ape_hist`, `theta_ape_train`, `theta_plr_struct_hist`, `theta_plr_obs_hist`, `theta_plr_struct_train`, `theta_plr_obs_train`, `ovb_gap_hist`, `overlap_gap_hist`, `mean_var_tau_cond_hist` | Exact population/sample estimand recovery evaluation |
| `product_heterogeneity` / `market_heterogeneity` | $\delta_i^{\text{prod}}$, $\delta_m^{\text{mkt}}$ | Heterogeneity verification |
