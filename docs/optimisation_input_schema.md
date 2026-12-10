# Stage 4 Optimisation Input Schema & Boundary Specification (Stage 3B)

**Project:** `causal-pricing-optimization`  
**Module:** [`src/causal_pricing/forecasting/readiness.py`](../src/causal_pricing/forecasting/readiness.py)  
**Date:** 2026-12-06

---

## 1. Boundary Principle & Truth Isolation

`OptimisationPolicyInputs` is constructed strictly from `HistoricalAccessiblePanel`, `CatalogAndMarketInfo`, `FuturePlanningFeatures`, `ForecastRunResult`, and validated `SegmentEstimate` outputs. `readiness.py` does **not** import `EvaluationGroundTruth` or `simulator.py`:

- **Accessible Operational Inputs (Allowed):** `product_market_df`, `segment_elasticity_df`, `related_pairs_df`, `discount_options_df`, `calibration` (`W_cal = [t_hist - t_plan + 1, t_hist]`), and policy track identifiers.
- **Evaluation-Only Objects (Strictly Excluded from MILP Policy Construction):** Weekly `true_mu0` (`t_hist+1 .. t_hist+13`), weekly heterogeneous elasticities `beta_imw`, exact quarterly counterfactual demand `q_true_expected`, structural oracle decisions $z^{\text{oracle, het}}$, and unobservable disturbance terms (`u_unobserved`, `epsilon_total`).

---

## 2. Schema of `OptimisationPolicyInputs`

### 2.1 Top-Level Metadata
`config_tier`, `scenario_id`, `replication_id`, `track_name` (`shared_baseline` or `estimator_specific`), `estimator_source`, `t_hist` (`104` Fallback-Mid / Dev; `208` Main), `t_plan` (`13`), `plan_start..plan_end` (`105..117` or `209..221`), `discount_grid = (0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15)`.

### 2.2 Product-Market Table (`product_market_df`, `N_p × N_m` Unique Rows)
Unique key: `(product_id, market_id)` (`720` rows on `Fallback-Mid` / `Main`; `180` rows on `Dev`):

| Column | Definition |
|---|---|
| `product_id`, `market_id`, `segment_id`, `segment_name` | Product, market, and segment keys (`0`-based IDs, `1`-based segment) |
| `list_price` ($P_i^0$), `unit_cost` ($C_i$) | Exogenous list price and unit variable cost (EUR) |
| `baseline_margin_ratio` ($m_i^0$), `contribution_margin_d0` | $(P_i^0 - C_i)/P_i^0$ and $(P_i^0 - C_i)$ at $d = 0$ |
| `powertrain`, `co2_g_km` ($e_i$), `prod_ev_score` | Powertrain class, $\text{CO}_2$ mass ($\text{g/km}$), EV score |
| `mu0_hat_quarterly` ($\hat{\mu}^0_{im, Q^*}$) | Exact 13-week sum of operational baseline forecasts (`shared_baseline` bit-identical across policies) |
| `q_obs_cal_im`, `r_obs_cal_im` | Realized historical calibration-quarter units ($\sum_{W_{\text{cal}}} Y_{imw}$) and list-price revenue |

### 2.3 Segment Elasticity Contract (`segment_elasticity_df`, `6` Unique Rows)
Distinguishes unmodified statistical inference outputs from economically restricted deployment parameters:

| Column | Definition / Policy Rule |
|---|---|
| `segment_id`, `segment_name`, `estimator_name` | Unique segment identifier (`1..6`) and estimator label (`M1`/`M2`/`M3`) |
| `status`, `is_deployable` | `True` iff `status == 'ok'` and all point/interval values are finite |
| `theta_hat`, `se_cr`, `ci_stat_low`, `ci_stat_high`, `df_clusters` | **Unmodified** statistical estimate and marginal $t_{G-1}$ confidence interval |
| `econ_point` | Economically restricted point input $\text{clip}(\hat{\theta}_s, -10.0, -0.05)$ for `P1`/`P2` (`NaN` if `!is_deployable`) |
| `econ_ci_low`, `econ_ci_high` | Economically restricted interval $\text{CI}^{\text{stat}}_{s, 0.95} \cap [-10.0, -0.05]$ for `P3` |
| `empty_econ_intersection`, `sign_violation`, `bound_violation`, `econ_clipped_point` | Separate violation indicators (`sign_violation`: $\hat{\theta}_s \ge 0$; `bound_violation`: $\hat{\theta}_s < 0$ outside $[-10.0, -0.05]$) |
| `violation_handling_note` | Explicit classification string (e.g., `admissible_ok`, `empty_econ_intersection_clamped_singleton`, `undeployable_failed:...`) |

**Invalid Estimates & Empty Economic Intersections Handling (No Silent Oracle Substitution):**
1. **Unavailable / Failed / Non-Finite Estimate (`is_deployable = False`):** Statistical and economic scalars remain `NaN`; downstream Stage 4 MILP builders reject deployment and log `infeasible`/`failed` cleanly without substituting oracle values.
2. **Sign or Parameter-Bound Violation (`status = 'ok'`):** Unmodified statistical outputs stay intact; `econ_point` clamps to `[-10.0, -0.05]` with separate `sign_violation` or `bound_violation` flags.
3. **Empty Economic Uncertainty Intersection (`empty_econ_intersection = True`):** Unmodified `CI_stat` stays intact; `econ_ci_low == econ_ci_high` clamps deterministically to the nearest boundary (`-0.05` if `ci_stat_low > -0.05`, `-10.0` if `ci_stat_high < -10.0`) so `P3` receives a logged singleton box without failing silently or borrowing ground truth.

### 2.4 Coupled Constraints & Discount Grid Tables
- **`related_pairs_df`:** `pair_id`, `segment_id`, `base_product_id`, `high_product_id`, `list_price_gap`, `delta_min`, `delta_max` (`18` pairs on `Fallback-Mid` / `Main`; `6` on `Dev`).
- **`discount_options_df`:** `(N_p × 8)` precomputed unit economics (`tier_k`, `discount_rate`, `effective_price = P_i^0(1-d_k)`, `unit_margin = P_i^0(1-d_k) - C_i`, `margin_eligible_8pct` binary indicator $m_{imk} \ge 0.08 P_i^0$).
- **`AccessibleCalibrationInputs`:** Aggregates `q_obs_cal_i` (inventory caps), `s_bev_obs_cal_m` (market BEV share floors), `r_obs_cal_s` / `r_obs_cal_m` / `global_revenue_cal` (discount budgets), and `fleet_co2_obs_cal` (fleet emissions target) strictly from historical calibration quarter `W_cal` (`92..104` on `Fallback-Mid` / `Dev`; `196..208` on `Main`).
