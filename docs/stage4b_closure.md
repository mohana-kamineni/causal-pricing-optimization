# Stage 4B Closure Report

**Project:** `causal-pricing-optimization`  
**Stage:** Stage 4B Closure (Fallback-Mid `S1–S4`, `rep=0` Integrated Pilot)  
**Pre-Closure Commit:** `a660a7f97f7fd0d3875f9751e9f868e4f5a690f4` (`main`)

---

## 1. Artifact Preservation & Reconciliation (`results/stage4b_pilot/`)

All original Stage 4B pilot result files are preserved unmodified in [results/stage4b_pilot/](../results/stage4b_pilot). Independent reconciliation of [pilot_policy_results.csv](../results/stage4b_pilot/pilot_policy_results.csv) and [pilot_conditional_regret_summary.csv](../results/stage4b_pilot/pilot_conditional_regret_summary.csv) confirms:

- **Row Inventory (`744` total rows):**
  - `648` estimated policy rows (`4` scenarios $\times$ `3` tracks $\times$ `3` estimators $\times$ `3` policies $\times$ `2` formulations $\times$ `3` regimes).
  - `24` `oracle_het`, `24` `oracle_seg`, `24` `reference_zero_discount`, `24` `reference_fixed_4pct` rows.
- **Policy Solver Statuses (`648` rows):** `389` `proven_optimal`, `240` `infeasible`, `19` `feasible_timeout_incumbent`, `0` solver errors or timeout-without-incumbent.
- **Policy Failure Categories (`648` rows):**
  - `feasible_evaluated`: `107`
  - `timeout_incumbent_gt_feasible`: `18` (`S4 controlled L`)
  - `timeout_incumbent_gt_infeasible`: `1` (`S3 shared_baseline M1 P3 Coupled T`)
  - `input_feasible_gt_infeasible`: `282` (`optimisation_input_feasible == True` under biased forecasts/point elasticities, `ground_truth_feasible == False`)
  - `solver_infeasible`: `240`
- **Conditional Regret Denominators (`648` policy rows):**
  - `n_opt_input_feasible = 408`, `n_gt_feasible = 125`, `n_regret_het_eligible = 125`, `n_regret_seg_eligible = 0`.
  - All `523` ineligible policy rows retain `NaN` (zero cases of `0.0` regret imputation).
  - Summed summary denominators in `pilot_conditional_regret_summary.csv` match `n_total = 648`, `n_gt_feasible = 125`, `n_regret_het_eligible = 125`.

---

## 2. Structural Expected Demand vs. Realized Stochastic Sales

Per `mathematical_specification.md` §2.7 (lines 100–103) and §5.1 (lines 189–190), all Stage 4B oracles and ground-truth policy evaluations operate strictly on **structural expected counterfactual demand** conditioning on $\mathcal{F}^{\text{truth}}_{imw} = (X_{imw}, U_{imw}, \beta_{imw})$:
$$q_{imk}^{\text{true}} := \mathbb{E}_{u,\nu,\xi}\!\left[\sum_{w \in Q^*} Y_{imw}(d_k) \;\middle|\; \mathcal{F}^{\text{truth}}_{im}\right] = \sum_{w \in Q^*} \mu_{imw}^{0,\text{true}}\,(1 - d_k)^{\beta_{imw}}$$
with exact Jensen disturbance offset $-\frac{1}{2}\sigma_\epsilon^2$ integrated out ($\mathbb{E}[\exp(-\frac{1}{2}\sigma_\epsilon^2 + u_{im} + \nu_{mw} + \xi_{imw})] = 1$). By contrast, **realized stochastic sales** (`q_realized_stochastic = sum_w mu0_{imw} (1-d_k)^{beta_{imw}} exp(-0.5*sigma_eps^2 + eps_total)`) reflect one single-quarter random disturbance draw and are **not** used in primary oracle optimization, constraint feasibility checks, or primary expected-profit regret.

---

## 3. Segment Oracle Verification & Causes of `oracle_seg` Ground-Truth Infeasibility

- **Alignment with Frozen Specification:** `solve_segment_oracle` matches `mathematical_specification.md` §5.1 (`constant-elasticity policy demand` $\tilde{\mu}^0_{im,Q^*} (1 - d_k)^{\tilde{\varepsilon}_s}$ with $\tilde{\mu}^0_{im,Q^*} = \sum_{w \in Q^*} \mu^{0,\text{true}}_{imw}$ and historical segment structural APE `theta_ape_hist` from `ground_truth.segment_estimands`).
- **Decomposed Cause of `oracle_seg` `0/8` GT Feasibility in Regime `L`:** Across `S1–S4`, `oracle_seg` solved to `proven_optimal` (`0` model-space violations) yet violated `1–3` tight product inventories (`p21, p22, p23, p31, p33, p34, p35`) under exact heterogeneous evaluation. Decomposing `q(d=0.15)` gaps (`q_het - q_seg(theta_ape_hist)`) on the violated products separates **aggregation/heterogeneity** (`q_het - q_seg(fut_beta_mean)`) from **historical-vs-future elasticity drift** (`q_seg(fut_beta_mean) - q_seg(theta_ape_hist)`):
  - **S1 (`fut - hist = +0.01718`):** `p21` (`+276.5 = +326.43` aggregation/convexity `- 49.93` drift), `p31` (`+62.85 = +94.53 - 31.68`), `p34` (`+11.91 = +40.49 - 28.58`).
  - **S2 (`+0.00730`):** `p34` (`+251.64 = +263.94 - 12.30`).
  - **S3 (`-0.01667`):** `p23` (`+476.03 = +429.80 + 46.23`), `p35` (`+140.10 = +111.61 + 28.49`).
  - **S4 (`+0.01713`):** `p22` (`+576.68 = +643.70 - 67.02`), `p33` (`+199.22 = +235.97 - 36.75`).
  - Thus `oracle_seg` GT infeasibility reflects **both** within-segment product/market/weekly heterogeneity (and Jensen convexity) **and** historical-to-future $Q^*$ elasticity drift (which reinforced overshoot by `10%–20%` in `S3` and partially offset it in `S1, S2, S4`). It is not attributed solely to Jensen convexity.

---

## 4. Integrity & Test Verification Prior to Commit

- Stage 0 SHA-256 manifest: `6 / 6` exact matches.
- Stage 2C artifact manifest: `216 / 216` exact matches.
- Complete `pytest -v` test suite: **`66 / 66` passed (`308.13 s`)** across all modules (`dgp`, `environment`, `estimators`, `forecasting`, `optimisation`, `readiness`, `evaluation`).
