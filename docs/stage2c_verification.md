# Stage 2C Verification Report — Registered Monte Carlo Elasticity Benchmark

**Repository:** `causal-pricing-optimization`  
**Stage:** Stage 2C (Registered Monte Carlo Elasticity Benchmark)  
**Baseline Commit (Stage 2B):** `bec2102` on branch `main` (`test: verify Main elasticity benchmark and computational feasibility`)  
**Frozen Protocol Compliance:** No forecasting, MILP optimisation, policy evaluation, or optional IV extensions were implemented or executed. No additional frameworks were installed.

---

## 1. Computational Configuration Selection (`Main` vs `Fallback-Mid`)

Per `docs/research_protocol.md` §3.2, single-replication computational probes were executed sequentially (`OMP_NUM_THREADS=1`) on `S3, rep=0` with `n_rep=1` before selecting the Stage 2C Monte Carlo benchmark configuration:

| Configuration | Dimensions (`P × M × W`, Folds, `n_rep`) | DGP Time (s) | DML (`M3`) Sum (s) | Total Time (s) | RSS (MB) | Peak Working Set (MB) | Projected `R=20` | Projected `R=50` | Projected `R=100` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Main (n_rep=1)` | `36 × 20 × 208`, `5` folds, `n_rep=1` | `0.16` | `49.19` | `49.71` | `281.02` | `366.32` | `1.10 h` | `2.76 h` | `5.52 h` |
| `Fallback-Mid (n_rep=1)` | `36 × 20 × 104`, `5` folds, `n_rep=1` | `0.15` | `28.02` | `28.36` | `249.39` | `291.20` | `0.63 h` | `1.58 h` | `3.15 h` |

**Decision (Strictly Computational):**  
Because `Main (n_rep=1)` recorded `49.19 s` for DML estimation on `S3, rep=0`—exceeding the frozen `45 s` stopping-rule threshold in `docs/research_protocol.md` §3.2 (and projecting `5.52 h > 4.0 h` at `R=100`)—the registered **`Fallback-Mid` (`n_rep=1`, `36` products, `20` markets, `104` historical weeks, `5` market-grouped cross-fitting folds)** configuration was engaged cleanly for Stage 2C.

**Configuration Comparability Policy:**  
No `Dev`, `Main (n_rep=3)`, or `Main (n_rep=1)` pilot runs were reused, pooled, or merged into `Fallback-Mid` results. All headline Monte Carlo tables and figures below reflect strictly the `R=50` `Fallback-Mid (n_rep=1)` campaign (`12,480` panel rows per segment per replication).

---

## 2. Execution & Interim `R=20` Checkpoint Verification

The benchmark (`experiments/run_stage2c_benchmark.py`) ran across `4` scenarios (`S1–S4`) × `50` replications (`200` scenario-replications, `6` segments × `3` estimators = `3,600` estimator fits):

- **Interim `R=20` Checkpoint ([interim_r20_checkpoint.json](../results/stage2c/interim_r20_checkpoint.json)):**
  - `completed_replications`: `20`
  - `elapsed_hours`: `0.5521934916388839`
  - `projected_r50_hours`: `1.3804837290972096`
  - `runtime_cap_hours`: `4.0`
  - `continue_to_r50`: `true`
- **Completed `R=50` Campaign & Independent Reconciliation:**
  - **Rows saved & key uniqueness:** `3,600` rows in `fallback_mid_results.csv` with `3,600` unique `(scenario, replication, segment_id, estimator)` keys (`config_tier = ['fallback_mid']`, `n_rep = [1]` strictly; zero configuration pooling).
  - **Independent reconciliation:** All `200` `replication_aggregates.csv` rows, `12` `scenario_summary.csv` rows, `72` `segment_summary.csv` rows, and `8` `paired_comparisons.csv` rows reconcile against `fallback_mid_results.csv` within `<= 1e-12` tolerance.
  - **Total wall time:** `83.33 min` (`1.389 h`)
  - **Per scenario-replication runtime (`runtime_memory_log.csv`, `n=200`):** mean `24.976 s` (`SD = 6.504 s`), min `16.190 s`, 25% `18.706 s`, median `24.639 s`, 75% `31.268 s`, max `38.291 s`
  - **Peak memory (`runtime_memory_log.csv`):** max `peak_wset_mb = 574.95703125 MB` (`575.0 MB`)
  - **Checkpoints exclusion:** `.gitignore` updated to exclude `results/**/checkpoints/`.

---

## 3. Aggregate Monte Carlo Results (`Fallback-Mid`, `n_rep=1`, `R=50`)

All `±` quantities below are Monte Carlo standard errors (`MCSE`) computed over `R = 50` independent replications from [scenario_summary.csv](../results/stage2c/scenario_summary.csv). Across all `12` scenario × estimator cells (`300` segment fits per cell), `failure_rate = 0.0` and `empty_econ_intersection_rate = 0.0`.

### 3.1 Structural Causal Target (`S1–S4`)

| Scenario | Estimator | Bias (± MCSE) | MAE (± MCSE) | RMSE | 95% Coverage (± MCSE) | Mean CI Width | Mean Fit Time (s) | Nuisance $R^2_Y$ / $R^2_D$ |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `S1` | `M1_Naive_OLS` | `+0.0070 (±0.0079 MCSE)` | `0.1220 (±0.0052 MCSE)` | `0.1520` | `0.9567 (±0.0115 MCSE)` | `0.6430` | `0.0073` | — |
| `S1` | `M2_Adjusted_OLS` | `-0.0005 (±0.0025 MCSE)` | `0.0339 (±0.0013 MCSE)` | `0.0435` | `0.9567 (±0.0104 MCSE)` | `0.1992` | `0.0718` | — |
| `S1` | `M3_DoubleML_PLR` | `+0.0103 (±0.0050 MCSE)` | `0.0739 (±0.0028 MCSE)` | `0.0947` | `0.9567 (±0.0115 MCSE)` | `0.3999` | `23.4391` | `0.7027 / -0.0169` |
| `S2` | `M1_Naive_OLS` | `+0.1430 (±0.0348 MCSE)` | `0.2371 (±0.0260 MCSE)` | `0.3191` | `0.9567 (±0.0217 MCSE)` | `1.3937` | `0.0076` | — |
| `S2` | `M2_Adjusted_OLS` | `-0.0031 (±0.0027 MCSE)` | `0.0336 (±0.0015 MCSE)` | `0.0425` | `0.9767 (±0.0083 MCSE)` | `0.2019` | `0.0731` | — |
| `S2` | `M3_DoubleML_PLR` | `+0.0290 (±0.0051 MCSE)` | `0.0717 (±0.0031 MCSE)` | `0.0909` | `0.9667 (±0.0106 MCSE)` | `0.3958` | `24.4437` | `0.7094 / 0.2684` |
| `S3` | `M1_Naive_OLS` | `-0.8156 (±0.0571 MCSE)` | `0.8248 (±0.0548 MCSE)` | `0.9290` | `0.5733 (±0.0528 MCSE)` | `1.7847` | `0.0079` | — |
| `S3` | `M2_Adjusted_OLS` | `+1.1284 (±0.0234 MCSE)` | `1.1284 (±0.0234 MCSE)` | `1.1443` | `0.0000` | `0.7987` | `0.0719` | — |
| `S3` | `M3_DoubleML_PLR` | `+0.1056 (±0.0049 MCSE)` | `0.1159 (±0.0044 MCSE)` | `0.1356` | `0.8633 (±0.0211 MCSE)` | `0.4013` | `25.2839` | `0.8038 / 0.3776` |
| `S4` | `M1_Naive_OLS` | `-3.8411 (±0.0261 MCSE)` | `3.8411 (±0.0261 MCSE)` | `3.8475` | `0.0000` | `0.9696` | `0.0076` | — |
| `S4` | `M2_Adjusted_OLS` | `-3.0614 (±0.0146 MCSE)` | `3.0614 (±0.0146 MCSE)` | `3.0640` | `0.0000` | `0.5426` | `0.0726` | — |
| `S4` | `M3_DoubleML_PLR` | `-4.0856 (±0.0043 MCSE)` | `4.0856 (±0.0043 MCSE)` | `4.0861` | `0.0000` | `0.3025` | `24.5679` | `0.6144 / 0.1684` |

*(In `S1`, mean cluster-robust standard errors `mean_se_cr` match empirical RMSE closely: `M1` `0.1536` vs `0.1520`; `M2` `0.0476` vs `0.0435`; `M3` `0.0955` vs `0.0947`.)*

### 3.2 `S4` Dual-Target Breakdown (Structural vs Observational PLR Target)

Because unobserved confounding breaks causal identification in `S4`, both structural ($\theta_{\text{struct}}$) and observational pseudo-true ($\theta_{\text{PLR,obs}}$) targets are reported from [scenario_summary.csv](../results/stage2c/scenario_summary.csv):

| Estimator | Structural Bias (± MCSE) | Structural MAE | Structural RMSE | Structural Cov | Observational Bias (± MCSE) | Observational MAE (± MCSE) | Observational RMSE | Observational Cov (± MCSE) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M1_Naive_OLS` | `-3.8411 (±0.0261 MCSE)` | `3.8411` | `3.8475` | `0.0000` | `+0.3792 (±0.0261 MCSE)` | `0.3854 (±0.0246 MCSE)` | `0.4391` | `0.6700 (±0.0443 MCSE)` |
| `M2_Adjusted_OLS` | `-3.0614 (±0.0146 MCSE)` | `3.0614` | `3.0640` | `0.0000` | `+1.1589 (±0.0149 MCSE)` | `1.1589 (±0.0149 MCSE)` | `1.1660` | `0.0000` |
| `M3_DoubleML_PLR` | `-4.0856 (±0.0043 MCSE)` | `4.0856` | `4.0861` | `0.0000` | `+0.1347 (±0.0044 MCSE)` | `0.1354 (±0.0043 MCSE)` | `0.1500` | `0.5867 (±0.0324 MCSE)` |

### 3.3 Paired Replication Comparisons (`M3_DoubleML_PLR - baseline`)

From [paired_comparisons.csv](../results/stage2c/paired_comparisons.csv) (`R=50` paired replications per scenario):

| Scenario | Comparison | `mean_diff_mae_struct` (± MCSE) | `m3_lower_mae_share` | `mean_diff_rep_rmse` (± MCSE) | `mean_diff_cov` (± MCSE) |
|---|---|---:|---:|---:|---:|
| `S1` | `M3 vs M2` | `+0.0401 (±0.0030 MCSE)` | `0.02` (`1/50`) | `+0.0490 (±0.0038 MCSE)` | — |
| `S1` | `M3 vs M1` | `-0.0481 (±0.0063 MCSE)` | `0.86` (`43/50`) | — | — |
| `S2` | `M3 vs M2` | `+0.0381 (±0.0031 MCSE)` | `0.04` (`2/50`) | `+0.0468 (±0.0036 MCSE)` | — |
| `S2` | `M3 vs M1` | `-0.1654 (±0.0261 MCSE)` | `0.90` (`45/50`) | — | — |
| `S3` | `M3 vs M2` | `-1.0125 (±0.0237 MCSE)` | `1.00` (`50/50`) | — | `+0.8633 (±0.0211 MCSE)` |
| `S3` | `M3 vs M1` | `-0.7089 (±0.0549 MCSE)` | `0.98` (`49/50`) | — | `+0.2900 (±0.0571 MCSE)` |
| `S4` | `M3 vs M2` | `+1.0242 (±0.0133 MCSE)` | `0.00` (`0/50`) | — | — |
| `S4` | `M3 vs M1` | `+0.2445 (±0.0246 MCSE)` | `0.08` (`4/50`) | — | — |

---

## 4. Scientific Findings, Negative Results & Diagnostics

1. **`S1` & `S2` (Parametric OLS Beats DML Under Correct Linear Specification):**
   Supporting Hypothesis `H1a`, `M2_Adjusted_OLS` outperforms `M3_DoubleML_PLR` in `98%` of `S1` replications (`MAE 0.0339` vs `0.0739`) and `96%` of `S2` replications (`MAE 0.0336` vs `0.0717`). In `S1` (randomised discounts), `M3`'s gradient-boosted (`HistGradientBoostingRegressor`) treatment nuisance model fits pure constant-propensity noise (`nuisance_r2_d = -0.0169`), adding estimation variance relative to parametric OLS while imposing ~`326×` longer fit runtime (`23.44 s` vs `0.072 s`).
2. **`S3` (DML Substantially Reduces Misspecification Bias Relative to OLS, While Retaining Finite-Sample Bias and Undercoverage):**
   In `S3` (non-linear confounding and heterogeneous elasticity), `M3_DoubleML_PLR` beats `M2_Adjusted_OLS` in `100%` of `50` replications (`MAE = 0.115897` vs `1.128365`, an **`89.73%`** MAE reduction; `RMSE = 0.1356` vs `1.1443`) and beats `M1_Naive_OLS` in `98%` of replications (`MAE = 0.115897` vs `0.824757`, an **`85.95%`** MAE reduction). However, `M3` does **not** eliminate nonlinear bias: it retains statistically significant positive finite-sample regularisation/smoothing bias (`+0.1056 ± 0.0049 MCSE`) on `Fallback-Mid` (`12,480` rows/segment, `n_rep=1`), depressing empirical 95% coverage to **`86.33% (±2.11% MCSE)`** rather than nominal `95%` (with per-segment coverage in [`segment_summary.csv`](../results/stage2c/segment_summary.csv) dropping to `80%` on `Midsize_Sedan` and `84%` on `Compact`).
3. **`S3` Economic Sign Violations vs Parameter-Bound Violations (`M2_Adjusted_OLS`, Unmodified Estimates Preserved):**
   The legacy boolean field `econ_sign_violation` in [`fallback_mid_results.csv`](../results/stage2c/fallback_mid_results.csv) and [`failure_warning_log.csv`](../results/stage2c/failure_warning_log.csv) flagged all `theta_hat > -0.05` (`2/300 = 0.0067` of `S3` `M2` fits, both on `segment_id=3 Executive_Sedan`). Without altering any original estimate, these separate cleanly into:
   - **Sign violation (`theta_hat >= 0.0`):** `1` fit (`1/300 = 0.0033` in `S3` `M2`): `rep=2`, `theta_hat = +0.1186659597017178` (`CI [-0.4025, 0.6399]`, `econ_clipped_point=True`, `empty_econ_intersection=False`).
   - **Parameter-bound violation (`theta_hat < 0.0` outside `[-10.0, -0.05]`):** `1` fit (`1/300 = 0.0033` in `S3` `M2`): `rep=15`, `theta_hat = -0.0368868198359134` (`CI [-0.5169, 0.4432]`, `econ_clipped_point=True`, `empty_econ_intersection=False`).
4. **`S4` (Failure of All Observables-Only Estimators Under Unobserved Confounding):**
   All three estimators exhibit `0.0000` structural coverage. Notably, `M3` exhibits a larger structural bias (`-4.0856 ± 0.0043 MCSE`) than `M2` (`-3.0614 ± 0.0146 MCSE`) because `M2` mixes misspecification and omitted-variable bias in opposing directions rather than achieving better causal identification. Relative to the observational pseudo-true PLR target (`theta_plr_obs`), `M3` achieves the lowest MAE (`0.1354 ± 0.0043 MCSE` vs `M1` `0.3854 ± 0.0246 MCSE` and `M2` `1.1589 ± 0.0149 MCSE`), yet finite-sample regularisation bias (`+0.1347 ± 0.0044 MCSE`) over narrow confidence intervals (`width = 0.3025`) lowers observational coverage to **`58.67% (±3.24% MCSE)`** (`M1` achieves `67.00% ± 4.43% MCSE` over much wider `0.9696` intervals).

---

## 5. Artifacts & Figures Inventory

### Data & Logs (`results/stage2c/`)
- [fallback_mid_results.csv](../results/stage2c/fallback_mid_results.csv) (`3,600` rows)
- [replication_aggregates.csv](../results/stage2c/replication_aggregates.csv)
- [scenario_summary.csv](../results/stage2c/scenario_summary.csv)
- [segment_summary.csv](../results/stage2c/segment_summary.csv)
- [paired_comparisons.csv](../results/stage2c/paired_comparisons.csv)
- [split_manifests.csv](../results/stage2c/split_manifests.csv)
- [runtime_memory_log.csv](../results/stage2c/runtime_memory_log.csv)
- [failure_warning_log.csv](../results/stage2c/failure_warning_log.csv)
- [config_snapshot.json](../results/stage2c/config_snapshot.json)
- [interim_r20_checkpoint.json](../results/stage2c/interim_r20_checkpoint.json)

### Scripts (`experiments/`)
- [run_stage2c_benchmark.py](../experiments/run_stage2c_benchmark.py)
- [generate_stage2c_figures.py](../experiments/generate_stage2c_figures.py)

### Generated Figures (`results/stage2c/figures/`)
- [fig1_estimation_error.png](../results/stage2c/figures/fig1_estimation_error.png)
- [fig2_signed_bias.png](../results/stage2c/figures/fig2_signed_bias.png)
- [fig3_ci_coverage.png](../results/stage2c/figures/fig3_ci_coverage.png)
- [fig4_s4_dual_targets.png](../results/stage2c/figures/fig4_s4_dual_targets.png)
- [fig5_segment_performance.png](../results/stage2c/figures/fig5_segment_performance.png)
- [fig6_runtime_tradeoffs.png](../results/stage2c/figures/fig6_runtime_tradeoffs.png)

---

## 6. Known Scope Limitations

- Stage 2C executed `Fallback-Mid` (`104` historical weeks, `n_rep=1`) rather than `Main` (`208` weeks, `n_rep=3`) under the registered `45 s` stopping rule; this reduces historical weeks per product-market (`104` vs `208`) and omits repeated-split variance stabilisation (`n_rep=1`), which contributes to variance and finite-sample bias in `M3`.
- Treatment-overlap severity is coupled to scenario definitions (`S1–S4`) rather than swept across an independent overlap axis (recorded in Stage 2A).
- Downstream Stages 3–5 (demand forecasting, Basic/Coupled MILP optimisation, policy regret evaluation) are deferred pending Stage 3 authorisation.
