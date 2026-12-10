# Stage 2A Verification & Development Benchmark Report

**Project:** `causal-pricing-optimization`  
**Stage:** Stage 2A — Causal Elasticity Estimator Implementation and Dev Verification  
**Date:** 2026-12-06  

---

## 1. Baseline Integrity & Scope Record (Part A)

- **Git Baseline Verified:** Branch `main` at commit `d5bbee9` (`feat: implement and verify registered synthetic panel DGP`) with clean working tree prior to Stage 2A edits.
- **Stage 0 SHA-256 Integrity:** All six frozen Stage 0 documents retain identical SHA-256 hashes (`5F8F6F1C...`, `C3857A41...`, `225CAC1A...`, `3145C16F...`, `C988C88A...`, `AE5A76F1...`).
- **Pre-Change Test Run:** All `16` Gate 1A/1B tests passed before Stage 2A implementation began (`16 passed in 10.61s`).
- **Recorded Research Limitation (No DGP Modification):** As noted in Gate 1B closure, the frozen Stage 0.1 protocol does **not** include an independently varied low-overlap vs. high-overlap experimental factor (`sigma_tau=0.030` and `d in [0.00, 0.20]` are shared across `S1–S4`). This absence is recorded as a protocol limitation; the DGP was not modified.

---

## 2. Implementation Architecture & Information Boundaries (Parts B–E)

### 2.1 Implemented Mandatory Estimators & Configurations
- **Configuration:** [estimators.yaml](../configs/estimators.yaml) validated by `EstimatorsConfig` in [config.py](../src/causal_pricing/config.py). Fixed pre-registered `HistGradientBoostingRegressor` hyperparameters (`max_iter=150, max_depth=5, learning_rate=0.05, min_samples_leaf=30, l2_regularization=1.0, max_bins=255, early_stopping=false`); no result-driven tuning performed.
- **M1 (`NaiveOLS`):** Log-log OLS of `log_sales` on `log_discount_treat` with intercept (`ols.py`).
- **M2 (`AdjustedOLS`):** Frisch–Waugh–Lovell OLS controlling for accessible market covariates (`mkt_gdp`, `mkt_log_size`, `mkt_ev_ready`, `mkt_tax`), time-varying covariates (`x_macro`, `x_comp`, `x_inv`, `x_age`), deterministic calendar harmonics/trend, and within-segment `product_id` fixed-effect dummies (`drop_first=True`), excluding collinear product-only attributes (`ols.py`).
- **M3 (`DoubleMLPLR`) & Manual DML Fallback:** `DoubleMLPLR` (`score="partialling out"`, `n_folds=5`, `n_rep=3`, `cluster_cols="market_id"`, `n_jobs_cv=1`) using fold-local `Pipeline([ColumnTransformer(passthrough + OneHotEncoder), HistGradientBoostingRegressor])` (`dml.py`, `dml_fallback.py`).
- **Feature Allowlist:** Documented in [feature_allowlist.md](feature_allowlist.md) and enforced in `boundaries.py` (`FORBIDDEN_ESTIMATOR_COLUMNS` excludes all truth-only variables, `unit_sales`, `discount_rate`, future columns, and unseen `market_id` dummies).

### 2.2 Market-Grouped Cross-Fitting & Inference Conventions
- **Splits (`splitting.py`):** Deterministic 5-fold market-disjoint partitions across 3 genuinely distinct repetitions (`manifest_hash` SHA-256 logged per run). `DoubleMLPLR` receives both `all_smpls` and `all_smpls_cluster` per the Gate 1A API check.
- **Statistical Inference (`inference.py`):**
  - M1 & M2: CR1 market-cluster sandwich variance $\frac{G}{G-1}\frac{N-1}{N-p}\frac{\sum_g S_g^2}{J^2}$ matching `statsmodels` (`cov_type="cluster"`) to `<= 1e-11`.
  - M3: Per-rep finite-cluster sandwich $\frac{G}{G-1}\frac{\sum_g S_g^2}{J^2}$ aggregated across `n_rep=3` via Chernozhukov et al. (2018, Def. 3.3) median variance $\text{median}_r[\widehat{\text{Var}}^{(r)} + (\hat{\theta}^{(r)} - \hat{\theta})^2]$, with unmodified marginal Student-$t_{G-1}$ 95% CIs (`df=9` for Dev $G=10$; `df=19` for Main $G=20$).
  - Downstream economic bounds `[-10.0, -0.05]` are computed separately (`econ_point`, `econ_ci_low`, `econ_ci_high`, `empty_econ_intersection`, `econ_sign_violation`) without altering statistical CIs.

---

## 3. Independent Numerical Verification & Library Discrepancy Audit (Part F)

1. **Manual DML vs. `DoubleMLPLR` Point Equivalence (`<= 1e-8`):**
   Verified in `test_dml_residualisation_score_and_doubleml_manual_equivalence` ([test_estimators.py](../tests/test_estimators.py)): under identical data, `(all_smpls, all_smpls_cluster)`, identical OOF nuisance predictions, Robinson partialling-out score, `1/|I_k|` fold-cluster weighting, and median repetition aggregation, `|coef_doubleml - coef_manual| <= 1e-8` holds across all 3 repetitions and aggregated point estimates.
2. **Documented SE Discrepancy (`se_cr` vs. `doubleml_native_se`):**
   We did **not** modify `DoubleMLPLR` or our registered inference to force artificial SE equivalence. Inspecting `doubleml==0.11.5` (`_var_est` and `_aggregate_coefs_and_ses`) revealed two documented convention differences:
   - `DoubleML` uses Chiang et al. (2022) asymptotic cluster scaling (without finite-cluster $\sqrt{G/(G-1)}$; in Dev $G=10$, $\sqrt{10/9} \approx 1.0541$).
   - `DoubleML` aggregates repeated-split SEs via $\text{median}_r(\hat{\theta}^{(r)} + 1.96\,\widehat{\text{SE}}^{(r)})$, whereas our registered protocol implements Chernozhukov et al. (2018, Def. 3.3) median variance $\widehat{\text{Var}}^{(r)} + (\hat{\theta}^{(r)} - \hat{\theta})^2$ and $t_{G-1}$ CIs.
   Both `se_cr` (primary registered) and `doubleml_native_se` (library native) are recorded in `reports/stage2a_dev_results.csv`.

---

## 4. Automated Test Execution Results (Part G)

Executed via `.venv\Scripts\pytest.exe -v` (`25 passed in 56.79s` before final benchmark; determinism test also re-verified `1 passed` after minor `elapsed_sec` exclusion fix in test assertion, and full suite re-verified below):
- `tests/test_environment.py`: 5/5 PASSED.
- `tests/test_dgp_and_boundaries.py`: 11/11 PASSED.
- `tests/test_estimators.py`: 9/9 PASSED covering all 16 Part G requirements (allowlist, window boundaries, truth/future exclusion, market-disjoint distinct splits, complete OOF coverage, fold-local preprocessing, analytical/statsmodels OLS match `<= 1e-11`, hand-calculable DML score, `DoubleML` vs. manual `<= 1e-8`, cluster sandwich variance & `df=9` vs `df=19`, unmodified CI preservation, segment alignment, determinism, future-data perturbation invariance, and explicit failure handling for degenerate treatment variance and `< n_folds` clusters).

*(Initial test run bug caught: `test_determinism_segment_alignment_and_future_perturbation_invariance` initially compared `SegmentEstimate` equality including wall-clock `elapsed_sec`; all 23 statistical/hash fields were bit-identical. Updated assertion to exclude `elapsed_sec`.)*

---

## 5. Non-Gating `Dev` Benchmark Results (`S1–S4 × R=3 × 6 Segments`, `216` Fits)

Executed sequentially (`OMP_NUM_THREADS=1`) via [run_stage2a_dev.py](../experiments/run_stage2a_dev.py). Machine-readable artifacts saved in `reports/stage2a_dev_results.csv` (216 rows) and `reports/stage2a_dev_summary.json`. All `216` fits returned `status="ok"`.

**Caveat:** Three development replications (`R = 3`, $G = 10$ markets, `df = 9`) are strictly preliminary verification evidence and are insufficient to establish asymptotic estimator dominance or reliable empirical CI coverage.

### 5.1 Scenario-by-Estimator Summary (Replication-Averaged Across 6 Segments)

| Scenario | Estimator | Mean $\hat{\theta}$ | Mean $\text{SE}_{\text{CR}}$ | Native DML SE | Bias vs `PLR_struct` | MAE vs `PLR_struct` | Bias vs `APE` | Bias vs `PLR_obs` | MAE vs `PLR_obs` | Cov `PLR_struct` | Cov `PLR_obs` | Mean Resid Var | Mean $R^2_Y$ / $R^2_D$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `S1` | `M1_Naive_OLS` | -2.6958 | 0.2315 | — | -0.0509 | 0.2182 | -0.0509 | -0.0509 | 0.2182 | 0.8889 | 0.8889 | 0.0009 | — |
| `S1` | `M2_Adjusted_OLS` | -2.6420 | 0.0857 | — | +0.0029 | 0.0518 | +0.0029 | +0.0029 | 0.0518 | 1.0000 | 1.0000 | 0.0009 | — |
| `S1` | `M3_DoubleML_PLR` | -2.6159 | 0.2557 | 0.2199 | +0.0290 | 0.1440 | +0.0290 | +0.0290 | 0.1440 | 1.0000 | 1.0000 | 0.0009 | `0.3422 / -0.0454` |
| `S2` | `M1_Naive_OLS` | -2.7003 | 0.4523 | — | -0.0420 | 0.4070 | -0.0435 | -0.0420 | 0.4070 | 1.0000 | 1.0000 | 0.0012 | — |
| `S2` | `M2_Adjusted_OLS` | -2.6507 | 0.0962 | — | +0.0076 | 0.0765 | +0.0061 | +0.0076 | 0.0765 | 1.0000 | 1.0000 | 0.0009 | — |
| `S2` | `M3_DoubleML_PLR` | -2.5433 | 0.2518 | 0.2230 | +0.1151 | 0.2742 | +0.1135 | +0.1151 | 0.2742 | 0.9444 | 0.9444 | 0.0009 | `0.3276 / 0.2436` |
| `S3` | `M1_Naive_OLS` | -3.1289 | 0.5408 | — | -0.4765 | 0.5933 | -0.4760 | -0.4765 | 0.5933 | 0.8333 | 0.8333 | 0.0015 | — |
| `S3` | `M2_Adjusted_OLS` | -1.2773 | 0.3010 | — | +1.3751 | 1.3751 | +1.3756 | +1.3751 | 1.3751 | 0.0000 | 0.0000 | 0.0013 | — |
| `S3` | `M3_DoubleML_PLR` | -2.3646 | 0.2805 | 0.2464 | +0.2878 | 0.2878 | +0.2883 | +0.2878 | 0.2878 | 0.9444 | 0.9444 | 0.0009 | `0.6286 / 0.3587` |
| `S4` | `M1_Naive_OLS` | -6.6084 | 0.3362 | — | -3.9561 | 3.9561 | -3.9541 | +0.2636 | 0.3085 | 0.0000 | 0.9444 | 0.0027 | — |
| `S4` | `M2_Adjusted_OLS` | -5.7793 | 0.2251 | — | -3.1270 | 3.1270 | -3.1250 | +1.0927 | 1.0927 | 0.0000 | 0.0000 | 0.0025 | — |
| `S4` | `M3_DoubleML_PLR` | -6.5598 | 0.1858 | 0.1669 | -3.9075 | 3.9075 | -3.9055 | +0.3121 | 0.3121 | 0.0000 | 0.6667 | 0.0023 | `0.4070 / 0.1291` |

### 5.2 Notable Empirical Observations (Transparently Reported)
1. **OLS Superiority in S1 & S2:** As hypothesized (`H1a`), `M2_Adjusted_OLS` achieves substantially lower error and smaller SEs than `M3_DoubleML_PLR` in randomized (`S1`: MAE `0.0518` vs `0.1440`) and weak-linear (`S2`: MAE `0.0765` vs `0.2742`) regimes. In `S1`, `M3` exhibits negative OOF `nuisance_r2_d = -0.0454` because tree splits on constant propensity fit sampling noise.
2. **S3 Nonlinear Misspecification & Regularization Attenuation:** `M2_Adjusted_OLS` fails under nonlinear confounding (`+1.3751` bias, `0%` coverage), including **2 `econ_sign_violation` cases** on `S3 Executive_Sedan` (`rep 0`: $\hat{\theta}=+0.3964$, CI `[-0.3918, +1.1847]`; `rep 2`: $\hat{\theta}=+0.0970$, CI `[-0.7657, +0.9596]`), where downstream economic clipping set `econ_point=-0.05` while preserving unmodified statistical CIs. Meanwhile, `M3_DoubleML_PLR` achieves `94.4%` coverage (`MAE=0.2878`) but retains `+0.2878` finite-sample tree regularization bias on `Dev` (`3,120` rows/seg).
3. **S4 Dual-Target Breakdown:** All estimators exhibit `-3.13` to `-3.96` downward bias relative to structural `theta_plr_struct` (`0%` coverage). Relative to observational `theta_plr_obs`, `M3` (`+0.3121` bias, `66.7%` obs coverage) and `M1` (`+0.2636` bias, `94.4%` obs coverage) track the pseudo-true observational limit, whereas misspecified `M2` deviates from both targets (`+1.0927`, `0%` obs coverage).

---

## 6. Computational Feasibility & Preliminary `Main` Projection (Part I)

- **Observed `Dev` Measurements (`OMP_NUM_THREADS=1`, Sequential):**
  - `M1_Naive_OLS`: mean `0.0008 s`/seg (`0.0004–0.0029 s`)
  - `M2_Adjusted_OLS`: mean `0.0017 s`/seg (`0.0009–0.0076 s`)
  - `M3_DoubleML_PLR`: mean `5.7557 s`/seg (`3.4392–8.2218 s`)
  - Total across `12` Dev replications (`4 × 3`): **`416.21 s` (`~34.7 s`/rep)**; peak process working set **`310.18 MB`**.
- **Preliminary `Main` Benchmark Extrapolation (Not Directly Executed):**
  `Main` has `24,960` rows/segment ($8\times$ `Dev` rows/segment). Assuming sub-linear to linear scaling (`~4×–8×` for `HistGradientBoostingRegressor` with fixed `max_bins=255, max_iter=150`), **preliminary projected `Main` DML runtime is ~`140–280 s` (`2.3–4.7 min`) per replication** (`~0.8–1.6 h` for `R=20`, `~1.9–3.9 h` for `R=50`, `~3.9–7.8 h` for `R=100`). Under `research_protocol.md` §3.2 (`45 s/rep` or `4.0 h` Tier 2/3 cap), Stage 2B will directly time the first `Main` replication before evaluating whether the registered `n_rep=1` / `Fallback-Mid` stopping rule triggers.
