# Stage 3A Verification Report — Quarterly Baseline Demand Forecasting & Dev Benchmark

**Repository:** `causal-pricing-optimization`  
**Stage:** Stage 3A (Quarterly Baseline Demand Forecasting Implementation & Development Verification)  
**Stage 2C Baseline Commit:** `9e08bb4` (`9e08bb40ddea73b90f57e68fa7b320c77c8357ec`) on branch `main` (`feat: complete registered Monte Carlo elasticity benchmark`)  
**Frozen Protocol Compliance:** No MILP optimisation, policy evaluation, full forecasting benchmark, or optional extension modules were implemented or executed. Frozen Stage 0 documents, DGP constants, estimator parameters, and Stage 2C CSV results remain untouched.

---

## 1. Configuration Alignment & Ambiguity Resolution

1. **Dynamic Boundary Mapping (Zero Hard-Coding):**
   [boundaries.py](../src/causal_pricing/forecasting/boundaries.py) (`resolve_forecast_boundaries()`) derives all splits dynamically from `HistoricalAccessiblePanel` and `FuturePlanningFeatures`:
   - **`Dev` (`18 × 10`):** Train `1..78`, Rolling Val Origins `{78, 85, 91}` (`79..104`), Full Refit `1..104` at origin `w0 = 104`, Planning Horizon $Q^* = 105..117$.
   - **`Fallback-Mid` (`36 × 20`):** Train `1..78`, Rolling Val Origins `{78, 85, 91}` (`79..104`), Full Refit `1..104` at origin `w0 = 104`, Planning Horizon $Q^* = 105..117$.
   - **`Main` (`36 × 20`):** Train `1..182`, Rolling Val Origins `{182, 189, 195}` (`183..208`), Full Refit `1..208` at origin `w0 = 208`, Planning Horizon $Q^* = 209..221$.
2. **Smallest Documented Resolution of Stage 0 Underspecification:**
   - **Rolling-origin weeks for `T_hist = 104` (`Fallback-Mid` & `Dev`):** `docs/mathematical_specification.md` §4 literally wrote `Main` origins `{182, 189, 195}` without writing the `T_hist = 104` formula. Without modifying frozen Stage 0 files, [forecasting.yaml](../configs/forecasting.yaml) parameterizes rolling origins as `t_train + [0, 7, 13]` $\implies$ `{78, 85, 91}` for `Dev`/`Fallback-Mid` and `{182, 189, 195}` for `Main` (preserving exact `100%` target containment inside the 26-week validation window and `w0 >= 52` lag completeness).
   - **Candidate hyperparameters & numerical guardrails:** Pre-registered in [forecasting.yaml](../configs/forecasting.yaml) and validated via Pydantic v2 schemas in [config.py](../src/causal_pricing/config.py): `F1` 13-week trailing mean + centered 3-week year-ago seasonal anomaly; `F2` `Ridge(alpha=10.0)` + `StandardScaler` + product/segment `OneHotEncoder`; `F3` `HistGradientBoostingRegressor(max_iter=150, max_depth=6, learning_rate=0.05, min_samples_leaf=30, l2_regularization=1.0, max_bins=255)`; smearing safety caps (`min_calibration_samples=10`, `max_abs_log_residual=5.0`, log-prediction bounds `[-20.0, 20.0]`).

---

## 2. Architecture, Information Boundaries & Retransformation Verification

- **Feature Allowlist & Truth Isolation:** Documented in [forecasting_feature_allowlist.md](forecasting_feature_allowlist.md). No module under `src/causal_pricing/forecasting/` imports `EvaluationGroundTruth` or `simulator.py`. Raw `market_id`, all `TRUTH_ONLY_COLUMNS`, and target-week stochastic columns (`x_macro`, `x_comp`, `x_inv`, `discount_rate`, `log_discount_treat`, `unit_sales`, `log_sales`) are strictly rejected.
- **Chronological Zero-Leakage Training & Validation:**
  - Discount-adjusted target $\tilde{y}^0_{imw} = y_{imw} - \hat{\varepsilon}_{s(i)}^{\text{econ}}\tau_{imw}$ uses `val` elasticities (`w <= t_train`) during validation and `full` elasticities (`w <= t_hist`) only for final planning refit, while keeping unmodified statistical $\hat{\theta}_s$ separate from bounded $\hat{\varepsilon}^{\text{econ}}_s \in [-10.0, -0.05]$.
  - Supervised training rows require `origin_week >= 52` and `origin_week + horizon <= cutoff_week` (so training targets never cross into validation `> t_train`).
  - Rolling validation feature slices at each origin `w0` strictly truncate stochastic history to `week <= w0`, combining with deterministic calendar schedules (`x_age`, harmonics, `week_scaled`) at `w0 + h`.
- **Duan (1983) Smearing Calibration ([models.py](../src/causal_pricing/forecasting/models.py)):**
  - **Residuals used:** Out-of-sample pooled rolling validation residuals $r_{im, w_0, h} = \tilde{y}^0_{im, w_0+h} - \hat{y}^0_{im, w_0+h}$ over validation origins.
  - **Grouping:** Global across `(i, m, w_0)` **per horizon $h \in \{1, \dots, 13\}$** (`sample_count = 3 * N_p * N_m = 540` per horizon on `Dev`).
  - **Validation vs Refit Separation:** $\hat{\phi}_h$ is frozen on validation residuals before full historical refit at `w0 = t_hist`; final predictions aggregate $\hat{\mu}^0_{im, Q^*} = \sum_{h=1}^{13} \hat{\phi}_h \exp(\hat{y}^0_{im, t_{\text{hist}}+h})$.
  - **Guardrails:** Non-finite residuals are excluded and counted; residuals exceeding `|r| > 5.0` are clipped and counted; horizons with `< 10` finite samples fall back to `1.0` with warning.
- **Forecasting Tracks:** Clearly separated into evaluation-only Track 1 (`true_mu0` summed outside the forecasting package), Operational Track 2 `shared_baseline` (`M3_DoubleML_PLR`), and Operational Track 3 `estimator_specific` (`M1`, `M2`, `M3`).

---

## 3. Automated Verification Suite (`tests/test_forecasting.py`)

All `12` forecasting tests (covering all `15` Part G checks) plus all `26` Stage 1–2 tests passed (`38 passed` total; see Section 6).

---

## 4. Stage 3A Development Benchmark Results (`Dev`, `R=3`, `S1–S4`)

Executed via [run_stage3a_dev.py](../experiments/run_stage3a_dev.py) (`dgp_dev.yaml`: `18 × 10`, `t_train = 78`, `t_hist = 104`, `Q* = 105..117`, `3` replications × `4` scenarios = `12` scenario-replications).

- **Relative Error Denominator Definition:** `WAPE = sum(|pred - true_mu0|) / sum(true_mu0)` (summed over `(product_id, market_id, week)` for weekly WAPE, or over `(product_id, market_id)` for quarterly WAPE).
- **Runtime & Peak Memory ([dev_run_manifest.json](../results/stage3a_dev/dev_run_manifest.json), [dev_runtime_memory_log.csv](../results/stage3a_dev/dev_runtime_memory_log.csv)):**
  - Total wall time: `890.12 s` (`mean = 74.169 s/scen-rep`, `SD = 14.023 s`, estimation mean `64.228 s`, forecasting mean `9.798 s`).
  - Peak working set memory: `355.47 MB`; end RSS: `239.61 MB` (`mean RSS = 238.975 MB`).
  - Failed forecast runs: `12 / 48` (all `12` `estimator_specific` `M2_Adjusted_OLS` runs; `0` failures in `shared_baseline`, `M1_Naive_OLS`, or `M3_DoubleML_PLR`; `0` numerical smearing/overflow warnings in ok runs).

### 4.1 Critical Configuration & Structural Failure Finding (`M2_Adjusted_OLS` on `train`)
In BOTH `Dev` (`18 × 10`, `t_train=78`) and `Fallback-Mid` (`36 × 20`, `t_train=78`), Segment 1 (`Compact`) has lifecycle age phase offsets `phi_phase = {0, 5, 11}` (`Dev`) and `{0, 2, 5, 8, 11, 14}` (`Fallback-Mid`). Inside `w in 1..78`, `(w - 1) + phi_phase <= 91 < t_hist = 104`, so `x_age` never wraps modulo `104` during `train` and becomes an **exact linear combination** of `week_scaled`, `intercept`, and within-segment `product_id` FEs.  
Consequently, frozen `fit_adjusted_ols` detects exact rank deficiency (`rank=15 < cols=16` on `Dev`; `rank=18 < cols=19` on `Fallback-Mid`) and returns `status='failed_numerical'` across `12/12` `Dev train` runs (`dev_elasticity_statuses.csv`), whereas full-history `M2` (`w <= 104`) and `Main` (`t_train=182`) are full rank (`status='ok'`). Per Part G #15 and the non-modification rule, `M2` operational validation forecasts fail explicitly (`status='failed'`) rather than silently altering DGP `x_age` or OLS controls. This also flags an important pre-Stage-3B implication for `Fallback-Mid` operational runs.

### 4.2 Scenario-Level Accuracy Against Evaluation-Only `true_mu0` (`mean ± between-rep SD`, `R=3`)

From [dev_scenario_summary.csv](../results/stage3a_dev/dev_scenario_summary.csv) and [dev_forecast_run_summary.csv](../results/stage3a_dev/dev_forecast_run_summary.csv) (`shared_baseline` matches `M3_DoubleML_PLR` bit-identically across all `12` runs):

| Scenario | Track / Estimator | Ok / N | Selected Models (`F*`) | Val WAPE (`F1 / F2 / F3`) | Weekly MAE (`± SD`) | Weekly WAPE (`± SD`) | Quarterly MAE (`± SD`) | Quarterly RMSE (`± SD`) | Quarterly Bias (`± SD`) | Quarterly WAPE (`± SD`) | Mean $\hat{\phi}_h$ |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `S1` | `shared` / `M3` | `3/3` | `F2 (1), F3 (2)` | `0.418 / 1.739 / 0.343` | `10.10 (±1.51)` | `0.3000 (±0.0266)` | `106.31 (±17.62)` | `139.44 (±8.53)` | `-28.45 (±87.08)` | `0.2430 (±0.0314)` | `1.0011` |
| `S1` | `specific` / `M1` | `3/3` | `F2 (1), F3 (2)` | `0.418 / 1.687 / 0.346` | `10.32 (±1.55)` | `0.3063 (±0.0280)` | `109.91 (±20.19)` | `144.00 (±9.61)` | `-31.09 (±93.67)` | `0.2512 (±0.0385)` | `0.9997` |
| `S2` | `shared` / `M3` | `3/3` | `F3 (3)` | `0.432 / 19.795 / 0.384` | `12.98 (±1.95)` | `0.3745 (±0.0568)` | `156.77 (±27.94)` | `197.77 (±37.59)` | `-153.33 (±29.27)` | `0.3487 (±0.0687)` | `0.8141` |
| `S2` | `specific` / `M1` | `3/3` | `F3 (3)` | `0.432 / 19.300 / 0.384` | `13.20 (±2.45)` | `0.3819 (±0.0784)` | `160.03 (±37.64)` | `199.84 (±42.59)` | `-155.43 (±41.70)` | `0.3572 (±0.0952)` | `0.8124` |
| `S3` | `shared` / `M3` | `3/3` | `F3 (3)` | `0.612 / 0.820 / 0.495` | `18.95 (±2.04)` | `0.4301 (±0.0644)` | `176.21 (±29.15)` | `262.05 (±38.49)` | `-36.62 (±80.31)` | `0.3084 (±0.0659)` | `1.0579` |
| `S3` | `specific` / `M1` | `3/3` | `F3 (3)` | `0.611 / 0.821 / 0.487` | `18.77 (±1.65)` | `0.4249 (±0.0423)` | `184.31 (±24.20)` | `271.43 (±33.08)` | `-80.12 (±94.03)` | `0.3204 (±0.0385)` | `1.0432` |
| `S4` | `shared` / `M3` | `3/3` | `F3 (3)` | `0.671 / 4.909 / 0.580` | `25.37 (±2.98)` | `0.5341 (±0.0644)` | `289.21 (±79.69)` | `391.87 (±83.18)` | `-271.55 (±104.86)` | `0.4686 (±0.1306)` | `0.9595` |
| `S4` | `specific` / `M1` | `3/3` | `F3 (3)` | `0.671 / 4.567 / 0.589` | `25.41 (±3.14)` | `0.5351 (±0.0681)` | `289.92 (±82.86)` | `390.32 (±88.19)` | `-274.80 (±106.45)` | `0.4698 (±0.1360)` | `0.9574` |
| `S1–S4` | `specific` / `M2` | `0/3` ea | — | — | `—` | `—` | `—` | `—` | `—` | `—` | `—` |

### 4.3 Negative & Diagnostic Empirical Findings

1. **`F2_Panel_Ridge` Extrapolation Instability on `Dev`:** `F2` suffers severe validation WAPE spikes (up to `58.07` in `S2 rep=1` and `11.63` in `S4 rep=2`) due to linear extrapolation over `exp(y_hat)`, so validation selection appropriately picks `F3_HGB_Direct` in `11/12` runs and `F2` only in `S1 rep=0` (`0.2891`).
2. **Negative Quarterly Forecast Bias & Smearing `< 1` on `S2` / `S4`:** With only `26` validation weeks (`79..104`) and persistent AR(1) macro/inventory dynamics ($\rho=0.88, 0.70$), validation drift produces systematic under-prediction in `Q* = 105..117` (`S2` `M3` quarterly bias `-153.33`, `phi_h` range `0.6900..0.9011`; `S4` `-271.55`, WAPE `0.4686`).
3. **Minimal Forecast Sensitivity Between `M1` and `M3` (`M1` Occasionally Lower Error):** Because observed log-discounts span a modest average range (`d ~ 7.5%`, `tau ~ -0.078`), errors from macro/unobserved-shock unpredictability dominate discount-stripping elasticity differences: `M3` and `M1` quarterly WAPEs differ by `< 1.2 percentage points` in `S1–S4`, and `M1` slightly edges out `M3` in `S3` weekly WAPE (`0.4249` vs `0.4301`) and `S3 rep=1` / `S4 rep=1,2` quarterly WAPE (`dev_forecast_run_summary.csv`).
4. **Weekly-to-Quarterly Aggregation Smoothing:** Across `S1–S4`, quarterly WAPE is consistently lower than weekly WAPE (`S1`: `0.2430` vs `0.3000`; `S3`: `0.3084` vs `0.4301`; `S4`: `0.4686` vs `0.5341`) as idiosyncratic weekly errors partially cancel over the 13-week sum.
5. **Segment- & Market-Level Heterogeneity ([dev_segment_summary.csv](../results/stage3a_dev/dev_segment_summary.csv), [dev_market_summary.csv](../results/stage3a_dev/dev_market_summary.csv)):**
   - Across segments (`M3`), `Compact` exhibits the largest absolute quarterly MAE (`143.4` in `S1`, `218.9` in `S2`, `204.6` in `S3`, `382.1` in `S4`) due to higher unit volume, whereas `BEV_Flagship` reaches the highest `S4` quarterly WAPE (`0.5045`) and `Executive_Sedan` reaches the highest `S3` quarterly WAPE (`0.3539`).
   - Across markets (`M3`), market `1` carries the highest absolute errors (`232.9` quarterly MAE in `S1`, `392.1` in `S3`, `661.0` in `S4` with `0.5164` quarterly WAPE) and market `5` shows the widest `S1` WAPE dispersion (`0.4368`).
6. **Duan Smearing Factors ([dev_smearing_factors.csv](../results/stage3a_dev/dev_smearing_factors.csv)):** All `h = 1..13` smearing factors were strictly positive and finite (`0.6900..1.3530` for `M3`, `0.6765..1.3481` for `M1`; `0` clipped or non-finite residuals across all `24` ok runs).

---

## 5. Stage 3A Deliverables Inventory

- **Config & Schemas:** [forecasting.yaml](../configs/forecasting.yaml), [config.py](../src/causal_pricing/config.py)
- **Forecasting Modules:** [`src/causal_pricing/forecasting/__init__.py`](../src/causal_pricing/forecasting/__init__.py), [boundaries.py](../src/causal_pricing/forecasting/boundaries.py), [features.py](../src/causal_pricing/forecasting/features.py), [models.py](../src/causal_pricing/forecasting/models.py)
- **Allowlist & Boundary Docs:** [forecasting_feature_allowlist.md](forecasting_feature_allowlist.md)
- **Tests:** [test_forecasting.py](../tests/test_forecasting.py)
- **Dev Benchmark Script & Results:** [run_stage3a_dev.py](../experiments/run_stage3a_dev.py) and `results/stage3a_dev/` (`dev_elasticity_statuses.csv`, `dev_forecast_run_summary.csv`, `dev_scenario_summary.csv`, `dev_segment_errors.csv`, `dev_segment_summary.csv`, `dev_market_errors.csv`, `dev_market_summary.csv`, `dev_smearing_factors.csv`, `dev_runtime_memory_log.csv`, `dev_run_manifest.json`).

---

## 6. Verification Scope Limits & Authorization Boundary

Stage 3A covers **only** operational baseline demand forecasting implementation and the `Dev` (`18 × 10`, `R=3`) verification benchmark. Full `Fallback-Mid` / `Main` forecasting benchmarks and MILP optimisation remain unimplemented pending explicit user approval.
