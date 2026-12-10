# Stage 3A Closure Report — Rank-Deficiency Resolution & Forecasting Numerical Verification

**Repository:** `causal-pricing-optimization`  
**Stage:** Stage 3A Closure (Baseline Demand Forecasting, OLS Rank Resolution, & Numerical Audits)  
**Pre-Closure Commit:** `9e08bb40ddea73b90f57e68fa7b320c77c8357ec` (`feat: complete registered Monte Carlo elasticity benchmark`)  
**Frozen Protocol Compliance:** No MILP optimisation, policy benchmarking, or full-tier (`Fallback-Mid`/`Main`) forecasting runs were executed. Zero changes were made to the DGP, registered estimator hyperparameters, Stage 2C CSV outputs, or the six frozen Stage 0 protocol documents.

---

## 1. Evidence Preservation & Baseline Integrity (Part A)

- **Original Stage 3A Evidence Archived:** All initial Stage 3A Dev outputs (including all `12/12` original `M2_Adjusted_OLS` `failed_numerical` status rows and manifest) are preserved unmodified inside [`results/stage3a_dev/archive_initial_m2_failure/`](../results/stage3a_dev/archive_initial_m2_failure/dev_run_manifest.json).
- **Stage 2C Result Protection:** SHA-256 checksums for every file under `results/stage2c/` are recorded in [`stage2c_sha256_baseline.txt`](../results/stage3a_dev/stage2c_sha256_baseline.txt) and verified `100%` unchanged after Stage 3A closure.

---

## 2. Root Cause & Rank-Aware Resolution of `M2_Adjusted_OLS` Nuisance Deficiency (Parts B & C)

### 2.1 Root Cause of Exact Collinearity in `Dev` / `Fallback-Mid` Training Windows
In the frozen weekly DGP ([`simulator.py`](../src/causal_pricing/dgp/simulator.py)), lifecycle age is:
$$x^{(4)}_{iw} = \frac{(w - 1 + \phi_i^{\text{phase}}) \bmod T_{\text{hist}}}{T_{\text{hist}} - 1}, \qquad \phi_i^{\text{phase}} = \left\lfloor \frac{(i - 1) T_{\text{hist}}}{N_p} \right\rfloor.$$
For `Segment 1 (Compact)`:
- On **`Dev`** ($N_p = 18, T_{\text{hist}} = 104, T_{\text{train}} = 78$): products $i \in \{0, 1, 2\}$ have $\phi^{\text{phase}} = \{0, 5, 11\}$. Across `train` weeks $w \in \{1, \dots, 78\}$, $(w - 1 + \phi^{\text{phase}}) \le 88 < 104$ never wraps modulo `104`, making `x_age` equal to `(T_hist / (T_hist - 1)) * week_scaled + const_prod` inside Segment 1 (`SVD rank = 15 < cols = 16`, smallest singular value `9.047e-15` vs next `10.35`, max fit residual `2.109e-15`).
- On **`Fallback-Mid`** ($N_p = 36, T_{\text{hist}} = 104, T_{\text{train}} = 78$): Segment 1 products $i \in \{0, \dots, 5\}$ have $\phi^{\text{phase}} = \{0, 2, 5, 8, 11, 14\}$ with $(w - 1 + \phi^{\text{phase}}) \le 91 < 104$ (`SVD rank = 18 < cols = 19`, smallest singular value `2.009e-14` vs next `15.15`, max fit residual `2.096e-15`).
- On **`Main`** ($N_p = 36, T_{\text{hist}} = 208, T_{\text{train}} = 182$): $\phi_5^{\text{phase}} = 28$ wraps at $w = 181\text{–}182$ ($180 + 28 = 208$), so all segments remain full rank (`19/19`). Full-history `w <= 104` on `Dev` and `Fallback-Mid` also wraps cleanly (`16/16` and `19/19`).

### 2.2 Numerical Implementation Clarification (Rank-Preserving Column Reduction)
This update is a **numerical implementation clarification** of FWL projection over $\mathcal{C}(Z_{\text{raw}})$ rather than a modification of the causal specification ([`ols.py`](../src/causal_pricing/estimation/ols.py), [`inference.py`](../src/causal_pricing/estimation/inference.py)):
1. **Exact Full-Rank Fast Path:** Checks singular values of $Z_{\text{raw}}$ against `sv_tol = max(N, p) * eps * sigma_max`. When `orig_rank == p`, $Z_{\text{raw}}$ is returned untouched (`dropped_nuisance_cols = ()`), guaranteeing bit-identical preservation of all Stage 2B/2C full-rank estimates and SEs.
2. **Deterministic Priority Reduction When Deficient:** Scans accessible historical nuisance columns in fixed order: `"intercept"` first, remaining covariates & within-segment product FEs next, and `"x_age"` last, orthogonalizing via two-pass Classical Gram-Schmidt (`CGS2`) at `NUISANCE_RANK_REL_TOL = 1e-10`. Whenever `x_age` is spanned by `{intercept, week_scaled, product FEs}`, `"x_age"` is deterministically dropped while preserving `"intercept"` and verifying $\|(I - Q_{\text{red}} Q_{\text{red}}^\top) Z_{\text{raw}}\|_F \le 10^{-12}$ and $\text{rank}(Z_{\text{red}}) = \text{orig\_rank}$.
3. **Protected Treatment Identifiability & Effective-Rank DoF:** Treatment $\tau$ is **never** dropped; after FWL projection against $Q_{\text{red}}$, `resid_treat_var <= min_resid_treat_var (1e-12)` triggers `failed_degenerate_treatment`. Cluster-robust CR1 inference uses exact effective rank `n_params = eff_rank + 1` in `df_adj = (n_obs - 1) / max(1, n_obs - n_params)`.

### 2.3 Independent Verification (Tests in `tests/test_estimators.py`)
- Against full-matrix SVD FWL projection (`np.linalg.svd`): `theta_hat` agrees within `<= 8.88e-16` (`2.22e-16` on `Dev` Seg 1; `4.44e-16` on `Fallback-Mid` Seg 1), column-space residual `<= 1e-12`, and CR1 SE with effective rank `eff_rank = 15` matches analytical calculation within `<= 1e-12`.
- Across all `6` segments in `Dev` and `Fallback-Mid` `train (w <= 78)`, `M2` returns `status='ok'` (`dropped=('x_age',)` on Seg 1 only, `()` on Segs 2–6).
- Representative full-rank Stage 2C `M2_Adjusted_OLS` results (`S1 rep=0`, `S3 rep=2, 15`, `S4 rep=0`) reproduce stored Stage 2C `theta_hat` and `se_cr` within `<= 1e-12` (`dropped = ()`).

---

## 3. F2 Panel Ridge Numerical Audit (Part D)

Audited extreme F2 validation WAPE instances directly (`Dev`, `S2 rep=1`, `S4 rep=2`, `S1 rep=2`):

| Instance | Overall Val WAPE | WAPE by Origin (`78 / 85 / 91`) | Train `y_tilde` Range | Val Pred `y_hat` Range | Max `exp(y_hat)` vs Actual | Val $\sum \exp(\tilde{y}^0)$ | Top Standardized Outlier (`z_val` × Ridge Coef) |
|---|---:|---|---:|---:|---|---:|---|
| `S2 rep=1` | `57.8317` | `7.34 / 51.68 / 109.10` | `[1.658, 5.138]` | `[2.726, 9.414]` | `12,259.95` vs `47.01` (`prod=0, mkt=1, w0=91, h=12`) | `207,753.83` | `week_scaled`: `5.66 × (+0.6123) = +3.465`; `cos_annual`: `2.14 × (+0.7695)` |
| `S4 rep=2` | `19.7904` | `2.68 / 15.82 / 35.80` | `[1.207, 5.880]` | `[2.574, 9.330]` | `11,269.87` vs `195.65` (`prod=1, mkt=1, w0=91, h=13`) | `328,751.96` | `week_scaled`: `5.66 × (+0.5671) = +3.209`; `cos_annual`: `2.14 × (+0.6504)` |
| `S1 rep=2` | `4.1676` | `0.52 / 3.14 / 9.57` | `[1.724, 5.157]` | `[2.337, 7.221]` | `1,368.10` vs `61.32` (`prod=1, mkt=1, w0=91, h=13`) | `203,676.52` | `week_scaled`: `5.66 × (+0.3700) = +2.094`; `sin_annual`: `5.43 × (+0.1421)` |

**Diagnosis & Root Cause:**  
**No implementation defect exists.** There are `0` NaN/Inf values, `StandardScaler` fits strictly on `X_train`, and WAPE denominators are healthy (`> 2e5`). Because `Dev` supervised training (`w_0 >= 52`, `w_tgt <= 78`) spans **only weeks `53..78`** (`26` weeks = half of an annual harmonic cycle, `week_scaled` in `[0.510, 0.750]`), linear Ridge trades off large positive slopes on `week_scaled` against half-cycle `(sin_annual, cos_annual)` collinearity. Extrapolating linearly onto validation weeks `79..104` (`week_scaled` up to `1.000`, **`+5.66` training SD**; `sin_annual` flips sign, **`5.43` SD**) produces `y_hat` up to `9.41`, magnified exponentially by `exp(y_hat)`. Because `F3_HGB_Direct` tree predictions stay bounded inside training leaf supports, rolling-origin WAPE selection cleanly rejects `F2` in `44/48` runs (`4` `S1 rep=0` runs only). Per protocol, `F2_Panel_Ridge` hyperparameters and unconstrained predictions were preserved without artificial caps.

---

## 4. Winsorised Duan Smearing & Validation Audit (Part E)

Across all `48` completed `Dev` forecast runs (`12` `shared_baseline`, `36` `estimator_specific`):
- **Validation Residual Exclusivity:** $\hat{\phi}_h$ is calibrated **solely** from pooled out-of-sample rolling validation residuals on `w in [79, 104]` using `w <= 78` elasticities and training targets (`target_week <= 78`).
- **Residual & Fallback Counts (`dev_smearing_factors.csv`, `dev_forecast_run_summary.csv`):**
  - Horizons per run: `13` (`624` rows total across `48` runs); **validation residuals per horizon:** exactly **`540`** (`3` origins × `18` products × `10` markets).
  - **Clipped residuals (`|r| > 5.0` winsorisation):** **`0`**.
  - **Non-finite residuals:** **`0`**.
  - **Minimum-sample fallbacks (`< 10` samples):** **`0`**.
  - **Smearing factor ($\hat{\phi}_h$) range:** overall `[0.6765, 1.3549]` (`M3`/`shared`: `[0.6900, 1.3530]`, `M1`: `[0.6765, 1.3481]`, `M2`: `[0.6984, 1.3549]`).
- **Methodology Label & Validation Overlap:** Implemented method is explicitly documented as **winsorised Duan smearing** (`max_abs_log_residual = 5.0` symmetric winsorisation before `exp(r)`), though `0` residuals triggered clipping on `Dev`. Both F1–F3 model selection (validation WAPE) and smearing calibration use the exact same validation window `79..104` (overlapping validation residuals), strictly disjoint from final refit `1..104` (`w0 = 104`) and planning horizon `Q* = 105..117`.

---

## 5. Completed Development Forecasting Results (`Dev`, `S1–S4`, `R=3`, `48/48` Ok)

Re-executed ONLY the `12` previously failed `M2_Adjusted_OLS` runs via [`complete_stage3a_dev_m2.py`](../experiments/complete_stage3a_dev_m2.py) (`77.51 s`, peak working set `363.69 MB`), reusing bit-identical `M1`, `M3`, and `shared_baseline` outputs (`initial wall = 890.12 s`, `peak = 355.47 MB`). All `48/48` Dev forecast runs succeeded (`0` failed, `0` warnings; [`dev_scenario_summary.csv`](../results/stage3a_dev/dev_scenario_summary.csv)):

| Scenario | Track / Estimator | Ok / N | Selected Models | Weekly MAE (`± SD`) | Weekly WAPE (`± SD`) | Quarterly MAE (`± SD`) | Quarterly RMSE (`± SD`) | Quarterly Bias (`± SD`) | Quarterly WAPE (`± SD`) | Mean $\hat{\phi}_h$ |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `S1` | `shared` / `M3` | `3/3` | `F2(1), F3(2)` | `10.10 (±1.51)` | `0.3000 (±0.0266)` | `106.31 (±17.62)` | `139.44 (±8.53)` | `-28.45 (±87.08)` | `0.2430 (±0.0314)` | `1.0011` |
| `S1` | `specific` / `M1` | `3/3` | `F2(1), F3(2)` | `10.32 (±1.55)` | `0.3063 (±0.0280)` | `109.91 (±20.19)` | `144.00 (±9.61)` | `-31.09 (±93.67)` | `0.2512 (±0.0385)` | `0.9997` |
| `S1` | `specific` / `M2` | `3/3` | `F2(1), F3(2)` | `10.23 (±1.55)` | `0.3037 (±0.0285)` | `108.27 (±21.46)` | `141.47 (±11.73)` | `-30.10 (±90.66)` | `0.2474 (±0.0419)` | `0.9968` |
| `S2` | `shared` / `M3` | `3/3` | `F3(3)` | `12.98 (±1.95)` | `0.3745 (±0.0568)` | `156.77 (±27.94)` | `197.77 (±37.59)` | `-153.33 (±29.27)` | `0.3487 (±0.0687)` | `0.8141` |
| `S2` | `specific` / `M1` | `3/3` | `F3(3)` | `13.20 (±2.45)` | `0.3819 (±0.0784)` | `160.03 (±37.64)` | `199.84 (±42.59)` | `-155.43 (±41.70)` | `0.3572 (±0.0952)` | `0.8124` |
| `S2` | `specific` / `M2` | `3/3` | `F3(3)` | `12.94 (±2.03)` | `0.3732 (±0.0575)` | `156.71 (±28.55)` | `197.38 (±39.24)` | `-154.02 (±29.56)` | `0.3484 (±0.0687)` | `0.8188` |
| `S3` | `shared` / `M3` | `3/3` | `F3(3)` | `18.95 (±2.04)` | `0.4301 (±0.0644)` | `176.21 (±29.15)` | `262.05 (±38.49)` | `-36.62 (±80.31)` | `0.3084 (±0.0659)` | `1.0579` |
| `S3` | `specific` / `M1` | `3/3` | `F3(3)` | `18.77 (±1.65)` | `0.4249 (±0.0423)` | `184.31 (±24.20)` | `271.43 (±33.08)` | `-80.12 (±94.03)` | `0.3204 (±0.0385)` | `1.0432` |
| `S3` | `specific` / `M2` | `3/3` | `F3(3)` | `19.53 (±2.25)` | `0.4438 (±0.0732)` | `177.29 (±36.24)` | `260.12 (±45.88)` | `+6.23 (±82.01)` | `0.3114 (±0.0815)` | `1.0508` |
| `S4` | `shared` / `M3` | `3/3` | `F3(3)` | `25.37 (±2.98)` | `0.5341 (±0.0644)` | `289.21 (±79.69)` | `391.87 (±83.18)` | `-271.55 (±104.86)` | `0.4686 (±0.1306)` | `0.9595` |
| `S4` | `specific` / `M1` | `3/3` | `F3(3)` | `25.41 (±3.14)` | `0.5351 (±0.0681)` | `289.92 (±82.86)` | `390.32 (±88.19)` | `-274.80 (±106.45)` | `0.4698 (±0.1360)` | `0.9574` |
| `S4` | `specific` / `M2` | `3/3` | `F3(3)` | `24.84 (±2.70)` | `0.5230 (±0.0593)` | `277.33 (±78.47)` | `385.47 (±76.57)` | `-250.05 (±119.48)` | `0.4495 (±0.1291)` | `0.9597` |

*(Note: `estimator_specific / M3_DoubleML_PLR` is bit-identical to `shared_baseline / M3_DoubleML_PLR`. In `S2` and `S4`, `M2` marginally achieves the lowest WAPE among the three estimators — reported transparently as non-gating empirical evidence.)*

---

## 6. Remaining Limitations & Caveats

1. **`Dev` / `Fallback-Mid` vs `Main` Seasonality Horizon:** Because `t_train = 78` (`Dev`/`Fallback-Mid`) yields supervised training target weeks `53..78` (`0.5` year), `F2_Panel_Ridge` suffers severe harmonic/trend extrapolation errors on `79..104`. On `Main` (`t_train = 182`), supervised training spans `53..182` (`2.5` full seasonal cycles), mitigating half-cycle collinearity.
2. **Overlapping Validation Residuals:** Model selection WAPE and winsorised Duan smearing share validation window `w in [t_train+1, t_hist]` (`79..104`), per registered protocol.
3. **High Unobserved-Shock Forecast Error in `S4`:** Without unobserved shock observables `U`, operational quarterly WAPE remains ~`45–47%` in `S4` across all estimators.
4. **Scope Boundary:** Stage 3A closure covers Dev baseline forecasting verification only; full forecasting and MILP optimisation remain deferred.
