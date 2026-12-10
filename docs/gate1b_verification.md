# Gate 1B Verification & Development Diagnostics Report

**Project:** `causal-pricing-optimization`  
**Gate:** Gate 1B — Synthetic DGP Implementation and Verification  
**Date:** 2026-12-06  

---

## 1. Repository Baseline & Frozen Stage 0 Integrity

- **Initial Commit Created:** `c1add4c` (`chore: freeze Stage 0 research protocol and verified environment`) on branch `main` (local repository only; no remote configured).
- **Exclusions Verified:** `.venv/`, `.pytest_cache/`, `__pycache__/`, temporary artifacts, and generated outputs are excluded by `.gitignore`.
- **Stage 0 Hash Integrity:** All six frozen Stage 0 documents retain identical SHA-256 hashes after Gate 1B implementation:
  - `docs/implementation_roadmap.md`: `5F8F6F1C4D2AF501BE4ADE1718A1761CC66B644921D85387B467C14B02657852`
  - `docs/literature_review.md`: `C3857A4189941C33EBE337DB3456D7749CBC29BF70B5ADD81B672E313B106FE7`
  - `docs/mathematical_specification.md`: `225CAC1AE3893B09BE28088F7A316E55194CA253EBB1F40CEA42535B202AF56E`
  - `docs/research_protocol.md`: `3145C16FCEADE9E56CD6008D0F85979984421D651C368C3FF22467AFCAB95152`
  - `docs/stage0_revision_log.md`: `C988C88A84A649E812494B6D37042F1AAF2B2B6412932CFFBAFFB112F287E84C`
  - `docs/verification_plan.md`: `AE5A76F17D52DEF6AD8180EE21B67363EC817C453A3EC517075DFEA3E7EFF6FC`

---

## 2. Deterministic Correctness Test Results (Part D & Closure Suite)

Executed via `.venv\Scripts\pytest.exe -v` (`16 passed in 13.41s`, exit code `0`):

| Test Suite | Tests | Result | Verified Scope |
|---|---:|---|---|
| `tests/test_environment.py` | 5 | **5 PASSED** | Gate 1A NumPy/pandas, sklearn `GroupKFold`/regression, statsmodels cluster OLS, `DoubleMLPLR` (`all_smpls_cluster`), SciPy/HiGHS MILP |
| `tests/test_dgp_and_boundaries.py` | 11 | **11 PASSED** | Config validation rejections; `Dev`/`Main`/`Fallback-Mid` dimensions & unique keys; `SeedSequence` reproducibility & independent RNG streams; catalog prices/costs/margins/CO2/pairs; discount/treatment clip bounds & centering/clipping order; AR(1) stationarity & Jensen $-\frac{1}{2}\sigma_\epsilon^2$ identity + weekly-summed `q_true_expected`; exact Tobit-II & 41-pt GH moments vs. `scipy.integrate.quad`; independent 401-pt trapezoidal estimand & S4 OVB decomposition reference (`<= 2.28e-10`); `Main` S4 smoke (`149,760` / `9,360` / `5,760` rows); strict data/future boundary isolation |

No correctness checks failed. Zero DGP constants were altered after observing outputs.

---

## 3. Non-Gating `Dev` Empirical Diagnostics (`R = 3` Replications)

Generated strictly using `configs/dgp_dev.yaml` ($N_p = 18$, $N_m = 10$, $S = 6$, $T_{\text{hist}} = 104$, $T_{\text{plan}} = 13$). No elasticity estimators, forecasting models, or MILP solvers were trained or executed.

### 3.1 Dataset Shapes & Schemas
- `HistoricalAccessiblePanel.df`: `(18,720 rows × 29 columns)` per replication (`train_view`: `14,040` rows for $w \le 78$; `validation_view`: `4,680` rows for $79 \le w \le 104$).
- `FuturePlanningFeatures.df`: `(2,340 rows × 25 columns)` for $w \in \{105, \dots, 117\}$ with origin-frozen `x_macro_origin` and `x_inv_origin` from $w_0 = 104$.
- `EvaluationGroundTruth.future_quarterly_counterfactuals`: `(1,440 rows × 12 columns)` covering $18 \times 10 \times 8$ discrete tier counterfactuals.
- Full column mapping documented in [data_dictionary.md](data_dictionary.md).

### 3.2 `Dev` Catalog Margin & Marginal Profitability Conditions (at Nominal $\bar{\beta}_s$)
All 18 products span $m_0 \in [0.260, 0.420]$:
- **Profit-enhancing (`m0 * |beta_bar| > 1.0`, positive $\left.\partial\Pi/\partial d\right|_{d=0}$):** `S1 Compact` (`1.0540–1.1780`), `S4 Compact_SUV` (`1.0800–1.2600`), `S6 BEV_Flagship` (`1.1200–1.2800`).
- **Boundary (`m0 * |beta_bar|` near `1.0`):** `S2 Midsize_Sedan` (`0.8550–0.9975`, straddles `1.0` under heterogeneity).
- **Profit-reducing (`m0 * |beta_bar| < 1.0`, negative $\left.\partial\Pi/\partial d\right|_{d=0}$):** `S3 Executive_Sedan` (`0.4480–0.5440`), `S5 Midsize_SUV` (`0.5460–0.6510`).

### 3.3 Scenario Summary, Treatment Overlap & Confounding Diagnostics (3 Replications per Scenario)

| Scenario | Rep | `d` Mean (SD) | `P(d=0)` | `P(d=0.2)` | `P(interior)` | `tau` Mean (SD) | Analytic Resid Var Ratio | Emp Resid Var Ratio | Sales Mean (p50) | `corr(tau, ln_mu0)` | `corr(tau, x_inv)` | `corr(tau, U)` |
|---|---:|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|
| `S1` | 0 | 0.0749 (0.0276) | 0.0048 | 0.0000 | 0.9952 | -0.0783 (0.0298) | 1.0044 | 1.0000 | 42.07 (36.78) | +0.0073 | +0.0104 | 0.0000 |
| `S1` | 1 | 0.0750 (0.0276) | 0.0042 | 0.0000 | 0.9958 | -0.0784 (0.0298) | 1.0039 | 1.0000 | 40.13 (34.33) | -0.0080 | -0.0025 | 0.0000 |
| `S1` | 2 | 0.0746 (0.0275) | 0.0040 | 0.0000 | 0.9960 | -0.0780 (0.0297) | 1.0103 | 1.0000 | 39.90 (35.05) | -0.0088 | +0.0037 | 0.0000 |
| `S2` | 0 | 0.0745 (0.0325) | 0.0139 | 0.0000 | 0.9861 | -0.0780 (0.0351) | 0.7120 | 0.7155 | 41.44 (35.38) | -0.0190 | -0.3970 | 0.0000 |
| `S2` | 1 | 0.0752 (0.0328) | 0.0148 | 0.0000 | 0.9852 | -0.0788 (0.0355) | 0.6981 | 0.7063 | 40.65 (34.83) | +0.0335 | -0.3959 | 0.0000 |
| `S2` | 2 | 0.0757 (0.0324) | 0.0120 | 0.0001 | 0.9879 | -0.0793 (0.0351) | 0.7166 | 0.7158 | 38.87 (33.59) | -0.0168 | -0.3992 | 0.0000 |
| `S3` | 0 | 0.0768 (0.0356) | 0.0215 | 0.0003 | 0.9782 | -0.0807 (0.0387) | 0.5818 | 0.5859 | 48.45 (36.45) | -0.0113 | +0.2950 | 0.0000 |
| `S3` | 1 | 0.0778 (0.0351) | 0.0182 | 0.0002 | 0.9816 | -0.0818 (0.0381) | 0.5992 | 0.5967 | 53.99 (40.50) | -0.0321 | +0.3140 | 0.0000 |
| `S3` | 2 | 0.0785 (0.0355) | 0.0199 | 0.0005 | 0.9796 | -0.0825 (0.0386) | 0.5834 | 0.5861 | 51.64 (35.82) | -0.0573 | +0.2854 | 0.0000 |
| `S4` | 0 | 0.0780 (0.0475) | 0.0710 | 0.0059 | 0.9231 | -0.0825 (0.0519) | 0.8115 | 0.8149 | 53.97 (39.33) | -0.3068 | +0.2114 | -0.7122 |
| `S4` | 1 | 0.0785 (0.0477) | 0.0697 | 0.0063 | 0.9240 | -0.0831 (0.0522) | 0.8035 | 0.8124 | 54.33 (37.80) | -0.2920 | +0.2114 | -0.7098 |
| `S4` | 2 | 0.0778 (0.0470) | 0.0741 | 0.0049 | 0.9210 | -0.0824 (0.0514) | 0.8276 | 0.8175 | 54.22 (38.08) | -0.2936 | +0.1923 | -0.7078 |

### 3.4 Segment Elasticity Distributions & Ground-Truth Estimands (Summary Across 3 Replications)
- **Within-Segment Elasticity (`S1` / `S3` range across reps):**
  - `S1`: mean `-3.089` to `-3.120`, SD `0.129–0.207`, share with $m_0|\beta| > 1$: `84.4%–98.3%`.
  - `S2`: mean `-2.839` to `-2.870`, SD `0.140–0.295`, share with $m_0|\beta| > 1$: `8.0%–33.3%`.
  - `S3`: mean `-1.589` to `-1.620`, SD `0.130–0.219`, share with $m_0|\beta| > 1$: `0.0%`.
  - `S4`: mean `-2.989` to `-3.020`, SD `0.158–0.321`, share with $m_0|\beta| > 1$: `81.6%–99.2%`.
  - `S5`: mean `-2.089` to `-2.120`, SD `0.143–0.323`, share with $m_0|\beta| > 1$: `0.0%`.
  - `S6`: mean `-3.194` to `-3.225`, SD `0.128–0.226`, share with $m_0|\beta| > 1$: `93.3%–99.9%`.
- **Ground-Truth Estimands (`theta_ape_hist`, `theta_plr_struct_hist`, `theta_plr_obs_hist`):**
  - **S1–S3:** `ovb_gap_hist == 0.0000` identically; `overlap_gap_hist = theta_plr_struct_hist - theta_ape_hist` is `0.0000` in S1 and `-0.0019` to `+0.0017` in S2–S3; `mean_var_tau_cond_hist = 0.0009`.
  - **S4:** `mean_var_tau_cond_hist = 0.0022` (reflecting $\text{Var}(\psi_D U + \eta^\tau)$ after clipping), and `ovb_gap_hist = theta_plr_obs_hist - theta_plr_struct_hist` lies in `[-4.2256, -4.2098]` (for example, S1/S4 segment `S1` structural `-3.108` vs. observational pseudo-true `-7.319`–`-7.332`), quantifying the exact downward OVB magnitude under $\psi_Y = +0.25, \psi_D = -0.04$.

### 3.5 Generation Runtime & Memory Measurements (`Dev`, 12 Runs Total)
- **S1–S3:** `0.030s – 0.052s` per replication (`RSS ~ 104–106 MB`, peak working set `117.0 MB`).
- **S4 (41-pt GH quadrature):** `0.175s – 0.182s` per replication (`RSS ~ 104.2 MB`, peak working set `177.9 MB`).
- **Total (`12` Dev runs):** `0.979 s` wall time (`0.075 s` mean/run), starting RSS `86.8 MB`, peak working set `177.9 MB`.


---

## 4. Gate 1B Closure Checkpoint Audits

### 4.1 Treatment Variation & Overlap Configuration Audit
All four registered confounding/overlap scenarios (`S1–S4`) are configured in `configs/dgp_dev.yaml`, `configs/dgp_main.yaml`, and `configs/dgp_fallback_mid.yaml` under `dgp_params` and `scenarios`, and implemented in `src/causal_pricing/dgp/simulator.py`:

| Scenario | YAML Parameters (`configs/dgp_*.yaml`) | `simulator.py` Implementation | Propensity & Overlap Regime |
|---|---|---|---|
| `S1` | `confounding_mode: randomized`, `psi_y: 0.0`, `psi_d: 0.0`, `tau_0: -0.078`, `sigma_tau: 0.030`, `d_clip_min: 0.00`, `d_clip_max: 0.20` | `m0_lat = tau_0` (lines 217–218) | Constant propensity; `P(interior) ~ 0.995` |
| `S2` | `confounding_mode: weak_linear`, `psi_y: 0.0`, `psi_d: 0.0`, shared `tau_0, sigma_tau, d_clip_*` | `m0_lat = tau_0 + 0.010*x1 - 0.014*x3 + 0.008*x2` (lines 219–220) | Mild linear confounding; `P(interior) ~ 0.986` |
| `S3` | `confounding_mode: strong_nonlinear`, `psi_y: 0.0`, `psi_d: 0.0`, shared `tau_0, sigma_tau, d_clip_*` | `m0_lat = tau_0 + 0.022*tanh(1.8*x3) - 0.018*sin(2*x1) - 0.016*x1*x2 - 0.014*(x3>0.75)` (lines 221–228) | Strong nonlinear confounding; `P(interior) ~ 0.980` |
| `S4` | `confounding_mode: strong_nonlinear`, `psi_y: 0.25`, `psi_d: -0.04`, shared `tau_0, sigma_tau, d_clip_*` | Same `m0_lat` as `S3` + `psi_d * U` (lines 221–231) | Unobserved confounding; `P(interior) ~ 0.923` |

**Explicit Configuration Gaps / Scope Notes:**
1. The frozen Stage 0.1 specification pre-registers a single shared overlap calibration (`sigma_tau = 0.030`, `d in [0.00, 0.20]`, `tau_0 = -0.078`) across `S1–S4`; no separate "low-overlap vs. high-overlap" stress scenario or per-scenario `sigma_tau` override exists in the frozen protocol or YAML schema.
2. While `tau_0`, `sigma_tau`, `d_clip_min`, `d_clip_max`, `psi_y`, `psi_d`, and `confounding_mode` are YAML-configurable, the propensity slope constants (`0.010, -0.014, 0.008` in `S2` and `0.022, 1.8, -0.018, -0.016, -0.014, 0.75` in `S3/S4`) and outcome slope constants are frozen directly inside `simulator.py` (not exposed as per-scenario YAML overrides).

### 4.2 Explanation of `S1` Analytical Residual Variance Ratio $> 1.0$ & Independent Estimand Check
- **Why `resid_var_ratio_analytic` Exceeded `1.0` in `S1` (`1.0044`, `1.0039`, `1.0103`):**
  In `diagnostics.py` (`resid_var_ratio = np.mean(var_cond) / np.var(tau)`), the numerator is the **theoretical population conditional variance** $\mathbb{E}[\text{Var}(\tau \mid \mu=-0.078)] \approx 0.0008917$, whereas the denominator is the **finite-sample empirical variance** of the $18{,}720$ realized draws of $\tau_{imw}$. Because finite-sample $\widehat{\text{Var}}(\tau)$ fluctuates randomly slightly below its population expectation in those 3 draws ($\text{SD} \approx 0.0297\text{–}0.0298$), the mixed ratio slightly exceeds `1.0`. It is intentionally **not** clipped to `1.0`, while `resid_var_ratio_emp = np.var(tau - m0_obs) / np.var(tau)` equals `1.0000` identically in `S1`.
- **Independent Reference Verification (`Dev` `S4` rep `0`, 401-pt Trapezoidal Quadrature on `[-7, 7]`):**
  Independently recomputed `APE`, `theta_plr_struct_hist`, `theta_plr_obs_hist`, and `ovb_gap_hist` without calling `simulator.py` moment helpers:

| Segment | `sim_struct` | `ref_struct` | `|diff|` | `sim_obs` | `ref_obs` | `|diff|` | `|ovb_diff|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1 Compact` | -3.108085 | -3.108085 | `8.18e-12` | -7.318629 | -7.318629 | `2.11e-10` | `2.03e-10` |
| `2 Midsize_Sedan` | -2.858002 | -2.858002 | `7.53e-12` | -7.084188 | -7.084188 | `2.10e-10` | `2.02e-10` |
| `3 Executive_Sedan` | -1.608504 | -1.608504 | `2.56e-11` | -5.824791 | -5.824791 | `2.28e-10` | `2.02e-10` |
| `4 Compact_SUV` | -3.008384 | -3.008384 | `7.90e-12` | -7.224242 | -7.224242 | `2.10e-10` | `2.02e-10` |
| `5 Midsize_SUV` | -2.107319 | -2.107319 | `5.61e-12` | -6.329727 | -6.329727 | `2.08e-10` | `2.02e-10` |
| `6 BEV_Flagship` | -3.212859 | -3.212859 | `8.39e-12` | -7.432308 | -7.432308 | `2.11e-10` | `2.03e-10` |

### 4.3 `Main` Configuration Smoke Test (`S4`, `rep=0`, `seed=20261206`)
Executed in memory (`test_main_configuration_s4_smoke` + telemetry run; zero dataset files persisted):
- **Row Counts Verified:** Historical `149,760` rows (`w = 1..208`, `train <= 182`, `val 183..208`), Future planning `9,360` rows (`w = 209..221`), Quarterly counterfactuals `5,760` rows (`36 × 20 × 8`).
- **Exact $Q^*$ Aggregation:** Recomputed $\sum_{w=209}^{221} \mu^{0,\text{true}}_{imw}(1 - d_k)^{\beta_{imw}}$ across all `5,760` rows matching `q_true_expected` within `rtol=1e-11, atol=1e-11`.
- **Runtime & Memory (`S4`, 41-pt GH quadrature):** `1.6223 s`, process RSS `183.46 MB`, peak working set `761.48 MB`.

### 4.4 Future Information Boundary Audit
`FuturePlanningFeatures` (`w in 209..221`) strictly partitions information known at forecast origin $w_0 = T_{\text{hist}}$ from unknown future realizations:
- **Included (Origin-Available Only):** Static catalog & market attributes (`list_price`, `unit_cost`, `baseline_margin_ratio`, `co2_g_km`, `powertrain`, `mkt_*`, `prod_*`), deterministic future calendar & staggered lifecycle schedules (`week`, `horizon`, `x_age`, `sin_*`, `cos_*`, `week_scaled`), and origin-frozen stochastic states (`x_macro_origin`, `x_inv_origin` equal to $w = T_{\text{hist}}$).
- **Excluded (Unknown Future / Truth-Only):** Future stochastic covariates (`x_macro`, `x_comp`, `x_inv` for $w > T_{\text{hist}}$), future shocks (`eps_u`, `eps_nu`, `eps_xi`, `u_unobserved`), future discounts (`discount_rate`, `log_discount_treat`), and future demand (`unit_sales`, `log_sales`, `true_mu0`, `beta_imw`).
