# Stage 2B Verification & Computational Feasibility Report

**Project:** `causal-pricing-optimization`  
**Stage:** Stage 2B — Main Configuration Pilot & Computational Feasibility Assessment  
**Date:** 2026-12-06  
**Stage 2A Commit Hash:** `66a0ba5` (`feat: implement and verify grouped causal elasticity estimators`)  

---

## 1. `Main` Configuration Pilot Setup & Telemetry (`S3`, `rep = 0`)

Executed sequentially (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `n_jobs_cv=1`) via [run_stage2b_pilot.py](../experiments/run_stage2b_pilot.py) using frozen `configs/dgp_main.yaml` and `configs/estimators.yaml`.

- **Total Generated Panel (with 13w future):** `159,120` rows (`149,760` historical + `9,360` future planning)
- **Estimation-Window Size (`hist`, `w = 1..208`):** `149,760` rows total (`24,960` rows per segment)
- **Markets & Degrees of Freedom:** `20` markets (`df = 19`)
- **Cross-Fitting & Nuisance Fits (`M3_DoubleML_PLR`):** `5` market-disjoint folds $\times$ `3` repeated splits $\times$ `2` learners (`ml_l`, `ml_m`) = **`30` HGB fits per segment** (**`180` total HGB fits**)
- **DGP Generation Time:** `0.2941 s`
- **Total Scenario-Replication Runtime (`S3`, `rep=0`):** **`168.1551 s`** (`M1`: `0.0156 s`; `M2`: `0.1723 s`; `M3`: `167.4245 s`)
- **Process Memory:** Starting RSS `214.28 MB`; Peak Working Set **`366.72 MB`**
- **Execution Status:** `18/18` estimator fits returned `status="ok"` (`0` failures)
- **Saved Machine-Readable Artifacts:**
  - `results/stage2b_pilot/main_s3_rep0_results.csv` (`18` rows)
  - `results/stage2b_pilot/main_s3_rep0_summary.json`

---

## 2. `Main` Pilot Results (`S3`, `rep = 0`, All 6 Segments)

### 2.1 Aggregated Across 6 Segments
| Estimator | Mean $\hat{\theta}$ | Mean $\text{SE}_{\text{CR}}$ | Native DML SE | Mean Bias vs `PLR_struct` | Mean MAE vs `PLR_struct` | Mean Bias vs `APE` | Cov (`6` segs) | Resid Treat Var | Nuisance $R^2_Y$ / $R^2_D$ | Total Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `M1_Naive_OLS` | -3.0064 | 0.3328 | — | -0.3718 | 0.3718 | -0.3713 | `6/6` (100%) | 0.001481 | — | `0.0156` |
| `M2_Adjusted_OLS` | -1.2683 | 0.1578 | — | +1.3663 | 1.3663 | +1.3668 | `0/6` (0%) | 0.001325 | — | `0.1723` |
| `M3_DoubleML_PLR` | -2.5417 | 0.0757 | 0.0638 | +0.0929 | 0.0929 | +0.0934 | `6/6` (100%) | 0.000892 | `0.8402 / 0.3978` | `167.4245` |

### 2.2 Per-Segment `M3_DoubleML_PLR` & `M2_Adjusted_OLS` Detail
| Seg | Name | `PLR_struct` | `M2` $\hat{\theta}$ (`SE`) | `M2` Bias | `M3` $\hat{\theta}$ (`SE`) | `M3` Unmodified 95% CI | `M3` Bias | `M3` $R^2_Y / R^2_D$ | `M3` Time (s) |
|---:|---|---:|---|---:|---|---:|---:|---|---:|
| 1 | `Compact` | -3.0924 | -1.7769 (0.1611) | +1.3155 | -3.0324 (0.0626) | `[-3.1635, -2.9013]` | +0.0600 | `0.861 / 0.396` | 29.65 |
| 2 | `Midsize_Sedan` | -2.8413 | -1.4173 (0.1778) | +1.4240 | -2.7147 (0.0784) | `[-2.8787, -2.5506]` | +0.1266 | `0.828 / 0.402` | 25.29 |
| 3 | `Executive_Sedan` | -1.5935 | -0.1100 (0.1680) | +1.4834 | -1.5054 (0.0629) | `[-1.6371, -1.3737]` | +0.0881 | `0.849 / 0.398` | 27.38 |
| 4 | `Compact_SUV` | -2.9913 | -1.6262 (0.1158) | +1.3651 | -2.9382 (0.0756) | `[-3.0964, -2.7799]` | +0.0532 | `0.853 / 0.397` | 24.59 |
| 5 | `Midsize_SUV` | -2.0916 | -0.7625 (0.1529) | +1.3291 | -2.0236 (0.0750) | `[-2.1805, -1.8666]` | +0.0680 | `0.869 / 0.400` | 29.78 |
| 6 | `BEV_Flagship` | -3.1975 | -1.9167 (0.1713) | +1.2807 | -3.0362 (0.0997) | `[-3.2449, -2.8275]` | +0.1613 | `0.781 / 0.394` | 30.73 |

*(Note: For `S3`, structural and observational targets coincide (`theta_plr_struct == theta_plr_obs`); `M3` MAE drops from `0.2878` in `Dev` to `0.0929` in `Main`, with `6/6` segment CI coverage.)*

---

## 3. Computational Feasibility & Runtime Projections (Part D)

### 3.1 Unit Distinction & Measured Scaling Anchors
- **One Scenario-Replication (`1 scen × 1 rep`):** Measured `Main (n_rep=3)` = **`168.16 s`** (`2.80 min`), of which `M3_DoubleML_PLR` is **`167.42 s`** (`99.6%`).
- **One Complete 4-Scenario Replication (`S1 + S2 + S3 + S4`):** Equals `4 × estimator_time + DGP_time` (with `S4` adding `~1.3 s` for 41-pt GH quadrature): **`~674 s`** (**`11.23 min`**) at `Main (n_rep=3)`.
- **Scaling Anchors:** `Main (n_rep=1)` runs `1/3` as many HGB fits (`60` vs `180` per scenario-rep $\implies \approx 56.1\text{ s}$/scenario-rep). `Fallback-Mid (n_rep=1)` halves segment rows from `24,960` to `12,480` (interpolating between observed `Dev` `1.92 s/seg` at `3,120` rows and `Main` `9.30 s/seg` at `24,960` rows $\implies \approx 4.7\text{–}5.7\text{ s/seg}$, or `~28–34 s` per scenario-rep).

### 3.2 Complete Four-Scenario Experiment Matrix Runtime Projections

| Configuration | Rows / Seg | HGB Fits / Scen-Rep | 1 Scen-Rep | 1 Full 4-Scen Rep | `R = 20` (80 runs) | `R = 50` (200 runs) | `R = 100` (400 runs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Main (n_rep=3)`** *(Measured)* | 24,960 | 180 | `168.16 s` (2.80m) | `~11.23 min` | **`~3.74 hours`** | **`~9.36 hours`** | **`~18.72 hours`** |
| **`Main (n_rep=1)`** *(Exact 1/3 HGB)* | 24,960 | 60 | `~56.1 s` (0.94m) | `~3.75 min` | **`~1.25 hours`** | **`~3.13 hours`** | **`~6.25 hours`** |
| **`Fallback-Mid (n_rep=1)`** *(Interpolated)* | 12,480 | 60 | `~28–34 s` (0.52m) | `~2.1 min` | **`~0.64–0.77 h`** | **`~1.60–1.92 h`** | **`~3.19–3.83 h`** |

### 3.3 Evaluation of Frozen Computational Stopping Rules (`research_protocol.md` §3.2 & §4.1)
1. **Triggered Rules:**
   - **Per-Replication DML Threshold (`> 45 s`):** **TRIGGERED** (`167.42 s` per scenario-rep and `~670 s` per 4-scenario rep both exceed `45 s`).
   - **Total Tier 2 / Tier 3 Runtime Cap (`> 4.0 hours`):** **TRIGGERED** for `Main (n_rep=3)` at `R = 50` (`~9.36 h > 4.0 h`) and `R = 100` (`~18.72 h > 4.0 h`), and Tier 3 `3.0 h` Tier 2 finish gate is exceeded.
2. **Pre-Registered Fallback Hierarchy (Not Auto-Invoked):**
   - **Step 1 (`Main` with `n_rep=1`):** Reduces `R=20` to `~1.25 h` and `R=50` to `~3.13 h` (`<= 4.0 h`, though slightly above `3.0 h` Tier 3 gate; `R=100` remains `~6.25 h > 4.0 h`).
   - **Step 2 (`Fallback-Mid` with `n_rep=1`, $T_{\text{hist}}=104$):** Brings `R=50` (`~1.6–1.9 h`) and `R=100` (`~3.2–3.8 h`) inside the `4.0 h` compute envelope.
3. **Statistical vs. Computational Trade-offs:**
   - **`Main (n_rep=3)`:** Highest nuisance precision (`R^2_Y ~ 0.84`, `MAE ~ 0.093`), stabilizes random split variance via Def. 3.3 median aggregation, but computationally prohibitive at `R=50/100` (`9.4–18.7 h`) sequentially.
   - **`Main (n_rep=1)`:** Preserves the full `208`-week panel and nuisance accuracy (`24,960` rows/seg) at `3×` speedup, sacrificing only sample-splitting variance stabilization across repeated splits (which Monte Carlo averaging across `R=50` replications largely absorbs for mean bias/RMSE, though per-rep CIs become slightly noisier).
   - **`Fallback-Mid (n_rep=1)`:** Halves estimation history to `104` weeks (`12,480` rows/seg), enabling `R=100` coverage runs under `4 h`, at the cost of modestly higher finite-sample HGB regularization bias and wider SEs (as seen between `Dev` and `Main`).

*Per Stage 2B rules, no configuration was silently switched; Stage 2C awaits explicit user selection between `Main (n_rep=1)` (e.g., `R=20/50`) and `Fallback-Mid (n_rep=1)` (for `R=100`).*

---

## 4. Verification & Git Integrity Summary
- **Stage 2A Commit Hash:** `66a0ba5` (`feat: implement and verify grouped causal elasticity estimators`).
- **Tests:** `26 passed in 48.40s` (verified prior to pilot; re-run check below after adding `run_stage2b_pilot.py`).
- **Stage 0 Hashes:** Unchanged across all six frozen documents.
