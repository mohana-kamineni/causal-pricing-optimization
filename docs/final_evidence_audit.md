# Final Evidence Audit and Reconciliation (Stage 7A Closure Revision)

**Project:** Causal Price Elasticity Estimation and Constrained Discount Optimisation Across Products and Markets (`causal-pricing-optimization`)  
**Audit Date:** 2026-12-08  
**Baseline Commit:** `a957eb6` (`main`, prior to Stage 7A documentation edits)  
**Frozen Artifact Manifests Verified:** Stage 0 (`6/6`), Stage 2C (`216/216`), Stage 5B (`26/26`), Stage 6 (`16/16`).

---

## 1. Purpose and Audit Scope

This document reconciles all numerical claims, formulas, and runtime evidence directly against the machine-readable Stage 2C, Stage 5B, and Stage 6 experimental tables, configuration snapshots, and source implementations without altering any frozen numeric artifacts or re-running benchmarks. Every claim is indexed in [claim_evidence_matrix.csv](claim_evidence_matrix.csv).

### 1.1 RNG Stream Independence and Experimental Design Scope

Audit of [seeding.py](../src/causal_pricing/seeding.py) confirms that `get_replication_streams(root_seed, config_tier, scenario_id, replication_id)` spawns five sub-streams from `numpy.random.SeedSequence([root_seed, 200, _TIER_CODE[config_tier], _SCENARIO_CODE[scenario_id], replication_id])`. Consequently:
- Every `(scenario_id, replication_id)` draw uses **mutually independent stochastic noise, confounding shocks, weekly disturbances, and demand realisations**, while sharing the deterministic `Fallback-Mid` product catalogue (`36` products × `20` markets × `6` segments).
- In Stage 2C (`R = 50` replications per scenario), within-scenario paired comparisons aggregate over `50` independent replications (`MCSE = SD / sqrt(50)`).
- In Stage 5B (`R = 5` replications per scenario under the computational amendment), cross-scenario paired comparisons group common-eligible cells by `replication_id` index (`n_reps_with_common = 5`, or `4` for `Shared-Baseline L: M3 vs M2`), where each replication index pools independent scenario draws `S1–S4`. Stage 5B paired uncertainties (`df = 4` or `3`) therefore serve as coarse synthetic comparative evidence strictly conditioned on joint ground-truth feasibility.

---

## 2. RQ1 Reconciliation — Causal Elasticity Estimation (Stage 2C)

**Configuration:** `Fallback-Mid` (`36` products across `6` segments [`Compact`, `Midsize_Sedan`, `Executive_Sedan`, `Compact_SUV`, `Midsize_SUV`, `BEV_Flagship`], `20` markets, `104` historical weeks = `74,880` panel rows total and `12,480` observations per segment-stratified fit), `R = 50` replications per scenario (`S1–S4`), `5` market-grouped cross-fitting folds, `n_rep = 1` (computational fallback from planned `Main` / `n_rep = 3`). Total completed fits: `3,600 / 3,600` (`0%` failure rate).

| Scenario | Estimator | Struct. PLR MAE (MCSE) | Struct. Bias | Pooled RMSE | Rep Mean RMSE | Struct. PLR Cov. (MCSE) | Obs. PLR MAE (Cov.) | Econ. Viols (> -0.05) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **S1** (RCT) | M1 Naive OLS | 0.122041 (0.005164) | +0.006989 | 0.151969 | 0.145220 | 95.67% (1.15%) | 0.122041 (95.67%) | 0 / 300 |
| **S1** (RCT) | **M2 Adjusted OLS** | **0.033858** (0.001325) | -0.000511 | **0.043521** | **0.042091** | 95.67% (1.04%) | 0.033858 (95.67%) | 0 / 300 |
| **S1** (RCT) | M3 DoubleML PLR | 0.073929 (0.002824) | +0.010332 | 0.094664 | 0.091102 | 95.67% (1.15%) | 0.073929 (95.67%) | 0 / 300 |
| **S2** (Linear) | M1 Naive OLS | 0.237097 (0.025954) | +0.143002 | 0.319118 | 0.263545 | 95.67% (2.17%) | 0.237097 (95.67%) | 0 / 300 |
| **S2** (Linear) | **M2 Adjusted OLS** | **0.033635** (0.001479) | -0.003069 | **0.042488** | **0.040574** | **97.67%** (0.83%) | 0.033635 (97.67%) | 0 / 300 |
| **S2** (Linear) | M3 DoubleML PLR | 0.071742 (0.003076) | +0.028965 | 0.090898 | 0.087414 | 96.67% (1.06%) | 0.071742 (96.67%) | 0 / 300 |
| **S3** (Nonlinear) | M1 Naive OLS | 0.824757 (0.054780) | -0.815559 | 0.928964 | 0.850591 | 57.33% (5.28%) | 0.824757 (57.33%) | 0 / 300 |
| **S3** (Nonlinear) | M2 Adjusted OLS | 1.128365 (0.023415) | +1.128365 | 1.144323 | 1.132593 | 0.00% (0.00%) | 1.128365 (0.00%) | 2 / 300 (1 pos, 1 neg) |
| **S3** (Nonlinear) | **M3 DoubleML PLR** | **0.115897** (0.004363) | **+0.105555** | **0.135645** | **0.131718** | **86.33%** (2.11%) | 0.115897 (86.33%) | 0 / 300 |
| **S4** (Unobserved) | M1 Naive OLS | 3.841081 (0.026080) | -3.841081 | 3.847460 | 3.843136 | 0.00% (0.00%) | 0.385449 (67.00%) | 0 / 300 |
| **S4** (Unobserved) | M2 Adjusted OLS | 3.061402 (0.014614) | -3.061402 | 3.064024 | 3.062318 | 0.00% (0.00%) | 1.158901 (0.00%) | 0 / 300 |
| **S4** (Unobserved) | M3 DoubleML PLR | 4.085560 (0.004268) | -4.085560 | 4.086091 | 4.085981 | 0.00% (0.00%) | **0.135404** (58.67%) | 0 / 300 |

### Key Audited Findings (RQ1)
1. **Nonlinear Confounding Gain (`S3`):** `M3 DoubleML PLR` reduces structural PLR MAE relative to `M2 Adjusted OLS` by **89.73%** (paired replication difference `-1.0124682101 ± 0.0237438656` MCSE; lower MAE in **50/50 = 100.0%** of replications) and relative to `M1 Naive OLS` by **85.95%** (paired replication difference `-0.7088604340 ± 0.0548809358` MCSE; lower MAE in **49/50 = 98.0%** of replications).
2. **Nuisance Approximation & Small-Cluster Limits (`S3`):** `M3` does **not** eliminate nonlinear bias completely: residual bias (`+0.105555`) with `mean_nuisance_r2_y = 0.8038` and `mean_nuisance_r2_d = 0.3776` leaves `86.33%` marginal `t_19` interval coverage—an **8.67 percentage-point shortfall** below the nominal `95.00%` level.
3. **Economic Violation Separation (`S3 M2`):** Under the optimisation range `[-10.0, -0.05]`, `M2` exhibits `2 / 300` (`0.67%`) violations in `S3`, `Executive_Sedan` (segment 3): `1` strictly positive **sign violation** (`rep=2`, $\hat{\theta} = +0.118666$) and `1` negative **upper-bound violation** (`rep=15`, $\hat{\theta} = -0.036887$). Zero violations occur for `M3`. Statistical confidence intervals are retained unmodified alongside the economically intersected interval.
4. **Correct Parametric Specification (`S1`, `S2`):** `M2 Adjusted OLS` achieves lower MAE than `M3` (`S1`: `0.033858` vs `0.073929`, paired diff `-0.040072 ± 0.003024`; `S2`: `0.033635` vs `0.071742`, paired diff `-0.038107 ± 0.003140`), confirming that flexible cross-fitted tree nuisance learners incur finite-sample variance when parametric controls are correctly specified.
5. **Estimand Distinction & Unobserved Confounding (`S4`):** Even under conditional unconfoundedness (`S1–S3`), the treatment-variance-weighted PLR estimand $\theta_s^{\text{PLR}} = \mathbb{E}[\bar{\beta}(X)\,\text{Var}(\tau \mid X)\mid s]/\mathbb{E}[\text{Var}(\tau \mid X)\mid s]$ does not identically coincide with the unweighted segment average partial effect $\theta_s^{\text{APE}} = \mathbb{E}[\beta_{imw}\mid s]$ because covariate heterogeneity $\delta_s^x(X)$, `-0.50` clipping, and doubly censored continuous treatment variances $\text{Var}(\tau \mid X)$ co-vary with $X$. Under `S4` unobserved confounding, the observational PLR limit $\theta_s^{\text{PLR, obs}}$ diverges below $\theta_s^{\text{struct}}$ ($\psi_Y \text{Cov}(U, \tau \mid X) < 0$), causing all observables-only methods to fail structurally (`0.00%` structural coverage; bias `-3.06` to `-4.09`), while `M3` tracks $\theta_s^{\text{PLR, obs}}$ (`0.135404` MAE).

---

## 3. RQ2 Reconciliation — Forecasting and Integrated MILP Policy Regret (Stage 5B)

**Configuration:** `Fallback-Mid`, `R = 5` replications × `4` scenarios (`20` instances), `80 / 80` operational baseline demand forecasts, `3,120` unique MILP solves expanded to `3,720` result rows (`3,240` policy rows + `480` oracle/reference rows). Approved uniform solver settings: `mip_rel_gap = 5e-4`, `time_limit = 5.0 s`. Measured execution across 20 instances totalled `4,157.72 s` (`1.155 h`) cumulative instance time (resumed final checkpoint aggregation finished in `total_wall_sec = 1.001 s`; peak process working set `861.41 MB`).

### 3.1 Solver Status and Oracle Denominator Reconciliation
- **Policy Solver Statuses (`3,240` rows):** `1,965` `proven_optimal` (optimal within configured `5e-4` MIP-gap tolerance), `1,216` `infeasible`, `57` `feasible_timeout_incumbent` (`4` ground-truth feasible, `53` ground-truth infeasible), `2` `timeout_no_incumbent`.
- **Oracle Ground-Truth Feasibility (`480` oracle/reference rows, `20` instances per formulation × regime):**
  - `oracle_het` (exact sum over weekly true expected demand and weekly heterogeneous $\beta_{imw}$): **20/20** GT-feasible in Regime `L` (`Basic` & `Coupled`); **4/20** GT-feasible in Regime `M` (`S1: 0/5`, `S2: 1/5`, `S3: 1/5`, `S4: 2/5`, capping maximum controlled Regime `M` eligible numerator at `12/60`); **0/20** GT-feasible in Regime `T`.
  - `oracle_seg` (evaluated with segment historical APE $\theta_s^{\text{APE, hist}}$ and quarterly true baseline $\mu_{im, Q^*}^{0, \text{true}}$): Only **3/20** GT-feasible in Regime `L` (`Basic` & `Coupled`) and **0/20** in Regimes `M` and `T`, demonstrating how segment-level pooling and historical-versus-future elasticity differences violate tight product inventory caps.

### 3.2 Regime `L` GT Feasibility & Conditional Structural Regret (`true_expected_profit_eur`)

All regret values reflect deterministic **structural expected profit** gaps against `oracle_het` (distinct from single-draw realised stochastic sales).

Paired highlights across common-eligible cells report **replication-block MCSE** over the `5` cross-scenario replication-index blocks (`n=4` blocks for Shared-Baseline L `M3 vs M2`):

| Track | Formulation | Mode | Total | GT Feasible | Cond. Mean Regret (M EUR) | Paired Comparison Highlights (`±` = Replication-Block MCSE) |
|---|---|---|---:|---:|---:|---|
| Controlled | Basic | P1 | 60 | 39 (65.0%) | 104.45 | `M3 vs M2` (L, `n=61/120`): `-18.11M ± 3.16M` (rep-block MCSE) |
| Controlled | Basic | P2 | 60 | 44 (73.3%) | 106.28 | `M3 vs M1` (L, `n=67/120`): `-16.08M ± 2.97M` (`91.0%` lower) |
| Controlled | Basic | P3 | 60 | **58 (96.7%)** | 81.15 | `Basic P3 vs P2` (`n=44`): `-6.30M ± 1.35M` |
| Controlled | Coupled | P1 | 60 | 22 (36.7%) | 51.21 | `Coupled P3 vs P2` (`n=28`): `-0.68M ± 0.84M` |
| Controlled | Coupled | P2 | 60 | 28 (46.7%) | 56.09 | `Basic P3 vs P1` (`n=39`, cond.): `+1.47M ± 3.00M` |
| Controlled | Coupled | P3 | 60 | **48 (80.0%)** | 50.54 | `Coupled P3 vs P1` (`n=22`, cond.): `+5.10M ± 3.59M` |
| Shared-Baseline | Basic | P1/P2/P3 | 60 each | 16 / 26 / 28 | 38.11 / 45.41 / 44.74 | `Shared-Base L P3 vs P1` (`n=28`): `+8.66M ± 3.78M` (`0%` lower) |
| Shared-Baseline | Coupled | P1/P2/P3 | 60 each | 12 / 21 / 23 | 23.05 / 37.11 / 36.67 | `Shared-Base L M3 vs M1` (`n=38`): `-11.43M ± 3.15M` (`94.7%` lower) |

- **Regime `M` Availability:** Only `12/60` controlled rows (`4` valid oracle instances × `3` estimators) can be evaluated. Under Controlled Basic `M`, GT feasibility is `8/60` (P1, regret `115.33M`), `9/60` (P2, `110.87M`), and `11/60` (P3, `89.85M`). Under Coupled `M`, only Controlled `P3` attains `1/60` (`18.67M` regret).
- **Operational Forecasting Breakdown & Exact S4 Violation Denominators (`S1–S4`):**
  Quarterly baseline WAPE and unit bias under `M3` degrade from `S1` (`26.39%`, `-18.85`) and `S2` (`29.82%`, `-46.53`) to `S3` (`36.94%`, `-161.06`) and `S4` (`46.94%`, `-265.22`). Across all `540` `S4` operational evaluations (`270` `Basic` + `270` `Coupled` across `shared_baseline` and `estimator_specific`), **`0 / 540`** reach GT feasibility:
  - **`S4` Operational `Basic` (`270` rows):** `270 / 270` (`100%`) inventory and budget violations (BEV floor and fleet CO\(_2\) constraints do not apply in `Basic`).
  - **`S4` Operational `Coupled` (`270` rows across `135` `Shared-Baseline` + `135` `Estimator-Specific`):** `269 / 270` inventory and budget violations (`135/135` Shared-Baseline; `134/135` Estimator-Specific [`1` timeout without incumbent]); **`115 / 135` (`85.2%`)** BEV-floor and **`80 / 135` (`59.3%`)** fleet CO\(_2\) violations in `Shared-Baseline Coupled`; **`114 / 135` (`84.4%`, or `114/134` with incumbents)** BEV-floor and **`82 / 135` (`60.7%`, or `82/134` with incumbents)** fleet CO\(_2\) violations in `Estimator-Specific Coupled` (combined operational `Coupled S4`: `229 / 270` BEV-floor and `162 / 270` fleet CO\(_2\) violations).
- **Verified Regret Interval vs. Empirical Observation:** Let $P = V(x)$ be a GT-feasible policy's structural profit, $L = \hat{V}_{\text{het}}$ the solver-tolerance-limited heterogeneous oracle incumbent profit, and $U = \hat{V}^{\text{dual}}_{\text{het}}$ HiGHS's global dual upper bound ($L \le V^*_{\text{het}} \le U$). As a **general mathematical guarantee**, any GT-feasible policy satisfies:
  $$\max(0,\, L - P) \le \text{optimal\_regret} \le U - P,$$
  where $\text{optimal\_regret} = V^*_{\text{het}} - P$ and $L - P$ can be negative if a policy outperforms a tolerance- or time-limited oracle incumbent ($L < P \le V^*_{\text{het}}$). **Empirically** across all `531` eligible Stage 5B policy evaluations (`78` summary cells in `stage5b_regret_bounds_summary.csv`), `min(L - P) = 3.73M EUR > 0`, oracle MIP gaps stay $\le 4.77 \times 10^{-4} < 5 \times 10^{-4}$, cell-mean dual slack stays $\le 1.19\text{M EUR}$ (individual instance max `2.93M EUR`, overall mean `0.71M EUR`), and no evaluated policy outperformed its oracle incumbent.

---

## 4. RQ3 Reconciliation — Scalability and Sparse MILP Performance (Stage 6)

**Configuration & Resumed Execution Accounting:** `108 / 108` synthetic scalability runs across `Scale-XS` (`5,760` vars) to `Scale-L` (`500` products × `40` markets × `8` tiers = `160,000` binary vars), `3` instances per tier, `Regime M`, `P1`, `OMP_NUM_THREADS=1`, HiGHS via `scipy.optimize.milp`. During the initial overnight batch, Windows host standby interrupted run #95 (`Scale-L inst=1 Coupled tl=120s gap=1e-4`); that single sleep-distorted checkpoint was removed and re-executed cleanly awake alongside the final `13` runs. Accordingly:
- **Recorded final invocation wall time (`total_wall_sec`):** `5,025.60 s` (`1.396 h`).
- **Cumulative per-cell wall time across all 108 clean runs (`sum_cell_wall_sec`):** `9,104.88 s` (`2.53 h`).
- **Summed solver duration across all 108 runs (`sum_solver_sec`):** `9,093.28 s` (`2.53 h`; elapsed wall duration measured around `solve_milp`, **not** raw OS CPU time).
- **Peak process working set:** `638.77 MB`; `stopped_early_4h_cap = false`.
- **Outcomes:** `81` optimal within configured MIP-gap tolerance, `1` feasible timeout incumbent, `26` timeouts without incumbent (`82 / 82` incumbents independently verified feasible against unscaled synthetic reference constraints).

| Tier (P × M × 8) | Formulation | Vars | Constraints | NNZ | Density | Solved Within Tol. | Incumbents Verified | Mean Solve Duration (s) | Max Solve Duration (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Scale-XS** (36×20) | Basic | 5,760 | 784 | 34,560 | 0.765% | 9 / 9 | 9 / 9 | 0.30–0.37 | 0.53 |
| **Scale-XS** (36×20) | Coupled | 5,760 | 1,165 | 51,840 | 0.773% | 9 / 9 | 9 / 9 | 0.97–1.21 | 1.80 |
| **Scale-S** (100×20) | Basic | 16,000 | 2,128 | 96,000 | 0.282% | 9 / 9 | 9 / 9 | 1.34–1.44 | 2.00 |
| **Scale-S** (100×20) | Coupled | 16,000 | 3,149 | 144,000 | 0.286% | 8 / 9 (+1 inc) | 9 / 9 | 7.32–8.21 | 10.09 |
| **Scale-M** (250×30) | Basic | 60,000 | 7,788 | 360,000 | 0.077% | 18 / 18 | 18 / 18 | 1.72–3.02 | 4.21 |
| **Scale-M** (250×30) | Coupled | 60,000 | 11,569 | 540,000 | 0.078% | 10 / 18 | 10 / 18 | 31.43–61.76 | 80.21 |
| **Scale-L** (500×40) | **Basic** | **160,000** | 20,548 | 960,000 | **0.0292%** | **18 / 18** | **18 / 18** | **11.46–25.23** | **27.70** |
| **Scale-L** (500×40) | Coupled | 160,000 | 30,589 | 1,440,000 | 0.0294% | 0 / 18 | 0 / 18 | 290.18–873.34 | 1,995.13 |

### Key Audited Findings (RQ3)
1. **Verified Large-Scale Tractability (`Basic`):** All `18/18` `Scale-L Basic` runs (`160,000` binary variables) terminate optimal within configured tolerances (`24.60–25.23s` mean at `1e-4`; `11.46–12.21s` mean at `1e-3`). Coefficient + sparse CSC build time averages `0.110 s` (`Scale-L Basic`) and `0.266 s` (`Scale-L Coupled`).
2. **Coupling Bottleneck (`Scale-L Coupled`):** At `Scale-M`, `Coupled` solves `10/18` instances (`3/3` per gap at `120s`, `1/3` at `30s` and `60s`). At `Scale-L` (`30,589` constraints), `0/18` return incumbents (`status = 1`, `res.x = None`), with recorded solver durations `269.62–1,995.13 s` against `30–120 s` caps because internal HiGHS step checks delayed exit before finding an incumbent (no specific internal phase is attributed absent verbose solver trace logs).
3. **Sparse CSC Memory Comparison (Theoretical):** A theoretical dense `float64` matrix for `Scale-L Coupled` (`160,000 × 30,589 × 8` bytes) equals **`36.465 GiB` (`39.15 GB`)** (`24.495 GiB` / `26.30 GB` for `Scale-L Basic`), compared against an observed `638.77 MB` peak process working set under sparse CSC assembly.
