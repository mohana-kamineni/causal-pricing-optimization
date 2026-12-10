# Stage 5B Verification Report: Final Integrated Discount Policy Benchmark

**Project:** `causal-pricing-optimization`  
**Baseline Commit:** `511657297fd40789abb5ef4ee0228ad121c6dc35` (`main`)  
**Frozen Stage 0 & Stage 2C Integrity:** `6/6` Stage 0 hashes matched (`docs/stage0_sha256_manifest.txt`); `216/216` Stage 2C checkpoint hashes matched (`results/stage3a_dev/stage2c_sha256_baseline.txt`).

---

## 1. Approved Computational Configuration & Experimental Matrix

Executed `experiments/run_stage5b_benchmark.py` using `configs/dgp_fallback_mid.yaml`, `configs/estimators.yaml` (with `n_rep = 1`), `configs/forecasting.yaml`, and `configs/optimization_stage5_proposed.yaml` under the formally approved amendments in `docs/computational_protocol_amendment.md`:

| Parameter | Stage 5B Setting | Status |
|---|---|---|
| **Panel Configuration** | `Fallback-Mid` (`36` products, `20` markets, `104` historical weeks, `13` planning weeks) | Pre-registered Stage 2C/3B fallback |
| **Scenarios & Replications** | `S1, S2, S3, S4` × `R = 5` (`rep = 0..4`) = `20` scenario-replications | Amended from `R=20` per wall-clock cap |
| **Cross-Fitting** | `5` market-grouped folds, `n_rep = 1` | Pre-registered Stage 2C fallback |
| **HiGHS Solver Settings (Uniform)** | `time_limit = 5.0 s`, `mip_rel_gap = 5.0e-4` (`0.05%`), `presolve = true` | Amended uniformly across all policies & oracles |
| **Feasibility Tolerances & `P2` Mode** | `rel_tol = 1e-7`, `abs_tol_eur = 1e-4`, `abs_tol_units = 1e-6`, `p2_conservative_mode = upper_econ_endpoint` | Unchanged |

### Matrix Completeness (`3,720 / 3,720` Planned Rows Executed)

- **Total rows:** `3,720` (`0` duplicate primary keys across `(scenario, replication, row_type, track, estimator, policy_mode, formulation, regime)`).
- **Policy rows:** `3,240` (`20` instances × `3` tracks × `3` estimators × `3` policy modes × `2` formulations × `3` constraint regimes).
- **Oracle / Reference rows:** `480` (`20` instances × `4` row types [`oracle_het`, `oracle_seg`, `reference_zero_discount`, `reference_fixed_4pct`] × `2` formulations × `3` constraint regimes).
- **Forecast runs:** `80/80` `status = "ok"` (`4` Stage 3B/4B cached `rep=0` instances verified against `pilot_forecast_summary.csv` to `< 1e-12` WAPE difference + `16` freshly computed `rep=1..4` instances).
- **Stage 2C Causal Elasticity Provenance (`20/20` instances):** Every run loaded and independently verified its `results/stage2c/checkpoints/{scenario}_rep{rep:03d}.csv` artifact: max OLS $\hat{\theta}$ diff `8.88e-16`, max OLS SE diff `9.71e-17`, and `6/6` DML split manifest hashes verified per instance (`results/stage5b/stage5b_artifact_reuse_manifest.csv`).
- **Stage 5A Pilot Parity (`rep=0`, `648` policy rows):** `648/648` (`100%`) exact agreement on `ground_truth_feasible` (`results/stage5a_solver_pilot/proposed_policy_results.csv`).

---

## 2. Structural Oracle, Reference Rule, and Policy Feasibility Overview

### Oracle & Reference Rule Outcomes (`480` Rows, `n = 20` per Formulation × Regime)

| Row Type | Formulation | Regime | Opt-Input Feas | GT Feas (`n/20`) | Mean GT Profit (EUR B, GT-Feas) | Cond. Regret vs Het Oracle (EUR M) |
|---|---|---|---:|---:|---:|---:|
| `oracle_het` | `Basic` | `L` | `20` | `20` (`S1–S4: 5/5/5/5`) | `6.7508` | `0.00` |
| `oracle_het` | `Basic` | `M` | `4` | `4` (`S1–S4: 0/1/1/2`) | `7.0324` | `0.00` |
| `oracle_het` | `Basic` | `T` | `0` | `0` | — | — |
| `oracle_het` | `Coupled` | `L` | `20` | `20` (`S1–S4: 5/5/5/5`) | `6.7501` | `0.00` |
| `oracle_het` | `Coupled` | `M` | `4` | `4` (`S1–S4: 0/1/1/2`) | `7.0255` | `0.00` |
| `oracle_het` | `Coupled` | `T` | `0` | `0` | — | — |
| `oracle_seg` | `Basic` | `L` | `20` | `3` (`S1–S4: 1/1/0/1`) | `6.2869` | `6.24` (`n=3`) |
| `oracle_seg` | `Coupled` | `L` | `20` | `3` (`S1–S4: 1/1/0/1`) | `6.3343` | `6.68` (`n=3`) |
| `reference_zero_discount` | `Basic` | `L` | `20` | `20` | `6.6774` | `73.42` (`n=20`) |
| `reference_zero_discount` | `Basic` | `M` | `4` | `4` | `6.9625` | `69.95` (`n=4`) |
| `reference_zero_discount` | `Coupled` | `L` | `10` | `10` | `6.0814` | `64.52` (`n=10`) |
| `reference_fixed_4pct` | `Basic` | `L` | `15` | `15` | `6.2239` | `174.29` (`n=15`) |
| `reference_fixed_4pct` | `Coupled` | `L` | `9` | `9` | `5.8972` | `162.94` (`n=9`) |

- **Regime `T` (`Tight`):** Both `oracle_het` (`0/20`) and every policy across all tracks/estimators (`0/60`) are strictly ground-truth infeasible in both `Basic` and `Coupled` formulations due to tighter calibration inventory bounds relative to stochastic/future demand variation.
- **`oracle_seg` Ground-Truth Infeasibility:** Although optimization-input feasible in `20/20` Regime `L` and `4/20` Regime `M` cases using its segment-aggregated `q_bar_seg`, `oracle_seg` is ground-truth feasible in only `3/20` Regime `L` (`0/20` Regime `M`) instances because replacing heterogeneous `q*_{i,m,t}` with `q_bar_seg` and historical-versus-future elasticity differences alters true volume and mix under near-binding inventory/BEV-floor constraints (`n_regret_seg_eligible = 81` policy rows).

### Solver Statuses & Failure Taxonomy (`3,240` Policy Rows)

| Status / Category | Count | Share | Notes |
|---|---:|---:|---|
| `proven_optimal` | `1,965` | `60.65%` | Optimal within configured `mip_rel_gap <= 5e-4` tolerance within `5.0s` |
| `infeasible` (solver `status == 2`) | `1,216` | `37.53%` | Dominated by Regime `M`/`T` calibration-inventory tightness |
| `feasible_timeout_incumbent` | `57` | `1.76%` | Incumbent found at `5.0s`; `4/57` GT-feasible (`1` S4 Basic M, `3` S4 Coupled L), `53/57` GT-infeasible |
| `timeout_no_incumbent` | `2` | `0.06%` | Both in `estimator_specific`, `Coupled`, Regime `T` (`S2 rep=1 M2 P1`, `S4 rep=4 M1 P3`) |
| **GT-Feasible & Het-Oracle Eligible** | **`531`** | **`16.39%`** | `527` proven optimal + `4` timeout incumbents; **zero regret imputation on the remaining `2,709` rows** |

---

## 3. Conditional Regret & Ground-Truth Feasibility by Track, Formulation, and Policy Mode

All regret values below are reported **strictly conditional on `regret_vs_het_eligible == True`** (`policy GT-feasible AND het_oracle GT-feasible`), with explicit denominators (`n_elig / n_total`) and oracle dual-bound interval `[mean(max(0, L-P)), mean(U-P)]` from `results/stage5b/stage5b_conditional_regret_by_regime.csv`:

### Regime `L` (`n_het_oracle_gt_feasible = 20 / 20`, `n_total = 60` per Row)

| Formulation | Track | Policy | Opt-Input Feas | GT Feas (`n/60`) | Cond. Mean Regret (EUR M) | Mean Rel Regret (%) | Mean Oracle Bound Slack (EUR M) |
|---|---|---|---:|---:|---:|---:|---:|
| `Basic` | `controlled` | `P1` | `60/60` (`100%`) | `39/60` (`65.0%`) | `104.45` | `1.418%` | `0.81` |
| `Basic` | `controlled` | `P2` | `60/60` (`100%`) | `44/60` (`73.3%`) | `106.28` | `1.472%` | `0.79` |
| `Basic` | `controlled` | `P3` | `60/60` (`100%`) | **`58/60` (`96.7%`)** | **`81.15`** | `1.136%` | `0.73` |
| `Basic` | `shared_baseline` | `P1` | `57/60` (`95%`) | `16/60` (`26.7%`) | `38.11` | `0.558%` | `0.56` |
| `Basic` | `shared_baseline` | `P2` | `57/60` (`95%`) | `26/60` (`43.3%`) | `45.41` | `0.700%` | `0.52` |
| `Basic` | `shared_baseline` | `P3` | `57/60` (`95%`) | `28/60` (`46.7%`) | `44.74` | `0.689%` | `0.52` |
| `Basic` | `estimator_specific` | `P1` | `57/60` (`95%`) | `15/60` (`25.0%`) | `39.18` | `0.571%` | `0.57` |
| `Basic` | `estimator_specific` | `P2` | `57/60` (`95%`) | `26/60` (`43.3%`) | `45.27` | `0.697%` | `0.52` |
| `Basic` | `estimator_specific` | `P3` | `57/60` (`95%`) | `26/60` (`43.3%`) | `46.06` | `0.710%` | `0.52` |
| `Coupled` | `controlled` | `P1` | `60/60` (`100%`) | `22/60` (`36.7%`) | `51.21` | `0.697%` | `0.46` |
| `Coupled` | `controlled` | `P2` | `60/60` (`100%`) | `28/60` (`46.7%`) | `56.09` | `0.816%` | `0.66` |
| `Coupled` | `controlled` | `P3` | `60/60` (`100%`) | **`48/60` (`80.0%`)** | **`50.54`** | `0.743%` | `0.61` |
| `Coupled` | `shared_baseline` | `P1` | `57/60` (`95%`) | `12/60` (`20.0%`) | `23.05` | `0.365%` | `0.99` |
| `Coupled` | `shared_baseline` | `P2` | `57/60` (`95%`) | `21/60` (`35.0%`) | `37.11` | `0.594%` | `0.97` |
| `Coupled` | `shared_baseline` | `P3` | `57/60` (`95%`) | `23/60` (`38.3%`) | `36.67` | `0.584%` | `0.89` |
| `Coupled` | `estimator_specific` | `P1` | `57/60` (`95%`) | `12/60` (`20.0%`) | `27.80` | `0.433%` | `0.99` |
| `Coupled` | `estimator_specific` | `P2` | `57/60` (`95%`) | `22/60` (`36.7%`) | `38.98` | `0.620%` | `0.92` |
| `Coupled` | `estimator_specific` | `P3` | `57/60` (`95%`) | `22/60` (`36.7%`) | `39.83` | `0.634%` | `0.92` |

> [!WARNING]
> **Selection Bias in Unpaired Marginal Means:** Notice why marginal `shared_baseline P1` (`EUR 38.11M`, `n=16/60`) appears lower than `controlled P1` (`EUR 104.45M`, `n=39/60`): `S4` (where baseline profit and absolute regret are largest) has **`0/45` (`0%`) GT-feasible operational policies** under `shared_baseline` due to forecast under-prediction, whereas `controlled` stays feasible in `S4`! Unpaired averages across different `n` denominators cannot be compared directly; paired common-eligible comparisons (`Section 4`) must be used.

### Regime `M` (`n_het_oracle_gt_feasible = 4 / 20`)

- `Basic controlled`: `P1 = 8/60 (13.3%, EUR 115.33M)`, `P2 = 9/60 (15.0%, EUR 110.87M)`, `P3 = 11/60 (18.3%, EUR 89.85M)`.
- `Basic operational`: `1/60` (`P1`) and `3/60` (`P2`, `P3`) in both `shared_baseline` and `estimator_specific`.
- `Coupled M`: `1/60` GT-feasible across all policies (`Controlled P3`: `EUR 18.67M`), `0/60` everywhere else.

---

## 4. Scientific Paired Comparisons (`R = 5` Common-Eligible Replication Averages)

From `results/stage5b/stage5b_paired_comparisons.csv` (averaging paired `regret_A - regret_B` within each replication before computing mean, SD, and MCSE across `R = 5` replications; negative difference = **A has lower regret**):

| Comparison (Regime `L`) | Common Eligible (`n / N`) | Reps (`n_reps`) | Mean Diff `A - B` (EUR M) | Rep SD (EUR M) | Rep MCSE (EUR M) | % Cells `A < B` | Scientific Finding |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Controlled L: M3_DoubleML vs M2_Adj_OLS`** | `61 / 120` | `5` | **`-18.11`** | `7.07` | **`3.16`** | `57.4%` | **Favourable:** M3 beats M2 in Controlled L (`-5.7` MCSEs) |
| **`Controlled L: M3_DoubleML vs M1_Naive_OLS`** | `67 / 120` | `5` | **`-16.08`** | `6.64` | **`2.97`** | **`91.0%`** | **Favourable:** M3 beats M1 in `91%` of paired cells |
| **`Shared-Baseline L: M3_DoubleML vs M1_Naive`** | `38 / 120` | `5` | **`-11.43`** | `7.04` | **`3.15`** | **`94.7%`** | **Favourable:** DML advantage persists under operational forecasts (`94.7%` of cells) |
| **`Shared-Baseline L: M3_DoubleML vs M2_Adj_OLS`** | `18 / 120` | `4` | `-14.56` | `36.57` | `18.28` | `44.4%` | **Noisy / inconclusive** across `R=4` common reps (`df=3`, huge variance from tiny `S2/S3` overlap) |
| `Controlled Basic L: P3 vs P1` | `39 / 60` | `5` | `+1.47` | `6.72` | `3.00` | `48.7%` | **Cost of robustness:** small/noisy regret diff when P1 stays feasible, while `P3` raises GT feas `65.0% -> 96.7%` |
| **`Controlled Basic L: P3 vs P2`** | `44 / 60` | `5` | **`-6.30`** | `3.03` | **`1.35`** | `40.9%` | **Favourable:** P3 matches/lowers regret vs P2 while lifting GT feas `73.3% -> 96.7%` |
| `Controlled Coupled L: P3 vs P1` | `22 / 60` | `5` | `+5.10` | `8.03` | `3.59` | `27.3%` | **Conservatism trade-off:** `P3` costs `+5.1M` regret on `22` common cells to double GT feas (`36.7% -> 80.0%`) |
| **`Shared-Baseline L: P3 vs P1`** | `28 / 120` | `5` | **`+8.66`** | `8.45` | `3.78` | **`0.0%`** | **Negative/Costly:** On cells where non-robust P1 survives operationally, P3 conservatism sacrifices `+8.66M` (`0%` cells lower) in exchange for nearly doubling feasibility (`23.3% -> 42.5%` across Basic+Coupled) |
| `Regime L: Controlled vs Shared-Baseline` | `101 / 360` | `5` | `-1.96` | `3.35` | `1.50` | `24.8%` | Small regret gap on surviving `S1–S3` cells; true impact of forecasting is **massive feasibility collapse in S2–S4** |
| `Regime L: Shared vs Estimator-Specific` | `120 / 360` | `5` | `+0.07` | `0.38` | `0.17` | `16.7%` | Minimal difference (`~0.07M`), since all operational estimators use same `F1–F3` models (`WAPE ~0.26–0.47`) |
| `Regime L: Coupled vs Basic` | `209 / 540` | `5` | `-1.23` | `0.57` | `0.25` | `88.0%` | Lower regret **against Coupled oracle** because `Coupled` oracle (`EUR 6.7501B`) itself is slightly constrained vs `Basic` (`EUR 6.7508B`), even though `Coupled` GT feasibility is much harder (`80.0%` vs `96.7%` in Controlled `P3`) |

---

## 5. Key Diagnostic Mechanisms (Upstream Forecast Bias & Constraint Violations)

1. **Upstream Forecasting Bias Causes Operational Collapse (`S3`, `S4`):**
   - From `results/stage5b/stage5b_forecast_summary.csv` (`shared_baseline M3`), mean quarterly baseline WAPE & bias deteriorate monotonically with confounding complexity:
     - `S1`: `WAPE = 26.4%`, `bias = -18.8` units (`Shared-Baseline L GT feasibility = 73.3%`)
     - `S2`: `WAPE = 29.8%`, `bias = -46.5` units (`Shared-Baseline L GT feasibility = 31.1%`)
     - `S3`: `WAPE = 36.9%`, `bias = -161.1` units (`Shared-Baseline L GT feasibility = 35.6%`)
     - `S4`: `WAPE = 46.9%`, **`bias = -265.2` units** (`Shared-Baseline L GT feasibility = 0/45 = 0.0%`!)
   - Because `F3_HGB_Direct` systematically under-predicts baseline demand `mu0_hat` in `S3/S4`, the MILP assumes smaller unit volumes and discount spend, issuing deeper discounts (e.g. `Shared-Baseline M1 P1` avg discount `5.71%` vs `Controlled M1 P1` `3.43%`), which triggers **`45/45` (`100%`) ground-truth `budget` and `inventory` violations** in `S4` across both `shared_baseline` and `estimator_specific`.
   - Crucially, **`controlled` exhibits `0/45` budget violations in every scenario and regime**, proving the budget collapse is induced strictly by upstream demand forecasting bias, not by elasticity estimation or MILP construction.
2. **Causal Estimation Bias (`M1`, `M2`) & Interval Robustness (`P3`):**
   - Under `Controlled Basic L`, **`P3` (`interval_robust`)** eliminates inventory over-optimism cleanly, reaching **`20/20 (100%)` GT feasibility for `M1` and `M3`** and `18/20 (90%)` for `M2` (`58/60 = 96.7%` pooled vs `39/60 = 65.0%` for `P1`), with `M3_DoubleML_PLR P3` achieving the lowest conditional regret among all estimators (**`EUR 69.92M`** in `Basic L`, **`EUR 32.60M`** in `Coupled L`).
   - Under `Controlled Coupled L`, `S4` shows sharp BEV-floor sensitivity (`5/15` for `P3`, `3/15` for `P1`/`P2`, with `34/45` `gt_bev_floor_viol` in `S4 Coupled L`), because heterogeneous product-level elasticity drift affects ICE vs BEV share shifts under the per-market `>= 20%` BEV share constraint even when true baseline `mu0*` is known.
3. **Solver Optimality-Gap Bounds:**
   - Among all `531` eligible policy runs (`514` with nonzero oracle MIP gap `<= 4.77e-4`), mean oracle dual-bound slack `U - L` is **`EUR 0.709M`** (`max EUR 2.927M`, or `max 0.048%` of true expected profit), confirming that solver MIP-gap tolerance is two orders of magnitude smaller than policy/estimator regret differentials (`EUR 11M–18M`).

---

## 6. Runtime, Memory Telemetry, and Figures

- **Total End-to-End Cumulative Instance Time (`20` scenario-replications):** **`4,157.72 s` (`1.155 hours`)** (`sum_instance_total_sec`), well inside the `4.0`-hour registered runtime cap (`stopped_early_4h_cap = false`). Notice `stage5b_runtime_summary.json` records `total_wall_sec = 1.001 s` from the final checkpointed aggregation pass reusing persisted per-instance outputs:
  - `rep=0` (Stage 3B/4B verified forecast cache reuse, `4` instances): `547.05 s` (`43.2s` S1, `77.8s` S2, `140.6s` S3, `285.5s` S4).
  - `rep=1..4` (fresh `train` OLS/DML + `F1–F3` forecasting + MILP + evaluation, `16` instances): `3,610.66 s` (`225.7s` mean/instance; `sum_val_est = 413.0s`, `sum_forecast = 949.8s`, `sum_solver = 2,735.7s` summed solver duration across `3,120` unique MILP solves).
- **Peak Process Working Set Memory:** **`861.41 MB`** (`results/stage5b/stage5b_runtime_memory_log.csv`).
- **Statistical Precision Limitation (`R = 5` vs `R = 50`):** Downstream `R = 5` replication MCSEs are $\sim 2\times$ larger than `R = 20` (`df = 4`, $t_{4,0.975} = 2.776$) and serve as exploratory/comparative downstream policy evidence, while primary causal estimator precision rests on the intact **Stage 2C `R = 50` benchmark (`3,600` fits)**.

### Generated Publication Figures (`results/stage5b/figures/`)

1. `fig1_feasibility_by_policy.png` — GT feasibility rates by track, policy mode, formulation & regime (`L`, `M`; noting `T = 0/60`).
2. `fig2_feasibility_by_scenario_and_estimator.png` — Scenario (`S1–S4`) & estimator (`M1–M3`) Regime `L` feasibility breakdown.
3. `fig3_conditional_regret_by_regime.png` — Conditional regret vs heterogeneous oracle with `n_elig/n_total` & MIP-gap intervals `[L-P, U-P]`.
4. `fig4_estimator_paired_comparisons.png` — Common-eligible `R=5` replication-level paired regret differences (`±1 MCSE` & `95% t-CI`).
5. `fig5_constraint_violation_diagnostics.png` — Solver input infeasibility vs GT `inventory`, `budget`, `bev_floor`, and `fleet_co2` violations.
6. `fig6_forecast_error_and_downstream_impact.png` — Upstream quarterly forecast WAPE/bias vs downstream operational budget & feasibility collapse.
7. `fig7_discount_allocation_and_conservatism.png` — Discount rate aggressiveness & realized budget utilization across `P1 -> P2 -> P3`.
8. `fig8_solver_runtime_and_status.png` — Uniform `5.0s / 5e-4` solver status mix, solve runtime, and end-to-end component timing.

---

## 7. Automated Test Verification

- Verified `tests/test_stage5b_outputs.py` (`4/4` tests checking `3,720`/`3,240`/`480` row counts, unique keys, zero imputation, regret bounds, `weekly_gt_max_diff < 1e-8`, exact reconciliation of conditional/replication/paired summary CSVs, `20/20` Stage 2C hash/parameter parity, and `8/8` PNG figures).
- Full test suite executed post-final-edit (recorded prior to Stage 5B commit; see final summary for exact full-suite counts).
