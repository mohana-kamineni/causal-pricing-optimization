# Stage 5A Computational Feasibility & Solver Configuration Pilot

**Project:** `causal-pricing-optimization`  
**Stage:** Stage 5A Only (Pre-Stage 5 Benchmark Configuration Gate)  
**Stage 4B Baseline Commit:** `86b9745cb50844da3844bcac3d530ce972bd8982` (`main`)

---

## 1. Proposed Computational Amendment ([optimization_stage5_proposed.yaml](../configs/optimization_stage5_proposed.yaml))

Original [optimization.yaml](../configs/optimization.yaml) (`time_limit: 60.0s`, `mip_rel_gap: 1.0e-4`) and all Stage 4B pilot results remain preserved unchanged. The separate Stage 5A candidate configuration amends **solver termination tolerances only**:

| Parameter | Original Stage 4A/4B | Proposed Stage 5A | Scope Note |
|---|---|---|---|
| `solver.time_limit` | `60.0 s` | **`5.0 s`** | Proposed computational amendment |
| `solver.mip_rel_gap` | `1.0e-4` (`0.01%`) | **`5.0e-4` (`0.05%`)** | Proposed computational amendment |
| `solver.presolve` | `true` | `true` | Unchanged |
| `discount_grid`, `regimes`, `scaling`, `tolerances`, `p2_conservative_mode` | Frozen / approved | Identical | Unchanged; zero Stage 0 files edited |

---

## 2. Solver Pilot Results (`S1–S4`, `rep=0` Fallback-Mid)

### 2.1 Gate Check: Expensive `S4 controlled L` (`18` Policy + `2` Oracle Solves)
- **`oracle_het` (`S4 L`):** `Basic` solved to `proven_optimal` in `0.231 s` (`gap = 1.63e-4`); `Coupled` solved to `proven_optimal` in `4.133 s` (`gap = 2.68e-6`), both `gt_feasible = True`.
- **`18` Policy Solves:** Total solve time dropped from **`1,082.05 s`** (18/18 at 60s timeout) to **`82.42 s`** (**13.1x speedup**): `10/18` reached `proven_optimal` (`Basic` `9/9`, `Coupled` `1/9`), `8/18` (`Coupled`) returned `feasible_timeout_incumbent` (`gap` `5.06e-4` to `2.94e-3`), `0` missing incumbents, `18/18` passed independent input verification, and `18/18` remained `ground_truth_feasible == True` (`gt_diff` within `-564k` to `+3.71M EUR`, `< 0.05%` of `~7.9B EUR`).

### 2.2 Full Four-Instance Comparison (`624` Unique Solves / `648` Policy Rows)
Across [solver_comparison_by_scenario_formulation.csv](../results/stage5a_solver_pilot/solver_comparison_by_scenario_formulation.csv), [solver_comparison_row_level.csv](../results/stage5a_solver_pilot/solver_comparison_row_level.csv), and [stage5a_summary.json](../results/stage5a_solver_pilot/stage5a_summary.json):

| Metric (`648` Policy Rows) | Original (`60.0s / 1e-4`) | Proposed (`5.0s / 5e-4`) | Delta / Audit |
|---|---|---|---|
| Total policy solve time (deduplicated sum) | `2,115.54 s` | **`767.21 s`** | **`2.76x` policy speedup** (`S4 L`: `5.5x–6.8x`) |
| `proven_optimal` (`status == 0`) | `389` | `341` | `-48` |
| `infeasible` (`status == 2`) | `240` | `240` | Exact parity (`0` discrepancies) |
| `feasible_timeout_incumbent` (`status == 1`, `x != None`) | `19` | `63` | `+44` |
| **`timeout_no_incumbent`** (`status == 1`, `x is None`) | **`0`** | **`4`** | **New failure mode under `5.0s` (`Coupled` only)** |
| Input-feasible among paired incumbents (`n=404`) | `404 / 404` (`100%`) | `404 / 404` (`100%`) | `4` changes strictly from the `4` missing incumbents |
| `ground_truth_feasible` (`648` rows) | `125` | `127` | `+2` (`S1 controlled M2/M3 Basic L P1` tie-break shift) |
| Policy MIP gap median / max | `1.34e-5` / `2.35e-4` | `2.45e-5` / `1.22e-2` | Max gap in `S3 Coupled M/T` timeouts (`~1.2%`) |
| Paired model profit rel. diff (`n=404`) | — | median `0.00019%`, max `1.19%` | Dual bound max diff: `0.0044%` |
| `oracle_het` & `oracle_seg` (`Regime L`, `16/16`) | `16/16` `proven_optimal` | `16/16` `proven_optimal` | `0` timeouts, max oracle diff `< 0.038%` |

- **Missing-Incumbent Cases (`4/648`, all `Coupled`):** `S3 shared_baseline M1 Coupled T {P1, P2, P3}` (took `15.86s–60.07s` under original) and `S4 shared_baseline M1 Coupled L P1` (took `9.91s` under original) failed to locate an initial primal solution within `5.0 s`. All four are logged explicitly as `timeout_no_incumbent` and never misclassified as `infeasible`.
- **Peak Memory:** `692.03 MB` (`494 ms` persistence overhead).

---

## 3. Oracle Regret Bounds Verification ([regret_bounds_audit.csv](../results/stage5a_solver_pilot/regret_bounds_audit.csv))

For every GT-feasible policy profit $P$ with GT-feasible Heterogeneous Oracle incumbent $L$ and valid maximization dual upper bound $U$, `lower_regret = max(0, L - P)`, signed difference `L - P`, and `upper_regret = U - P` (plus `%` normalization `100 * regret / L`) were verified across both runs:
- **Original (`125` eligible rows):** `0` negative `L - P` (`min = 10,305,093.56 EUR`), `0` negative `U - P` (`min = 10,317,803.03 EUR`).
- **Proposed (`127` eligible rows):** `0` negative `L - P` (`min = 10,305,093.56 EUR`), `0` negative `U - P` (`min = 10,317,803.03 EUR`).
- All infeasible/missing-incumbent policies (`523` original, `521` proposed) and infeasible oracle cells (`M`, `T`) retain `NaN` regret cleanly.

---

## 4. Complete Non-Overlapping Runtime Budget (`R=5`, `R=10`, `R=20`)

Measured component times per full replication (`4` scenarios `S1..S4`, Fallback-Mid, `n_rep=1`, `OMP_NUM_THREADS=1`) from Stage 2C (`runtime_memory_log.csv`), Stage 3B (`pilot_runtime_memory_log.csv`), and Stage 5A (`stage5_non_overlapping_component_times.csv`):

| Component | `S1 (s)` | `S2 (s)` | `S3 (s)` | `S4 (s)` | `4`-Scenario Sum (`s`) |
|---|---|---|---|---|---|
| DGP simulation | `0.20` | `0.19` | `0.19` | `2.13` | `2.71` |
| Stage 2C elasticity reuse & verify *(fresh DML `~25.0s`/run)* | `0.35` | `0.35` | `0.33` | `0.39` | `1.42` *(+99.9s if fresh)* |
| Validation-window (`train`) OLS/DML | `43.31` | `39.19` | `49.21` | `53.75` | `185.47` |
| Rolling-origin forecasting (`F1–F3`, Duan, refit) | `43.56` | `96.73` | `119.32` | `125.41` | `385.01` |
| Input assembly, coeff & MILP build | `1.73` | `1.65` | `1.61` | `2.04` | `7.04` |
| MILP solves (`5.0s / 5e-4`, `624` unique solves, excl. slack MILPs) | `56.40` | `114.42` | `182.00` | `440.98` | `793.79` |
| Ground-truth evaluation & persistence (`0.49s / 4`) | `0.39` | `0.57` | `0.57` | `0.75` | `2.29` |
| **End-to-End Total (Reusing Stage 2C)** | **`145.93`** | **`253.11`** | **`353.23`** | **`625.45`** | **`1,377.72 s` (`22.96 min`)** |

Projected wall-clock runtimes ([runtime_projection_r5_r10_r20.csv](../results/stage5a_solver_pilot/runtime_projection_r5_r10_r20.csv)):

| Matrix Scale | Total Runs (`4R`) | E2E Reusing Stage 2C | Cached Forecasts Only | Fresh Incl. Stage 2C | Fits `4.0h` Cap? |
|---|---|---|---|---|---|
| **`R = 5`** | `20` | **`1.91 hours`** | `1.12 hours` | **`2.05 hours`** | **Yes (all modes)** |
| **`R = 10`** | `40` | `3.83 hours` | `2.24 hours` | `4.10 hours` | Borderline / exceeds fresh (`10m` margin) |
| **`R = 20`** | `80` | `7.65 hours` | `4.48 hours` | `8.21 hours` | **No (exceeds `4.0h` cap)** |

---

## 5. Proposed Stage 5 Execution Plan & Required Protocol Amendments

- **Recommended Replication Count Under `4.0`-Hour Cap:** **`R = 5` (`20` balanced Fallback-Mid scenario-replications, `~1.91 h` E2E reusing Stage 2C)**. `R = 5` is the largest balanced replication count safely inside `4.0 hours` while retaining **100%** of scenarios (`S1–S4`), estimators (`M1–M3`), tracks (`controlled`, `shared_baseline`, `estimator_specific`), formulations (`Basic`, `Coupled`), regimes (`L/M/T`), uncertainty policies (`P1–P3`), reference rules, and both structural oracles (arithmetic inventory certificates preserved; repeated Phase-I slack MILPs omitted from the multi-replication run).
  - *Note on `timeout_no_incumbent` tradeoff:* At `R = 5`, raising `time_limit` slightly from `5.0s` to `10.0s–15.0s` (on `Coupled`, keeping `Basic` at `5.0s`) eliminates the `4` `timeout_no_incumbent` cases seen at `5.0s` (`9.9s–17.7s` original solve times) while keeping `R=5` E2E cleanly under **`~2.2–2.5 hours`**!
- **Explicit Computational Protocol Amendments Requiring User Approval Prior to Stage 5:**
  1. **Solver Tolerance Amendment:** Adopt `configs/optimization_stage5_proposed.yaml` (`mip_rel_gap: 5.0e-4`, `time_limit: 5.0s` — or `10.0s/15.0s` if eliminating the 4 `timeout_no_incumbent` cases is desired) instead of `60.0s / 1.0e-4`.
  2. **Tier-1 Replication Count Amendment:** Reduce policy benchmark `Tier 1` from `R = 20` (`research_protocol.md` §4.1 line 75) to **`R = 5`** (with binomial MCSE at `p=0.95` widening from `±4.87%` to `±9.75%`), while noting causal elasticity estimation and CI coverage remain completed at **`R = 50`** in Stage 2C. *(Alternatively, executing `R = 20` under `5.0s / 5e-4` requires explicit approval to waive the `4.0`-hour cap for an ~`7.7–8.2 hour` run.)*

---

## 6. Verification Summary
- **Stage 4B Local Commit:** `86b9745` (`86b9745cb50844da3844bcac3d530ce972bd8982`).
- **Stage 0 & Stage 2C Hashes:** `6/6` Stage 0 SHA-256 hashes and `216/216` Stage 2C hashes verified exact.
- **Complete Test Suite (`pytest -v`):** **`67 / 67` passed (`347.05 s`)**, including `7/7` in [test_evaluation_and_oracles.py](../tests/test_evaluation_and_oracles.py).
