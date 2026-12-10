# Stage 4A Verification Report: Basic, Coupled, and Interval-Robust MILP Implementation

**Project:** `causal-pricing-optimization`  
**Stage:** Stage 4A Only (Pre-Stage 4B Mathematical & Solver Verification)  
**Baseline Git Commit:** `b3c17615f9d6faa7b6333b5b40c474c75b3f1e70` (`main`)  
**Solver Backend:** `scipy.optimize.milp` (`scipy==1.17.1` HiGHS wrapper; no Pyomo/Gurobi installed)

---

## 1. Scope & Governance Compliance

- **No Stage 4B Execution:** No full policy benchmark, no registered `R=20` forecasting matrix, no scalability (`Scale-XS..L`) benchmark, and no Oracle (`z^oracle, het`, `z^oracle, seg`) or regret computations were executed (`oracle_or_regret_computed: false`).
- **No Constraint Relaxation or Parameter Tuning:** Zero DGP constants, estimator hyperparameters, forecasting pipelines, or Stage 0/Stage 2C/Stage 3A/Stage 3B results were modified. All infeasible MILP instances (`status == 2`) are reported verbatim.
- **Static Truth Isolation:** AST test (`test_optimisation_modules_never_import_ground_truth`) verifies no module under `src/causal_pricing/optimisation/` imports or references `simulator`, `EvaluationGroundTruth`, `true_mu0`, `beta_imw`, or `oracle_elasticities`.
- **Pre-Stage 4B Ambiguity Flagged (`P2 Conservative`):** Frozen Stage 0 docs name `Nominal (P1)`, `Conservative (P2)`, and `Interval-Robust (P3)` without specifying `P2`'s algebraic formula (`research_protocol.md` §2 `2c`; `mathematical_specification.md` line 162), while §5.3 mandates identical constraint RHS limits across all policies. Stage 4A implements the smallest reversible choice (`configs/optimization.yaml`: `p2_conservative_mode: "upper_econ_endpoint"`), mapping `P2` to single profit-conservative scalar $\hat{\varepsilon}_{s,U}^{\text{econ}}$ across objective and constraints. Explicit user confirmation is requested before Stage 4B.

---

## 2. Implemented Package Architecture

- `configs/optimization.yaml` and `src/causal_pricing/config.py` (`OptimizationConfig`, `load_optimization_config`)
- `src/causal_pricing/optimisation/__init__.py`
- `src/causal_pricing/optimisation/contracts.py` (`validate_optimisation_inputs`, `extract_policy_elasticities`, `OptimisationInputError`, `PolicyElasticityVectors`)
- `src/causal_pricing/optimisation/calibration.py` (`CalibratedConstraints`, `calibrate_business_constraints`)
- `src/causal_pricing/optimisation/coefficients.py` (`DiscountCoefficientGrid`, `compute_discount_coefficient_grid`)
- `src/causal_pricing/optimisation/milp_builder.py` (`BuiltMILP`, `build_milp_from_components`, `build_milp`, `build_basic_milp`, `build_coupled_milp`)
- `src/causal_pricing/optimisation/solver.py` (`SolveMILPResult`, `decode_solution_vector`, `solve_milp`)
- `src/causal_pricing/optimisation/verifier.py` (`IndependentVerificationReport`, `verify_decoded_allocation`)
- Detailed specification-to-code mapping table: [constraint_specification_mapping.md](constraint_specification_mapping.md)

---

## 3. Sparse Matrix Dimensions, Scaling, and Tolerances

- **Dev Dimensions (`18` products $\times$ `10` markets $\times$ `8` discount tiers, `6` segments, `6` related pairs):**
  - `n_vars = 1,440` binary variables ($z_{imk} \in \{0, 1\}$, `var_ub = 0` when $m_{imk} < 0.08 P_i^0$).
  - `MILP_Basic`: `n_constraints = 216` (`180` one-hot + `1` global budget + `10` market budgets + `6` segment budgets + `18` product inventories + `1` portfolio margin), `nnz = 8,640` entries before zero elimination (`A` stored as `scipy.sparse.csc_matrix`).
  - `MILP_Coupled`: `n_constraints = 287` (`+ 10` market BEV floors + `1` fleet $\text{CO}_2$ cap + `60` pairwise trim price gaps), `nnz = 12,480` entries.
- **Coefficient Scaling Equivalence:**
  - Objective vector $c = -10^{-6}\cdot \pi$, constraint scaling (`monetary_scale = 1e-6`, `unit_scale = 1e-3`, `price_gap_scale = 1e-3`), profit recovered via `-res.fun / 1e-6`.
  - Automated test (`test_discount_algebra_margin_eligibility_and_scaling_equivalence`) verifies scaled (`1e-6/1e-3/1e-3`) vs. unscaled (`1.0/1.0/1.0`) solves on the `18 x 10` `Coupled` system yield identical unscaled EUR profit (`rel_tol = 1e-6`) and pass independent unscaled primal verification (`objective_diff_eur < 1e-4`).
- **Verification & Status Taxonomy:**
  - `verify_decoded_allocation` recomputes unscaled constraints directly from decoded tiers and raw inputs at `rel_tol = 1e-7`, `abs_tol_eur = 1e-4`, `abs_tol_units = 1e-6`, `integrality_tol = 1e-7`, `one_hot_tol = 1e-7`.
  - HiGHS `status = 0` sets `is_proven_optimal = True`; `status = 1` sets `is_proven_optimal = False` (`feasible_timeout_incumbent` or `timeout_no_incumbent`); `status = 2` reports `infeasible` without fallback.

---

## 4. Automated Mathematical & Exhaustive Enumeration Verification

Suite: `tests/test_optimisation.py` (**14 / 14 tests passing**):
1. Static AST audit verifying zero ground-truth imports across all 7 modules in `src/causal_pricing/optimisation/`.
2. Calibration isolation & monotonicity (`L > M > T` for budgets/inventory/$\text{CO}_2$; `L <= M <= T` for BEV floors) and identical RHS delivery across `P1`, `P2`, `P3`.
3. Constant-elasticity discount algebra $\hat{q}_{imk} = \tilde{\mu}^0_{im}(1 - d_k)^{\tilde{\varepsilon}_s}$, $d=0$ baseline identity, `8%` unit-margin eligibility clamping (`var_ub = 0` for $d \in \{0.12, 0.15\}$ on low-margin product), and scaled-vs-unscaled solve parity.
4. `Basic` vs `Coupled` sparse CSC structure (`1440` vars, `216` vs `287` constraints) and related-pair effective price-gap enforcement $\Delta^{\min}_{i_1,i_2} \le p_{i_2,m} - p_{i_1,m} \le \Delta^{\max}_{i_1,i_2}$.
5. Zero-discount non-feasibility demonstration: instance where $d=0$ violates BEV share floor and fleet $\text{CO}_2$ cap while positive BEV discounts yield a verified `proven_optimal` allocation.
6. Signed `P3` interval endpoints ($q^{\text{low}} < q^{\text{high}}$ for $d>0$), mixed-sign conservative inner-approximation checks (negative vs. positive $m_{imk}$, $a^{\text{pm}}$, $a^{\text{bev}}$, $a^{\text{co2}}$), degenerate `P3 == P1`, and `P2 == P1(econ_ci_high)`.
7. Guardrails: undeployable failed segment estimates raise `OptimisationInputError` without oracle substitution; empty economic intersections clamped to admissible boundary (`-0.05` or `-10.0`) remain solveable.
8. **Exhaustive Enumeration (`8^4 = 4,096` allocations across `Basic`/`Coupled` × `P1`/`P2`/`P3`, 6 parametrized tests):** Brute-force vectorized evaluation in unscaled arithmetic matches `solve_milp` optimal objective within `rel=1e-9, abs=1e-6` EUR and `verify_decoded_allocation` feasibility across non-trivial binding constraints.
9. Infeasible handling (`status == 2`), timeout status isolation (`time_limit=1e-7` -> never `proven_optimal`), and tamper detection (`global_budget`, `unit_margin_eligibility`).

---

## 5. Limited Stage 4A Development MILP Checks (`experiments/run_stage4a_dev_checks.py`)

Executed on registered `Dev` (`18 x 10`, `W_cal = 92..104`, `Q* = 105..117`) for `S1` & `S3` (`rep=0`) across `shared_baseline` (`M3_DoubleML_PLR`) and `estimator_specific` (`M2_Adjusted_OLS`, `M3_DoubleML_PLR`) × `{Basic, Coupled}` × `{L, M, T}` × `{P1, P2, P3}` (**108 solves total**, artifacts saved under `results/stage4a_dev/`).

| Scenario | Track / Estimator | Selected Forecast Model | $\max_i (\hat{\mu}^0_i / Q^{\text{obs, cal}}_i)$ | `Basic` Proven Optimal (of 9) | `Coupled` Proven Optimal (of 9) | Infeasible `status == 2` |
|---|---|---|---|---|---|---|
| `S1 rep=0` | `shared_baseline` (`M3`) | `F2_Panel_Ridge` | `1.3809` (`> 1.35` L cap) | `0` (`L/M/T` infeasible) | `0` (`L/M/T` infeasible) | `18` |
| `S1 rep=0` | `estimator_specific` (`M2`) | `F2_Panel_Ridge` | `1.3785` (`> 1.35` L cap) | `0` (`L/M/T` infeasible) | `0` (`L/M/T` infeasible) | `18` |
| `S1 rep=0` | `estimator_specific` (`M3`) | `F2_Panel_Ridge` | `1.3809` (`> 1.35` L cap) | `0` (`L/M/T` infeasible) | `0` (`L/M/T` infeasible) | `18` |
| `S3 rep=0` | `shared_baseline` (`M3`) | `F3_HGB_Direct` | `1.0943` (`> 1.05` T cap) | **`6`** (`L, M`: `P1/P2/P3`; `T`: `0`) | **`1`** (`L-P1`; `L-P2/P3`, `M`, `T` infeasible) | `11` |
| `S3 rep=0` | `estimator_specific` (`M2`) | `F3_HGB_Direct` | `1.1390` (`> 1.05` T cap) | **`6`** (`L, M`: `P1/P2/P3`; `T`: `0`) | `0` (`L/M/T` infeasible) | `12` |
| `S3 rep=0` | `estimator_specific` (`M3`) | `F3_HGB_Direct` | `1.0943` (`> 1.05` T cap) | **`6`** (`L, M`: `P1/P2/P3`; `T`: `0`) | **`1`** (`L-P1`; `L-P2/P3`, `M`, `T` infeasible) | `11` |

**Key Empirical Observations & Telemetry:**
- **Verifier Parity:** All `20 / 20` `proven_optimal` solves passed `verify_decoded_allocation` (`objective_diff_eur == 0.0 EUR`, zero violated constraints).
- **S1 Seasonal Trough + Forecast Overshoot Infeasibility:** On `Dev` (`104` weeks), calibration quarter `92..104` falls in the seasonal Q4 trough whereas planning quarter `105..117` falls in seasonal Q1, and winning `F2_Panel_Ridge` in `S1` over-predicted $\hat{\mu}^0_i$ relative to $Q^{\text{obs, cal}}_i$ by up to `1.3809x` (`> 1.35` Loose inventory cap), rendering even zero-discount demand above `L` inventory on `1` product (`16–17` under `M`, `18` under `T`). This demonstrates why zero-relaxation feasibility reporting (`research_protocol.md` §1 & §5.2) is essential before interpreting Stage 4B regret.
- **Coupled Tightness & `P2/P3` Conservatism in `S3`:** In `S3` (`shared_baseline` & `estimator_specific` `M3`), `Coupled L-P1` achieved `1,775,607,269.76 EUR` (`mip_rel_gap = 5.11e-5`, `1` branch node), whereas switching to conservative `P2`/`P3` or regime `M` became infeasible (`status == 2`) without silent relaxation. `Basic` under `M3` `L/M` achieved `1,777,930,382.57 EUR` (`P1`) and `1,777,034,184.45 EUR` (`P2` / `P3`).
- **Solver Performance & Memory (`results/stage4a_dev/dev_config_snapshot.json`):**
  - `108` MILP solves: max single HiGHS solve **`0.293 s`**, cumulative MILP solve time **`4.984 s`**, total Dev script runtime (dominated by `DoubleML` `n_rep=3` nuisance fitting across `S1` & `S3`) **`858.99 s`**, peak working set **`356.86 MB`**.

---

## 6. Stage 4A Limitations & Pre-Stage 4B Decision Required

1. **`P2 Conservative` Definition:** Formal confirmation needed on `p2_conservative_mode = "upper_econ_endpoint"` (using $\hat{\varepsilon}_{s,U}^{\text{econ}}$ across objective and constraints without touching calibrated RHS limits) before Stage 4B execution.
2. **Seasonal Q4-to-Q1 Inventory Tightness:** Even with `true_mu0` (`S1 rep=0` Dev ratio `true_mu0 / cal_q` up to `1.175`, Fallback-Mid up to `1.254`), `T` (`1.05 * cal_q`) and sometimes `M` (`1.15 * cal_q`) calibration limits calibrated strictly from Q4 `W_cal` can be structurally tight or infeasible relative to Q1 demand. Registered protocol rules prohibit altering DGP/calibration multipliers post-hoc; Stage 4B must therefore report feasibility-gated oracle regret alongside raw feasibility rates.
3. **MILP Scale Envelope Tested:** Stage 4A verified `1,440` binary variables (`Dev 18 x 10`). `Main`/`Fallback-Mid` (`36 x 20 x 8 = 5,760` binary vars) and `Scale-S/M/L` (`16,000`–`160,000` vars) remain deferred to approved Stages 4B/5.
