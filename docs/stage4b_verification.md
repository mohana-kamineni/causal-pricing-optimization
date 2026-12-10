# Stage 4B Verification Report: Integrated Optimisation Pilot, Oracles, and Ground-Truth Evaluation

**Project:** `causal-pricing-optimization`  
**Stage:** Stage 4B Only (Fallback-Mid `S1–S4`, `rep=0` Integrated Pilot; Pre-`R=20` Gate)  
**Stage 4A Commit:** `a660a7f97f7fd0d3875f9751e9f868e4f5a690f4` (`main`)

---

## 1. Governance, Scope, and Integrity Verification

- **Strict Stage 4B Boundary:** Executed only the four Stage 3B Fallback-Mid pilot instances (`S1..S4`, `rep=0`; `36 × 20 × 8 = 5,760` binary variables per solve). Did **not** run the registered `R=20` benchmark or `Scale-XS..L` experiments.
- **No Post-Hoc Changes:** DGP constants, estimator parameters, forecasts, constraint multipliers (`L/M/T`), and Stage 0/2C/3A/3B results remain completely unmodified.
- **Hash & Suite Verification:**
  - `6/6` frozen Stage 0 SHA-256 hashes verified unchanged ([stage0_sha256_manifest.txt](stage0_sha256_manifest.txt)).
  - `216/216` Stage 2C artifact hashes verified unchanged ([stage2c_sha256_baseline.txt](../results/stage3a_dev/stage2c_sha256_baseline.txt)).
  - Full test suite (`pytest -v`): **`66 / 66 passed`** (`308.13 s`), including **`6/6`** new oracle/evaluation/diagnostics tests in [test_evaluation_and_oracles.py](../tests/test_evaluation_and_oracles.py).

---

## 2. Evaluation-Only Package Architecture (`src/causal_pricing/evaluation/`)

- **[oracles.py](../src/causal_pricing/evaluation/oracles.py):**
  - **Heterogeneous Oracle (`solve_heterogeneous_oracle`):** Uses exact weekly-summed expected demand $q^{\text{het}}_{imk} = \sum_{w \in Q^*} \mu^{0,\text{true}}_{imw} (1 - d_k)^{\beta_{imw}}$ directly from `future_weekly_truth` (verified within `0.0` diff against `future_quarterly_counterfactuals["q_true_expected"]`; never approximates via averaged weekly $\beta_{imw}$).
  - **Segment Oracle (`solve_segment_oracle`):** Uses exact $\tilde{\mu}^0_{im, Q^*} = \sum_{w \in Q^*} \mu^{0,\text{true}}_{imw}$ and segment structural APE (`segment_estimands["theta_ape_hist"]`).
  - **Controlled Track (`build_controlled_policy_inputs`):** Pairs `true_mu0_quarterly` with Stage 2C estimated elasticities (`M1`, `M2`, `M3`).
  - **Information-Set Parity & Isolation:** All policies (`controlled`, `shared_baseline`, `estimator_specific`), references (`zero_discount`, `fixed_4pct`), and both oracles receive identical accessible `W_cal` (`92..104`) `CalibratedConstraints`. AST audit (`test_truth_isolation_of_optimisation_and_forecasting`) confirms zero imports of `evaluation` or `GroundTruth` inside `optimisation/` or `forecasting/`.
- **[evaluator.py](../src/causal_pricing/evaluation/evaluator.py):** Reconstructs demand, profit, revenue, spend, inventories, budgets, portfolio margin, BEV shares, fleet $\text{CO}_2$, and price gaps strictly from weekly `true_mu0` and `beta_imw` (`weekly_verification_max_diff == 0.0` across all 744 matrix rows).
- **[metrics.py](../src/causal_pricing/evaluation/metrics.py):** Implements mutually exclusive failure categories (`feasible_evaluated`, `timeout_incumbent_gt_feasible`, `timeout_incumbent_gt_infeasible`, `input_feasible_gt_infeasible`, `solver_infeasible`, `solver_timeout_no_incumbent`, `execution_failed`) and feasibility-gated conditional regret (`NaN` — never `0.0` — for infeasible/failed policies or infeasible oracles), tracking HiGHS `het_oracle_mip_rel_gap` and `het_oracle_bound_slack_eur`.
- **[diagnostics.py](../src/causal_pricing/evaluation/diagnostics.py):** Non-invasive arithmetic minimum-inventory certificates, constraint-family ablations (`drop-one` & `isolated`), and isolated Phase-I normalized slack MILP (`diagnostic_only=True`).

---

## 3. Integrated Fallback-Mid Pilot Results (`results/stage4b_pilot/`)

Matrix executed in [run_stage4b_pilot.py](../experiments/run_stage4b_pilot.py): `4 scenarios × (162 policy rows + 24 oracle/reference rows) = 744 total rows` (`624` unique MILP policy & oracle solves + `276` diagnostic slack solves), reusing Stage 2C OLS/DML estimates and verified Stage 3B forecasts (`max_wape_diff <= 1e-12`).

### 3.1 Oracle & Reference Comparison ([pilot_oracle_comparison.csv](../results/stage4b_pilot/pilot_oracle_comparison.csv))
- **Heterogeneous Oracle (`oracle_het`):** `proven_optimal` and `gt_feasible` in **`8 / 8` Regime `L`** instances (`S1..S4 × Basic/Coupled`, `mip_rel_gap` between `6.47e-7` and `9.88e-5`). Structurally **`infeasible` (`status == 2`) in `16 / 16` Regime `M` and `T`** instances due to Q4-to-Q1 seasonal baseline demand growth exceeding `1.15x` / `1.05x` calibrated inventory.
  - Note nonzero MIP-gap evidence: in `S3 L`, `Coupled` (`6,598,353,466 EUR`, `gap=2.03e-6`) ended `71,315 EUR` higher than `Basic` (`6,598,282,151 EUR`, `gap=9.88e-5`) solely because both terminated inside `1.0e-4` MIP-gap tolerance.
- **Segment Oracle (`oracle_seg`):** Solved to `proven_optimal` on `8 / 8` `L` instances, **yet failed ground-truth feasibility (`gt_feasible = False`) on ALL `8 / 8` `L` instances (`n_regret_seg_eligible = 0`)**. Convexity over heterogeneous elasticities ($\mathbb{E}[(1-d)^{\beta_{imw}}] > (1-d)^{\bar{\beta}_s}$ at $d > 0$) caused true demand to overshoot `1–3` tight inventory caps (`p21, p22, p23, p31, p33, p34, p35`).
- **Fixed References (`zero_discount`, `fixed_4pct`):**
  - `zero_discount` was GT-feasible in `4/4` `Basic L` (`1.09%` mean regret) and `2/4` `Coupled L` (`S3, S4` violated `market_bev_floor_m3` / `market_bev_floor_m12`, confirming zero-discount is not guaranteed feasible under Coupled constraints), and `0/16` in `M` & `T`.
  - `fixed_4pct` was GT-feasible in `3/4` `Basic L` (`2.76%` mean regret; `S4` breached 4 inventories) and `2/4` `Coupled L` (`S3` BEV floor, `S4` 4 inventories), and `0/16` in `M` & `T`.

### 3.2 Policy Matrix Feasibility, Regret, and Failure Breakdown ([pilot_policy_results.csv](../results/stage4b_pilot/pilot_policy_results.csv))
Across all **`648` policy rows**:
- **Solver Status:** `389` `proven_optimal`, `240` `infeasible`, `19` `feasible_timeout_incumbent` (`60s` limit reached in `S4 controlled L` [18 cases] and `S3 shared_baseline M1 P3 Coupled T` [1 case]).
- **Failure Taxonomy:**
  - `feasible_evaluated`: **`107` (`16.5%`)**
  - `timeout_incumbent_gt_feasible`: **`18` (`2.8%`)** $\implies$ Total GT-feasible & `oracle_het` regret-eligible: **`125 / 648` (`19.3%`)**
  - `timeout_incumbent_gt_infeasible`: **`1` (`0.2%`)**
  - `input_feasible_gt_infeasible`: **`282` (`43.5%`)** (passed policy-input verification yet violated ground-truth constraints)
  - `solver_infeasible`: **`240` (`37.0%`)**

Key Regime `L` track comparison ([pilot_conditional_regret_by_regime.csv](../results/stage4b_pilot/pilot_conditional_regret_by_regime.csv), [pilot_conditional_regret_summary.csv](../results/stage4b_pilot/pilot_conditional_regret_summary.csv)):
- **`Controlled` Track (`true_mu0_quarterly`):**
  - `Basic L` (`n=12`/policy): `P1` `50%` (`6/12`) GT-feasible, cond. mean regret `97.61M EUR` (`1.31%`); `P2` `75%` (`9/12`), `79.85M EUR` (`1.10%`); **`P3` `100%` (`12/12`), `61.64M EUR` (`0.86%`)**. `M3_DoubleML_PLR + P3` achieved lowest regret (`53.51M EUR` / `0.74%`, `4/4` feasible).
  - `Coupled L` (`n=12`/policy): `P1` `41.7%` (`5/12`), `102.14M EUR` (`1.34%`); `P2` `66.7%` (`8/12`), `85.07M EUR` (`1.17%`); **`P3` `100%` (`12/12`), `60.44M EUR` (`0.84%`)** (`M3 + P3`: `52.58M EUR` / `0.72%`, `4/4` feasible).
- **Operational Tracks (`shared_baseline`, `estimator_specific`):**
  - **Negative Forecast Bias Collapse (`M`, `T`, and `S4 L`):** Under `M` & `T`, `oracle_het` was `0/24` feasible, yet biased Stage 3B `F3_HGB_Direct` under-predictions (`-22%` to `-49%`) caused operational policies to achieve `75%` `optimisation_input_feasible` (`Basic M/T`, `Coupled M`) while achieving `0%` `ground_truth_feasible`. Even under **`S4 L`**, operational `-48.9%` baseline underprediction caused over-discounting with `39–43` GT budget/inventory violations (`0/18` GT-feasible across `shared_baseline` & `estimator_specific`).
  - Under `S1–S3 L`, `shared_baseline M3 + P3` & `estimator_specific M3 + P3` maintained `3/4` GT feasibility (`~32.9M EUR` mean regret) vs `M1`/`M2` (`2/4` GT feasibility in `Basic`/`estimator_specific Coupled`).

---

## 4. Non-Invasive Infeasibility Diagnosis ([pilot_infeasibility_diagnostics.csv](../results/stage4b_pilot/pilot_infeasibility_diagnostics.csv))

Across **`276` unique infeasible/non-optimal diagnostic checks**:
1. **Structural `oracle_het` Infeasibility (`M` & `T`, `16/16` instances):** Every `M` and `T` instance has an exact **minimum eligible inventory certificate** even before budgets/CO$_2$/BEV (`Basic M`: `1–10` products exceed `1.15x cal_q`, excess `8.3%–16.1%`; `Basic T`: `11–25` products exceed `1.05x cal_q`, excess `18.7%–27.2%`). In **`Coupled M` & `Coupled T`**, joint Phase-I slack confirms **multiple interacting constraint families** fail simultaneously: `inventory + bev_floor + price_gap` (plus `fleet_co2` in `S1, S2`, and `budgets` in `S2`). Removing `inventory` alone restores feasibility in `M`, whereas removing no single family restores `Coupled T` (`drop_one_restores_families` empty).
2. **Coupled & Robust Policy Infeasibilities (`S2/S3 T` & `S4 L`):** In `S2` and `S3` operational `T`, `Basic` appeared falsely feasible (`F3` under-prediction) while `Coupled T` failed jointly on `bev_floor`, `fleet_co2`, and `price_gap` (`cause_coupled_constraint = True`). In `S4 controlled L`, `9 Basic L` + `9 Coupled L` `status=1` timeouts (`60s`) had zero primal infeasibility (`slack = 0`, `gt_feasible = True`).

---

## 5. Computational Performance & `R=20` Projection ([pilot_runtime_memory_projection.json](../results/stage4b_pilot/pilot_runtime_memory_projection.json))

| Scenario | Forecast Step (`s`) | Coeff + Build (`s`) | Solve (`s`) | Eval (`s`) | Diag Slack (`s`) | Excl. Diag Total (`s`) | Peak WSet (`MB`) |
|---|---|---|---|---|---|---|---|
| `S1 rep=0` | `0.02` (cached) | `1.75` | `104.75` | `0.34` | `222.17` | `108.79` | `558.2` |
| `S2 rep=0` | `151.40` (verify+cache) | `1.58` | `129.59` | `0.52` | `292.21` | `285.70` | `886.9` |
| `S3 rep=0` | `153.15` (verify+cache) | `1.62` | `394.52` | `0.54` | `186.24` | `552.43` | `916.0` |
| `S4 rep=0` | `149.27` (verify+cache) | `1.78` | **`1521.50`** | `0.78` | `171.20` | `1677.99` | **`929.6`** |

- **Solver Breakdown ([pilot_solver_time_by_formulation_regime.csv](../results/stage4b_pilot/pilot_solver_time_by_formulation_regime.csv)):** `Basic L`: mean `6.68s` (`87/96` optimal, `9` `S4` timeouts); `Coupled L`: mean `8.97s` (`87/96` optimal, `9` `S4` timeouts); `M`/`T`: `0.67s–2.69s` mean (`1` `60s` timeout in `Coupled T`).
- **Pilot Total:** `3,497.35 s` (`58.3 min` incl. diagnostics; mean `656.23 s` / scenario excl. diagnostics; peak memory `929.61 MB`).
- **Projected `R=20` Integrated Fallback-Mid Benchmark (`80` scenario-replications):** **`14.58 hours` (excl. diagnostics) / `19.43 hours` (incl. diagnostics)**. Because this **exceeds the pre-registered `4.0`-hour wall-clock limit** (`research_protocol.md` §3) — driven largely by `18` `S4 L` HiGHS `60s` timeouts chasing `1.0e-4` MIP gap when solutions are already within `2.3e-4` — pre-Stage 5 authorisation is needed on MIP-gap / timeout settings (or `R`-tier scope) before running the full matrix.
