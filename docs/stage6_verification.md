# Stage 6 Verification Report: Computational Scalability & Solver Performance Benchmark

**Project:** `causal-pricing-optimization`  
**Baseline Commit:** `4a97a117c74064cbd64ebdca20e648257bb801a8` (`main`)  
**Frozen Artifact Integrity Verified:**  
- **Stage 0 Protocol (`docs/stage0_sha256_manifest.txt`):** `6/6` hashes verified unchanged.  
- **Stage 2C Causal Elasticity (`results/stage3a_dev/stage2c_sha256_baseline.txt`):** `216/216` hashes verified unchanged.  
- **Stage 5B Integrated Policy Benchmark (`docs/stage5b_sha256_manifest.txt`):** `26/26` hashes frozen and verified unchanged.

---

## 1. Registered Scalability Matrix & Resolved Protocol Decisions

Executed `experiments/run_scalability.py` using `configs/scalability.yaml` and `configs/optimization.yaml` under single-threaded CPU execution (`OMP_NUM_THREADS=1`, Windows 11, 16-core Intel64, 31.50 GB RAM, Python `3.13.7`, SciPy `1.17.1` / HiGHS):

| Scale Tier | Dimensions ($N_p \times N_m \times K$) | Binary Vars | Trim Pairs ($\times N_m$ Coupled Rows) | Time Limits (s) | Target `mip_rel_gap` | Instances ($R_{\text{scale}}$) | Planned Solves | Completed Solves |
|---|---|---:|---:|---|---|---:|---:|---:|
| **`Scale-XS`** | `36 × 20 × 8` | `5,760` | `18` (`360`) | `10, 30, 60` | `1e-4` | `3` | `18` | **`18 / 18`** |
| **`Scale-S`** | `100 × 20 × 8` | `16,000` | `50` (`1,000`) | `10, 30, 60` | `1e-4` | `3` | `18` | **`18 / 18`** |
| **`Scale-M`** | `250 × 30 × 8` | `60,000` | `125` (`3,750`) | `30, 60, 120` | `1e-4, 1e-3` | `3` | `36` | **`36 / 36`** |
| **`Scale-L`** | `500 × 40 × 8` | `160,000` | `250` (`10,000`) | `30, 60, 120` | `1e-4, 1e-3` | `3` | `36` | **`36 / 36`** |
| **Total** | — | — | — | Uniform per formulation | §6 Registered Grid | `12` unique instances | **`108`** | **`108 / 108`** |

### Documented Ambiguity Resolutions & Synthetic Instance Calibration (Parts C & D)

1. **Segment Mapping for $N_p \notin 6\mathbb{Z}$ (`100, 250, 500` products):** Because the frozen protocol sets $S=6$ segments (`36 = 6 \times 6` in `Main`) without specifying segment allocation when $N_p \in \{100, 250, 500\}$, `build_scalable_catalog_and_markets` (`src/causal_pricing/optimisation/scalability.py`) allocates the exact $N_p / 2$ base/high trim pairs (`18, 50, 125, 250`) round-robin across `S1..S6` and cycles each segment's frozen 3 powertrain pairs. Both trims of every pair stay in the same segment and preserve fleet BEV share and list-price/CO2 structure.
2. **Synthetic Demand & Calibration Quarter (`Regime M` Unmodified):** Synthetic scalability instances use random demand/heterogeneity draws from `dgp_main.yaml` scales without running historical causal estimation or forecasting, and are strictly labeled `Synthetic_Scalability` (never described as empirical BMW sales data and never mixed with Stage 5B). To avoid trivially infeasible instances under unmodified Stage 5B `Regime M` multipliers (`0.065, 0.080, 0.085, 1.15, 1.02, 0.96`), calibration volume $Q^{\text{obs, cal}}_{im}$ evaluates baseline demand at a mild non-BEV historical discount (`d_cal = 0.04` on ICE/PHEV, `0.00` on BEV), yielding a **known feasible reference allocation** ($d^{\text{ref}} = 0.02$ on BEV, `0.00` on ICE/PHEV) that independently passes `verify_decoded_allocation` on **`12/12` instances (`Basic` & `Coupled`)**.
3. **Solver Budgets (`Part F`):** Followed the explicitly registered §6 `(time_limit, mip_rel_gap)` grid identically across `Basic` and `Coupled` without selective extensions.
- **OS Standby Note & Split Runtime Metrics During Execution:** An initial overnight run encountered Windows host sleep during run #95 (`Scale-L inst=1 Coupled tl=120s gap=1e-4`); that single sleep-distorted checkpoint was removed and cleanly re-run awake alongside the final 13 runs (`stopped_early_4h_cap = false`). Accordingly, recorded final invocation wall time is **`5,025.60 s` (`1.396 hours`)**, cumulative cell wall runtime across all `108` clean runs is **`9,104.88 s` (`2.53 hours`)**, and summed solver duration (`sum_solver_sec`, elapsed wall solver time) is **`9,093.28 s`** (not raw CPU time).

---

## 2. Structural Dimensions & Memory Growth (`CSC` Sparse Representation)

From `results/stage6/stage6_scale_aggregates.csv`:

| Scale Tier | Formulation | `n_vars` | `n_eq` (`One-Hot`) | `n_ineq` | `n_constraints` | Sparse `nnz` | Density | Coeff + CSC Build (s) | Mean Solve $\Delta$RSS (MB) | Max Process Peak WSet (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Scale-XS` | `Basic` | `5,760` | `720` | `64` | `784` | `34,560` | `0.765%` | `0.009` | `1.3–3.6` | `272.6` |
| `Scale-XS` | `Coupled` | `5,760` | `720` | `445` | `1,165` | `51,840` | `0.773%` | `0.013` | `1.6–2.2` | `272.6` |
| `Scale-S` | `Basic` | `16,000` | `2,000` | `128` | `2,128` | `96,000` | `0.282%` | `0.016` | `2.4–6.3` | `348.9` |
| `Scale-S` | `Coupled` | `16,000` | `2,000` | `1,149` | `3,149` | `144,000` | `0.286%` | `0.023` | `3.4–4.5` | `352.9` |
| `Scale-M` | `Basic` | `60,000` | `7,500` | `288` | `7,788` | `360,000` | `0.077%` | `0.030` | `-11.5–26.7` | `589.9` |
| `Scale-M` | `Coupled` | `60,000` | `7,500` | `4,069` | `11,569` | `540,000` | `0.078%` | `0.078` | `-31.6–37.0` | `589.9` |
| `Scale-L` | `Basic` | `160,000` | `20,000` | `548` | `20,548` | `960,000` | `0.029%` | `0.111` | `-11.6–85.8` | **`638.8`** |
| `Scale-L` | `Coupled` | `160,000` | `20,000` | `10,589` | `30,589` | `1,440,000` | `0.029%` | `0.267` | `-5.6–78.6` | **`638.8`** |

- **Sparse vs. Dense Scaling:** At `Scale-L Coupled` (`30,589 × 160,000`), a dense `float64` constraint matrix would require `36.5 GiB` (exceeding the `31.5 GiB` host RAM), whereas sparse CSC assembly uses **`17.1 MiB`** (`~0.27s` total coefficient + CSC construction) and keeps entire solver peak working set at **`638.8 MB`** (`0` memory failures).

---

## 3. Solver Convergence, Runtime, and Bottleneck Findings (`108` Runs)

| Milestone | Observed Result (`results/stage6/stage6_runtime_summary.json`) |
|---|---|
| **Largest Constructed Sparse MILP** | **`160,000` binary vars** (`Scale-L Basic` & `Scale-L Coupled`, `100%` constructed cleanly) |
| **Largest Independently Verified Feasible Incumbent** | **`160,000` binary vars** (`Basic` `18/18` at `Scale-L`; **`60,000` vars** for `Coupled`) |
| **Largest Solved Within Optimality Tolerance (`status == 0`)** | **`160,000` binary vars** for `Basic` (`18/18` optimal within configured solver tolerance); **`60,000` binary vars** for `Coupled` (`10/18` optimal within tolerance at `Scale-M`, `0/18` at `Scale-L`) |
| **Status Distribution (`108` Total)** | `proven_optimal: 81 (75.0%)`, `timeout_no_incumbent: 26 (24.1%)`, `feasible_timeout_incumbent: 1 (0.9%)`, `infeasible: 0`, `memory_failure: 0`, `numerical_error: 0` |
| **Independent Feasibility Verification (`Incumbents`)** | **`82 / 82 (100%)`** available incumbents verified feasible against unscaled constraints (`0` objective diffs `> 1e-4 EUR` or tolerance violations) |

### Key Empirical Findings (`Basic` vs. `Coupled` Across Time Budgets)

1. **`Basic` Scales Cleanly to `160,000` Binary Variables:** All `54/54` (`100%`) `Basic` runs reached `proven_optimal` (optimal within configured solver tolerance) well inside every time limit: mean **`0.33s`** (`Scale-XS`), **`1.38s`** (`Scale-S`), **`2.36s`** (`Scale-M`, `1.72–2.09s` at `gap=1e-3`), and at **`Scale-L` (`160k` vars)**: mean **`24.6–25.2s`** (`gap=1e-4`, achieved gaps `1.33e-5` to `4.10e-5`) and **`11.5–12.2s`** (`gap=1e-3`, achieved gaps `1.18e-4` to `2.10e-4`).
2. **Sharp Phase Transition Under `Coupled` Constraints (`Scale-M` & `Scale-L` Bottleneck):**
   - `Scale-XS Coupled`: `9/9` `proven_optimal` (`mean 1.11s`, `max 1.80s`).
   - `Scale-S Coupled`: `8/9` `proven_optimal` (`mean 7.39s`), `1/9` `feasible_timeout_incumbent` at `tl=10s` (`10.09s`, `gap=2.72e-5`, verified feasible) $\to$ optimal by `tl=30s`.
   - `Scale-M Coupled`: `10/18` `proven_optimal` (`21.2–80.2s`), `8/18` `timeout_no_incumbent` (`inst=1,2` both failed to produce a primal incumbent within `30s` and `60s`, then reached `proven_optimal` in `72.8–80.2s` at `tl=120s`). Mean optimal solve multiplier vs `Basic` (`tl=120s, gap=1e-4`) jumped to **`25.7×`**.
   - **`Scale-L Coupled` (`160,000` vars, `10,000` trim price-gap constraints):** **`0/18` incumbents (`18/18` `timeout_no_incumbent`)** across all `30s`, `60s`, and `120s` budgets. **HiGHS internal step checks delayed termination beyond the requested wall-clock `time_limit` before returning an incumbent**, taking **`269.6–343.5 s`** on `inst=0,1` and **`308.9–1,995.1 s`** on `inst=2` before terminating with `status=1, res.x=None` (no internal solver phase is attributed without verbose HiGHS logs). Thus, `Basic` remains tractable to MIP-gap tolerance at `500 × 40 × 8`, whereas cross-product `Coupled` constraints exhaust single-threaded HiGHS's search budget above `250 × 30` unless time limits increase or decomposition is applied.

---

## 4. Saved Outputs, Figures, and Automated Verification

- **Data & Manifests (`results/stage6/`):** `stage6_scalability_results.csv`, `stage6_scale_aggregates.csv`, `stage6_basic_vs_coupled_comparison.csv`, `stage6_solver_status_summary.csv`, `stage6_instance_telemetry.csv`, `stage6_planned_matrix.csv`, `stage6_seed_manifest.csv`, `stage6_environment.json`, `stage6_config_snapshot.json`, `stage6_runtime_summary.json`, plus `108` JSON checkpoints (`checkpoints/`).
- **Publication Figures (`results/stage6/figures/`):** `fig1_solver_runtime_vs_vars.png` through `fig6_constraint_and_nnz_growth.png`.
- **Automated Tests:** Added `tests/test_scalability.py` covering matrix accounting (`108` runs), unique seeds, sparse CSC dimensions & analytical NNZ (`6 * N_vars` Basic; `8 * N_vars + 2*K*pairs*N_m` Coupled), zero dense allocations (`< 250 MB` build delta), verified feasible reference allocations (`12/12`), deterministic reproducibility, status taxonomy, and post-run verification of all `108` outputs & `6` figures.

---

## 5. Limitations

1. Empirical benchmark spans `4` discrete scales (`R_scale = 3`); no formal asymptotic complexity exponent is inferred beyond finite-sample solver behavior.
2. Time-limited `Coupled` solves (`8/18` at `Scale-M`, `18/18` at `Scale-L`) are censored runtime observations without incumbents (reflecting HiGHS termination delays past the requested wall-clock limit before returning an incumbent), not exact times to optimality.
3. Single-threaded CPU execution (`OMP_NUM_THREADS=1`, open-source SciPy/HiGHS) isolates baseline sequential scaling and excludes multi-threaded or commercial MIP solver performance.
