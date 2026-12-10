# Implementation Roadmap and Repository Architecture (Stage 0 — Revision 2)

**Project:** `causal-pricing-optimization`  
**Stage:** Stage 0.1 — Proposed Repository Structure, Dependencies, and Execution Roadmap (Consistency Revision)  
**Date:** 2026-12-06  

---

## 1. Proposed Repository Structure

```text
causal-pricing-optimization/
├── README.md
├── pyproject.toml                     # Core CPU-only mandatory dependencies
├── requirements-lock.txt              # Generated at Stage 1 Gate 1A via `pip freeze`
├── configs/
│   ├── dgp_dev.yaml                   # Dev (18 x 10 x 104w + 13w)
│   ├── dgp_main.yaml                  # Main (36 x 20 x 208w + 13w) & Fallback-Mid (104w)
│   ├── estimators.yaml                # Naive/Adjusted OLS, DoubleMLPLR, fallback & econ range
│   ├── forecasting.yaml               # Rolling-origin lags, F1–F3, Duan smearing, refit
│   ├── optimization.yaml              # Discount grid, accessible L/M/T calibration, P1–P3, scaling
│   └── scalability.yaml               # Scale-XS to Scale-L (500 x 40 x 8) HiGHS benchmark
├── docs/
│   ├── research_protocol.md
│   ├── mathematical_specification.md
│   ├── literature_review.md
│   ├── verification_plan.md
│   ├── implementation_roadmap.md
│   └── stage0_revision_log.md
├── src/
│   └── causal_pricing/
│       ├── __init__.py
│       ├── config.py                  # Pydantic v2 schemas & YAML config loaders
│       ├── seeding.py                 # Deterministic SeedSequence stream registry
│       ├── dgp/
│       │   ├── catalog.py             # Fixed catalog, persistent W_mkt/W_prod & trim pairs
│       │   ├── simulator.py           # Weekly DGP (S1–S4), Tobit moments, exact Q* truth
│       │   └── boundaries.py          # Strict AccessiblePanel vs. GroundTruth isolation
│       ├── estimation/
│       │   ├── ols.py                 # Naive OLS & Adjusted OLS (cluster-robust SEs)
│       │   ├── dml.py                 # DoubleMLPLR (cluster_cols='market_id', n_rep=3)
│       │   ├── dml_fallback.py        # Manual GroupKFold Robinson partialling-out fallback
│       │   └── inference.py           # Repeated median var, unmodified CI_stat & econ U_econ
│       ├── forecasting/
│       │   ├── features.py            # Rolling-origin causal-boundary weekly lag features
│       │   └── models.py              # F1–F3 rolling selection, Duan smearing, full refit
│       ├── optimization/
│       │   ├── calibration.py         # Accessible 196..208 RHS limits (L/M/T) shared across policies
│       │   ├── milp_builder.py        # Scaled sparse SciPy/HiGHS Basic & Coupled MILP builders
│       │   ├── robust_policies.py     # P1 Nominal, P2 Conservative, P3 Interval-Robust, References
│       │   └── solver.py              # HiGHS wrapper, c=-pi_scaled, status/incumbent logger
│       ├── evaluation/
│       │   ├── policy_eval.py         # Exact weekly-summed heterogeneous evaluator & oracle regret
│       │   └── metrics.py             # Bias, RMSE, replication-level MCSE, CI coverage, WAPE
│       └── extensions/                # Optional extensions (isolated from mandatory imports)
│           ├── gamma_robust.py        # Optional Bertsimas–Sim Gamma counterpart
│           ├── iv_pliv.py             # Optional S4-IV & DoubleMLPLIV
│           ├── lgbm_learner.py        # Optional LightGBM nuisance wrapper
│           └── pyomo_bench.py         # Optional Pyomo comparison wrapper
├── experiments/
│   ├── run_benchmark.py               # Tier 0 (R=3), Tier 1 (R=20), Tier 2 (R=50), Tier 3 (R=100)
│   └── run_scalability.py             # Basic vs. Coupled HiGHS scaling (up to 500 x 40 x 8)
├── tests/
│   ├── test_config_and_seeding.py
│   ├── test_dgp_and_boundaries.py
│   ├── test_estimators_and_fallback.py
│   ├── test_forecasting_leakage.py
│   └── test_milp_and_robustness.py
└── reports/
```

---

## 2. Dependency Profile & Local Compatibility Plan (CPU-Only Windows)

- **Host Verified (2026-12-06):** Windows, 16 logical CPUs, 31.5 GB RAM, Python `3.13.7`.
- **Currently Installed & Verified Locally:** `numpy==2.1.1`, `pandas==2.2.3`, `scipy==1.17.1`, `scikit-learn==1.8.0`, `pydantic==2.13.5`, `PyYAML==6.0.3`, `pytest==9.1.1`, `psutil==7.2.2`.
- **PyPI-Available Mandatory Additions (Compatibility NOT Yet Verified on Python 3.13.7):** `doubleml==0.11.5`, `statsmodels==0.15.0`.
- **Optional Extension Dependencies (Excluded from Core Requirements):** `lightgbm==4.7.0`, `pyomo`.

**Stage 1 Entry Protocol (Gate 1A):** Before writing any `src/` module, Stage 1 creates `.venv`, installs mandatory packages, runs `pip check`, executes minimal smoke imports (`DoubleMLPLR`, `DoubleMLData`, `statsmodels`, `scipy.optimize.milp`, `HistGradientBoostingRegressor`), and freezes `requirements-lock.txt`.

---

## 3. Phased Execution Plan (Post-Approval Only)

Execution **remains paused at Stage 0.1** until explicit user approval for Gate 1A:

1. **Stage 1 — Environment Verification (`Gate 1A`) & Core Infrastructure (`Gate 1B`):**
   - Clean `.venv` install, `pip check`, import verification, `requirements-lock.txt`, Pydantic schemas, `SeedSequence` registry.
2. **Stage 2 — Frozen Weekly DGP & Tobit/Economic Calibration (`Gate 2`):**
   - Implement `Dev`, `Main`, and `Fallback-Mid` DGP (`S1–S4`), exact Tobit clipped moments & 41-pt Gauss–Hermite S4 evaluator, `m0*|beta|` regime check, and `AccessiblePanel` vs. `GroundTruth` isolation.
3. **Stage 3 — Causal Estimators, Fallback Arithmetic & Inference (`Gate 3`):**
   - Implement Naive/Adjusted OLS, `DoubleMLPLR` (`cluster_cols='market_id'`, no `market_id` one-hots), `dml_fallback.py`, `<= 1e-8` isolated arithmetic equivalence test, separate `CI_stat` ($t_{19}$) and `U_econ` (`[-10.0, -0.05]`) inference verification.
4. **Stage 4 — Rolling-Origin Forecasting & Duan Smearing (`Gate 4`):**
   - Implement rolling-origin feature/target builder (`w <= 208`), F1–F3 validation selection (`183..208`), horizon-specific Duan smearing $\hat{\phi}_h$, final full-history refit, and zero-leakage perturbation tests.
5. **Stage 5 — Accessible Constraint Calibration, Scaled MILP & Exact Evaluator (`Gate 5`):**
   - Implement `calibration.py` (`196..208` realized sales only), scaled sparse HiGHS `MILP_Basic` / `MILP_Coupled`, `P1–P3` + `zero_discount` / `fixed_4pct` references, exact weekly-summed heterogeneous Oracle/Evaluator, and `1e-7` / `1e-4` EUR feasibility checks.
6. **Stage 6 — Benchmark Execution, Replication Aggregation & Scalability (`Gate 6`):**
   - Execute Tier 0 (`R=3`), Tier 1 (`R=20` across Controlled + Shared-Baseline + Estimator-Specific Operational tracks), Tier 2 (`R=50`), Tier 3 (`R=100` or compute-cap stop), and `Scale-XS` to `Scale-L` (`R_scale=3`). Report all diagnostics, negative results, and replication-level MCSEs transparently.
