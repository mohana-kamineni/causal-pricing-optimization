# Causal Price Elasticity Estimation and Constrained Discount Optimisation Across Products and Markets

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](#environment--quick-start)
[![Tests](https://img.shields.io/badge/tests-78%20passing-brightgreen.svg)](#stored-result-verification-vs-full-reproduction)

A prospectively specified, seeded synthetic computational benchmark evaluating how causal price-elasticity estimation, chronological log-linear demand forecasting with out-of-sample Duan smearing, and sparse mixed-integer linear programming (MILP) interact across multi-product, multi-market quarterly discount decisions.

> **Synthetic Benchmark Scope & Public Context Disclaimer:** Whilst European fleet CO\(_2\) targets under Regulation (EU) 2019/631 (as amended by Regulation (EU) 2023/851) and direct-sales agency structures motivate the constraint formulation, **all product catalogues, prices, unit costs, elasticities, budgets, inventory limits, and weekly demand series in this repository are 100% synthetic research assumptions**. Monetary profits and regret metrics reflect synthetic simulation scales, not empirical commercial figures.

### Research Paper & Supplementary Appendix

- **Main Paper (9 pages, IEEEtran):** [paper/main.pdf](paper/main.pdf) ([LaTeX source](paper/main.tex))
- **Supplementary Appendix (4 pages):** [paper/appendix.pdf](paper/appendix.pdf) ([LaTeX source](paper/appendix.tex))

---

## Key Empirical Findings (Synthetic Benchmark)

| Research Question | Headline Evidence (Independently Reconciled From Raw Outputs) | Source |
|---|---|---|
| **RQ1: Causal Elasticity** (`3,600` fits across `S1–S4`) | Under nonlinear confounding (**S3**, `900` fits), market-grouped 5-fold **DoubleML PLR** reduces structural PLR MAE by **89.73%** vs.\ rank-aware Adjusted OLS (`0.1159` vs.\ `1.1284`, `-1.0125 ± 0.0237` MCSE, winning in **`50/50 = 100%`** of replications) and **85.95%** vs.\ Naive OLS (`0.8248`, `-0.7089 ± 0.0549` MCSE, winning in **`49/50 = 98%`** of replications), whilst retaining `+0.1056` regularisation bias and `86.33%` marginal $t_{19}$ coverage (**`8.67` percentage points** below `95%`). Adjusted OLS remains best under randomised (**S1**) and linear (**S2**) regimes, whereas all observables-only estimators incur `0%` structural coverage under unobserved confounding (**S4**). | [final_evidence_audit.md](docs/final_evidence_audit.md#2-rq1-reconciliation--causal-elasticity-estimation-stage-2c) |
| **RQ2: Policy Feasibility & Regret** (`3,720` rows) | Under **Controlled-demand Loose-regime** settings, shared-segment box-interval robustness (**P3**) raises ground-truth constraint feasibility from `65.0%` (`P1`) to **`96.7%`** (`Basic`) and from `36.7%` to **`80.0%`** (`Coupled`). Paired on jointly feasible Controlled L cells (`5` replication-index blocks), DoubleML achieves **`-18.11M ± 3.16M EUR`** (`replication-block MCSE`) lower regret than Adjusted OLS (`n=61/120`) and **`-16.08M ± 2.97M EUR`** vs.\ Naive OLS (`n=67/120`, `91.04%` share). Under Shared-Baseline L, `P3` incurs a **`+8.66M ± 3.78M EUR`** price of robustness vs.\ `P1` (`n=28/120`). Unmeasured **S4** forecast under-prediction produces **`0/540`** operational feasibility (`115/135` BEV-floor and `80/135` CO\(_2\) violations in Shared-Baseline Coupled S4; `229/270` and `162/270` across both operational Coupled S4 tracks). | [final_evidence_audit.md](docs/final_evidence_audit.md#3-rq2-reconciliation--forecasting-and-integrated-milp-policy-regret-stage-5b) |
| **RQ3: Sparse MILP Scalability** (`108` runs) | Sparse CSC assembly solves all `18/18` **Scale-L** (`500 x 40 x 8 = 160,000` binary vars; `0.0292%` density) **less-coupled Basic** problems optimal within configured solver tolerances (`11.46–25.23 s` mean duration; `0.110 s` build), keeping peak working set across all 108 runs at **`638.77 MB`** (vs.\ `36.465 GiB` theoretical `float64` dense array for `Scale-L Coupled`, `0.0294%` density). Cross-product **Coupled** constraints solve `10/18` at `Scale-M` (`60,000` vars) and yield `0/18` incumbents at `Scale-L` with HiGHS exit delays up to `1,995.13 s`. | [final_evidence_audit.md](docs/final_evidence_audit.md#4-rq3-reconciliation--scalability-and-sparse-solver-performance-stage-6) |

---

## Architecture Overview

1. **`causal_pricing.dgp`:** Synthetic multi-market weekly panels across 6 vehicle segments (`Compact`, `Midsize_Sedan`, `Executive_Sedan`, `Compact_SUV`, `Midsize_SUV`, `BEV_Flagship`) and 3 powertrains (`ICE`, `PHEV`, `BEV`), with uncensored log-normal structural demand, weekly covariate-dependent elasticity heterogeneity $\beta_{imw} \le -0.50$, and doubly clipped continuous historical discounts $d_{imw} \in [0.00, 0.20]$ across four scenarios (`S1–S4`).
2. **`causal_pricing.estimation`:** Segment-stratified causal elasticity estimators (`M1` Naive OLS, `M2` Rank-Aware Adjusted OLS verified equivalent to Frisch–Waugh–Lovell projection, `M3` 5-fold market-grouped DoubleML PLR with `HistGradientBoostingRegressor`), unmodified marginal $t_{G-1}$ confidence intervals, and downstream economic projection onto `[-10.0, -0.05]`.
3. **`causal_pricing.forecasting`:** Chronological baseline demand forecasting (`F1` Seasonal Trailing Mean, `F2` Panel Ridge, `F3` Direct HGB) selected by out-of-sample rolling-validation WAPE with validation-residual Duan smearing $\hat{\phi}_h$.
4. **`causal_pricing.optimisation` & `causal_pricing.evaluation`:** Vectorised CSC sparse MILP builders (`Basic` and `Coupled`) enforcing 8% unit-margin eligibility filtering, budgets, inventory caps, 16% portfolio margin floor, BEV mix floors, fleet CO\(_2\) caps, and trim price-gap corridors across `P1`–`P3`, evaluated against heterogeneous weekly (`oracle_het`) and historical-APE segment (`oracle_seg`) structural oracles under the verified regret interval `max(0, L - P) <= optimal_regret <= U - P`.

---

## Environment & Quick Start

Requires Python `3.13.x` (`>=3.13,<3.14`). Core packages are pinned in [requirements.txt](requirements.txt) and [requirements-lock.txt](requirements-lock.txt):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

### Quick-Start Optimisation Example (< 2 seconds, Read-Only)

Run one self-contained `Scale-XS` (`36 x 20 x 8 = 5,760` binary vars) Coupled MILP solve and independent unscaled verifier check without writing to `results/`:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -c "
from causal_pricing.config import load_dgp_config, load_estimators_config, load_optimization_config, load_scalability_config
from causal_pricing.optimisation import build_coupled_milp, extract_policy_elasticities, solve_milp, verify_decoded_allocation
from causal_pricing.optimisation.scalability import build_scalability_instance

dgp, est, opt, scal = load_dgp_config('configs/dgp_main.yaml'), load_estimators_config('configs/estimators.yaml'), load_optimization_config('configs/optimization.yaml'), load_scalability_config('configs/scalability.yaml')
pkg = build_scalability_instance(tier_cfg=scal.tiers[0], tier_index=0, instance_id=0, scal_cfg=scal, dgp_ref_cfg=dgp, opt_cfg=opt, econ_bounds=est.economic_bounds)
built = build_coupled_milp(pkg.policy_inputs, pkg.limits, 'P1', opt, est.economic_bounds)
res = solve_milp(built, opt)
ver = verify_decoded_allocation(res, pkg.policy_inputs, pkg.limits, extract_policy_elasticities(pkg.policy_inputs, 'P1', opt, est.economic_bounds), opt)
print(f'vars={built.n_vars}, nnz={built.nnz}, status={res.status_label}, profit_eur={res.unscaled_profit_eur:,.2f}, verified_feasible={ver.is_feasible}')
"
```

Expected output:
```text
vars=5760, nnz=51840, status=proven_optimal, profit_eur=5,794,108,795.85, verified_feasible=True
```

---

## Stored-Result Verification vs.\ Full Reproduction

- **Verify Stored Results & Suite (~32 s smoke / ~3–5 min full 78-test suite):**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests/test_environment.py tests/test_dgp_and_boundaries.py tests/test_optimisation.py -v
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- **Reproduce Full Multi-Hour Experimental Benchmarks (Zero-Arg Runners Reading `configs/`):**
  - Stage 2C (`4,995.20 s` / `83.25 min` measured across 200 reps): `.\.venv\Scripts\python.exe experiments/run_stage2c_benchmark.py`
  - Stage 5B (`4,157.72 s` / `1.155 h` cumulative across 20 instances; resumable via instance checkpoints): `.\.venv\Scripts\python.exe experiments/run_stage5b_benchmark.py`
  - Stage 6 (`9,104.88 s` / `2.53 h` cumulative across 108 clean runs; `5,025.60 s` final resumed invocation post-standby): `.\.venv\Scripts\python.exe experiments/run_scalability.py`

See [docs/reproducibility.md](docs/reproducibility.md) for SHA-256 manifest checks and Overleaf/local LaTeX compilation instructions (`pdflatex -> bibtex -> pdflatex -> pdflatex`).

---

## Repository Structure

```text
├── configs/                # Registered YAML specs for DGP tiers, estimators, forecasting, MILP, scalability
├── docs/                   # Frozen SHA-256 manifests, evidence audit, claim matrix, correction log, guides
├── experiments/            # Zero-argument experiment and figure scripts (Stages 2–6)
├── paper/                  # IEEEtran LaTeX source & compiled PDFs (main.pdf, appendix.pdf, main.tex, appendix.tex, references.bib, figures/)
├── results/                # Frozen empirical CSV/JSON tables and PNG charts (stage2c, stage5b, stage6)
├── src/causal_pricing/     # Modular Python research package
└── tests/                  # Pytest unit, mathematical verification, and artifact-parity suite (78 tests)
```

- **Browse results & docs:** [docs/results_index.md](docs/results_index.md)
- **Claim-to-artifact audit table:** [docs/claim_evidence_matrix.csv](docs/claim_evidence_matrix.csv)
- **Stage 7A correction log:** [docs/stage7a_correction_log.md](docs/stage7a_correction_log.md)

---

## Citation & Licensing

- **Citation:** See [CITATION.cff](CITATION.cff).
- **Code & Synthetic Benchmark Artifacts:** Licensed under the [MIT License](LICENSE).
- **Original Manuscript & Figures (`paper/`, `results/*/figures/`):** Licensed under [CC BY 4.0](paper/LICENSE-CC-BY-4.0.txt).
- **Licence Scope & Third-Party Notice:** See [LICENSING.md](LICENSING.md).
