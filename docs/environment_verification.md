# Environment Verification & Gate 1A Audit Report

**Project:** `causal-pricing-optimization`  
**Gate:** Gate 1A — Environment Setup and Dependency Verification  
**Date:** 2026-12-06  

---

## 1. Repository Baseline & Git Status Audit

- **Repository Path:** `./` (`causal-pricing-optimization` repository root)
- **Active IDE Workspace Note:** No IDE workspace was pre-attached to the agent session; all commands explicitly targeted the repository root.
- **Git Status Result (Explicit Check):** `git status` exited with:
  ```text
  fatal: not a git repository (or any of the parent directories): .git
  ```
  Git has not yet been initialized in this folder; `.gitignore` has been created to exclude `.venv/`, `__pycache__/`, `.pytest_cache/`, temporary artifacts, and generated report binaries once `git init` is authorized.
- **Repository Inventory (Post-Gate 1A):**
  - `.gitignore`
  - `requirements.txt`
  - `requirements-lock.txt`
  - `.venv/` (isolated virtual environment; excluded from git)
  - `docs/` containing the six frozen Stage 0 documents plus this verification report (`docs/environment_verification.md`)

### Frozen Stage 0 Document SHA-256 Hash Manifest

| Document | Size (bytes) | SHA-256 Hash |
|---|---:|---|
| `docs/implementation_roadmap.md` | 7,277 | `5F8F6F1C4D2AF501BE4ADE1718A1761CC66B644921D85387B467C14B02657852` |
| `docs/literature_review.md` | 12,494 | `C3857A4189941C33EBE337DB3456D7749CBC29BF70B5ADD81B672E313B106FE7` |
| `docs/mathematical_specification.md` | 25,979 | `225CAC1AE3893B09BE28088F7A316E55194CA253EBB1F40CEA42535B202AF56E` |
| `docs/research_protocol.md` | 15,008 | `3145C16FCEADE9E56CD6008D0F85979984421D651C368C3FF22467AFCAB95152` |
| `docs/stage0_revision_log.md` | 9,004 | `C988C88A84A649E812494B6D37042F1AAF2B2B6412932CFFBAFFB112F287E84C` |
| `docs/verification_plan.md` | 7,430 | `AE5A76F17D52DEF6AD8180EE21B67363EC817C453A3EC517075DFEA3E7EFF6FC` |

---

## 2. Host System & Dedicated `.venv` Specification

- **Virtual Environment Executable:** `.venv\Scripts\python.exe` (relative to repository root)
- **Global Python Unmodified:** Verified `M:\python\python.exe` still has `doubleml = None` and `statsmodels = None`.
- **Python Version:** `3.13.7 (tags/v3.13.7:bcee1c3, Aug 14 2025, 14:15:11) [MSC v.1944 64 bit (AMD64)]`
- **Operating System:** `Windows-11-10.0.26300-SP0`
- **CPU Architecture & Cores:** `AMD64` (`64bit`, `WindowsPE`), 16 physical / 16 logical cores
- **Memory (Observed via `psutil`):** `33.82 GB` total (`31.5 GiB`), `4.58 GB` available at verification time (note: memory headroom should be checked prior to large `Scale-L` or `R=100` runs).

---

## 3. Dependency Verification & Compatibility Results

- **Direct Mandatory Dependencies (`requirements.txt`):** Zero downgrades or pin adjustments were required. All proposed pins resolved cleanly on Windows Python `3.13.7`. Optional extensions (`lightgbm`, `pyomo`) were **not** installed.
- **`pip check` Result:** `No broken requirements found.` (exit code `0`).
- **Full Frozen Lockfile:** Recorded in `requirements-lock.txt` (`DoubleML==0.11.5` plus transitive dependencies including `optuna==5.1.0`, `plotly==7.2.0`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `formulaic==1.2.2`, `patsy==1.0.3`, etc.).

| Mandatory Package | Requested Pin | Verified Installed Version | Import Status |
|---|---|---|---|
| `numpy` | `==2.1.1` | `2.1.1` | Passed |
| `pandas` | `==2.2.3` | `2.2.3` | Passed |
| `scipy` | `==1.17.1` | `1.17.1` | Passed |
| `scikit-learn` | `==1.8.0` | `1.8.0` | Passed |
| `doubleml` (`DoubleML`) | `==0.11.5` | `0.11.5` | Passed |
| `statsmodels` | `==0.15.0` | `0.15.0` | Passed |
| `pydantic` | `==2.13.5` | `2.13.5` | Passed |
| `PyYAML` | `==6.0.3` | `6.0.3` | Passed |
| `pytest` | `==9.1.1` | `9.1.1` | Passed |
| `psutil` | `==7.2.2` | `7.2.2` | Passed |

---

## 4. Functional Smoke Test Results

Smoke tests were executed via `.venv\Scripts\pytest.exe` on a transient scratch script outside the repository (`test_gate1a_smoke.py`) using trivial synthetic toy arrays unrelated to the frozen research DGP.

### Initial Smoke Failure Observed & API Finding (Reported Explicitly)
- **Failure on First Run:** `test_doubleml_plr_and_external_splits_smoke` initially failed with:
  ```text
  ValueError: For cluster data, all_smpls_cluster must be provided.
  ```
  when calling `plr_ext.set_sample_splitting(ext_splits)` with `DoubleMLData(..., cluster_cols=...)` in `doubleml==0.11.5`.
- **Resolution & Re-Verification:** Inspecting `DoubleMLPLR.set_sample_splitting(all_smpls, all_smpls_cluster=None)` confirmed that clustered `DoubleMLPLR` requires **both** `all_smpls` (nested repetition/fold `(train_obs, test_obs)` tuples) and `all_smpls_cluster` (nested repetition/fold `([train_clusters], [test_clusters])` tuples). Updating the smoke test to pass both passed cleanly. This exact API requirement will be used in Stage 3 (`dml.py` / `test_estimators_and_fallback.py`).

### Final Smoke Suite Output (`5 passed in 6.71s`, exit code `0`)

| Test Case | Verified Scope | Observed Output / Assertion | Status |
|---|---|---|---|
| `test_numpy_and_pandas_smoke` | NumPy RNG/mean & pandas DataFrame shape | `(50, 3)`, finite mean | **PASSED** |
| `test_sklearn_regression_and_group_kfold_smoke` | `GroupKFold(5)` cluster disjointness, `Ridge`, `HistGradientBoostingRegressor` | Zero group overlap across folds; finite predictions | **PASSED** |
| `test_statsmodels_cluster_ols_smoke` | `statsmodels.api.OLS` with `cov_type="cluster"` | `coef=2.0100, se=0.0312` | **PASSED** |
| `test_doubleml_plr_and_external_splits_smoke` | `DoubleMLData(cluster_cols=...)`, `DoubleMLPLR` default split & external `GroupKFold` via `(all_smpls, all_smpls_cluster)` | Default: `coef=-1.5538, se=0.0367`; External splits: `coef=-1.5594, se=0.0360` | **PASSED** |
| `test_scipy_milp_highs_binary_sparse_smoke` | `scipy.optimize.milp` (HiGHS), binary integrality, `csc_matrix`, `time_limit`, `mip_rel_gap` | `status=0, obj=22.00, mip_gap=0.0, mip_dual_bound=22.00` | **PASSED** |

---

## 5. Frozen Terminology Clarifications (Editorial Notes Only)

Per Gate 1A approval conditions, the following clarifications apply to the frozen Stage 0 baseline without altering any mathematical equations or SHA-256-hashed Stage 0 documents:
1. **Oracle Terminology:** The heterogeneous and segment oracles ($z^{\text{oracle, het}}$, $z^{\text{oracle, seg}}$) are **structural expected-demand oracles** (evaluating $\mathbb{E}_{u,\nu,\xi}[Y_{imw}(d) \mid X_{imw}, U_{imw}, \beta_{imw}]$), not necessarily fully information-optimal forecasting oracles over realized future disturbances.
2. **Clipped Treatment Distribution:** The observed treatment $\tau_{imw} = \text{clip}(\tilde{\tau}_{imw}, \tau_{\min}, 0)$ follows a **doubly censored normal distribution** conditional on $(\mu_\tau(X, U), \sigma_\tau)$ (with point-mass pileups at $\tau_{\min}$ and $0$).
