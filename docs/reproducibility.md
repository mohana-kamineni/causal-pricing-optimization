# Reproducibility and Verification Guide

This guide distinguishes strictly between **(A) stored-result and unit verification** (30\,s--3.5\,min, read-only on frozen results) and **(B) full experimental reproduction** from seeded synthetic data generation (multi-hour execution with resumable per-instance checkpoints).

---

## 1. Software, Threading, and Hardware Environment

- **Python:** `3.13.7` (`requires-python = ">=3.13,<3.14"` in [pyproject.toml](../pyproject.toml)).
- **Pinned Packages (`requirements.txt` & `requirements-lock.txt`):** `numpy==2.1.1`, `pandas==2.2.3`, `scipy==1.17.1` (HiGHS MILP backend), `scikit-learn==1.8.0`, `doubleml==0.11.5`, `statsmodels==0.15.0`, `pydantic==2.13.5`, `PyYAML==6.0.3`, `pytest==9.1.1`, `psutil==7.2.2`.
- **Single-Threaded Worker Control:** Experiment runners pin `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and `MKL_NUM_THREADS=1` before importing NumPy/SciPy to avoid CPU contention and preserve sequential timing comparability.
- **Reference Host:** Windows 11 (AMD64, 16 cores, 31.50 GB physical RAM).

Create and activate `.venv` (installing `-e .` exposes `causal_pricing` directly, or prefix commands with `PYTHONPATH=src`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-lock.txt
pip install -e .
```

---

## 2. Mode A — Stored-Result Verification & Smoke Suite (Non-Destructive)

All empirical outputs cited in [final_evidence_audit.md](final_evidence_audit.md), [claim_evidence_matrix.csv](claim_evidence_matrix.csv), and [paper/main.tex](../paper/main.tex) are locked under four SHA-256 manifests:
- Stage 0 specifications: `docs/stage0_sha256_manifest.txt` (`6` files)
- Stage 2C causal results: `results/stage3a_dev/stage2c_sha256_baseline.txt` (`216` files, UTF-16LE encoded)
- Stage 5B policy benchmark: `docs/stage5b_sha256_manifest.txt` (`26` files)
- Stage 6 scalability benchmark: `docs/stage6_sha256_manifest.txt` (`16` files)

### Verify Frozen SHA-256 Hashes
```powershell
.\.venv\Scripts\python.exe -c "import hashlib, pathlib; manifests=['docs/stage0_sha256_manifest.txt','results/stage3a_dev/stage2c_sha256_baseline.txt','docs/stage5b_sha256_manifest.txt','docs/stage6_sha256_manifest.txt']; dec=lambda b: b.decode('utf-16') if b.startswith((b'\xff\xfe',b'\xfe\xff')) else b.decode('utf-8'); [print(m, sum(hashlib.sha256(pathlib.Path(l.split()[1].replace('\\\\','/')).read_bytes()).hexdigest().upper()==l.split()[0].upper() for l in dec(pathlib.Path(m).read_bytes()).splitlines() if l.strip() and not l.strip().startswith('#')), '/', len([l for l in dec(pathlib.Path(m).read_bytes()).splitlines() if l.strip() and not l.strip().startswith('#')])) for m in manifests]"
```

### Quick-Start Smoke Test (~32 seconds, 30 tests)
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_environment.py tests/test_dgp_and_boundaries.py tests/test_optimisation.py -v
```

### Complete Verification Test Suite (78 tests, ~3–5 minutes)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 3. Mode B — Full Experimental Reproduction from Seeded DGP

All main experiment scripts are **zero-argument CLI entrypoints** that read registered YAML configurations inside `configs/` and write outputs (plus per-instance JSON/CSV checkpoints under `results/*/checkpoints/`) into `results/`. Re-running full benchmarks will regenerate `results/` files; branch or back up existing `results/` first if preserving original timestamps.

| Stage | Executable Reproduction Commands | Fixed Configs Read | Measured Benchmark Runtime & Checkpointing Behavior |
|---|---|---|---|
| **Stage 2C (RQ1)** | `.\.venv\Scripts\python.exe experiments/run_stage2c_benchmark.py`<br>`.\.venv\Scripts\python.exe experiments/generate_stage2c_figures.py` | [dgp_fallback_mid.yaml](../configs/dgp_fallback_mid.yaml), [estimators.yaml](../configs/estimators.yaml) (overridden in runner to `n_rep=1`, `R=50`) | **4,995.20 s (83.25 min)** summed scenario-replication elapsed time across `200` instances (`3,600` fits; `runtime_memory_log.csv`); resumable via `results/stage2c/checkpoints/*.csv` with interim stop-check at `R=20` (`33.13 min`). |
| **Stage 5B (RQ2)** | `.\.venv\Scripts\python.exe experiments/run_stage5b_benchmark.py`<br>`.\.venv\Scripts\python.exe experiments/generate_stage5b_figures.py` | [dgp_fallback_mid.yaml](../configs/dgp_fallback_mid.yaml), [estimators.yaml](../configs/estimators.yaml), [forecasting.yaml](../configs/forecasting.yaml), [optimization_stage5_proposed.yaml](../configs/optimization_stage5_proposed.yaml) (`R=5`, `gap=5e-4`, `tl=5s`) | **4,157.72 s (1.155 h)** cumulative instance execution across `20` instances (`3,120` unique MILP solves; `sum_solver_sec = 2,735.68 s`). Final resumed aggregation pass reusing saved instance checkpoints completed in **`1.001 s`** (`stage5b_runtime_summary.json`). |
| **Stage 6 (RQ3)** | `.\.venv\Scripts\python.exe experiments/run_scalability.py`<br>`.\.venv\Scripts\python.exe experiments/generate_stage6_figures.py` | [dgp_main.yaml](../configs/dgp_main.yaml), [estimators.yaml](../configs/estimators.yaml), [optimization.yaml](../configs/optimization.yaml), [scalability.yaml](../configs/scalability.yaml) (`108` runs across `Scale-XS` to `Scale-L`) | **9,104.88 s (2.53 h)** cumulative clean cell wall time (`sum_solver_sec = 9,093.28 s`, wall duration rather than raw OS CPU time). Resumable via per-run checkpoints (`results/stage6/checkpoints/`): an initial overnight batch encountered Windows standby on run #95 (`Scale-L inst=1 Coupled tl=120s gap=1e-4`), whose sleep-distorted checkpoint was removed and cleanly re-run awake (`total_wall_sec = 5,025.60 s` recorded for that final invocation). |

All synthetic random draws derive deterministically from `SeedSequence(20261206)` via [seeding.py](../src/causal_pricing/seeding.py) and `derive_scalability_instance_seed` in [scalability.py](../src/causal_pricing/optimisation/scalability.py). Note that `Scale-L Coupled` instances exceed requested 30--120\,s caps (`269.62--1,995.13 s`) before HiGHS exits with `status = 1`, so full Stage 6 execution requires ~2.5--3.0\,hours on comparable hardware.

---

## 4. Compiled Research Paper & LaTeX Compilation (`pdflatex -> bibtex -> pdflatex -> pdflatex`)

The approved compiled documents are included directly at [paper/main.pdf](../paper/main.pdf) (9 pages) and [paper/appendix.pdf](../paper/appendix.pdf) (4 pages). Manuscript sources live in [paper/main.tex](../paper/main.tex), [paper/appendix.tex](../paper/appendix.tex), [paper/references.bib](../paper/references.bib), and `paper/figures/` (see [paper/OVERLEAF_README.md](../paper/OVERLEAF_README.md) for Overleaf build settings). Compiling from source requires TeX Live (`scheme-medium`+ with `ieeetran`, `cite`, `booktabs`, `graphicx`, `hyperref`) or MiKTeX:

```powershell
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode appendix.tex
```

**Important:** Running `bibtex main` plus **two** subsequent `pdflatex` passes is mandatory; skipping `bibtex` produces `[?]` citations and omits the bibliography.
