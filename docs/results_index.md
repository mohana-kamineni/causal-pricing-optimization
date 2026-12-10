# Benchmark Results and Documentation Index

Quick navigation across all Stage 0–7A deliverables, audited tables, and publication materials.

## 1. Evidence Audit & Governance
- **Claim-Evidence Matrix:** [claim_evidence_matrix.csv](claim_evidence_matrix.csv) — row-by-row traceability mapping every RQ1–RQ3 numerical statement to its raw CSV/JSON field, sample size, replication count, calculation, and caveats.
- **Final Evidence Audit:** [final_evidence_audit.md](final_evidence_audit.md) — reconciled statistical summary of Stage 2C, Stage 5B, and Stage 6 including RNG independence verification.
- **Protocol Amendments:** [computational_protocol_amendment.md](computational_protocol_amendment.md) — Stage 5B approved `R=5`, `mip_rel_gap=5e-4`, uniform `time_limit=5.0s` adjustment.
- **Stage 7A Correction Log:** [stage7a_correction_log.md](stage7a_correction_log.md) — itemised audit of original vs.\ corrected statements across Sections A–I.
- **Stage 7A Verification & Readiness:** [stage7a_verification.md](stage7a_verification.md).
- **Literature Review (Stage 0):** [literature_review.md](literature_review.md).
- **Artifact Freeze Manifests:** `docs/stage0_sha256_manifest.txt`, `results/stage3a_dev/stage2c_sha256_baseline.txt`, `docs/stage5b_sha256_manifest.txt`, `docs/stage6_sha256_manifest.txt`.

## 2. Empirical Results (`results/`)

### RQ1 — Stage 2C Causal Elasticity Benchmark (`results/stage2c/`)
- `fallback_mid_results.csv` (`3,600` estimator segment fits across `S1–S4 × 50 reps × 6 segments × 3 estimators`)
- `scenario_summary.csv` & `paired_comparisons.csv` (reconciled MAE, bias, RMSE, MCSE, `t_19` coverage, economic violations)
- Figures (`results/stage2c/figures/`): `fig1_estimation_error.png` through `fig6_runtime_tradeoffs.png`

### RQ2 — Stage 5B Integrated Forecasting & MILP Benchmark (`results/stage5b/`)
- `stage5b_all_results.csv` (`3,720` rows: `3,240` policies + `480` oracle/reference benchmarks)
- `stage5b_conditional_regret_by_regime.csv`, `stage5b_paired_comparisons.csv`, `stage5b_regret_bounds_summary.csv`
- `stage5b_forecast_summary.csv`, `stage5b_constraint_violation_diagnostics.csv`, `stage5b_runtime_summary.json`
- Figures (`results/stage5b/figures/`): `fig1_feasibility_by_policy.png` through `fig8_solver_runtime_and_status.png`

### RQ3 — Stage 6 Computational Scalability (`results/stage6/`)
- `stage6_scalability_results.csv` (`108` solver runs spanning `Scale-XS` `5,760` vars to `Scale-L` `160,000` vars)
- `stage6_scale_aggregates.csv`, `stage6_basic_vs_coupled_comparison.csv`, `stage6_instance_telemetry.csv`, `stage6_runtime_summary.json`
- Figures (`results/stage6/figures/`): `fig1_solver_runtime_vs_vars.png` through `fig6_constraint_and_nnz_growth.png`

## 3. Research Manuscript (`paper/`)
- **Compiled Main Paper (9 pages):** [paper/main.pdf](../paper/main.pdf)
- **Compiled Supplementary Appendix (4 pages):** [paper/appendix.pdf](../paper/appendix.pdf)
- Main IEEEtran paper source: [paper/main.tex](../paper/main.tex)
- Supplementary appendix source: [paper/appendix.tex](../paper/appendix.tex)
- Verified bibliography: [paper/references.bib](../paper/references.bib) (`16` verified entries)
- **Curated Figures & Architecture Diagram:** `paper/figures/` (`13` PNG files)
- **Overleaf Build Notes:** [OVERLEAF_README.md](../paper/OVERLEAF_README.md)
- **Licensing & Scope Notice:** [LICENSE](../LICENSE) (MIT), [paper/LICENSE-CC-BY-4.0.txt](../paper/LICENSE-CC-BY-4.0.txt) (CC BY 4.0), [LICENSING.md](../LICENSING.md)
