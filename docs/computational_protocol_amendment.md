# Computational Protocol Amendment (Stage 5A Approval)

**Project:** `causal-pricing-optimization`  
**Effective Stage:** Stage 5B (Integrated Discount Policy Benchmark)  
**Pre-Amendment Commit:** `86b9745cb50844da3844bcac3d530ce972bd8982` (`main`)

---

## 1. Summary of Approved Computational Amendments

All six frozen Stage 0 protocol documents (`docs/research_protocol.md`, `docs/mathematical_specification.md`, `docs/literature_review.md`, `docs/verification_plan.md`, `docs/implementation_roadmap.md`, `docs/stage0_revision_log.md`), original `configs/optimization.yaml`, Stage 4B outputs (`results/stage4b_pilot/`), and Stage 5A pilot outputs (`results/stage5a_solver_pilot/`) are preserved unmodified.

Two pre-registered runtime adjustments are formally amended based strictly on measured Stage 4B and Stage 5A computational measurements relative to the registered `4.0`-hour wall-clock limit (`research_protocol.md` §3):

| Dimension | Original Stage 0 / 4A Setting | Approved Stage 5B Setting | Status |
|---|---|---|---|
| **Panel Tier & Cross-Fitting** | `Main` (`208w`, `n_rep=3`) $\to$ `Fallback-Mid` (`104w`, `n_rep=1`, `5` folds) | `Fallback-Mid` (`36 × 20 × 104w`, `5` folds, `n_rep=1`) | Pre-registered Stage 2C/3B fallback retained |
| **Policy Benchmark Replications** | `R = 20` (`80` scenario-replications) | **`R = 5` (`rep = 0..4`, `20` scenario-replications)** | **Amended (`Tier 1` replication count)** |
| **Uniform HiGHS `mip_rel_gap`** | `1.0e-4` (`0.01%`) | **`5.0e-4` (`0.05%`)** | **Amended (solver config `configs/optimization_stage5_proposed.yaml`)** |
| **Uniform HiGHS `time_limit`** | `60.0 s` | **`5.0 s`** | **Amended (applied uniformly to all policies & oracles)** |
| **Independent Feasibility Tolerances** | `rel_tol = 1e-7`, `abs_tol_eur = 1e-4`, `abs_tol_units = 1e-6`, `integrality_tol = 1e-7`, `one_hot_tol = 1e-7` | Identical | **Unchanged** |
| **DGP, Estimators, Forecasting, Constraints, `P2` Mode** | Frozen / approved (`p2_conservative_mode: upper_econ_endpoint`) | Identical | **Unchanged** |

---

## 2. Computational Justification (Measured Wall-Clock Constraints Only)

Both amendments are motivated **exclusively by measured CPU runtime bounds**, never by empirical policy profit, feasibility rates, or estimator rankings:

1. **Solver Configuration Amendment (`60.0s / 1e-4` $\to$ `5.0s / 5e-4`):**
   - Under `60.0s / 1e-4` in Stage 4B (`S1–S4`, `rep=0`), `18` `S4 controlled L` solves consumed `1,082.05 s` chasing the final `0.01%` gap (`1.03e-4` to `2.35e-4`), projecting **`14.58 hours`** (excl. diagnostics) for `R = 20` (`80` scenario-replications) — `3.6x` above the `4.0`-hour cap.
   - Under `5.0s / 5e-4` in Stage 5A (`S1–S4`, `rep=0`), `S4 controlled L` dropped `13.1x` (`1,082.05s -> 82.42s`) and total matrix solve time dropped `2.76x` (`2,115.54s -> 767.21s`), with `16/16` Regime `L` oracles still reaching `proven_optimal` (`< 0.038%` diff), `100%` paired incumbent input feasibility (`404/404`), and median profit difference `0.00019%`, at the documented cost of `4/648` `Coupled` `timeout_no_incumbent` cases and up to `~1.2%` gaps on `S3 Coupled M/T` timeouts.
   - The `5.0s / 5e-4` limits apply **uniformly** across all estimators, tracks, formulations, constraint regimes, policies, and oracles without selective extension.
2. **Replication Count Amendment (`R = 20` $\to$ `R = 5`):**
   - Even with `5.0s / 5e-4`, complete end-to-end execution (reusing verified Stage 2C `R=50` estimates while running fresh `train` validation OLS/DML, forecasting `F1–F3`, optimisation, and evaluation) takes **`1,377.72 s` (`22.96 min`) per full 4-scenario replication**.
   - Projected runtimes across all four scenarios:
     - **`R = 20` (`80` runs):** **`7.65 hours`** E2E reusing Stage 2C (`8.21 h` fresh; `4.48 h` cached forecasts) $\to$ **exceeds `4.0h` cap**.
     - **`R = 10` (`40` runs):** **`3.83 hours`** E2E reusing Stage 2C (`4.10 h` fresh) $\to$ **borderline / exceeds `4.0h` cap under fresh runs**.
     - **`R = 5` (`20` runs, `rep = 0..4`):** **`1.91 hours`** E2E reusing Stage 2C (`2.05 h` fresh) $\to$ **largest balanced replication block safely within `4.0 hours`** while preserving every scenario, estimator, track, formulation, regime, policy, reference rule, and structural oracle.

---

## 3. Limitations for Statistical Inference & Monte Carlo Precision

- **Wider Downstream Monte Carlo Uncertainty (`R = 5`):** Reducing `R` from `20` to `5` widens replication-level Monte Carlo standard errors by $\sqrt{20 / 5} = 2\times$: for example, binomial MCSE at $p = 0.95$ widens from $\pm 4.87\%$ to $\pm 9.75\%$ (and at $p = 0.50$, from $\pm 11.18\%$ to $\pm 22.36\%$), with $df = R - 1 = 4$ ($t_{4, 0.975} = 2.776$). Stage 5B downstream findings are therefore interpreted as **exploratory/descriptive comparative evidence** rather than high-precision hypothesis tests across small differences.
- **Preserved Primary Causal Estimation Evidence (`R = 50`):** The separate **Stage 2C Fallback-Mid `R = 50` elasticity benchmark** (`3,600` fits across `200` scenario-replications, binomial MCSE $\pm 3.08\%$ at $p=0.95$) remains completely intact and serves as the authoritative statistical evidence base for causal estimator bias, RMSE, and 95% CI coverage.
- **MIP-Gap Tolerance (`5e-4`) & Missing Incumbents:** Policy and oracle profits reflect optimality within `5.0e-4` (or `5.0s` `feasible_timeout_incumbent`), requiring strict regret interval reporting `[max(0, L - P), U - P]` and explicit tracking of any `timeout_no_incumbent` outcomes without conflating them with `status == 2` infeasibility.
