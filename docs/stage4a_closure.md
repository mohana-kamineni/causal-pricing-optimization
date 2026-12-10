# Stage 4A Closure Report

**Project:** `causal-pricing-optimization`  
**Stage:** Stage 4A Closure (Pre-Stage 4B Authorisation Checkpoint)  
**Pre-Commit Baseline:** `b3c17615f9d6faa7b6333b5b40c474c75b3f1e70` (`main`)

---

## 1. Approved `P2 Conservative` Definition & Distinction from `P3`

- **Approved Stage 0 Underspecification Resolution:** Retained `p2_conservative_mode: "upper_econ_endpoint"` in [configs/optimization.yaml](../configs/optimization.yaml), explicitly approved by the user prior to Stage 4B evaluation. Frozen Stage 0 documents (`research_protocol.md` §2 `2c`, `mathematical_specification.md` line 162 & §5.3) left `P2`'s formula unspecified while requiring identical constraint RHS limits across all policies.
- **Economic Meaning and Asymmetry of `P2`:** Under positive unit contribution margins ($m_{imk} \ge 0$), `P2` evaluates both the profit objective and all business constraints at the single scalar upper endpoint $\hat{\varepsilon}_{s,U}^{\text{econ}} \in [-10.0, -0.05]$ (`theta_U >= theta_hat`). Because $(1 - d_k)^{\hat{\varepsilon}_{s,U}^{\text{econ}}} \le (1 - d_k)^{\hat{\varepsilon}_{s}^{\text{econ}}}$ for $d_k \ge 0$, `P2` is **profit-conservative** for positive-margin items (it understates demand lift from discounting, curbing profit over-optimism and reducing discount aggressiveness). However, **understating discount lift also understates worst-case budget spend and unit inventory usage** relative to the lower elasticity endpoint $\hat{\varepsilon}_{s,L}^{\text{econ}}$, so `P2` does **not** guarantee robust feasibility of resource constraints across $\mathcal{U}_s^{\text{econ}}$.
- **Distinction Between `P2` and `P3` (Interval-Robust):**
  - **`P2` (Point-Conservative):** Evaluates all terms at the single point $\hat{\varepsilon}_{s,U}^{\text{econ}}$ (`q_low == q_high == q_nominal`).
  - **`P3` (Box Interval-Robust + Inner Approximation):** Evaluates every objective and constraint term at its worst-case endpoint over the segment box $\mathcal{U}_s^{\text{econ}} = [\hat{\varepsilon}_{s,L}^{\text{econ}}, \hat{\varepsilon}_{s,U}^{\text{econ}}]$, placing positive-margin profit at $q^{\text{low}}(\hat{\varepsilon}_{s,U}^{\text{econ}})$, budget spend and inventory consumption at $q^{\text{high}}(\hat{\varepsilon}_{s,L}^{\text{econ}})$, and mixed-sign intra-segment constraints (`portfolio_margin`, `bev_floor`, `fleet_co2`) at signed per-term worst cases yielding a conservative inner approximation $\mathcal{Z}_{\text{rob}}^{\text{box}} \subseteq \mathcal{Z}_{\text{rob}}^{\text{exact}}$.

---

## 2. Solver Optimality Tolerance, Objective Sign, and Dual-Bound Scaling

- **Meaning of HiGHS `status == 0` (`proven_optimal`):** Solver termination with `status == 0` certifies optimality **only up to the configured relative MIP optimality tolerance (`mip_rel_gap = 1.0e-4`) and numerical feasibility tolerances** (`rel_tol = 1e-7`, `abs_tol_eur = 1e-4`, `abs_tol_units = 1e-6`), not zero-gap mathematical exactness unless `mip_rel_gap == 0.0`.
- **Objective and Dual-Bound Sign & Scale Verification:**
  - `scipy.optimize.milp` solves a minimization problem with vector `c = -monetary_scale * obj_profit`, where `monetary_scale = 1.0e-6` (`EUR` to `EUR millions`).
  - Optimal primal profit is recovered as `unscaled_profit_eur = -res.fun / monetary_scale`.
  - HiGHS returns `res.mip_dual_bound` in the **minimization (`-EUR millions`) space** (`dual_bound <= res.fun`). Therefore `-res.mip_dual_bound / monetary_scale` gives the **upper bound on maximized EUR profit** (`dual_bound_eur >= unscaled_profit_eur`).
  - Empirical verification across all `20` `proven_optimal` solves in `results/stage4a_dev/dev_optimisation_checks.csv` confirms `min(dual_bound_eur - unscaled_profit_eur) = -7.15e-7 EUR` (float64 ULP precision on `1.9e9 EUR` profit), and in `S3 rep=0 Coupled L-P1` (`mip_rel_gap = 5.11357218e-5`): `profit = 1,775,607,269.7555 EUR`, `dual_bound = 1,775,698,066.7149 EUR`, matching `(dual - profit)/|profit| = 5.11357218e-5`.

---

## 3. Preserved Stage 4A Evidence & Integrity Baseline

- All **`88` infeasible** (`status == 2`) and **`20` `proven_optimal`** development MILP outcomes in `results/stage4a_dev/dev_optimisation_checks.csv` (108 solves total) are preserved verbatim without constraint relaxation or parameter changes.
- Complete repository test suite verified at `60 / 60` passing tests prior to local Stage 4A commit (`tests/test_optimisation.py` covers 14 tests including 6 `4,096`-allocation exhaustive enumerations).
- Frozen `6/6` Stage 0 protocol SHA-256 hashes and `216/216` Stage 2C artifact hashes verified unchanged.
