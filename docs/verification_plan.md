# Verification Plan: Correctness Gates vs. Research Diagnostics (Stage 0 — Revision 2)

**Project:** `causal-pricing-optimization`  
**Stage:** Stage 0.1 — Pre-Registered Verification Plan (Consistency Revision)  
**Date:** 2026-12-06  

---

## 1. Separation of Implementation Correctness Gates from Research Diagnostics

To prevent post-hoc tuning or DGP calibration driven by estimator outcomes, verification is strictly partitioned into:
- **Part A — Deterministic Implementation & Correctness Gates (Hard Pass/Fail):** Automated unit/integration tests verifying code correctness, information boundaries, mathematical identities, numerical scaling, and solver integrity.
- **Part B — Statistical & Economic Research Diagnostics (Non-Gating, Reported Transparently):** Empirical overlap, nonlinear vs. linear $R^2$, finite-sample residual correlations, estimator bias, forecasting WAPE, and CI coverage are computed and reported in full—including disappointing or unexpected findings—and **never** act as pass/fail gates to alter DGP parameters.

---

## 2. Part A — Deterministic Implementation & Correctness Gates

### Gate 0: Stage 0.1 Protocol Consistency Approval (Current Gate)
- All six Stage 0 documents updated and mutually consistent; `stage0_revision_log.md` maps all 11 inspection points.
- Zero source code, dependency installs, or datasets created prior to explicit user approval.

### Gate 1A: Clean Virtual Environment & Dependency Verification (Initial Stage 1 Gate)
1. Create clean `.venv` on Windows Python `3.13.7`.
2. Install mandatory packages (`numpy==2.1.1`, `pandas==2.2.3`, `scipy==1.17.1`, `scikit-learn==1.8.0`, `doubleml==0.11.5`, `statsmodels==0.15.0`, `pydantic==2.13.5`, `PyYAML==6.0.3`, `pytest==9.1.1`, `psutil==7.2.2`).
3. Run `pip check` (exit code `0`).
4. Run minimal smoke imports (`DoubleMLData`, `DoubleMLPLR`, `scipy.optimize.milp`, `HistGradientBoostingRegressor`, `statsmodels.api.OLS`) and freeze `requirements-lock.txt`.

### Gate 1B: Config Schema & Seed Determinism (Stage 1)
- Pydantic schemas reject invalid discount grids, negative budgets, or missing seed keys; identical `SeedSequence(20261206)` yields bit-identical outputs (`<= 1e-12`).

### Gate 2: DGP Mathematical Identities & Boundary Isolation (Stage 2)
- **Truth Isolation Gate:** Static/schema tests confirm `accessible_panel` excludes `true_mu0`, `beta_imw`, `theta_plr`, `theta_ape`, `u_unobserved`, and shocks; estimation/forecasting/calibration modules cannot import `GroundTruth`.
- **Positivity & Centering/Clipping Order:** $Y_{imw} > 0$; $\delta_i^{\text{prod}}$ sums to $0$ within each segment and $\delta_m^{\text{mkt}}$ sums to $0$ across markets prior to final $\min(-0.50, \cdot)$ clip.
- **Exact Tobit Clipped-Moment Verification:** Closed-form `m0_obs(mu)` and `var_obs(mu)` match independent 41-point Gauss–Hermite / $N=10^6$ Monte Carlo quadrature within `<= 1e-4`.
- **Exact Jensen Identity Check:** Analytical verification that $\exp(-\frac{1}{2}\sigma_\epsilon^2)\,\mathbb{E}[\exp(u_{im}+\nu_{mw}+\xi_{imw})] = 1.0$ (MC $N=10^6$ mean within `1.000 ± 0.005`).
- **Economic Regime Presence:** Verify analytical $\left.\partial\Pi/\partial d\right|_{d=0} = \mu^0 P^0(m_0|\beta| - 1)$ yields both $>0$ (`S1, S4, S6`) and $<0$ (`S3, S5`) products in the frozen catalog.

### Gate 3: Causal Estimators, DML Fallback Arithmetic, and Inference (Stage 3)
- **Market-Holdout Structural Integrity:** Verify zero `market_id` one-hot columns enter $X^{\text{dml}}$ and 100% of rows for each `market_id` map to the same fold.
- **Isolated DML Fallback Equivalence Gate:** Under **identical out-of-fold nuisance predictions** $(\hat{\ell}^{(r)}, \hat{m}^{(r)})$, **identical group fold assignments**, **identical Robinson partialling-out score**, and **identical `n_rep` median aggregation**, `dml_fallback.py` matches `DoubleMLPLR.coef` within `<= 1e-8` absolute tolerance.
- **Separate Statistical Inference Verification:** Verify cluster-robust sandwich $\widehat{\text{SE}}_{\text{CR}}$, repeated-split median variance (`Chernozhukov et al. 2018` Def. 3.3), unmodified $\text{CI}^{\text{stat}}_{s, 0.95}$ ($t_{19}$), and separate economically restricted $\mathcal{U}^{\text{econ}}_s$ (including `empty_econ_intersection` handling) against analytical reference formulas (`<= 1e-10`).

### Gate 4: Chronological Rolling-Origin Forecasting & Zero-Leakage (Stage 4)
- **Zero-Oracle & Future-Perturbation Invariance:** Modifying any value in $w \ge 209$ or any `GroundTruth` attribute leaves $\hat{\mu}^0_{im, Q^*}$ bit-identical (`np.array_equal`); modifying $w > 182$ leaves validation $\hat{\varepsilon}_s^{\text{val}}$ and rolling validation forecasts on `183..208` bit-identical.
- **Duan Smearing Check:** Verify $\hat{\phi}_h > 0$ finite and computed strictly from validation residuals ($w \in [183, 208]$).

### Gate 5: MILP Scaling, Exact Heterogeneous Oracle, and Signed-Bound Robustness (Stage 5)
- **Accessible Calibration Check:** Verify `calibration.py` consumes only `accessible_panel` in `196..208` and emits identical RHS constraint limits to all policies, reference allocations, and oracles.
- **Exact Heterogeneous Quarterly Demand Check:** Verify Heterogeneous Oracle and Evaluator compute $q^{\text{true}}_{imk} = \sum_{w \in Q^*} \mu^{0,\text{true}}_{imw}(1-d_k)^{\beta_{imw}}$ (weekly sum), matching direct brute-force summation within `<= 1e-10`.
- **Objective Sign & Coefficient Scaling:** Verify `1e-6` monetary scaling (`1e-3` unit scaling), `c = -pi_scaled`, and unscaled objective `-res.fun * 1e6` match brute-force optimal solution on a toy grid ($3 \times 2 \times 4$) within `<= 1e-9`.
- **Signed Elasticity Bound & Mixed-Sign Counterpart Verification:** Verify $q^{\text{low}} < q^{\text{high}}$ for $d_k > 0$, exact worst-case signs on budgets/inventory/objective, and conservative inner-approximation signs on portfolio margin, BEV mix, and fleet $\text{CO}_2$.
- **Independent Feasibility & Status Handling:** Check all unscaled constraints at `rel_tol = 1e-7`, `abs_tol = 1e-4` EUR (`1e-6` units); cleanly handle `status == 2` (infeasible) and `status == 1` (timeout with or without `res.x` incumbent).

### Gate 6: Benchmark Execution & Reproducibility Manifest (Stage 6)
- All planned tiers ($R=3, 20, 50$, target $100$ or runtime-rule stop, `Scale-XS..L` $R_{\text{scale}} = 3$) complete with full run manifests (git commit, `requirements-lock.txt` hash, seeds, wall times, status counts).

---

## 3. Part B — Statistical & Economic Research Diagnostics (Non-Gating)

The following diagnostics are computed, logged, and reported transparently in the Stage 6 scientific report without acting as DGP-tuning gates:
1. **DGP Empirical Overlap & Confounding Telemetry:** $\mathbb{P}(0 < d_{imw} < 0.20)$, $\text{Var}(\tau - m_0(X))/\text{Var}(\tau)$, nonlinear vs. linear $R^2$ on $\tau$ and $y$, and finite-sample cross-market residual correlations.
2. **Estimator Performance:** Segment-wise and replication-averaged bias, RMSE, empirical SD vs. mean $\widehat{\text{SE}}_{\text{CR}}$, and 95% marginal CI coverage with MCSEs.
3. **Forecasting Accuracy:** Rolling-origin 13-week validation WAPE/RMSE for F1/F2/F3 and $Q^*$ forecast bias.
4. **Policy & Regret Diagnostics:** Feasibility rates (`%`), `status == 2` counts, `empty_econ_intersection` rates, raw vs. feasibility-gated oracle regret, and optional stochastic realized-sales feasibility checks.
