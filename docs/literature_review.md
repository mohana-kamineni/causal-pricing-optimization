# Literature Review and Official Documentation Audit (Stage 0 — Revision 2)

**Project:** Causal Price Elasticity Estimation and Constrained Discount Optimisation Across Products and Markets (`causal-pricing-optimization`)  
**Stage:** Stage 0.1 — Pre-Registered Research Protocol (Consistency Revision)  
**Date:** 2026-12-06  

---

## 1. Scope and Epistemic Standards

This review synthesizes primary peer-reviewed academic literature, official software documentation, and public regulatory/industry context relevant to:
1. Semiparametric causal elasticity estimation, heterogeneous estimands, and finite-cluster inference.
2. Retransformation bias in log-linear demand forecasting (Duan's smearing estimate).
3. Revenue management, constrained discount MILP optimisation, and predict-then-optimize regret.
4. Interval-robust optimisation under signed parameter uncertainty.
5. Public automotive direct-sales (agency) and EU fleet emissions context.

**Separation of Documented Facts vs. Simulated Assumptions:** All regulatory figures and industry developments in Section 6 reflect publicly documented sources verified during Stage 0. All product catalogs, cost structures, elasticities, discount ladders, budgets, and demand equations used in the benchmark are **synthetic research assumptions** constructed solely for reproducible experimentation; they do not represent BMW Group proprietary data, internal pricing rules, or empirical business parameters.

---

## 2. Causal Inference, Semiparametric Regression, and Cluster-Robust Inference

### 2.1 Semiparametric Partialling-Out Foundation
- **Robinson, P. M. (1988).** "Root-N-Consistent Semiparametric Regression." *Econometrica*, 56(4), 931–954.
  - **Core Contribution:** Establishes the double-residual ("partialling-out") identification strategy for the partially linear model $Y = X^\top \beta + g(Z) + U$, subtracting conditional expectations $\mathbb{E}[Y \mid Z]$ and $\mathbb{E}[X \mid Z]$ before regressing residualized outcomes on residualized treatments.
  - **Relevance:** Provides the mathematical score function used by both our primary `DoubleMLPLR` estimator and our manual grouped cross-fitted fallback estimator.

### 2.2 Double/Debiased Machine Learning (DML)
- **Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W. K., & Robins, J. (2018).** "Double/debiased machine learning for treatment and structural parameters." *The Econometrics Journal*, 21(1), C1–C68.
  - **Core Contribution:** Shows that naive ML plug-in estimation suffers from regularization and overfitting bias. Combining **Neyman-orthogonal scores** with **$K$-fold cross-fitting** (and median aggregation across repeated splits, Definition 3.3) restores $\sqrt{N}$-consistency and asymptotic normality under mild $N^{-1/4}$ nuisance convergence rates.
  - **Relevance:** Forms the primary ML-based causal elasticity framework under nonlinear confounding (Scenario S3) and provides the exact repeated cross-fitting variance aggregation rule used in `mathematical_specification.md` §3.4. Under linear or randomized settings (S1–S2), DML theory does **not** guarantee superiority over correctly specified parametric OLS, which may exhibit lower finite-sample variance.

### 2.3 Cluster-Robust Inference and Panel Cross-Fitting
- **Cameron, A. C., & Miller, D. L. (2015).** "A Practitioner's Guide to Cluster-Robust Inference." *Journal of Human Resources*, 50(2), 317–372.
  - **Core Contribution:** Demonstrates how intra-cluster correlation inflates Type I errors under standard OLS SEs and reviews **few-cluster inference pitfalls** ($G < 30$–$50$), recommending Student-$t_{G-1}$ critical values, finite-cluster bias corrections, or wild cluster bootstrap, alongside multi-way clustering when errors correlate across multiple dimensions.
  - **Relevance:** Directly governs our treatment of $G = 20$ market clusters: we explicitly acknowledge that $G = 20$ **remains in the small-cluster regime**, apply $t_{19}$ critical values for marginal segment confidence intervals, and document multi-way clustering requirements whenever shared stochastic time shocks exist.

- **Chiang, H. D., Kato, K., Ma, Y., & Sasaki, Y. (2022).** "Multiway Cluster Robust Double/Debiased Machine Learning." *Journal of Business & Economic Statistics*, 40(3), 1046–1056 (preprint: arXiv:1909.03489).
  - **Core Contribution:** Proves that row-level random cross-fitting leaks within-cluster dependence across folds in clustered/panel settings. Derives cluster-aware one-way and multiway ($K \times K$) cross-fitting schemes with cluster-robust sandwich variance estimators.
  - **Relevance:** Motivates our grouped cross-fitting design (`cluster_cols='market_id'` in `DoubleMLData` and `GroupKFold` in our fallback) and informs our explicit separation of market-independent errors from multiway time-shock extensions.

---

## 3. Demand Forecasting and Retransformation

### 3.1 Nonparametric Retransformation (Duan's Smearing Estimate)
- **Duan, N. (1983).** "Smearing Estimate: A Nonparametric Retransformation Method." *Journal of the American Statistical Association*, 78(383), 605–610.
  - **Core Contribution:** Shows that naive back-transformation $\exp(\hat{y})$ of log-scale regressions predicts the conditional median rather than the conditional mean due to Jensen's inequality, while parametric $\exp(\hat{y} + \frac{1}{2}\hat{\sigma}^2)$ adjustments rely strictly on Gaussian error assumptions. Proposes the nonparametric smearing factor $\frac{1}{n}\sum_j \exp(\hat{r}_j)$ over model residuals $\hat{r}_j$.
  - **Relevance:** Essential for our chronological operational forecaster (`mathematical_specification.md` §4), which forecasts discount-adjusted weekly log baseline demand $\tilde{y}^0_{imw}$—whose residuals combine structural noise and $\hat{\varepsilon}$ estimation error—and retransforms weekly predictions to unit levels before summing to 13-week quarterly demand.

### 3.2 Differentiated-Product Automotive Demand
- **Berry, S., Levinsohn, J., & Pakes, A. (1995).** "Automobile Prices in Market Equilibrium." *Econometrica*, 63(4), 841–890.
  - **Core Contribution:** Establishes random-coefficients discrete-choice (BLP) demand for differentiated automotive markets with realistic cross-price substitution patterns.
  - **Relevance:** Establishes our explicit structural scope boundary (Limitation L4): our single-equation own-price elasticity model intentionally excludes cross-price substitution and cannibalization across competing models.

---

## 4. Revenue Management, MILP Optimisation, and Robustness

- **Bitran, G., & Caldentey, R. (2003).** "An Overview of Pricing Models for Revenue Management." *Manufacturing & Service Operations Management*, 5(3), 203–229. DOI: `10.1287/msom.5.3.203.16031`.
  - **Relevance:** Grounds inventory-constrained pricing over finite horizons and motivates the classical Lerner/marginal profitability condition linking baseline margin $m_0$ and elasticity $|\varepsilon|$.

- **Ferreira, K. J., Lee, B. H. A., & Simchi-Levi, D. (2016).** "Analytics for an Online Retailer: Demand Forecasting and Price Optimization." *Manufacturing & Service Operations Management*, 18(1), 69–88.
  - **Relevance:** Precedent for separating ML demand forecasting from discrete multi-product MILP price-ladder optimisation under operational business rules.

- **Elmachtoub, A. N., & Grigas, P. (2022).** "Smart 'Predict, then Optimize'." *Management Science*, 68(1), 9–26.
  - **Relevance:** Demonstrates that statistical prediction accuracy does not map monotonically to downstream constrained decision quality, motivating our Controlled vs. Operational regret decomposition.

- **Huangfu, Q., & Hall, J. A. J. (2018).** "Parallelizing the dual revised simplex method." *Mathematical Programming Computation*, 10(1), 119–142. DOI: `10.1007/s12532-017-0130-5`.
  - **Relevance:** Algorithmic foundation of the **HiGHS** solver accessed via `scipy.optimize.milp`.

- **Bertsimas, D., & Sim, M. (2004).** "The Price of Robustness." *Operations Research*, 52(1), 35–53.
  - **Relevance:** Provides the theoretical framing for the "price of robustness" (profit sacrifice vs. constraint protection). Box-interval robustness (`P3`, forming a conservative inner approximation of the robust feasible set on mixed-sign constraints) is mandatory in our benchmark; tunable $\Gamma$-budget counterparts are an **Optional Extension** (not a mandatory dependency).

- **Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017).** "LightGBM: A Highly Efficient Gradient Boosting Decision Tree." *Advances in Neural Information Processing Systems (NeurIPS)*, 30.
  - **Relevance:** Reference for `LightGBM` (`LGBMRegressor`), moved to **Optional Extensions** alongside `DoubleMLPLIV` so mandatory nuisance learning depends solely on `scikit-learn`.

---

## 5. Official Software Library Audit (Local Verification vs. PyPI Status)

Status verified on **2026-12-06** on Windows (Python `3.13.7`):

| Package | Local Environment Status | PyPI Status | Mandatory / Optional Role & Notes |
|---|---|---|---|
| `numpy` | **Installed & verified** (`2.1.1`) | — | Core arrays, `SeedSequence` |
| `pandas` | **Installed & verified** (`2.2.3`) | — | Weekly/quarterly panel dataframes |
| `scipy` | **Installed & verified** (`1.17.1`) | — | **Mandatory** primary MILP solver: `scipy.optimize.milp` (HiGHS), `LinearConstraint`, `Bounds`, `csc_matrix`, `scipy.stats.t`, `scipy.stats.norm`. Note: `milp` minimizes $c^\top x$; supports `time_limit`, `mip_rel_gap`, `presolve`. |
| `scikit-learn` | **Installed & verified** (`1.8.0`) | — | **Mandatory** nuisance learners (`HistGradientBoostingRegressor`), `GroupKFold`, `Ridge`, forecasting pipelines |
| `pydantic` / `PyYAML` / `pytest` / `psutil` | **Installed & verified** (`2.13.5` / `6.0.3` / `9.1.1` / `7.2.2`) | — | Config validation, YAML loading, verification suite, RSS memory tracking |
| `doubleml` | **Not yet installed locally** | Available (`0.11.5`) | **Mandatory (preferred)** grouped DML (`DoubleMLData(..., cluster_cols=...)`, `DoubleMLPLR`). Local Python `3.13.7` compatibility must be verified at Stage 1 Gate 1A; manual `GroupKFold` fallback documented if incompatible. |
| `statsmodels` | **Not yet installed locally** | Available (`0.15.0`) | **Mandatory** (`doubleml` dependency & cluster-robust OLS verification). Local install verified at Stage 1 Gate 1A. |
| `lightgbm` | **Not yet installed locally** | Available (`4.7.0`) | **Optional Extension** secondary GBDT learner only (non-blocking). |
| `DoubleMLPLIV` / `Pyomo` | Not installed | Available | **Optional Extensions** only (excluded from mandatory pipeline). |

*(Note: PyPI availability does NOT establish wheel/runtime compatibility with Python `3.13.7` + `numpy 2.1.1` + `scikit-learn 1.8.0`; clean `.venv` installation, `pip check`, and import verification are scheduled as Gate 1A before any Stage 1 module development.)*

---

## 6. Documented Public Context vs. Simulated Assumptions

### 6.1 Documented Public Context
1. **EU Fleet $\text{CO}_2$ Regulation:** Under Regulation (EU) 2019/631 (amended by Regulation (EU) 2023/851), EU passenger car fleet-wide $\text{CO}_2$ targets are evaluated on a sales-weighted average against a $95\text{ g }\text{CO}_2/\text{km}$ WLTP baseline (2021), stepping to a 15% reduction (2025–2029), 55% reduction (2030–2034), and 100% reduction (2035+), with an excess premium of €95 per $\text{g }\text{CO}_2/\text{km}$ per registered vehicle.
2. **BMW Group Direct Sales / Genuine Agency Transition:** Public automotive reporting (2024–2026) documents that BMW Group launched a genuine agency model for MINI in European markets starting in 2024 (Italy, Poland, Sweden; Germany and Belgium in October 2024; expanding across ~23–24 European markets by late 2025), where the OEM sets harmonized national transaction prices directly and dealers earn fixed agency commissions, while the core BMW brand rollout was rescheduled toward mid-2027/2028.

### 6.2 Simulated Benchmark Assumptions (Synthetic Only)
All catalog attributes, unit costs, margin ratios, segment elasticities, weekly dynamics, 8-tier discount options ($0\%$–$15\%$), Loose/Moderate/Tight budgets, inventory caps, BEV mix floors, price-gap ratios, and simplified single-quarter linear fleet $\text{CO}_2$ caps are **100% synthetic research assumptions** created solely for this benchmark.
