# Pre-Registered Research Protocol (Stage 0 — Revision 2)

**Project Title:** Causal Price Elasticity Estimation and Constrained Discount Optimisation Across Products and Markets  
**Repository:** `causal-pricing-optimization`  
**Stage:** Stage 0.1 — Pre-Registered Experimental Protocol (Consistency Revision, Frozen Prior to Implementation)  
**Date:** 2026-12-06  

---

## 1. Research Objective and Scientific Governance

This project develops a reproducible, open-source methodological benchmark linking **causal price elasticity estimation**, **chronological baseline demand forecasting**, and **constrained mixed-integer linear programming (MILP)** for multi-product, multi-market discount steering. While inspired by automotive direct-sales (agency) pricing structures, it is strictly an **independent academic/portfolio research benchmark** built on synthetic data, not a production software system or empirical BMW AG model.

### Anti-Bias and Non-Selective Reporting Rules
1. **DGP Freeze Rule:** Every parameter, functional form, and seed architecture in `mathematical_specification.md` §2 is fixed prior to Stage 1 implementation and will not be adjusted post-hoc based on estimator performance.
2. **Non-Suppression Rule:** All negative results, regimes where OLS matches or outperforms DML, diagnostic deviations (empirical overlap, residual correlation, non-monotonic WAPE), failed/infeasible MILP instances, and excessive "price of robustness" outcomes will be reported completely without selective omission.
3. **Truth Isolation Rule:** `accessible_panel` and `ground_truth` are strictly separated across schemas and module boundaries.

---

## 2. Research Questions, Sub-Experiments, and Hypotheses

The benchmark investigates **three primary research questions**, organizing specific methodological mechanisms as **sub-experiments**:

### RQ1: Causal Elasticity Estimation
*How accurately and reliably do Naive OLS, Adjusted OLS, and Grouped Cross-Fitted DML recover causal price elasticity across varying confounding structures, within-segment heterogeneity, and finite market clusters?*
- **Sub-experiment 1a (Confounding Regimes S1–S4):** Compare estimation bias and RMSE against exact population estimand $\theta_s^{\text{PLR}}$ (S1–S3) and distinguish structural causal target $\theta_s^{\text{APE}}$ from observational PLR pseudo-true parameter $\theta_s^{\text{PLR, S4}}$ (S4):
  - *H1a:* Under Randomized (S1) and Weak Observed (S2) regimes, Adjusted OLS achieves equal or lower RMSE than Grouped DML (lower variance, no splitting/regularization loss).
  - *H1b:* Under Strong Nonlinear Observed confounding (S3), Grouped DML achieves smaller bias relative to $\theta_s^{\text{PLR}}$ and closer-to-nominal 95% marginal CI coverage than Naive OLS and misspecified Adjusted OLS.
  - *H1c (S4 OVB Direction):* Under Unobserved Confounding (S4, $\psi_Y = +0.25, \psi_D = -0.04 \implies \text{Cov}(\psi_Y U, \tau) < 0$), both Adjusted OLS and standard DML PLR exhibit **downward bias** in signed elasticity relative to the structural causal target ($\theta_s^{\text{PLR, S4}} < \theta_s^{\text{struct}}$, exaggerating $|\varepsilon|$ magnitude), confirming that ML nuisance flexibility does not cure omitted-variable bias.
- **Sub-experiment 1b (Clipped Treatment Overlap):** Quantify interior support $\mathbb{P}(0 < d_{imw} < 0.20)$, exact Tobit-clipped conditional variance $\text{Var}(\tau \mid X)$, and resulting gap $(\theta_s^{\text{PLR}} - \theta_s^{\text{APE}})$.
- **Sub-experiment 1c (Within-Segment Heterogeneity & Aggregation Error):** Under fixed heterogeneity ($\sigma_{\text{prod}} = 0.14, \sigma_{\text{mkt}} = 0.10$), decompose estimation error ($\hat{\theta}_s - \theta_s^{\text{PLR}}$), estimand overlap gap ($\theta_s^{\text{PLR}} - \theta_s^{\text{APE}}$), and segment-pooling aggregation regret $\Pi^{\text{true}}(z^{\text{oracle, het}}) - \Pi^{\text{true}}(z^{\text{oracle, seg}})$.
- **Sub-experiment 1d (Finite-Cluster Inference):** Evaluate empirical 95% marginal CI coverage using unmodified $\text{CI}^{\text{stat}}_{s, 0.95}$ ($t_{19}$) under $G = 20$ market clusters, explicitly acknowledging finite-cluster ($G < 30$) coverage limitations.

### RQ2: Discount Decision Quality Under Uncertainty
*How do causal estimation error, chronological demand forecasting error, constraint tightness, and signed-bound interval-robustness jointly determine downstream MILP profit, feasibility, and oracle regret?*
- **Sub-experiment 2a (Error Decomposition — Controlled vs. Operational Tracks):**
  Compare three information settings against the exact heterogeneous weekly-summed Oracle ($z^{\text{oracle, het}}$), Segment Oracle ($z^{\text{oracle, seg}}$), Zero-Discount Reference ($z^{\text{zero}}: d_k=0$), and Predetermined Fixed-Discount Reference ($z^{\text{fixed4}}: d_k=0.04$):
  1. **Controlled Mode:** Known $\mu^{0,\text{true}}_{im, Q^*}$ + estimated $\hat{\varepsilon}_s$ (isolating elasticity & aggregation error).
  2. **Operational — Shared-Baseline-Forecast Track:** Single shared chronological forecast $\hat{\mu}^{0,\text{shared}}_{im, Q^*}$ (produced using DML $\hat{\varepsilon}_s^{\text{full}}$ for discount-stripping across all compared elasticity estimators) + estimator-specific $\hat{\varepsilon}_s$ in MILP (isolating elasticity effects under realistic forecast noise).
  3. **Operational — Estimator-Specific Track:** Each estimator's own $\hat{\varepsilon}_s$ drives both its discount-stripped baseline forecast $\hat{\mu}^0(\hat{\varepsilon}_s)$ and MILP coefficients (quantifying combined estimation + forecasting error).
- **Sub-experiment 2b (Constraint Tightness Regimes):** Compare **Loose (`L`)**, **Moderate (`M`)**, and **Tight (`T`)** constraint limits calibrated identically for all policies and oracles from accessible calibration quarter `196..208`.
- **Sub-experiment 2c (Robust Policy Trade-offs):** Compare **Nominal (`P1`)**, **Conservative (`P2`)**, and **Interval-Robust (`P3`)** over economically restricted intervals $\mathcal{U}^{\text{econ}}_s$ (protecting against segment-level coefficient uncertainty only, forming a conservative inner approximation on mixed-sign constraints).

### RQ3: Computational Scalability
*How do SciPy/HiGHS solve times, optimality gaps, incumbent availability, and memory usage scale across less-coupled Basic MILP and Coupled MILP formulations up to 500 products, 40 markets, and 8 discount options under fixed CPU time limits?*
- **Sub-experiment 3a (Formulation Structure):** Contrast less-coupled Basic MILP against Coupled MILP (market BEV mix, fleet $\text{CO}_2$, pairwise trim price gaps) from `Scale-XS` (`36 × 20 × 8`) to `Scale-L` (`500 × 40 × 8`).

### Optional Extensions (Non-Mandatory)
Decoupled from mandatory pipeline and dependencies (`extensions/`): Bertsimas–Sim $\Gamma$-robustness (`P3-Gamma`), simulated cost-shifter IV (`S4-IV` / `DoubleMLPLIV`), `LightGBM`, and `Pyomo`.

---

## 3. Panel Design: Weekly Historical Observations to Quarterly Planning

1. **Why Weekly Historical Data:** Automotive promotions, dealer stock pressure, and competitor offers vary weekly; quarterly aggregation averages out within-quarter price variation and shrinks ML nuisance samples. Weekly history ($T_{\text{hist}} = 208$ weeks = 4 years) yields $24{,}960$ rows/segment before forecasting 13-week quarterly campaigns ($Q^*$).
2. **Configurations & Compute Fallback:**

| Config | $N_p$ | $N_m$ | $T_{\text{hist}}$ | Train / Val Split | Planning $Q^*$ | Historical Rows (Per Seg) | Role |
|---|---|---|---|---|---|---|---|
| **`Dev`** | 18 | 10 | 104 | `1..78` / `79..104` | `105..117` (13w) | 18,720 (3,120) | Development & smoke tests |
| **`Main`** | 36 | 20 | 208 | `1..182` / `183..208` | `209..221` (13w) | 149,760 (24,960) | Primary benchmark |
| **`Fallback-Mid`** | 36 | 20 | 104 | `1..78` / `79..104` | `105..117` (13w) | 74,880 (12,480) | Pre-registered runtime fallback |

**Pre-Registered Computational Fallback Rule:** Triggered **strictly by wall-clock runtime**, never by results: if `Main` DML exceeds `45s` per replication or projected Tier 2/3 runtime exceeds `4.0 hours`, first reduce `n_rep` from `3` to `1`; if still above cap, engage `Fallback-Mid` ($T_{\text{hist}} = 104$). `Dev`, `Main`, and `Fallback-Mid` results are **never pooled** without explicit configuration stratification.

---

## 4. Monte Carlo Design, Experiment Matrix, and Replication Aggregation

### 4.1 Replication Tiers & Stopping Rules
| Tier | Config | Replications | Scope Covered | Binomial MCSE ($p=0.95$) |
|---|---|---|---|---|
| **Tier 0** | `Dev` | $R = 3$ | Full pipeline smoke validation | — |
| **Tier 1** | `Main` (or fallback) | $R = 20$ | Full matrix: S1–S4 × Controlled / Operational (Shared & Specific) × Basic/Coupled × L/M/T × P1–P3 + References & Oracles | $\pm 4.87\%$ |
| **Tier 2** | `Main` (or fallback) | $R = 50$ | Main causal elasticity & CI comparison across S1–S4 | $\pm 3.08\%$ |
| **Tier 3** | `Main` (or fallback) | $R = 100$ (target) | Empirical 95% marginal CI coverage audit (runs if Tier 2 finishes $\le 3.0\text{ hours}$; else stops at $R=50$ or `Fallback-Mid` $R=100$) | $\pm 2.18\%$ |
| **Scalability** | `Scale-XS..L` | $R_{\text{scale}} = 3$ | Independent random instances per `(scale_tier, formulation)` | — |

### 4.2 Replication-Level Aggregation Rules
Because $S = 6$ segment estimates within a single replication $r$ share market/macro structures and are not mutually independent:
1. **Per-Segment Metrics:** Across $R$ independent replications for fixed segment $s$, report empirical bias, RMSE, coverage $\hat{p}_s = \frac{1}{R}\sum_{r=1}^R \mathbb{I}(\theta_s \in \text{CI}^{\text{stat}}_{s,r})$, continuous MCSE $= \text{SD}/\sqrt{R}$, and binomial MCSE $= \sqrt{\hat{p}_s(1-\hat{p}_s)/R}$.
2. **Across-Segment Portfolio Summaries:** First average within each replication $r$ ($\bar{c}_r = \frac{1}{S}\sum_{s=1}^S c_{s,r}$), then report mean $\frac{1}{R}\sum_{r=1}^R \bar{c}_r$ and replication-level MCSE $= \text{SD}(\bar{c}_1,\dots,\bar{c}_R)/\sqrt{R}$ (never treating $S \times R$ as $6R$ independent draws).

---

## 5. Pre-Registered Portfolio, Economic, and Constraint Calibrations

### 5.1 Segment Economic Calibration
| Segment ID | Name | Count | List Price (EUR) | Margin $m_0$ | $\bar{\beta}_s$ | $m_0 |\bar{\beta}_s|$ | Economic Regime | Powertrain (ICE/PHEV/BEV) |
|---|---|---|---|---|---|---|---|---|
| `S1` | Compact | 6 | 32,000–42,000 | `0.34 – 0.38` | `-3.10` | `1.05 – 1.18` | **Profit-enhancing** ($d^*_{\text{unc}} \approx 5\text{–}9\%$) | 3 / 1 / 2 |
| `S2` | Midsize Sedan | 6 | 44,000–56,000 | `0.30 – 0.35` | `-2.85` | `0.86 – 1.00` | **Boundary** (straddles $1.0$) | 3 / 2 / 1 |
| `S3` | Executive Sedan | 6 | 62,000–82,000 | `0.28 – 0.34` | `-1.60` | `0.45 – 0.54` | **Profit-reducing** ($d^*_{\text{unc}} = 0\%$) | 2 / 2 / 2 |
| `S4` | Compact SUV | 6 | 38,000–50,000 | `0.36 – 0.42` | `-3.00` | `1.08 – 1.26` | **Profit-enhancing** ($d^*_{\text{unc}} \approx 4\text{–}13\%$) | 3 / 2 / 1 |
| `S5` | Midsize SUV | 6 | 55,000–74,000 | `0.26 – 0.31` | `-2.10` | `0.55 – 0.65` | **Profit-reducing** ($d^*_{\text{unc}} = 0\%$) | 3 / 2 / 1 |
| `S6` | BEV Flagship | 6 | 68,000–98,000 | `0.35 – 0.40` | `-3.20` | `1.12 – 1.28` | **Profit-enhancing + EV/CO2 driver** | 0 / 1 / 5 |

### 5.2 Accessible Constraint Regimes (Calibrated from Calibration Quarter `196..208`)
All RHS limits scale from **model-accessible realized historical sales** $(R^{\text{obs, cal}}_{im}, Q^{\text{obs, cal}}_i, s^{\text{obs, cal}}_{\text{BEV}, m}, \bar{e}^{\text{obs, cal}})$ (`mathematical_specification.md` §5.3) and apply identically to all policies, reference benchmarks, and oracles:

| Parameter | Loose (`L`) | Moderate (`M`, Primary) | Tight (`T`) |
|---|---|---|---|
| $B^{\text{global}}$ | $0.120 \sum R^{\text{obs, cal}}_{im}$ | $0.065 \sum R^{\text{obs, cal}}_{im}$ | $0.040 \sum R^{\text{obs, cal}}_{im}$ |
| $B_m^{\text{mkt}}$ | $0.140 \sum_i R^{\text{obs, cal}}_{im}$ | $0.080 \sum_i R^{\text{obs, cal}}_{im}$ | $0.050 \sum_i R^{\text{obs, cal}}_{im}$ |
| $B_s^{\text{seg}}$ | $0.150 \sum_{i\in\mathcal{I}_s,m} R^{\text{obs, cal}}_{im}$ | $0.085 \sum_{i\in\mathcal{I}_s,m} R^{\text{obs, cal}}_{im}$ | $0.055 \sum_{i\in\mathcal{I}_s,m} R^{\text{obs, cal}}_{im}$ |
| $I_i^{\text{prod}}$ | $1.35\, Q^{\text{obs, cal}}_i$ | $1.15\, Q^{\text{obs, cal}}_i$ | $1.05\, Q^{\text{obs, cal}}_i$ |
| $\rho_{\text{BEV}, m}$ | $0.90\, s^{\text{obs, cal}}_{\text{BEV}, m}$ | $1.02\, s^{\text{obs, cal}}_{\text{BEV}, m}$ | $1.08\, s^{\text{obs, cal}}_{\text{BEV}, m}$ |
| $\bar{e}_{\text{target}}$ | $1.05\, \bar{e}^{\text{obs, cal}}$ | $0.96\, \bar{e}^{\text{obs, cal}}$ | $0.90\, \bar{e}^{\text{obs, cal}}$ |

*(Note: Zero-discount $z^{\text{zero}}$ and fixed 4% $z^{\text{fixed4}}$ are evaluated transparently; neither is assumed guaranteed feasible.)*

---

## 6. Scalability Grid (`Basic` vs. `Coupled` MILP)

| Scale Tier | $N_p$ | $N_m$ | $K$ | Binary Vars | Coupling Pairs | Time Limits (s) | Target `mip_rel_gap` | Instances |
|---|---|---|---|---|---|---|---|---|
| `Scale-XS` | 36 | 20 | 8 | 5,760 | 360 | 10, 30, 60 | `1e-4` | 3 |
| `Scale-S` | 100 | 20 | 8 | 16,000 | 1,000 | 10, 30, 60 | `1e-4` | 3 |
| `Scale-M` | 250 | 30 | 8 | 60,000 | 3,750 | 30, 60, 120 | `1e-4`, `1e-3` | 3 |
| `Scale-L` | 500 | 40 | 8 | 160,000 | 10,000 | 30, 60, 120 | `1e-4`, `1e-3` | 3 |

---

## 7. Standardized Reporting & Explicit Limitations

### 7.1 Reporting Standards
- **Exact Estimands & Boundaries:** Report $\theta_s^{\text{PLR}}$, $\theta_s^{\text{APE}}$, S4 observational $\theta_s^{\text{PLR, S4}}$, and strict week cutoffs (`1..182`, `183..208`, `209..221`).
- **Objective Sign & Scaling:** `scipy.optimize.milp` minimizes $c^\top z = -\pi_{\text{scaled}}^\top z$; reported profit is `-res.fun * 1e6`.
- **Feasibility & Solver Status:** Independent primal check at `rel_tol = 1e-7`, `abs_tol = 1e-4` EUR (`1e-6` units); explicit logging of `status` (`0` optimal; `1` timeout with incumbent availability `res.x is not None`, dual bound, and `mip_gap`; `2` infeasible without silent relaxation; `3/4` error).
- **Regret Interpretation:** Separate **Feasibility-Gated Oracle Regret** (vs. exact heterogeneous $z^{\text{oracle, het}}$) from **Raw Profit Differences** and **Violation Rates**. Report `empty_econ_intersection` and `econ_sign_violation` counts transparently.

### 7.2 Explicit Limitations
1. Synthetic external validity only (not empirical OEM data).
2. Identification assumes conditional ignorability, interior overlap, SUTVA, and market-cluster independence conditional on $X_w^{\text{time}}$ ($G = 20$ finite-cluster coverage caveat applies).
3. Segment-level pooling induces aggregation error under fixed within-segment heterogeneity.
4. Own-price constant-elasticity demand omits cross-price substitution across models (BLP 1995).
5. Static single-quarter $Q^*$ optimisation omits intertemporal carryover and consumer postponement.
