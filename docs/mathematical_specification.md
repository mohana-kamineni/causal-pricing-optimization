# Mathematical Specification (Stage 0 — Revision 2)

**Project:** `causal-pricing-optimization`  
**Stage:** Stage 0.1 — Pre-Registered Mathematical Specification (Consistency Revision)  
**Date:** 2026-12-06  

---

## 1. Notation and Weekly-to-Quarterly Panel Indexing

| Symbol | Domain / Meaning |
|---|---|
| $i \in \mathcal{I} = \{1, \dots, N_p\}$ | Synthetic vehicle configuration ($N_p = 36$ main/fallback, $18$ dev) |
| $s(i) \in \mathcal{S} = \{1, \dots, 6\}$ | Product segment ($6$ products/segment main, $3$ dev) |
| $m \in \mathcal{M} = \{1, \dots, N_m\}$ | Synthetic regional market ($N_m = 20$ main/fallback, $10$ dev) |
| $w \in \mathcal{W}_{\text{hist}} = \{1, \dots, T_{\text{hist}}\}$ | Historical weekly periods ($T_{\text{hist}} = 208$ main, $104$ dev/fallback) |
| $Q^* = \{T_{\text{hist}}+1, \dots, T_{\text{hist}}+13\}$ | Out-of-sample 13-week quarterly planning horizon ($w \in \{209, \dots, 221\}$ main) |
| $P_i^0 > 0, C_i > 0$ | Exogenous reference (MSRP) price and unit cost ($P_{im}^0 = P_i^0, C_{im} = C_i$); baseline margin ratio $m^0_i := (P_i^0 - C_i)/P_i^0$ |
| $e_i \ge 0$ | Simulated tailpipe $\text{CO}_2$ rating ($\text{g/km}$) |
| $d_{imw} \in [0, 0.20]$ | Observed weekly promotional discount rate in historical DGP |
| $\tau_{imw} := \ln(1 - d_{imw}) \in [\tau_{\min}, 0]$ | Observed log-price discount treatment, where $\tau_{\min} := \ln(0.80) \approx -0.22314355$ |
| $W_m^{\text{mkt}} \in \mathbb{R}^4, W_i^{\text{prod}} \in \mathbb{R}^4$ | Model-accessible persistent market and product attributes |
| $X_{imw} \in \mathbb{R}^{16}$ | Full model-accessible covariate vector ($W_m^{\text{mkt}}, W_i^{\text{prod}}, X_{imw}^{\text{tv}}, X_w^{\text{time}}$) |
| $U_{imw} \sim \mathcal{N}(0, 1)$ | Unobserved demand shock (active in Scenario S4 only; excluded from `accessible_panel`) |
| $Y_{imw} > 0$ | Realized weekly unit demand; log-demand $y_{imw} := \ln Y_{imw}$ |

---

## 2. Complete Frozen Synthetic DGP Specification

Every parameter and construction rule below is frozen prior to implementation.

### 2.1 Independent Random Stream Architecture
Root `SeedSequence(20261206)` deterministically spawns independent sub-streams:
1. **Catalog Stream** (keyed by `config_tier` $\in \{\text{dev}, \text{main}, \text{fallback}\}$): generates fixed product catalog $(P_i^0, C_i, e_i, \text{powertrain}_i, s(i), \mathcal{P}_{\text{rel}})$ and market attributes $(w_{m,1}, A_m, w_{m,2}, w_{m,3}, w_{m,4})$ shared across replications of a given tier.
2. **Replication Streams** (keyed by `(config_tier, scenario_id, replication_id)`): spawns disjoint `numpy.random.Generator` sub-streams for `(heterogeneity, covariates, shocks, treatment_noise, unobserved_u)`.

### 2.2 Deterministic Catalog, Powertrain, and Related-Model Pair Construction
For `Main` ($N_p = 36$, $S = 6$, $6$ products/segment indexed locally $j \in \{0,\dots,5\}$ within segment $s$):
- **Pairs $\mathcal{P}_{\text{rel}}$:** Each segment contains 3 pairs $(j_1, j_2) \in \{(0,1), (2,3), (4,5)\}$ ($18$ pairs total; for `Dev` $N_p = 18$, 1 pair $(0,1)$ + 1 standalone $(2)$ per segment = 6 pairs total).
- **List Prices & Margins:** Base trim prices $P^0_{s, 2r}$ ($r \in \{0,1,2\}$) are evenly spaced over $[P^{\min}_s, P^{\max}_s / 1.14]$, and paired high-trim price is $P^0_{s, 2r+1} = 1.14\, P^0_{s, 2r}$ (guaranteeing $P^0_{i_2} > P^0_{i_1}$). Baseline margin ratios $m^0_{s, 2r}$ are evenly spaced over $[m^{\min}_s, m^{\max}_s - 0.015]$ with high-trim margin $m^0_{s, 2r+1} = m^0_{s, 2r} + 0.015$. Unit cost is $C_i = P_i^0(1 - m^0_i)$.
- **Powertrain & $\text{CO}_2$ Ratings $e_i$:** Assigned deterministically to match segment powertrain counts (`research_protocol.md` §5):
  - BEV: $e_i = 0.0\text{ g/km}$ ($w_{i,2} = 1.0$).
  - PHEV: $e_i$ evenly spaced on $[28.0, 44.0]\text{ g/km}$ ($w_{i,2} = 0.5$).
  - ICE: $e_i$ evenly spaced on $[132.0, 205.0]\text{ g/km}$ ($w_{i,2} = 0.0$).
- **Price-Gap Bounds (Coupled MILP):** For each $(i_1, i_2) \in \mathcal{P}_{\text{rel}}$ and market $m$:
  $$\Delta^{\min}_{i_1,i_2,m} = 0.65\,(P_{i_2}^0 - P_{i_1}^0), \qquad \Delta^{\max}_{i_1,i_2,m} = 1.45\,(P_{i_2}^0 - P_{i_1}^0)$$

### 2.3 Persistent Market & Product Features (No Market One-Hot Dummies)
To preserve valid out-of-fold generalization under market-grouped cross-fitting ($K=5$ folds over `market_id`), raw `market_id` one-hot indicators are **excluded** from $X_{imw}$.
- **Market Attributes $W_m^{\text{mkt}}$ ($N_m = 20$ main, $10$ dev):**
  - $w_{m,1}^{\text{raw}} \sim \text{Uniform}(0.85, 1.20)$ (GDP index); standardized across markets to $w_{m,1} := (w_{m,1}^{\text{raw}} - \bar{w}_1)/\text{SD}(w_1)$.
  - $A_m^{\text{raw}} \sim \text{clip}(\text{LogNormal}(0, 0.45^2), 0.50, 2.50)$, normalized $A_m := A_m^{\text{raw}} / \bar{A}$; $w_{m,2} := \ln A_m$.
  - $w_{m,3} \sim \text{clip}(\mathcal{N}(0, 1), -2.5, 2.5)$ (EV readiness index).
  - $w_{m,4} \sim \text{clip}(\mathcal{N}(0, 1), -2.5, 2.5)$ (structural tax/incentive index).
- **Product Attributes $W_i^{\text{prod}}$:**
  - $w_{i,1}$: $\ln P_i^0$ standardized to mean $0$, SD $1$ across the $N_p$ catalog products.
  - $w_{i,2} \in \{0.0, 0.5, 1.0\}$ (powertrain EV score).
  - $w_{i,3}$: $e_i$ standardized to mean $0$, SD $1$ across the $N_p$ catalog products.
  - $w_{i,4} = s(i) \in \{1, \dots, 6\}$ (segment identifier; within segment-stratified estimation, product ID indicators within segment $s$ are included because every product appears in every market fold).

### 2.4 Time-Varying Covariates, AR(1) Initialization, and Standardization
All weekly AR(1) processes $z_w = \rho z_{w-1} + \eta_w$ are initialized at stationary variance ($z_{-26} \sim \mathcal{N}(0, 1)$, innovation $\eta_w \sim \mathcal{N}(0, 1 - \rho^2)$) and burned in for 26 weeks ($w = -25 \dots 0$) before $w = 1$. Because theoretical mean is $0$ and theoretical variance is $1$ at every $w$, **no sample-wide empirical re-standardization is applied** (eliminating future-window leakage):
1. $x^{(1)}_{mw}$ (market macro demand index): $\rho_1 = 0.88$, $\eta^{(1)}_{mw} \sim \mathcal{N}(0, 1 - 0.88^2)$, independent across markets $m$.
2. $x^{(2)}_{imw}$ (competitor promo intensity): $\rho_2 = 0.60$, $\eta^{(2)}_{imw} \sim \mathcal{N}(0, 1 - 0.60^2)$, independent across $(i, m)$.
3. $x^{(3)}_{imw}$ (pre-week inventory pressure): $\rho_3 = 0.70$, $\eta^{(3)}_{imw} \sim \mathcal{N}(0, 1 - 0.70^2)$, independent across $(i, m)$.
4. $x^{(4)}_{iw} = \big((w + \phi_i^{\text{phase}}) \bmod T_{\text{hist}}\big)/(T_{\text{hist}} - 1) \in [0, 1]$ (lifecycle age), with $\phi_i^{\text{phase}} = \lfloor (i - 1) T_{\text{hist}} / N_p \rfloor$.
5. **Calendar Harmonics $X^{\text{time}}_w$:** $\sin(2\pi w/52)$, $\cos(2\pi w/52)$, $\sin(4\pi w/52)$, $\cos(4\pi w/52)$, plus scaled week index $w/T_{\text{hist}}$.

### 2.5 Within-Segment Elasticity Heterogeneity (Fixed Regime)
Within-segment heterogeneity is **fixed** (not swept across low/medium/high tiers) with exact centering and clipping order:
1. Draw $\tilde{\delta}_i^{\text{prod}} \sim \mathcal{N}(0, 0.14^2)$ and center within each segment $s$: $\delta_i^{\text{prod}} = \tilde{\delta}_i^{\text{prod}} - \frac{1}{|\mathcal{I}_s|}\sum_{j\in\mathcal{I}_s}\tilde{\delta}_j^{\text{prod}}$.
2. Draw $\tilde{\delta}_m^{\text{mkt}} \sim \mathcal{N}(0, 0.10^2)$ and center across markets: $\delta_m^{\text{mkt}} = \tilde{\delta}_m^{\text{mkt}} - \frac{1}{N_m}\sum_{m'=1}^{N_m}\tilde{\delta}_{m'}^{\text{mkt}}$.
3. Compute covariate interaction $\delta_{s(i)}^x(X_{imw}) = 0.10\, x^{(1)}_{mw} - 0.08\, w_{i,2} w_{m,3}$ (population mean zero; not sample-centered over $w$).
4. Apply final economic sign bound:
   $$\beta_{imw} = \min\!\Big(-0.50,\;\; \bar{\beta}_{s(i)} + \delta_i^{\text{prod}} + \delta_m^{\text{mkt}} + \delta_{s(i)}^x(X_{imw})\Big)$$

### 2.6 Marginal Profitability Condition (Economic Calibration)
For constant-elasticity demand $q(d) = \mu^0(1-d)^{\varepsilon}$ with baseline margin $m_0 = (P^0 - C)/P^0 \in (0,1)$, profit is $\Pi(d) = \mu^0[P^0(1-d)^{\varepsilon+1} - C(1-d)^\varepsilon]$. Differentiating at the reference price ($d = 0$):
$$\left.\frac{\partial \Pi}{\partial d}\right|_{d=0} = \mu^0 P^0 \big(-1 - m_0 \varepsilon\big) = \mu^0 P^0 \big(m_0|\varepsilon| - 1\big)$$
- **Profit-enhancing discounting ($m_0|\varepsilon| > 1$):** Moderate discounts increase standalone profit, with unconstrained interior optimum (for $|\varepsilon| > 1$) at $d^*_{\text{unc}} = 1 - \frac{|\varepsilon|}{|\varepsilon|-1}(1 - m_0) > 0$.
- **Profit-reducing discounting ($m_0|\varepsilon| < 1$):** Any $d > 0$ decreases standalone profit ($d^*_{\text{unc}} = 0$); discounting occurs only to satisfy coupled constraints.

Pre-registered segment means $\bar{\beta}_s$ and margin intervals $m^0_i$ (`research_protocol.md` §5) explicitly span both regimes (`S1, S4, S6` profit-enhancing; `S2` boundary; `S3, S5` profit-reducing).

### 2.7 Structural Demand, Conditioning Set, and Jensen Correction
Zero-discount structural weekly baseline $\mu_{imw}^{0,\text{true}}$ is given by:
$$\ln \mu_{imw}^{0,\text{true}} = \alpha_0 + \phi_\alpha(W_m^{\text{mkt}}, W_i^{\text{prod}}) + \gamma_w + g_Y(X_{imw}) + \psi_Y U_{imw}$$
with exact pre-registered constants:
- $\alpha_0 = \ln(30.0) \approx 3.401197$,
- $\phi_\alpha(W_m^{\text{mkt}}, W_i^{\text{prod}}) = 0.75\, w_{m,2} + 0.20\, w_{m,1} - 0.25\, w_{i,1} + 0.15\, w_{i,2} w_{m,3} + 0.08\, w_{m,4}$,
- $\gamma_w = 0.0005\,(w - 104) + 0.08\,\sin(2\pi w/52) - 0.05\,\cos(2\pi w/52)$,
- $g_Y^{\text{lin}}(X_{imw}) = 0.28 x^{(1)}_{mw} - 0.18 x^{(2)}_{imw} + 0.08 x^{(3)}_{imw} + 0.12 w_{i,2} w_{m,3} + 0.10 x^{(5)}_w - 0.06 x^{(6)}_w$,
- $g_Y^{\text{nl}}(X_{imw}) = g_Y^{\text{lin}}(X_{imw}) + 0.26\sin(2.0 x^{(1)}_{mw}) - 0.30\tanh(1.5(x^{(3)}_{imw} - 0.4)) + 0.22(x^{(4)}_{iw} - 0.5)^2 - 0.24 x^{(1)}_{mw} x^{(2)}_{imw} + 0.18\,\mathbb{I}(x^{(3)}_{imw} > 0.75) w_{i,2}$.

**Clustered Disturbance Structure:**
$$\epsilon_{imw} = u_{im} + \nu_{mw} + \xi_{imw}$$
where $u_{im} \sim \mathcal{N}(0, 0.05^2)$, $\nu_{mw} = 0.70\nu_{m,w-1} + \zeta_{mw}$ (initialized $\nu_{m,-26} \sim \mathcal{N}(0, 0.06^2)$, $\zeta_{mw} \sim \mathcal{N}(0, 0.06^2(1-0.70^2))$), and $\xi_{imw} \sim \mathcal{N}(0, 0.07^2)$ i.i.d., all independent across markets $m \neq m'$. Total variance is $\sigma_\epsilon^2 = 0.05^2 + 0.06^2 + 0.07^2 = 0.0110$.

**Exact Conditioning for Expected Demand & Oracle Evaluation:**
Let $\mathcal{F}^{\text{truth}}_{imw} := (X_{imw}, U_{imw}, \beta_{imw})$ denote the ex-ante structural state conditioned upon by the Oracle and primary evaluator, while the entire disturbance vector $\epsilon_{imw} = (u_{im}, \nu_{mw}, \xi_{imw})$ is **integrated out**. Because log-sales include the exact total-variance Jensen offset $-\frac{1}{2}\sigma_\epsilon^2$:
$$y_{imw} = \ln \mu_{imw}^{0,\text{true}} + \beta_{imw}\tau_{imw} - \frac{1}{2}\sigma_\epsilon^2 + \epsilon_{imw}, \qquad Y_{imw} = \exp(y_{imw})$$
it follows identically that $\mathbb{E}_{u,\nu,\xi}[Y_{imw}(d) \mid \mathcal{F}^{\text{truth}}_{imw}] = \mu_{imw}^{0,\text{true}}(1 - d)^{\beta_{imw}}$. An optional secondary **realized stochastic sales** evaluation uses the single realized draw $\exp(-\frac{1}{2}\sigma_\epsilon^2 + u_{im} + \nu_{mw} + \xi_{imw})$ in $Q^*$ without altering primary expected-profit regret.

### 2.8 Clipped Treatment Distribution and Confounding Scenarios
Latent unclipped log-discount is $\tilde{\tau}_{imw} = m_0^{\text{lat}}(X_{imw}) + \psi_D U_{imw} + \eta^{\tau}_{imw}$ with $\eta^{\tau}_{imw} \sim \mathcal{N}(0, \sigma_\tau^2)$, $\sigma_\tau = 0.030$. Observed discount and log-price treatment are clipped to $d \in [0, 0.20]$ ($\tau \in [\tau_{\min}, 0]$, $\tau_{\min} = \ln(0.80)$):
$$d_{imw} = \text{clip}\!\big(1 - \exp(\tilde{\tau}_{imw}),\; 0.00,\; 0.20\big), \qquad \tau_{imw} = \ln(1 - d_{imw}) = \text{clip}\!\big(\tilde{\tau}_{imw},\; \tau_{\min},\; 0\big)$$

| Scenario | $g_Y(X)$ | Latent Location $m_0^{\text{lat}}(X)$ | $(\psi_Y, \psi_D)$ | Confounding Mechanism |
|---|---|---|---|---|
| **S1: Randomized** | $g_Y^{\text{lin}}$ | $-0.078$ (constant) | $(0, 0)$ | Zero confounding; variance & efficiency benchmark |
| **S2: Weak Observed** | $g_Y^{\text{lin}}$ | $-0.078 + 0.010 x^{(1)}_{mw} - 0.014 x^{(3)}_{imw} + 0.008 x^{(2)}_{imw}$ | $(0, 0)$ | Mild linear observed confounding |
| **S3: Strong Nonlinear** | $g_Y^{\text{nl}}$ | $-0.078 + 0.022\tanh(1.8 x^{(3)}_{imw}) - 0.018\sin(2 x^{(1)}_{mw}) - 0.016 x^{(1)}_{mw} x^{(2)}_{imw} - 0.014\,\mathbb{I}(x^{(3)}_{imw} > 0.75)$ | $(0, 0)$ | Strong nonlinear confounding with interior overlap |
| **S4: Unobserved** | $g_Y^{\text{nl}}$ | Same as S3 | $(+0.25, -0.04)$ | Negative treatment-outcome OVB ($\text{Cov}(\psi_Y U, \tau) < 0 \implies$ **downward bias** in signed $\theta_s$) |

*(Optional extension S4-IV omitted from mandatory pipeline.)*

**Exact Clipped Conditional Moments:**
Because $\tau$ is doubly censored to $[\tau_{\min}, 0]$, the unclipped location $\mu = m_0^{\text{lat}}(X) + \psi_D U$ and $\sigma_\tau^2$ are **not** the observed conditional mean and variance. Defining $a(\mu) = (\tau_{\min} - \mu)/\sigma_\tau$, $b(\mu) = -\mu/\sigma_\tau$, and standard normal PDF/CDF $\varphi, \Phi$:
$$m_0^{\text{obs}}(\mu) := \mathbb{E}[\tau \mid \mu] = \tau_{\min}\Phi(a) + \mu\big(\Phi(b) - \Phi(a)\big) - \sigma_\tau\big(\varphi(b) - \varphi(a)\big)$$
$$\mathbb{E}[\tau^2 \mid \mu] = \tau_{\min}^2 \Phi(a) + (\mu^2 + \sigma_\tau^2)\big(\Phi(b) - \Phi(a)\big) + \sigma_\tau\big[(\tau_{\min} + \mu)\varphi(a) - \mu\varphi(b)\big]$$
$$\text{Var}(\tau \mid \mu) = \mathbb{E}[\tau^2 \mid \mu] - \big(m_0^{\text{obs}}(\mu)\big)^2$$
- **S1–S3 ($U=0$):** $m_0(X) = m_0^{\text{obs}}(m_0^{\text{lat}}(X))$ and $\text{Var}(\tau \mid X) = \text{Var}(\tau \mid m_0^{\text{lat}}(X))$ exactly.
- **S4 ($U \sim \mathcal{N}(0,1)$):** $m_0(X) = \mathbb{E}_U[m_0^{\text{obs}}(m_0^{\text{lat}}(X) + \psi_D U)]$, $\mathbb{E}[\tau^2 \mid X]$, and $\mathbb{E}[U\tau \mid X]$ are evaluated via 41-point Gauss–Hermite quadrature over $U$.

---

## 3. Population Estimands, Error Taxonomy, and Inference

### 3.1 Exact Population PLR Estimand vs. Structural APE and S4 Pseudo-True Limit
Under S1–S3 ($\delta \perp \tau \mid X$), let $\bar{\beta}(X) := \mathbb{E}[\beta_{imw} \mid X_{imw} = X]$ and $\tilde{\tau} := \tau - m_0(X)$. Solving Robinson's population score $\mathbb{E}[(y - \mathbb{E}[y \mid X] - \theta_s \tilde{\tau})\tilde{\tau} \mid s(i)=s] = 0$ yields:
$$\theta_s^{\text{PLR}} = \frac{\mathbb{E}\!\left[\bar{\beta}(X)\,\text{Var}(\tau \mid X) \;\middle|\; s(i)=s\right]}{\mathbb{E}\!\left[\text{Var}(\tau \mid X) \;\middle|\; s(i)=s\right]}$$
where $\text{Var}(\tau \mid X)$ is the **exact clipped** conditional variance from Section 2.8.
Under Scenario S4, unobserved $U$ enters both $g_Y$ ($\psi_Y = +0.25$) and $\tau$ ($\psi_D = -0.04$), creating a **strict divergence** between the structural causal target $\theta_s^{\text{struct}}$ ($\theta_s^{\text{APE}} = \mathbb{E}[\beta_{imw} \mid s]$) and the **observational PLR pseudo-true parameter**:
$$\theta_s^{\text{PLR, S4}} = \frac{\mathbb{E}\!\left[\bar{\beta}(X)\,\text{Var}(\tau \mid X) + \psi_Y \text{Cov}(U, \tau \mid X) \;\middle|\; s(i)=s\right]}{\mathbb{E}\!\left[\text{Var}(\tau \mid X) \;\middle|\; s(i)=s\right]} < \theta_s^{\text{struct}}$$
Because $\psi_Y > 0$ and $\psi_D < 0$ make $\text{Cov}(U, \tau \mid X) < 0$, $\theta_s^{\text{PLR, S4}}$ is **strictly more negative** than $\theta_s^{\text{struct}}$ (downward bias in signed elasticity).

### 3.2 Three-Way Error Separation
1. **Estimation Error:** $\hat{\theta}_s - \theta_s^{\text{PLR}}$ (in S1–S3) or $\hat{\theta}_s - \theta_s^{\text{PLR, S4}}$ (pseudo-true recovery in S4), alongside structural bias $\hat{\theta}_s - \theta_s^{\text{APE}}$.
2. **Estimand & Aggregation Error:** Overlap gap ($\theta_s^{\text{PLR}} - \theta_s^{\text{APE}}$) plus segment-pooling regret $\Pi^{\text{true}}(z^{\text{oracle, het}}) - \Pi^{\text{true}}(z^{\text{oracle, seg}})$.
3. **Total Decision Regret:** $\Pi^{\text{true}}(z^{\text{oracle, het}}) - \Pi^{\text{true}}(z^*)$.

### 3.3 Mandatory Estimators (Segment-Stratified)
1. **E1 — Naive OLS:** $y_{imw} = \alpha_s + \theta_s^{\text{Naive}}\tau_{imw} + e_{imw}$.
2. **E2 — Adjusted OLS:** $y_{imw} = \alpha_s + \theta_s^{\text{Adj}}\tau_{imw} + \lambda_s^\top X_{imw} + e_{imw}$ (plus within-segment product indicators; no `market_id` dummies).
3. **E3 — Grouped Cross-Fitted DML (`DoubleMLPLR` + Manual Fallback):**
   - `DoubleMLData` with `cluster_cols='market_id'`, $K = 5$ folds, `n_rep = 3` (`HistGradientBoostingRegressor` nuisance learners; no `market_id` one-hots in $X^{\text{dml}}$).
   - Manual fallback (`dml_fallback.py`) uses `GroupKFold(n_splits=5)` on `market_id` and Robinson partialling-out.

### 3.4 Repeated Cross-Fitting Aggregation, Unmodified CIs, and Economic Restrictions
For each repetition $r \in \{1, \dots, R_{\text{split}}\}$ ($R_{\text{split}} = 3$) and $G = 20$ market clusters ($df = 19$):
$$\widehat{\text{Var}}_{\text{CR}}^{(r)}(\hat{\theta}_s) = \frac{G}{G - 1}\frac{\sum_{g=1}^{G} (S_g^{(r)})^2}{(\hat{J}_s^{(r)})^2}$$
Following Chernozhukov et al. (2018, Definition 3.3), repeated splits are aggregated by median:
$$\hat{\theta}_s = \text{median}_{r}\,\hat{\theta}_s^{(r)}, \qquad \widehat{\text{Var}}_{\text{CR}}(\hat{\theta}_s) = \text{median}_{r}\!\left[\widehat{\text{Var}}_{\text{CR}}^{(r)}(\hat{\theta}_s) + \big(\hat{\theta}_s^{(r)} - \hat{\theta}_s\big)^2\right], \qquad \widehat{\text{SE}}_{\text{CR}}(\hat{\theta}_s) = \sqrt{\widehat{\text{Var}}_{\text{CR}}(\hat{\theta}_s)}$$

1. **Unmodified Marginal Statistical CI (For Inference & Coverage Only):**
   $$\text{CI}^{\text{stat}}_{s, 0.95} = \Big[\hat{\theta}_s - t_{19, 0.975}\,\widehat{\text{SE}}_{\text{CR}}(\hat{\theta}_s),\;\; \hat{\theta}_s + t_{19, 0.975}\,\widehat{\text{SE}}_{\text{CR}}(\hat{\theta}_s)\Big]$$
   Never clipped or altered. Notice that $\prod_{s=1}^6 \text{CI}^{\text{stat}}_{s, 0.95}$ is a **Cartesian product of six marginal 95% intervals**, **not** a simultaneous 95% confidence region across segments.
2. **Economically Restricted Uncertainty Interval (For MILP Policies Only):**
   Intersect $\text{CI}^{\text{stat}}_{s, 0.95}$ with the pre-registered economic range $\mathcal{E}_{\text{adm}} = [-10.0, -0.05]$:
   - If $\text{CI}^{\text{stat}}_{s, 0.95} \cap \mathcal{E}_{\text{adm}} \ne \emptyset$: $[\hat{\varepsilon}_{s,L}^{\text{econ}}, \hat{\varepsilon}_{s,U}^{\text{econ}}] = [\max(-10.0, \text{CI}_L), \min(-0.05, \text{CI}_U)]$.
   - If $\text{CI}^{\text{stat}}_{s, 0.95} \cap \mathcal{E}_{\text{adm}} = \emptyset$: log `empty_econ_intersection = True` and clamp to nearest boundary (`[-0.05, -0.05]` if $\text{CI}_L > -0.05$, `[-10.0, -10.0]` if $\text{CI}_U < -10.0$) alongside an explicit `econ_sign_violation` flag. Point inputs to `P1`/`P2` similarly use $\hat{\varepsilon}_s^{\text{econ}} = \text{clip}(\hat{\theta}_s, -10.0, -0.05)$ with clipping logged.

---

## 4. Rolling-Origin Chronological Baseline Demand Forecasting

Operational forecasting predicts 13-week zero-discount demand $\hat{\mu}^0_{im, Q^*}$ for $Q^* = \{209, \dots, 221\}$ using **only** `accessible_panel` ($w \le 208$) and estimated $\hat{\varepsilon}_s$ (never oracle parameters or $w \ge 209$):

1. **Discount-Adjusted Historical Log Target:**
   Using $\hat{\varepsilon}_s^{\text{val}}$ fitted on $w \in \{1,\dots,182\}$ during rolling validation, and $\hat{\varepsilon}_s^{\text{full}}$ fitted on $w \in \{1,\dots,208\}$ for final planning:
   $$\tilde{y}^0_{imw} := y_{imw} - \hat{\varepsilon}_{s(i)}^{\text{econ}}\, \tau_{imw}$$
2. **Rolling-Origin Validation & Model Selection ($w \in \{183, \dots, 208\}$):**
   Across rolling origins $w_0 \in \{182, 189, 195\}$ predicting horizons $h \in \{1, \dots, 13\}$ ($w = w_0 + h \le 208$):
   - Features $F_{im, w_0, h}$ strictly available at $w_0$: lagged $\tilde{y}^0_{im, w_0}, \tilde{y}^0_{im, w_0-1}, \tilde{y}^0_{im, w_0-3}, \tilde{y}^0_{im, w_0-51}$, trailing 13-week mean of $\tilde{y}^0$ up to $w_0$, origin states $(x^{(1)}_{m, w_0}, x^{(3)}_{im, w_0})$, deterministic target-week $(X^{\text{time}}_{w_0+h}, x^{(4)}_{i, w_0+h})$, and persistent $(W_m^{\text{mkt}}, W_i^{\text{prod}})$.
   - Compare **F1** (Seasonal Trailing Mean), **F2** (Panel Ridge), and **F3** (`HistGradientBoostingRegressor` direct horizon-indexed forecaster) by out-of-sample 13-week validation WAPE; select winning architecture $F^*$.
3. **Horizon-Specific Duan (1983) Smearing Calibration & Final Refit:**
   Compute validation smearing multipliers from pooled validation residuals $r_{im, w_0, h} = \tilde{y}^0_{im, w_0+h} - \hat{y}^0_{im, w_0+h}$:
   $$\hat{\phi}_h = \frac{1}{|V_h|}\sum_{(i,m,w_0) \in V_h} \exp\!\big(r_{im, w_0, h}\big), \qquad h = 1, \dots, 13$$
   Refit selected architecture $F^*$ on full history $w \le 208$ at origin $w_0 = 208$, forecast $\hat{y}^0_{im, 208+h}$, retransform, and sum over $Q^*$:
   $$\hat{\mu}^0_{im, Q^*} = \sum_{h=1}^{13} \hat{\phi}_h \exp\!\big(\hat{y}^0_{im, 208+h}\big)$$

---

## 5. Exact Ground-Truth MILP, Accessible Constraint Calibration, and Solver Rules

### 5.1 Decision Coefficients: Heterogeneous Truth vs. Policy Approximations
For $z_{imk} \in \{0, 1\}$ ($d_k \in \{0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15\}$, $K=8$), $p_{imk} = P_i^0(1-d_k)$, $m_{imk} = p_{imk} - C_i$:
- **Exact Heterogeneous Ground-Truth Demand (Used by Heterogeneous Oracle $z^{\text{oracle, het}}$ & Evaluator):**
  $$q_{imk}^{\text{true}} := \sum_{w \in Q^*} \mu_{imw}^{0,\text{true}}\,(1 - d_k)^{\beta_{imw}}, \qquad \pi_{imk}^{\text{true}} = m_{imk}\, q_{imk}^{\text{true}}, \qquad b_{imk}^{\text{true}} = d_k P_i^0\, q_{imk}^{\text{true}}$$
- **Constant-Elasticity Policy Demand (Used by Segment Oracle & All Estimated Policies):**
  $$\hat{q}_{imk}(\tilde{\varepsilon}_s) := \tilde{\mu}^0_{im, Q^*}\,(1 - d_k)^{\tilde{\varepsilon}_s}$$

### 5.2 Less-Coupled Basic MILP vs. Coupled MILP
1. **Less-Coupled Basic MILP ($\text{MILP}_{\text{Basic}}$):** Maximizes $\sum_{i,m,k} \pi_{imk} z_{imk}$ subject to one-hot $\sum_k z_{imk} = 1$, global/market/segment discount budgets ($B^{\text{global}}, B_m^{\text{mkt}}, B_s^{\text{seg}}$), global per-product inventory caps ($I_i^{\text{prod}}$), unit margin eligibility ($z_{imk}=0$ if $m_{imk} < 0.08 P_i^0$), and portfolio margin ratio floor ($\bar{\rho}_{\min} = 0.16$). *(Even Basic MILP has cross-product and cross-market coupling via budgets, inventory, and portfolio margin; it is "less-coupled" rather than block-separable.)*
2. **Coupled MILP ($\text{MILP}_{\text{Coupled}}$):** Adds market BEV share floors ($\rho_{\text{BEV}, m}$), fleet sales-weighted $\text{CO}_2$ cap ($\bar{e}_{\text{target}}$), and pairwise trim price-gap constraints ($\Delta^{\min}_{i_1,i_2,m} \le \Delta p_{i_1,i_2,m} \le \Delta^{\max}_{i_1,i_2,m}$).

### 5.3 Accessible Constraint Calibration (Shared Across All Policies & Oracles)
All RHS limits are computed strictly from **model-accessible realized historical data** in calibration quarter $\mathcal{W}_{\text{cal}} = \{196, \dots, 208\}$ (never `true_mu0`):
- $Q^{\text{obs, cal}}_{im} := \sum_{w=196}^{208} Y_{imw}$, $\quad Q^{\text{obs, cal}}_i := \sum_m Q^{\text{obs, cal}}_{im}$, $\quad R^{\text{obs, cal}}_{im} := P_i^0 Q^{\text{obs, cal}}_{im}$,
- $s^{\text{obs, cal}}_{\text{BEV}, m} := \frac{\sum_{i\in\mathcal{I}_{\text{BEV}}} Q^{\text{obs, cal}}_{im}}{\sum_i Q^{\text{obs, cal}}_{im}}$, $\quad \bar{e}^{\text{obs, cal}} := \frac{\sum_{i,m} e_i Q^{\text{obs, cal}}_{im}}{\sum_{i,m} Q^{\text{obs, cal}}_{im}}$.

Identical Loose (`L`), Moderate (`M`), and Tight (`T`) RHS limits (`research_protocol.md` §5.3) apply to **every** policy, benchmark (`zero_discount`, `fixed_4pct`), and oracle in that replication.

### 5.4 Numerical Coefficient Scaling & Solver Conventions
Because quarterly profits and budgets reach $\sim 10^8\text{ EUR}$, MILP coefficients are scaled prior to passing to `scipy.optimize.milp` (`1e-6` monetary scaling to EUR millions, `1e-3` unit scaling to thousand vehicles), minimizing $c^\top z = -\pi_{\text{scaled}}^\top z$ and rescaling `-res.fun * 1e6`. Primal feasibility is checked independently on unscaled constraints using `rel_tol = 1e-7` and `abs_tol = 1e-4` EUR (`1e-6` units).

---

## 6. Interval-Robust Counterparts (Inner Approximation Clarification)

For $d_k \ge 0$ and economically restricted segment box $\mathcal{U}^{\text{econ}}_s = [\hat{\varepsilon}_{s,L}^{\text{econ}}, \hat{\varepsilon}_{s,U}^{\text{econ}}] \subset [-10.0, -0.05]$:
$$q^{\text{low}}_{imk} := \tilde{\mu}^0_{im, Q^*}(1 - d_k)^{\hat{\varepsilon}_{s,U}^{\text{econ}}} \le \hat{q}_{imk}(\varepsilon_s) \le \tilde{\mu}^0_{im, Q^*}(1 - d_k)^{\hat{\varepsilon}_{s,L}^{\text{econ}}} =: q^{\text{high}}_{imk}$$

- **Uncertainty Protection Boundary:** `P3` protects **solely** against coefficient sampling uncertainty inside $\prod_s \mathcal{U}^{\text{econ}}_s$. It does **not** cover within-segment heterogeneity, forecast error, or omitted-variable bias.
- **Exact vs. Conservative Inner Approximation:**
  - Single-sign monotone expressions (profit objective with $m_{imk} > 0$, discount budgets, inventory caps) attain their exact segment-wise worst case at $\hat{\varepsilon}_{s,U}^{\text{econ}}$ (objective) or $\hat{\varepsilon}_{s,L}^{\text{econ}}$ (budgets/inventory).
  - Mixed-sign intra-segment constraints (**Portfolio Margin Floor**, **Market BEV Mix Floor**, **Fleet $\text{CO}_2$ Cap**) assign $q^{\text{low}}_{imk}$ vs. $q^{\text{high}}_{imk}$ per term sign ($a_{imk} \ge 0 \implies q^{\text{low}}$, $a_{imk} < 0 \implies q^{\text{high}}$ for $\ge 0$ constraints; reversed for $\le 0$ constraints). Because positive- and negative-coefficient items within the same segment $s$ cannot simultaneously realize opposite endpoints of a single scalar $\varepsilon_s$, this yields a **tractable conservative inner approximation** $\mathcal{Z}_{\text{rob}}^{\text{box}} \subseteq \mathcal{Z}_{\text{rob}}^{\text{exact}}$ of the exact robust feasible set.
