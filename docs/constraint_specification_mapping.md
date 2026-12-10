# MILP Formulation & Constraint Specification Mapping (Stage 4A)

**Project:** `causal-pricing-optimization`  
**Stage:** Stage 4A — Mathematical Mapping Between Frozen Stage 0 Protocol and `src/causal_pricing/optimisation/`  
**Solver Backend:** `scipy.optimize.milp` (HiGHS via `scipy==1.17.1`; no Pyomo/Gurobi installed)

---

## 1. Objective, Decision Variables, and Formulations

| Mathematical Component | Mathematical Definition (Stage 0) | Frozen Specification Reference | Implementation Location |
|---|---|---|---|
| **Binary Tier Variables** | $z_{imk} \in \{0, 1\}$, row-major index `(i * N_m + m) * K + k` across $K=8$ discrete tiers $d_k \in \{0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15\}$ | `mathematical_specification.md` §5.1 (line 188) | `configs/optimization.yaml` (`discount_grid`); `src/causal_pricing/optimisation/milp_builder.py` (`integrality=1`, `idx_grid`) |
| **Effective Price & Unit Margin** | $p_{imk} = P_i^0 (1 - d_k)$, $m_{imk} = p_{imk} - C_i$ | `mathematical_specification.md` §5.1 (line 188) | `src/causal_pricing/optimisation/coefficients.py` (`p_eff`, `m_unit`) |
| **Policy Constant-Elasticity Demand** | $\hat{q}_{imk}(\tilde{\varepsilon}_s) = \tilde{\mu}^0_{im, Q^*} (1 - d_k)^{\tilde{\varepsilon}_s}$ with $d=0 \implies \hat{q}_{im,0} = \tilde{\mu}^0_{im, Q^*}$ | `mathematical_specification.md` §5.1 (lines 191–192) | `src/causal_pricing/optimisation/coefficients.py` (`compute_discount_coefficient_grid`) |
| **Maximized Profit Objective** | Maximize $\sum_{i,m,k} \pi_{imk} z_{imk}$ via minimization vector $c = -10^{-6}\cdot \pi$, recovering unscaled profit `-res.fun * 1e6` EUR | `mathematical_specification.md` §5.2 & §5.4 (lines 195, 206); `research_protocol.md` §7.1 (line 130); `verification_plan.md` Gate 5 (line 51) | `src/causal_pricing/optimisation/milp_builder.py` (`c_vec`); `src/causal_pricing/optimisation/solver.py` (`unscaled_profit_eur`) |
| **Less-Coupled `MILP_Basic`** | Includes `one_hot`, `global_budget`, `market_budget`, `segment_budget`, `product_inventory`, variable-bound `unit_margin` eligibility, `portfolio_margin`. Excludes BEV mix, fleet $\text{CO}_2$, and price gaps. | `mathematical_specification.md` §5.2 item 1 (line 195); `research_protocol.md` §3a (line 47) | `src/causal_pricing/optimisation/milp_builder.py` (`build_basic_milp`, `build_milp(..., formulation="Basic")`) |
| **Full `MILP_Coupled`** | Adds `bev_floor`, `fleet_co2`, and `price_gap` constraints to `MILP_Basic`. | `mathematical_specification.md` §5.2 item 2 (line 196) | `src/causal_pricing/optimisation/milp_builder.py` (`build_coupled_milp`, `build_milp(..., formulation="Coupled")`) |

---

## 2. Constraint Block-by-Block Mapping

| Constraint Group | Applies To | Exact Inequality / Equality | Scaling Applied in `A` | Frozen Specification Location | Builder & Independent Verifier Location |
|---|---|---|---|---|---|
| **`one_hot`** | `Basic`, `Coupled` | $\sum_{k=1}^K z_{imk} = 1 \;\;\forall (i,m)$ | `1.0` (unscaled) | `mathematical_specification.md` §5.2 (line 195) | `milp_builder.py` (lines 112–123); `verifier.py` (lines 90–93) |
| **Unit Margin Eligibility** | `Basic`, `Coupled` | $z_{imk} = 0$ if $m_{imk} < 0.08 P_i^0$ | Enforced via `var_ub = 0.0` (hard variable bound) | `mathematical_specification.md` §5.2 (line 195) | `coefficients.py` (line 72); `milp_builder.py` (line 76); `verifier.py` (lines 109–110, 164–165) |
| **`global_budget`** | `Basic`, `Coupled` | $\sum_{i,m,k} d_k P_i^0 q^{\text{wc}}_{imk} z_{imk} \le B^{\text{global}}$ | `monetary_scale = 1e-6` | `mathematical_specification.md` §5.2 & §5.3; `research_protocol.md` §5.2 (line 104) | `milp_builder.py` (lines 125–134); `verifier.py` (lines 167–169) |
| **`market_budget`** | `Basic`, `Coupled` | $\sum_{i,k} d_k P_i^0 q^{\text{wc}}_{imk} z_{imk} \le B_m^{\text{mkt}} \;\;\forall m$ | `monetary_scale = 1e-6` | `mathematical_specification.md` §5.2 & §5.3; `research_protocol.md` §5.2 (line 105) | `milp_builder.py` (lines 136–146); `verifier.py` (lines 171–183) |
| **`segment_budget`** | `Basic`, `Coupled` | $\sum_{i \in \mathcal{I}_s, m, k} d_k P_i^0 q^{\text{wc}}_{imk} z_{imk} \le B_s^{\text{seg}} \;\;\forall s$ | `monetary_scale = 1e-6` | `mathematical_specification.md` §5.2 & §5.3; `research_protocol.md` §5.2 (line 106) | `milp_builder.py` (lines 148–158); `verifier.py` (lines 185–191) |
| **`product_inventory`** | `Basic`, `Coupled` | $\sum_{m,k} q^{\text{wc}}_{imk} z_{imk} \le I_i^{\text{prod}} \;\;\forall i$ | `unit_scale = 1e-3` | `mathematical_specification.md` §5.2 & §5.3; `research_protocol.md` §5.2 (line 107) | `milp_builder.py` (lines 160–170); `verifier.py` (lines 193–199) |
| **`portfolio_margin`** | `Basic`, `Coupled` | $\sum_{i,m,k} \big(m_{imk} - 0.16 p_{imk}\big) q^{\text{pm}}_{imk} z_{imk} \ge 0$ | `monetary_scale = 1e-6` | `mathematical_specification.md` §5.2 & §6 (lines 195, 218) | `milp_builder.py` (lines 172–181); `verifier.py` (lines 201–206) |
| **`bev_floor`** | `Coupled` only | $\sum_{i,k} \big(\mathbb{I}(\text{BEV})_i - \rho_{\text{BEV}, m}\big) q^{\text{bev}}_{imk} z_{imk} \ge 0 \;\;\forall m$ | `unit_scale = 1e-3` | `mathematical_specification.md` §5.2 & §6 (lines 196, 218); `research_protocol.md` §5.2 (line 108) | `milp_builder.py` (lines 184–193); `verifier.py` (lines 215–221) |
| **`fleet_co2`** | `Coupled` only | $\sum_{i,m,k} \big(e_i - \bar{e}_{\text{target}}\big) q^{\text{co2}}_{imk} z_{imk} \le 0$ | `unit_scale = 1e-3` | `mathematical_specification.md` §5.2 & §6 (lines 196, 218); `research_protocol.md` §5.2 (line 109) | `milp_builder.py` (lines 195–204); `verifier.py` (lines 223–228) |
| **`price_gap`** | `Coupled` only | $\Delta^{\min}_{i_1,i_2} \le \sum_k p_{i_2,m,k} z_{i_2,m,k} - \sum_k p_{i_1,m,k} z_{i_1,m,k} \le \Delta^{\max}_{i_1,i_2} \;\;\forall (\text{pair}, m)$ | `price_gap_scale = 1e-3` | `mathematical_specification.md` §5.2 (line 196) | `milp_builder.py` (lines 206–243); `verifier.py` (lines 230–240) |

---

## 3. Accessible Calibration & Regime Multipliers

All RHS business constraint limits are computed strictly from realized historical sales in calibration quarter $\mathcal{W}_{\text{cal}}$ (`[T_hist - 12, T_hist]`; `196..208` in `Main`, `92..104` in `Dev`/`Fallback-Mid`), never from `EvaluationGroundTruth`, and passed identically across all policies (`P1`, `P2`, `P3`), references, and Stage 4B oracles (`research_protocol.md` §5.2, `mathematical_specification.md` §5.3, `verification_plan.md` Gate 5):

- **Baseline Aggregates (`src/causal_pricing/forecasting/readiness.py`):**
  - $Q^{\text{obs, cal}}_i = \sum_{m, w \in \mathcal{W}_{\text{cal}}} Y_{imw}$, $\quad R^{\text{obs, cal}}_{im} = P_i^0 \sum_{w \in \mathcal{W}_{\text{cal}}} Y_{imw}$,
  - $s^{\text{obs, cal}}_{\text{BEV}, m} = \frac{\sum_{i \in \mathcal{I}_{\text{BEV}}} Q^{\text{obs, cal}}_{im}}{\sum_i Q^{\text{obs, cal}}_{im}}$, $\quad \bar{e}^{\text{obs, cal}} = \frac{\sum_{i,m} e_i Q^{\text{obs, cal}}_{im}}{\sum_{i,m} Q^{\text{obs, cal}}_{im}}$.
- **Regime Multipliers (`src/causal_pricing/optimisation/calibration.py`, `configs/optimization.yaml`):**
  - **Loose (`L`):** `(0.120, 0.140, 0.150)` budgets, `1.35` inventory, `0.90` BEV floor, `1.05` CO$_2$ cap.
  - **Moderate (`M`, Primary):** `(0.065, 0.080, 0.085)` budgets, `1.15` inventory, `1.02` BEV floor (capped at `1.0`), `0.96` CO$_2$ cap.
  - **Tight (`T`):** `(0.040, 0.050, 0.055)` budgets, `1.05` inventory, `1.08` BEV floor (capped at `1.0`), `0.90` CO$_2$ cap.

Zero-discount (`d=0`) and fixed-4% allocations are **never assumed feasible** (`research_protocol.md` line 111).

---

## 4. Policy Modes (`P1`, `P2`, `P3`) and Signed Robustness Specification

1. **Uncertainty Set Boundary:** Economically restricted Cartesian interval box $\mathcal{U}^{\text{econ}}_s = [\hat{\varepsilon}_{s,L}^{\text{econ}}, \hat{\varepsilon}_{s,U}^{\text{econ}}] \subseteq [-10.0, -0.05]$, protecting **solely** against segment-level coefficient sampling uncertainty (`mathematical_specification.md` §6, lines 212–218; `research_protocol.md` §2 `2c`, line 43). Does **not** cover within-segment heterogeneity ($\sigma_{\text{prod}}, \sigma_{\text{mkt}}$), demand forecast error, or omitted-variable bias.
2. **Nominal (`P1`):** Uses economically clipped point vector $\hat{\varepsilon}^{\text{econ}}_s = \text{clip}(\hat{\theta}_s, -10.0, -0.05)$ identically across objective and constraints (`mathematical_specification.md` line 162).
3. **Conservative (`P2`) — Pre-Stage 4B Ambiguity Flagged:**
   - **Specification Gap:** Frozen Stage 0 docs name `Conservative (P2)` (`research_protocol.md` line 43) and group `P1`/`P2` as point-input policies (`mathematical_specification.md` line 162) without giving a distinct mathematical formula for `P2`, while `§5.3` mandates identical constraint RHS limits for all policies.
   - **Stage 4A Implementation (`configs/optimization.yaml`: `p2_conservative_mode: "upper_econ_endpoint"`):** `P2` uses the single profit-conservative scalar $\hat{\varepsilon}_{s,U}^{\text{econ}}$ across objective and constraints (least elastic admissible endpoint, so discount lift is understated and discounting profit is not overstated, while leaving constraint RHS limits untouched). **Requires user confirmation before Stage 4B.**
4. **Interval-Robust (`P3`):** Since $d_k \in [0, 1) \implies \ln(1 - d_k) \le 0$:
   $$q^{\text{low}}_{imk} = \tilde{\mu}^0_{im,Q^*}(1 - d_k)^{\hat{\varepsilon}_{s,U}^{\text{econ}}} \le \hat{q}_{imk}(\varepsilon_s) \le \tilde{\mu}^0_{im,Q^*}(1 - d_k)^{\hat{\varepsilon}_{s,L}^{\text{econ}}} = q^{\text{high}}_{imk}$$
   - **Profit Objective (`m >= 0` -> `q_low`; `m < 0` -> `q_high`)**: exact segment-wise minimum when $m_{imk} \ge 0$.
   - **Budgets & Inventory (`spend >= 0`, `+1 > 0`)**: exact maximum at `q_high`.
   - **Mixed-Sign Constraints (`portfolio_margin >= 0`, `bev_floor >= 0`, `fleet_co2 <= 0`)**: per-term signed worst case (`a >= 0` uses `q_low` for `>= 0` and `q_high` for `<= 0`, reversed for `a < 0`), yielding a tractable conservative **inner approximation** $\mathcal{Z}_{\text{rob}}^{\text{box}} \subseteq \mathcal{Z}_{\text{rob}}^{\text{exact}}$ (`mathematical_specification.md` line 218).
5. **Undeployable Guardrail:** If any segment fails finite estimation (`is_deployable == False`), `contracts.py` raises `OptimisationInputError` immediately without oracle substitution. Empty statistical-vs-economic CI intersections are clamped to `[-0.05, -0.05]` or `[-10.0, -10.0]` (`empty_econ_intersection=True`) and solved cleanly.

---

## 5. Solver Status Taxonomy & Independent Verification

Implemented in `src/causal_pricing/optimisation/solver.py` and `src/causal_pricing/optimisation/verifier.py` matching `research_protocol.md` §7.1 (line 131) and `verification_plan.md` Gate 5 (line 53):

- **Status Classification:** `0 -> proven_optimal` (`is_proven_optimal = True`), `1` with `res.x is not None -> feasible_timeout_incumbent` (`is_proven_optimal = False`), `1` without incumbent -> `timeout_no_incumbent`, `2 -> infeasible` (no silent relaxation), `3 -> unbounded`, else `numerical_or_other_error`.
- **Independent Verification:** Recomputes all unscaled constraints directly from decoded tiers `(product_id, market_id) -> k`, `list_price`, `unit_cost`, `mu0_hat_quarterly`, and raw `limits` without trusting `A`, `c`, or solver status alone, verifying at `rel_tol = 1e-7`, `abs_tol_eur = 1e-4`, `abs_tol_units = 1e-6`, `integrality_tol = 1e-7`, `one_hot_tol = 1e-7`.
