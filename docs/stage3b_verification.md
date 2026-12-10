# Stage 3B Verification Report — Fallback-Mid Forecasting Pilot & Input Readiness

**Repository:** `causal-pricing-optimization`  
**Stage:** Stage 3B (Fallback-Mid Pilot & Stage 4 Optimisation Input Readiness Verification)  
**Baseline Commit (Stage 3A Closure):** `b7083f3` (`b7083f39f54be0f76fd947673d07ef4dc503230c`) on branch `main`  
**Frozen Protocol Compliance:** Executed ONLY `4` `Fallback-Mid` pilot replications (`S1–S4`, `rep=0`). Did NOT execute full forecasting benchmarks or implement any MILP formulations.

---

## 1. Baseline & Stage 2C Alignment Verification (Parts A & B)

1. **Repository & Hashes:** Confirmed `main` at `b7083f3`, unchanged six frozen Stage 0 SHA-256 hashes, `100%` unchanged `216/216` Stage 2C artifact hashes ([`stage2c_sha256_baseline.txt`](../results/stage3a_dev/stage2c_sha256_baseline.txt)), and intact Stage 3A archives (`archive_initial_m2_failure/`).
2. **Stage 2C Estimate Reuse Parity ([`pilot_stage2c_alignment.csv`](../results/stage3b_pilot/pilot_stage2c_alignment.csv)):**
   `load_and_verify_stage2c_estimates()` verified `config_tier='fallback_mid'`, `root_seed=20261206`, `n_rep=1`, `n_folds=5`, `n_obs=12,480/segment`, `n_clusters=20` against [`config_snapshot.json`](../results/stage2c/config_snapshot.json), confirmed `24/24` DML `split_manifest_hash` matches (`6/6` segments × `4` scenarios), and reproduced live Stage 2C `M1`/`M2` `theta_hat` (`max diff <= 8.88e-16`) and `se_cr` (`max diff <= 9.71e-17`) on `(S1–S4, rep=0)`.
3. **Separate Validation-Origin Elasticity Estimation:** Validation-window (`w <= 78`) elasticities (`M1`, `M2`, `M3` with `n_rep=1, n_folds=5`) were estimated separately per scenario-replication (`72/72` `val_status='ok'`), with rank-aware `M2` deterministically dropping `x_age` (`eff_rank = 18`) on Segment 1 (`Compact`) across all four instances.

---

## 2. Fallback-Mid Pilot Forecasting Results (`S1–S4`, `rep=0`)

Executed via [`run_stage3b_pilot.py`](../experiments/run_stage3b_pilot.py) (`36 × 20`, `T_hist=104`, train `1..78`, rolling validation origins `{78, 85, 91}` across `79..104`, planning $Q^* = 105..117$, `16/16` operational forecast runs `status='ok'`, `0` warnings; [`pilot_forecast_summary.csv`](../results/stage3b_pilot/pilot_forecast_summary.csv)):

| Scenario | Track / Estimator | Selected Model | Val WAPE (`F1 / F2 / F3`) | Weekly MAE | Weekly RMSE | Weekly Bias | Weekly WAPE | Quarterly MAE | Quarterly RMSE | Quarterly Bias | Quarterly WAPE | Mean $\hat{\phi}_h$ (`min..max`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `S1` | `shared` / `M3` | `F1_Seasonal_Trailing_Mean` | `0.359 / 7.308 / 0.369` | `15.63` | `25.07` | `+5.06` | `0.4180` | `157.07` | `253.84` | `+65.81` | `0.3232` | `1.1082` (`1.062..1.160`) |
| `S1` | `specific` / `M1` | `F1_Seasonal_Trailing_Mean` | `0.360 / 7.288 / 0.365` | `15.57` | `24.93` | `+4.91` | `0.4165` | `156.41` | `252.00` | `+63.86` | `0.3218` | `1.1082` (`1.062..1.160`) |
| `S1` | `specific` / `M2` | `F1_Seasonal_Trailing_Mean` | `0.360 / 7.313 / 0.366` | `15.57` | `24.92` | `+4.91` | `0.4165` | `156.39` | `251.80` | `+63.85` | `0.3218` | `1.1082` (`1.062..1.160`) |
| `S2` | `shared` / `M3` | `F3_HGB_Direct` | `0.369 / 0.565 / 0.326` | `9.72` | `13.98` | `-6.86` | `0.2767` | `102.69` | `133.12` | `-89.20` | `0.2249` | `0.8649` (`0.802..0.966`) |
| `S2` | `specific` / `M1` | `F3_HGB_Direct` | `0.369 / 0.566 / 0.322` | `9.42` | `13.55` | `-6.14` | `0.2683` | `95.89` | `125.87` | `-79.82` | `0.2101` | `0.8774` (`0.810..0.972`) |
| `S2` | `specific` / `M2` | `F3_HGB_Direct` | `0.369 / 0.566 / 0.322` | `9.53` | `13.71` | `-6.36` | `0.2713` | `98.55` | `128.26` | `-82.70` | `0.2159` | `0.8819` (`0.820..0.976`) |
| `S3` | `shared` / `M3` | `F3_HGB_Direct` | `0.559 / 3.649 / 0.504` | `15.72` | `28.99` | `-10.96` | `0.4156` | `168.80` | `262.77` | `-142.54` | `0.3433` | `0.8739` (`0.777..0.989`) |
| `S3` | `specific` / `M1` | `F3_HGB_Direct` | `0.552 / 2.667 / 0.498` | `16.77` | `30.52` | `-14.36` | `0.4435` | `194.68` | `292.30` | `-186.65` | `0.3960` | `0.8752` (`0.792..0.989`) |
| `S3` | `specific` / `M2` | `F3_HGB_Direct` | `0.564 / 4.040 / 0.501` | `15.23` | `28.13` | `-9.24` | `0.4026` | `156.21` | `247.81` | `-120.17` | `0.3177` | `0.8790` (`0.774..0.990`) |
| `S4` | `shared` / `M3` | `F3_HGB_Direct` | `0.595 / 0.806 / 0.471` | `24.76` | `42.00` | `-22.39` | `0.5341` | `294.53` | `404.59` | `-291.06` | `0.4886` | `0.9511` (`0.892..1.025`) |
| `S4` | `specific` / `M1` | `F3_HGB_Direct` | `0.596 / 0.808 / 0.482` | `24.79` | `42.00` | `-22.44` | `0.5347` | `295.58` | `404.34` | `-291.74` | `0.4904` | `0.9393` (`0.880..1.020`) |
| `S4` | `specific` / `M2` | `F3_HGB_Direct` | `0.598 / 0.816 / 0.462` | `23.37` | `40.20` | `-19.77` | `0.5041` | `266.62` | `372.69` | `-256.96` | `0.4423` | `0.9663` (`0.905..1.044`) |

### Key & Negative Forecasting Findings
1. **Ridge Extrapolation Preserved:** `F2_Panel_Ridge` exhibits severe extrapolation errors on `Fallback-Mid` as well (`wape_f2 = 7.31` in `S1`, `3.65` in `S3`), due to the `53..78` half-year training window; rolling validation selects `F1` (`S1`) or `F3` (`S2–S4`), cleanly avoiding `F2` without artificial prediction caps.
2. **Better Causal Elasticity Need Not Minimize Baseline Forecast WAPE:** On `S2 rep=0`, `M1` (`0.2101`) and `M2` (`0.2159`) outperform `M3` (`0.2249`) on quarterly WAPE; on `S3` and `S4`, misspecified `M2` (`0.3177`, `0.4423`) achieves lower quarterly WAPE than `M3` (`0.3433`, `0.4886`) because `M2`'s attenuated elasticity partially offsets negative macro drift in $Q^*$.
3. **Segment & Market Dispersion ([`pilot_segment_errors.csv`](../results/stage3b_pilot/pilot_segment_errors.csv), [`pilot_market_errors.csv`](../results/stage3b_pilot/pilot_market_errors.csv)):** `Compact` carries highest absolute MAE (`238.1` `S1`, `437.7` `S4`); market-level quarterly WAPE ranges widely (`S1`: `0.1240..0.9328` worst market `2`; `S3`: `0.0894..0.6456` worst market `19`; `S4`: `0.0801..0.7254` worst market `17`).
4. **Winsorised Duan Smearing ([`pilot_smearing_factors.csv`](../results/stage3b_pilot/pilot_smearing_factors.csv)):** `208` horizon entries, exact `2,160` validation residuals per horizon (`3 × 36 × 20`), `0` clipped (`|r| > 5.0`), `0` non-finite, `0` fallbacks.

---

## 3. Optimisation Input Readiness & Arithmetic Verification (Parts D & E)

Verified across all `24/24` policy readiness assemblies (`pilot_readiness_verification.csv`, [`optimisation_input_schema.md`](optimisation_input_schema.md)):
- **Uniqueness & Horizon:** Exact `720` unique `(product_id, market_id)` rows (`36 × 20`), `18` `related_pairs`, `8` discount tiers, `plan_weeks = 105..117`, `cal_weeks = 92..104`, `6/6` deployable segments (`0` sign/bound/empty violations on `rep=0`, with schema rules explicitly verified in `tests/test_readiness.py` for Stage 2C `S3 rep=2,15` and synthetic empty/failed inputs).
- **Exact Arithmetic Tolerances:**
  - Weekly-to-quarterly sum difference (`agg_max_diff`): `0.0`.
  - Shared-baseline equality across `M1`, `M2`, `M3` (`shared_mu0_eq_max_diff`): `0.0`.
  - Unmodified statistical `theta_hat` & CI preservation (`max_stat_preservation_diff`): `0.0`.
  - Price/cost/margin alignment (`margin_alignment_max_diff`): `0.0`; margin ratio max diff: `1.11e-16`.

---

## 4. Computational Feasibility & Caching Analysis (Part F)

Measured per component in [`pilot_runtime_memory_log.csv`](../results/stage3b_pilot/pilot_runtime_memory_log.csv) and [`pilot_config_snapshot.json`](../results/stage3b_pilot/pilot_config_snapshot.json):

| Scenario (`rep=0`) | DGP (s) | Stage 2C Verify (s) | Val DML+OLS (`w<=78`, s) | Forecast (`4` tracks, s) | Readiness Check (s) | Total (s) | Peak Working Set (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S1` | `0.25` | `0.46` | `43.31` | `43.56` (`F1` selected) | `0.59` | `88.17` | `554.6` |
| `S2` | `0.22` | `0.38` | `39.19` | `96.73` (`F3` refit ×3) | `0.60` | `137.13` | `600.3` |
| `S3` | `0.23` | `0.42` | `49.21` | `119.32` (`F3` refit ×3) | `1.00` | `170.19` | `616.5` |
| `S4` | `2.58` | `0.42` | `53.75` | `125.41` (`F3` refit ×3) | `0.97` | `183.14` | `620.5` |
| **Mean / Total** | `0.82` | `0.42` | `46.37` | `96.26` | `0.79` | **`144.66` (`578.77s` tot)** | **`620.52 MB` max** |

- **Projected Full Forecasting Benchmark (NOT Executed):**
  - **Tier 1 (`R=20`, `80` scenario-replications):** **`3.21 hours`** (within the `4.0-hour` cap in `research_protocol.md` §3.2!).
  - **Tier 2 (`R=50`, `200` scenario-replications):** **`8.04 hours`** (exceeds `4.0-hour` cap — note Stage 2C already ran Tier 2 `R=50` elasticity benchmark, while `research_protocol.md` §4.1 schedules full MILP + forecasting matrix strictly at **Tier 1 `R=20`**!).
- **Caching Opportunities for Stage 4 / Stage 5 (Mathematically Lossless):**
  1. Reuse Stage 2C saved `full` estimates via `load_and_verify_stage2c_estimates()` (verified `< 0.5 s` vs ~`25–30 s` DML refit).
  2. Cache `shared_baseline` (`M3`) directly across `M1`, `M2`, `M3` policies (`run_operational_forecast_tracks` already avoids redundant `M3` fit).
  3. Cache each replication's assembled `OptimisationPolicyInputs` + `cal` aggregates across all downstream MILP combinations (`Basic`/`Coupled` × `L`/`M`/`T` × `P1`/`P2`/`P3`), ensuring forecasting runs ONCE per track-estimator rather than per MILP instance.
  4. Checkpoint serialized per-replication `val` estimates and `OptimisationPolicyInputs` cleanly for fault-tolerant Tier 1 (`R=20`) execution.

---

## 5. Verification Status & Deliverables
- **Deliverables:** [`run_stage3b_pilot.py`](../experiments/run_stage3b_pilot.py), [`readiness.py`](../src/causal_pricing/forecasting/readiness.py), [`optimisation_input_schema.md`](optimisation_input_schema.md), [`stage3b_verification.md`](stage3b_verification.md), [`test_readiness.py`](../tests/test_readiness.py), and `results/stage3b_pilot/`.
- **Scope Boundary:** Stage 3B is stopped prior to Basic, Coupled, or Robust MILP implementation awaiting explicit Stage 4 authorisation.
