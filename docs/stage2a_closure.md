# Stage 2A Closure Report: Inference Verification & Evidence Preservation

**Project:** `causal-pricing-optimization`  
**Date:** 2026-12-06  

---

## 1. Independent Cluster-Aware Inference & SE Decomposition

To audit the documented SE divergence between `DoubleMLPLR` native `.se` and our registered finite-cluster inference (`se_cr`), we decomposed every repetition $r \in \{0, 1, 2\}$ on `Dev`, Scenario `S3`, Replication `0`, Segment `1` (`Compact`, $N = 3{,}120$, $G = 10$ markets, $df = 9$, `5` folds $\times$ `3` repeated splits):

| Repetition $r$ | $\hat{\theta}^{(r)}$ | `DoubleML` `all_se` | Independent Chiang Asymptotic SE | $|\text{diff}|$ | Registered $\widehat{\text{Var}}^{(r)}_{\text{CR}}$ | Registered $\widehat{\text{SE}}^{(r)}_{\text{CR}}$ | Ratio $\text{SE}_{\text{CR}}^{(r)} / \text{all\_se}$ | Exact $\sqrt{G/(G-1)}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `-2.518749` | `0.218404` | `0.218404` | `1.39e-16` | `0.053001` | `0.230219` | `1.054093` | `1.054093` |
| `1` | `-2.730612` | `0.216904` | `0.216904` | `2.78e-17` | `0.052275` | `0.228637` | `1.054093` | `1.054093` |
| `2` | `-2.677724` | `0.269682` | `0.269682` | `0.00e+00` | `0.080809` | `0.284269` | `1.054093` | `1.054093` |

### Repeated-Split Aggregation Comparison
1. **Point Estimate (Identical):** $\hat{\theta} = \text{median}(-2.518749, -2.730612, -2.677724) = -2.677724$ (`DoubleML.coef[0] == -2.677724`).
2. **Native `DoubleML` Aggregation:** Takes $\text{median}_r(\hat{\theta}^{(r)} + 1.96\,\text{all\_se}^{(r)}) = -2.677724 + 1.96 \times 0.269682$, yielding `doubleml_native_se = 0.269682`.
3. **Registered Chernozhukov et al. (2018, Def. 3.3) Aggregation:** Computes $\widehat{\text{Var}}^{(r)}_{\text{CR}} + (\hat{\theta}^{(r)} - \hat{\theta})^2 = [0.078274,\; 0.055072,\; 0.080809]$, whose median is `0.078274`, yielding $\widehat{\text{SE}}_{\text{CR}} = \sqrt{0.078274} = 0.279774$.
4. **Marginal 95% Statistical CI ($t_{9, 0.975} = 2.262157$):** `[-3.310616, -2.044831]` (unmodified).

Both per-repetition Chiang equivalence (`<= 1.39e-16`) and Def. 3.3 / $\sqrt{G/(G-1)}$ scaling are now enforced in `test_doubleml_native_vs_registered_se_decomposition` ([test_estimators.py](../tests/test_estimators.py)).

---

## 2. S4 Target Alignment & S3 MAE Reduction Verification

- **S4 Estimand Alignment (All `54` S4 Rows):** Verified independently against `EvaluationGroundTruth.segment_estimands` to `atol=1e-12`:
  - `theta_plr_struct`, `theta_ape`, `theta_plr_obs`, `bias_vs_plr_struct`, and `bias_vs_plr_obs` match ground truth exactly across all 3 replications, 6 segments, and 3 estimators.
- **S3 MAE Reduction Arithmetic (Replication-Averaged Across 6 Segments):**
  - `M1_Naive_OLS` MAE $= 0.593307$
  - `M2_Adjusted_OLS` MAE $= 1.375070$
  - `M3_DoubleML_PLR` MAE $= 0.287809$
  - `M2 -> M3` reduction: `1.0873` absolute (**`79.07%`** relative MAE reduction).
  - `M1 -> M3` reduction: `0.3055` absolute (**`51.49%`** relative MAE reduction).

---

## 3. Preserved Stage 2A Version-Controlled Artifacts (`results/stage2a_dev/`)

Compact, non-dataset artifacts preserved under version control:
- `results/stage2a_dev/dev_results.csv` (`216` rows; all estimator fits, CIs, biases, coverage, timings, memory)
- `results/stage2a_dev/dev_summary.json` (aggregated metrics & replication runtimes)
- `results/stage2a_dev/split_manifests.json` (`72` SHA-256 split manifest hashes across `(S1..S4, R=0..2, seg=1..6)`)
- `results/stage2a_dev/config_snapshot.json` (exact `dgp_dev.yaml` + `estimators.yaml` snapshot)
