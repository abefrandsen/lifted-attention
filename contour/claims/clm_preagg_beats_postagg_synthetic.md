---
title: Pre-Agg pairwise nonlinear value attention outperforms FLOPs- and param-matched
  Vanilla MHA and Post-Agg Query-Gating on multi-key conditional value extraction
status: active
verification: agent_audited
goals:
- '[[goal_lifted_attention]]'
supports:
- '[[run_20261201_775b70cf]]'
- '[[run_20261201_8321096e]]'
contradicts: []
qualifies:
- '[[ana_20261201_6c8761e2]]'
audit_note: 'Audited all linked Stage 1 runs and ana_20261201_6c8761e2: metrics, Holds/Breaks
  (including GatedV-SiLU and copy_and_agg caveats), and single-seed limitations match
  recorded evidence.'
verified_hash: dcfddc1f
---

## Hypothesis & Mechanism
In Post-Agg Query-Gating, the nonlinearity $\phi$ sits outside $\sum_i \alpha_{ji}$, so the query only sees the first moment $\bar{b}_j = \sum_i \alpha_{ji} b_i$. When a query attends broadly over multiple keys and must aggregate a nonlinear function of each $(q_j, k_i)$ pair, moving $\phi$ inside $\sum_i \alpha_{ji}$ (Pre-Agg) strictly increases expressivity even with identical parameters.

## Evidence Synthesis
Full 27-run sweep matrix summarized in [[ana_20261201_6c8761e2]] (commit `c17e4ac`):
- **Holds:** On FLOPs-matched `smooth_agg` (500 steps, seed 0), `PreAgg-SiLU` ([[run_20261201_775b70cf]], $R^2=0.979$, MSE `0.0916`) cuts validation MSE by 53% vs. `PostAggGated` (`0.1930`) and by 57% vs. `VanillaMHA` (`0.2112`). On `threshold_agg`, `PreAgg-SiLU` ([[run_20261201_8321096e]], MSE `0.0031`) slightly improves over `VanillaMHA` (`0.0034`) and `PostAggGated` (`0.0035`).
- **Breaks:** On multi-group `copy_and_agg` at 500 steps, `PostAggGated` ($R^2=0.901$, MSE `0.5409`) slightly edges out `PreAgg-SiLU` ($R^2=0.898$, MSE `0.5563`). Moreover, on `smooth_agg` and `threshold_agg`, the simpler query-independent `GatedV-SiLU` baseline (`0.0527` and `0.0020`) beats `PreAgg-SiLU` because `SiLU(v_i)` + SwiGLU FFN acts as a full-width separable lifting; however, on copying-sensitive `copy_and_agg`, `GatedV-SiLU` regresses below `VanillaMHA` (`0.5645` vs. `0.5564`) while `ResGatedV-SiLU` (`0.5552`) and `Lifted-Cheb(d=2)` (`0.5427`) preserve linear copying.
- **Untested / Caveats:** Single seed (seed 0) and 500 steps; needs multi-seed confirmation, longer training on `copy_and_agg`, and a truly high-rank non-separable pairwise task where `d_model` bottlenecks `GatedV-SiLU`.
