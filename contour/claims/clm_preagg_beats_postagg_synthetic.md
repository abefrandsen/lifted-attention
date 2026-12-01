---
title: Pre-Agg pairwise nonlinear value attention outperforms FLOPs- and param-matched
  Vanilla MHA and Post-Agg Query-Gating on multi-key conditional value extraction
status: active
verification: draft
goals:
- '[[goal_lifted_attention]]'
---

## Hypothesis & Mechanism
In Post-Agg Query-Gating, the nonlinearity $\phi$ sits outside $\sum_i \alpha_{ji}$, so the query only sees the first moment $\bar{b}_j = \sum_i \alpha_{ji} b_i$. When a query attends broadly over multiple keys and must aggregate a nonlinear function of each $(q_j, k_i)$ pair, moving $\phi$ inside $\sum_i \alpha_{ji}$ (Pre-Agg) strictly increases expressivity even with identical parameters.

## Evidence Synthesis
- **Holds:** Pending committed Stage 1 synthetic sweep.
- **Breaks:** Pending.
- **Untested / Caveats:** Needs both parameter-matched and FLOPs-matched controls across multiple seeds and attention-entropy regimes.
