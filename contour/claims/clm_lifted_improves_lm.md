---
title: Lifted-Attention lowers validation loss on small-scale language modeling at matched parameters and FLOPs vs. Vanilla MHA and Post-Agg Query-Gating
status: active
verification: draft
goals:
  - "[[goal_lifted_attention]]"
---

## Hypothesis & Mechanism
Natural language modeling requires both diffuse context aggregation and conditional feature extraction from attended tokens. Providing query-adaptive nonlinear value lifting on top of standard $v_i$ should improve next-token prediction per FLOP once trained on a real LM corpus.

## Evidence Synthesis
- **Holds:** Not yet tested (dataset selection and GPU VM runs pending).
- **Breaks:** Not yet tested.
- **Untested / Caveats:** Must verify gains are not due to extra parameters, extra FLOPs, or hyperparameter sensitivity (LR / weight decay).
