---
title: FlashAttention-native separable feature-map lifting (M <= 4) recovers >=90%
  of Pre-Agg's gain on smooth pairwise tasks at Vanilla-class throughput
status: active
verification: draft
goals:
- '[[goal_lifted_attention]]'
---

## Hypothesis & Mechanism
Smooth bivariate interactions $\phi(\text{int}(a, b))$ have rapidly decaying singular values in their Hilbert-Schmidt expansion $\sum_m \xi_m(a)\psi_m(b)$. Packing a small feature-map dictionary $\psi(b_i)$ ($M \le 4$) into $V$ recovers almost all of Pre-Agg's pairwise nonlinearity inside standard Tensor-Core FlashAttention, whereas sharp threshold interactions (high numerical rank) should still favor exact $O(N^2 R)$ Pre-Agg.

## Evidence Synthesis
- **Holds:** Pending committed Stage 1 synthetic sweep.
- **Breaks:** Pending.
- **Untested / Caveats:** Wall-clock throughput parity must still be measured on GPU with FlashAttention-2/3 across sequence lengths $N \in [128, 4096]$.
