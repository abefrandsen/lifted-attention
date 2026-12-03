---
title: FlashAttention-native separable feature-map lifting (M <= 4) recovers >=90%
  of Pre-Agg's gain on smooth pairwise tasks at Vanilla-class throughput
status: active
verification: agent_audited
goals:
- '[[goal_lifted_attention]]'
supports:
- '[[run_20261201_50f8e0e7]]'
- '[[run_20261201_df3272aa]]'
- '[[run_20261201_6d2c78a8]]'
- '[[run_20261201_d8b3a486]]'
- '[[run_20261201_fc86b006]]'
- '[[run_20261201_a7d097f5]]'
contradicts: []
qualifies:
- '[[ana_20261201_6c8761e2]]'
audit_note: 'Audited all 6 linked Stage 1 runs and ana_20261201_6c8761e2: lifted MSE/R2
  vs PreAgg-SiLU, Lifted-Poly caveat, and throughput notes match recorded evidence.'
verified_hash: 66ff5356
---

## Hypothesis & Mechanism
Smooth bivariate interactions $\phi(\text{int}(a, b))$ have rapidly decaying singular values in their Hilbert-Schmidt expansion $\sum_m \xi_m(a)\psi_m(b)$. Packing a small feature-map dictionary $\psi(b_i)$ ($M \le 4$) into $V$ recovers almost all of Pre-Agg's pairwise nonlinearity inside standard Tensor-Core FlashAttention, whereas sharp threshold interactions (high numerical rank) should still favor exact $O(N^2 R)$ Pre-Agg.

## Evidence Synthesis
Full 27-run sweep matrix summarized in [[ana_20261201_6c8761e2]] (commit `c17e4ac`):
- **Holds:** On FLOPs-matched `smooth_agg` (500 steps, seed 0), `Lifted-Neural(M=4)` ([[run_20261201_50f8e0e7]], $R^2=0.984$, MSE `0.0664`), `Lifted-Cheb(d=2)` ([[run_20261201_df3272aa]], $R^2=0.981$, MSE `0.0823`), and `Lifted-Fourier(F=2)` ([[run_20261201_6d2c78a8]], $R^2=0.976$, MSE `0.1035`) match or exceed exact `PreAgg-SiLU` (`0.0916`) at higher CPU throughput. `Lifted-Cheb(d=2)` ([[run_20261201_d8b3a486]], `0.0024`) and `Lifted-Neural(M=4)` ([[run_20261201_fc86b006]], `0.0027`) also beat `PreAgg-SiLU` (`0.0031`) on `threshold_agg`, and `Lifted-Cheb(d=2)` ([[run_20261201_a7d097f5]], `0.5427`) beats both `PreAgg-SiLU` (`0.5563`) and `GatedV-SiLU` (`0.5645`) on `copy_and_agg`.
- **Breaks:** `Lifted-Poly(d=2)` consistently trails `Lifted-Cheb(d=2)` and `Lifted-Neural(M=4)` (and regresses on `copy_and_agg`, MSE `0.5887`), showing bounded/learned feature maps outperform unbounded monomials. On non-copying tasks (`smooth_agg`, `threshold_agg`), `GatedV-SiLU` still beats all lifted variants.
- **Untested / Caveats:** Single seed (seed 0); wall-clock throughput parity must still be measured on GPU with FlashAttention-2/3 across sequence lengths $N \in [128, 4096]$.
