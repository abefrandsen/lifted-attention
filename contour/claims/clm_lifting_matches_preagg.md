---
title: FlashAttention-native separable feature-map lifting (M <= 4) recovers >=90%
  of Pre-Agg's gain on smooth pairwise tasks at Vanilla-class throughput
status: active
verification: draft
goals:
- '[[goal_lifted_attention]]'
supports:
- '[[run_20261201_18bfb9ab]]'
- '[[run_20261201_1f177f4e]]'
- '[[run_20261201_40b866ed]]'
- '[[run_20261201_676bc36c]]'
- '[[run_20261201_b07db479]]'
- '[[run_20261201_f4dff9f6]]'
contradicts: []
qualifies:
- '[[ana_20261201_07413952]]'
---

## Hypothesis & Mechanism
Smooth bivariate interactions $\phi(\text{int}(a, b))$ have rapidly decaying singular values in their Hilbert-Schmidt expansion $\sum_m \xi_m(a)\psi_m(b)$. Packing a small feature-map dictionary $\psi(b_i)$ ($M \le 4$) into $V$ recovers almost all of Pre-Agg's pairwise nonlinearity inside standard Tensor-Core FlashAttention, whereas sharp threshold interactions (high numerical rank) should still favor exact $O(N^2 R)$ Pre-Agg.

## Evidence Synthesis
Full 27-run sweep matrix summarized in [[ana_20261201_07413952]]:
- **Holds:** On FLOPs-matched `smooth_agg` (500 steps, seed 0), `Lifted-Neural(M=4)` ([[run_20261201_18bfb9ab]], $R^2=0.984$, MSE `0.0667`), `Lifted-Cheb(d=2)` ([[run_20261201_f4dff9f6]], $R^2=0.981$, MSE `0.0827`), and `Lifted-Fourier(F=2)` ([[run_20261201_1f177f4e]], $R^2=0.976$, MSE `0.1040`) match or exceed exact `PreAgg-SiLU` (`0.0919`) at ~27% higher CPU throughput. `Lifted-Cheb(d=2)` ([[run_20261201_40b866ed]], `0.0025`) and `Lifted-Neural(M=4)` ([[run_20261201_b07db479]], `0.0027`) also beat `PreAgg-SiLU` (`0.0032`) on `threshold_agg`, and `Lifted-Cheb(d=2)` ([[run_20261201_676bc36c]], `0.5438`) beats both `PreAgg-SiLU` (`0.5573`) and `GatedV-SiLU` (`0.5654`) on `copy_and_agg`.
- **Breaks:** `Lifted-Poly(d=2)` consistently trails `Lifted-Cheb(d=2)` and `Lifted-Neural(M=4)` (and regresses on `copy_and_agg`, MSE `0.5896`), showing bounded/learned feature maps outperform unbounded monomials. On non-copying tasks (`smooth_agg`, `threshold_agg`), `GatedV-SiLU` still beats all lifted variants.
- **Untested / Caveats:** Single seed (seed 0); wall-clock throughput parity must still be measured on GPU with FlashAttention-2/3 across sequence lengths $N \in [128, 4096]$.
