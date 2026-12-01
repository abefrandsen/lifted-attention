---
title: LAttenT — Nonlinear Pairwise & Feature-Map Lifted Value Attention
status: active
---

## Objective & Success Criteria
Determine whether making Transformer value vectors nonlinearly adaptive to $(q_j, k_i)$ pairs—either via exact pre-aggregation $\sum_i \alpha_{ji}\phi(\text{int}(a_j, b_i))$ or FlashAttention-native separable feature-map lifting $\langle \xi(a_j), \sum_i \alpha_{ji}\psi(b_i)\rangle$—improves quality over **parameter- and FLOPs-matched** Vanilla MHA, GatedV (`SiLU(v_i)`), and Post-Aggregation Query-Gated Attention.

Success criteria:
- Establish a clear synthetic benchmark separating Pre-Agg / Lifted Value Attention from Vanilla MHA, GatedV, and Post-Agg Query-Gating at matched FLOPs and parameters.
- Map the expressivity-vs-efficiency frontier between finite-rank FlashAttention-native lifting (Polynomial, Chebyshev, Fourier, Neural Feature Map) and exact $O(N^2 R)$ Pre-Agg.
- Validate whether gains transfer to small-scale language modeling at matched FLOPs and wall-clock throughput.

## Current Synthesis
27 FLOPs-matched CPU synthetic runs logged across `smooth_agg`, `threshold_agg`, and `copy_and_agg` (9 variants each, 500 steps, seed 0). Key findings:
1. On `smooth_agg`, FlashAttention-native `Lifted-Neural(M=4)` (MSE `0.0667`) and `Lifted-Cheb(d=2)` (`0.0827`) beat both `PostAggGated` (`0.1933`) and exact `PreAgg-SiLU` (`0.0919`).
2. `GatedV-SiLU` (`SiLU(v_i)` before SDPA, 0 extra params) wins both `smooth_agg` (`0.0530`) and `threshold_agg` (`0.0020`) because `SiLU(v_i)` + SwiGLU FFN acts as a full-width separable lifting, **but regresses below `VanillaMHA` on copying-sensitive `copy_and_agg`** (`0.5654` vs. `0.5577`).
3. Residual variants (`ResGatedV-SiLU` `0.5562`, `Lifted-Cheb(d=2)` `0.5438`, `PostAggGated` `0.5420`) preserve signed linear copying on `copy_and_agg`, with `Lifted-Cheb(d=2)` being the strongest all-rounder across all three tasks.

## Open Questions
- When attention weights are diffuse (high entropy), how large is the expressivity gap between Pre-Agg nonlinear values and Post-Agg Query-Gating / GatedV?
- How closely does low-degree FlashAttention-native lifting (Polynomial/Chebyshev/Fourier/Neural, $M \le 4$) match exact $O(N^2 R)$ Pre-Agg SiLU/ReLU across smooth vs. sharp/threshold tasks?
- Under the unified bilinear-affine interaction $\gamma(ab) + (1-\gamma)(a+b) + c$, do learned gates $\gamma$ specialize toward multiplicative, additive, or mixed interactions?
- Does using `value_source: key` bottleneck $k_i$ compared to `value_source: value` or `value_source: input`?
- Do synthetic advantages transfer to real language modeling at matched FLOPs and wall-clock throughput on GPU?
