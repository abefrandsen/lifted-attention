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
**Stage 1 (Synthetic, CPU):** 27 FLOPs-matched runs logged across `smooth_agg`, `threshold_agg`, and `copy_and_agg` (9 variants each, 500 steps, seed 0; [[ana_20261201_6c8761e2]]).
1. On `smooth_agg`, FlashAttention-native `Lifted-Neural(M=4)` (MSE `0.0664`) and `Lifted-Cheb(d=2)` (`0.0823`) beat both `PostAggGated` (`0.1930`) and exact `PreAgg-SiLU` (`0.0916`).
2. `GatedV-SiLU` (`SiLU(v_i)` before SDPA, 0 extra params) wins `smooth_agg` (`0.0527`) and `threshold_agg` (`0.0020`), **but regresses below `VanillaMHA` on copying-sensitive `copy_and_agg`** (`0.5645` vs. `0.5564`).
3. Residual variants (`ResGatedV-SiLU` `0.5552`, `Lifted-Cheb(d=2)` `0.5427`, `PostAggGated` `0.5409`) preserve signed linear copying on `copy_and_agg`, with `Lifted-Cheb(d=2)` the strongest all-rounder on Stage 1.

**Stage 2 (FineWeb-Edu LM, NVIDIA L4 GPU):** All 8 FLOPs-matched RoPE variants completed at 5,000 steps (327.7M tokens, `seq_len=512`, ~77–79M params, bf16, `torch.compile`; [[ana_20261203_3d1a55a2]]).
1. **`PostAggGated` wins outright** (`val_loss=3.9444`, PPL `51.65`, **-0.0081 nats vs. `VanillaMHA`** `3.9526`) using fewer params (`78.1M` vs. `78.8M`) and fewer FLOPs/tok (`113.6M` vs. `114.5M`), at **91.8% of Vanilla throughput** (`60.2k` vs. `65.6k tok/s`).
2. **Pre-aggregation & lifting do not beat `PostAggGated` at `seq_len=512`:** `Lifted-Cheb(d=2)` (`3.9526`, `57.7k tok/s`), `Lifted-Neural(M=4)` (`3.9538`, `58.7k tok/s`), `PreAgg-SiLU` (`3.9534`, `24.7k tok/s`), and `PreAgg-ReLU` (`3.9534`, `25.1k tok/s`) all finish essentially tied with `VanillaMHA` (`3.9526`), though FlashAttention-native lifting delivers **2.3–2.4× higher GPU throughput** than exact $O(N^2 R)$ `PreAgg-*` (and `Lifted-Neural(M=4)` led early at steps 800–1,400).
3. **Destructive `GatedV-SiLU` regresses on real LM** (`3.9719`, `+0.0193` nats, peaking at `+0.073` around step 1,200), directly validating Stage 1's `copy_and_agg` prediction; `ResGatedV-SiLU` (`3.9546`) restores copying with zero net gain over `VanillaMHA`.
4. **Learned $\gamma$ stays balanced (~0.50):** Across `PostAggGated`, `PreAgg-SiLU`, and `PreAgg-ReLU`, $\gamma$ stayed tightly clustered around `0.501–0.504` (std `0.014–0.016`, range `0.464–0.574`) with active `t3` norms (`1.56–2.08`).
5. **`value_source` ablation (`key` vs. `value` vs. `input`; [[ana_20261203_243a43ba]]):** Across both `PostAggGated` (`key` `3.9444`, `value` `3.9445`, `input` `3.9460`) and `Lifted-Cheb(d=2)` (`key` `3.9526`, `value` `3.9525`, `input` `3.9540`), zero-extra-KV-cache `key` and `value` match within `0.0001` nats and slightly beat `input` — ruling out a $k_i$ routing/payload bottleneck at `rank=8, head_dim=64` and establishing `value_source="key"` as optimal.

## Open Questions
- Does `PostAggGated`'s `-0.0081` nat gain over `VanillaMHA` hold across multiple seeds, tuned LR, and larger model/token scales — and does scaling `PostAggGated` rank (`rank=16, 32`) push the win further?
- At longer sequence lengths (`seq_len=2048–4096`, where attention is more diffuse), do higher-moment `Lifted-*` or exact `PreAgg-*` surpass `PostAggGated`?
- Why did `Lifted-Neural(M=4)` surge to `-0.015` nats ahead of `VanillaMHA` at step 1,000 before giving back its lead — FFN capacity (`d_ff=1408` vs. `1472`), optimization/LR, or regularization?
- On Stage 1 synthetics, does multi-seed confirmation and a high-rank non-separable pairwise task cleanly separate `PreAgg-*` from `GatedV-SiLU`?
