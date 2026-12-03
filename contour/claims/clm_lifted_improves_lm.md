---
title: Lifted-Attention lowers validation loss on small-scale language modeling at
  matched parameters and FLOPs vs. Vanilla MHA and Post-Agg Query-Gating
status: active
verification: agent_audited
goals:
- '[[goal_lifted_attention]]'
supports: []
contradicts:
- '[[run_20261202_a4c083a4]]'
- '[[run_20261202_b4d70b63]]'
- '[[run_20261203_92ac2a47]]'
- '[[run_20261203_58d14520]]'
- '[[run_20261203_0df14740]]'
qualifies:
- '[[ana_20261203_3d1a55a2]]'
audit_note: 'Audited all 8 Stage 2 FineWeb-Edu LM runs, checkpoints, and ana_20261203_3d1a55a2:
  accurately records refutation of Lifted/PreAgg > PostAgg at seq_len=512, PostAggGated
  -0.0081 nat win, and FlashAttention 2.3-2.4x speedup.'
verified_hash: 66c70248
---

## Hypothesis & Mechanism
Natural language modeling requires both diffuse context aggregation and conditional feature extraction from attended tokens. Providing query-adaptive nonlinear value lifting on top of standard $v_i$ should improve next-token prediction per FLOP once trained on a real LM corpus.

## Evidence Synthesis
Full 8-variant FLOPs-matched FineWeb-Edu LM sweep (5,000 steps = 327.7M tokens, `seq_len=512`, ~77–79M params, bf16, `torch.compile`, NVIDIA L4, commit `64065b2`) summarized in [[ana_20261203_3d1a55a2]]:
- **Holds (narrowly — query-adaptive values beat VanillaMHA, and lifting matches Pre-Agg at 2.3–2.4× speed):** Query-adaptive value gating via `PostAggGated` ([[run_20261202_a4c083a4]], `val_loss=3.9444`, PPL `51.65`) beats `VanillaMHA` ([[run_20261202_1d255709]], `3.9526`, PPL `52.07`) by `-0.0081` nats (`-0.42` PPL) despite fewer params (`78.1M` vs. `78.8M`) and fewer FLOPs/tok (`113.6M` vs. `114.5M`), at 91.8% Vanilla throughput (`60.2k` vs. `65.6k tok/s`). FlashAttention-native `Lifted-Cheb(d=2)` (`3.9526`, `57.7k tok/s`) and `Lifted-Neural(M=4)` (`3.9538`, `58.7k tok/s`) match exact `PreAgg-SiLU`/`PreAgg-ReLU` (`3.9534`) at **2.3–2.4× higher GPU throughput** (`57.7k–58.7k` vs. `24.7k–25.1k tok/s`), and `Lifted-Neural(M=4)` briefly led the entire ladder early (steps 800–1,400, `-0.0150` nats vs. `VanillaMHA` at step 1,000). Additionally, `GatedV-SiLU` ([[run_20261202_5cdc9ca4]], `3.9719`, `+0.0193`) regresses on real LM just as on Stage 1's `copy_and_agg`, while `ResGatedV-SiLU` ([[run_20261202_41b58a38]], `3.9546`) restores copying without improving over `VanillaMHA`.
- **Breaks (core Lifted/Pre-Agg > PostAgg claim refuted at `seq_len=512`):** Neither FlashAttention-native lifting (`Lifted-Cheb(d=2)` [[run_20261202_b4d70b63]] `3.9526`, `Lifted-Neural(M=4)` [[run_20261203_92ac2a47]] `3.9538`) nor exact $O(N^2 R)$ pre-aggregation (`PreAgg-SiLU` [[run_20261203_58d14520]] `3.9534`, `PreAgg-ReLU` [[run_20261203_0df14740]] `3.9534`) beat `PostAggGated` (`3.9444`) or `VanillaMHA` (`3.9526`) at 5,000 steps. Checkpoint diagnostics confirm the adaptive branches were actively trained (`t3` L2 norm `1.56–2.08` mean) and learned $\gamma$ remained near `0.50` (`0.501–0.504`, std `0.014–0.016`), so the gap is not due to dead branches; rather, first-moment `PostAggGated` captures the query-adaptive value gain at lower SDPA channel cost (retaining `d_ff=1472` vs. `1408` for `Lifted-Neural`/`PreAgg-*`).
- **Untested / Caveats:** Single seed (`seed=0`), shared LR (`6e-4`), short context (`seq_len=512`), `rank=8`, and `value_source="key"`. Still untested whether longer contexts (`seq_len=2048–4096`, where attention is more diffuse), larger scale, `value_source="value"`, or multi-seed/LR sweeps separate `Lifted-*`/`PreAgg-*` from `PostAggGated`.
