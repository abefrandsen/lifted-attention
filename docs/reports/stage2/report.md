# Contour Research Report

## Integrity Banner
- **Claims:** 3 total (0 `human_verified`, 3 `agent_audited`, 0 `draft`)
- **Evidence hygiene (load-bearing):** 0 stale | 17 dirty | 17 exploratory | 0 check issue(s)
- **Warnings:**
  - Uncommitted code (`code.dirty: true`) on load-bearing evidence: run_20261201_50f8e0e7, run_20261201_6d2c78a8, run_20261201_775b70cf, run_20261201_8321096e, run_20261201_a7d097f5, run_20261201_d8b3a486, run_20261201_df3272aa, run_20261201_fc86b006, run_20261202_a4c083a4, run_20261202_b4d70b63, run_20261203_0df14740, run_20261203_448a9655, run_20261203_58d14520, run_20261203_92ac2a47, run_20261203_cdc24196, run_20261203_e784c904, run_20261203_f7ce51a6.
  - Exploratory load-bearing evidence included: run_20261201_50f8e0e7, run_20261201_6d2c78a8, run_20261201_775b70cf, run_20261201_8321096e, run_20261201_a7d097f5, run_20261201_d8b3a486, run_20261201_df3272aa, run_20261201_fc86b006, run_20261202_a4c083a4, run_20261202_b4d70b63, run_20261203_0df14740, run_20261203_448a9655, run_20261203_58d14520, run_20261203_92ac2a47, run_20261203_cdc24196, run_20261203_e784c904, run_20261203_f7ce51a6.

## Goal: LAttenT — Nonlinear Pairwise & Feature-Map Lifted Value Attention (`goal_lifted_attention` — active)
> Determine whether making Transformer value vectors nonlinearly adaptive to $(q_j, k_i)$ pairs—either via exact pre-aggregation $\sum_i \alpha_{ji}\phi(\text{int}(a_j, b_i))$ or FlashAttention-native separable feature-map lifting $\langle \xi(a_j), \sum_i \alpha_{ji}\psi(b_i)\rangle$—improves quality over **parameter- and FLOPs-matched** Vanilla MHA, GatedV (`SiLU(v_i)`), and Post-Aggregation Query-Gated Attention.

**Open Questions:**
- Does `PostAggGated`'s `-0.0081` nat gain over `VanillaMHA` hold across multiple seeds, tuned LR, and larger model/token scales — and does scaling `PostAggGated` rank (`rank=16, 32`) push the win further?
- At longer sequence lengths (`seq_len=2048–4096`, where attention is more diffuse), do higher-moment `Lifted-*` or exact `PreAgg-*` surpass `PostAggGated`?
- Why did `Lifted-Neural(M=4)` surge to `-0.015` nats ahead of `VanillaMHA` at step 1,000 before giving back its lead — FFN capacity (`d_ff=1408` vs. `1472`), optimization/LR, or regularization?
- On Stage 1 synthetics, does multi-seed confirmation and a high-rank non-separable pairwise task cleanly separate `PreAgg-*` from `GatedV-SiLU`?

## Claim: Lifted-Attention lowers validation loss on small-scale language modeling at matched parameters and FLOPs vs. Vanilla MHA and Post-Agg Query-Gating (`clm_lifted_improves_lm`)
**Status:** `active` | `agent_audited`
**Audit Note:** Audited all 12 Stage 2 FineWeb-Edu LM runs (8-variant ladder + 2x3 value_source ablation), checkpoints, ana_20261203_3d1a55a2, and ana_20261203_243a43ba.

**Hypothesis:** Natural language modeling requires both diffuse context aggregation and conditional feature extraction from attended tokens. Providing query-adaptive nonlinear value lifting on top of standard $v_i$ should improve next-token prediction per FLOP once trained on a real LM corpus.

**Evidence Synthesis & Caveats:**

![Stage 2 FineWeb-Edu LM: Δ Validation Loss vs. VanillaMHA](assets/lm_delta_val_curves.svg)

![Stage 2 FineWeb-Edu LM: Quality vs. Throughput Pareto Frontier](assets/lm_quality_vs_throughput.svg)

Full 8-variant FLOPs-matched FineWeb-Edu LM sweep (5,000 steps = 327.7M tokens, `seq_len=512`, ~77–79M params, bf16, `torch.compile`, NVIDIA L4, commit `64065b2`) summarized in [[ana_20261203_3d1a55a2]]:
- **Holds (narrowly — query-adaptive values beat VanillaMHA, and lifting matches Pre-Agg at 2.3–2.4× speed):** Query-adaptive value gating via `PostAggGated` ([[run_20261202_a4c083a4]], `val_loss=3.9444`, PPL `51.65`) beats `VanillaMHA` ([[run_20261202_1d255709]], `3.9526`, PPL `52.07`) by `-0.0081` nats (`-0.42` PPL) despite fewer params (`78.1M` vs. `78.8M`) and fewer FLOPs/tok (`113.6M` vs. `114.5M`), at 91.8% Vanilla throughput (`60.2k` vs. `65.6k tok/s`). FlashAttention-native `Lifted-Cheb(d=2)` (`3.9526`, `57.7k tok/s`) and `Lifted-Neural(M=4)` (`3.9538`, `58.7k tok/s`) match exact `PreAgg-SiLU`/`PreAgg-ReLU` (`3.9534`) at **2.3–2.4× higher GPU throughput** (`57.7k–58.7k` vs. `24.7k–25.1k tok/s`), and `Lifted-Neural(M=4)` briefly led the entire ladder early (steps 800–1,400, `-0.0150` nats vs. `VanillaMHA` at step 1,000). Additionally, `GatedV-SiLU` ([[run_20261202_5cdc9ca4]], `3.9719`, `+0.0193`) regresses on real LM just as on Stage 1's `copy_and_agg`, while `ResGatedV-SiLU` ([[run_20261202_41b58a38]], `3.9546`) restores copying without improving over `VanillaMHA`.
- **Breaks (core Lifted/Pre-Agg > PostAgg claim refuted at `seq_len=512` across all `value_source` modes):** Neither FlashAttention-native lifting (`Lifted-Cheb(d=2)` [[run_20261202_b4d70b63]] `3.9526`, `Lifted-Neural(M=4)` [[run_20261203_92ac2a47]] `3.9538`) nor exact $O(N^2 R)$ pre-aggregation (`PreAgg-SiLU` [[run_20261203_58d14520]] `3.9534`, `PreAgg-ReLU` [[run_20261203_0df14740]] `3.9534`) beat `PostAggGated` (`3.9444`) or `VanillaMHA` (`3.9526`) at 5,000 steps. Checkpoint diagnostics confirm the adaptive branches were actively trained (`t3` L2 norm `1.56–2.08` mean) and learned $\gamma$ remained near `0.50` (`0.501–0.504`, std `0.014–0.016`), so the gap is not due to dead branches; rather, first-moment `PostAggGated` captures the query-adaptive value gain at lower SDPA channel cost (retaining `d_ff=1472` vs. `1408` for `Lifted-Neural`/`PreAgg-*`). A follow-up 2×3 `value_source` ablation ([[ana_20261203_243a43ba]]) confirmed this is **not** a `k_i` bottleneck: zero-extra-cache `key` and `value` match within `0.0001` nats (`PostAggGated`: [[run_20261202_a4c083a4]] `3.9444` vs. [[run_20261203_448a9655]] `3.9445`; `Lifted-Cheb(d=2)`: [[run_20261202_b4d70b63]] `3.9526` vs. [[run_20261203_e784c904]] `3.9525`) and slightly outperform full-hidden-state `input` ([[run_20261203_f7ce51a6]] `3.9460` and [[run_20261203_cdc24196]] `3.9540`).
- **Untested / Caveats:** Single seed (`seed=0`), shared LR (`6e-4`), short context (`seq_len=512`), and `rank=8`. Still untested whether longer contexts (`seq_len=2048–4096`, where attention is more diffuse), larger scale, `PostAggGated` rank scaling (`rank=16, 32`), or multi-seed/LR sweeps separate `Lifted-*`/`PreAgg-*` from `PostAggGated`.

| Relation | ID | Type / Control | Outcome / Summary | GPU hr |
| :--- | :--- | :--- | :--- | :--- |
| `contradicts` | `run_20261202_a4c083a4` | run (`exploratory`) | sys/flops_per_tok: -8.489e+05 [marginal]; sys/params: -6.871e+05; sys/tok_per_sec: -5356 [regression]; train/loss: -0.00747; val/loss: -0.008148 [clear] (flags: code_dirty) | 1.511904 |
| `contradicts` | `run_20261202_b4d70b63` | run (`exploratory`) | sys/params=78099456.0, sys/flops_per_tok=114128896.0, train/loss=3.886631, val/loss=3.952557, sys/tok_per_sec=57683.835905 | 1.577971 |
| `contradicts` | `run_20261203_92ac2a47` | run (`exploratory`) | sys/flops_per_tok: -4.649e+05 [marginal]; sys/params: -7.542e+05; sys/tok_per_sec: +1057 [marginal]; train/loss: +0.002924; val/loss: +0.001252 [neutral] (flags: code_dirty) | 1.549572 |
| `contradicts` | `run_20261203_58d14520` | run (`exploratory`) | sys/flops_per_tok: -5.304e+05 [marginal]; sys/params: -7.9e+05; sys/tok_per_sec: -3.297e+04 [regression]; train/loss: +0.00062; val/loss: +0.0008 [neutral] (flags: code_dirty) | 3.683663 |
| `contradicts` | `run_20261203_0df14740` | run (`exploratory`) | sys/flops_per_tok: -5.304e+05 [marginal]; sys/params: -7.9e+05; sys/tok_per_sec: -3.256e+04 [regression]; train/loss: +0.001403; val/loss: +0.000851 [neutral] (flags: code_dirty) | 3.62312 |
| `contradicts` | `run_20261203_448a9655` | run (`exploratory`) | sys/params=78095872.0, sys/flops_per_tok=113601536.0, train/loss=3.880192, val/loss=3.944535, sys/tok_per_sec=60419.982786 | 1.506515 |
| `contradicts` | `run_20261203_e784c904` | run (`exploratory`) | sys/flops_per_tok: +5.274e+05 [neutral]; sys/params: +3584; sys/tok_per_sec: -2642 [neutral]; train/loss: +0.006605; val/loss: +0.007957 [regression] (flags: code_changed, code_dirty) | 1.57541 |
| `contradicts` | `run_20261203_f7ce51a6` | run (`exploratory`) | sys/params=78325248.0, sys/flops_per_tok=114060288.0, train/loss=3.88013, val/loss=3.946034, sys/tok_per_sec=60605.531057 | 1.501902 |
| `contradicts` | `run_20261203_cdc24196` | run (`exploratory`) | sys/flops_per_tok: +5.274e+05 [neutral]; sys/params: +3584; sys/tok_per_sec: -3085 [regression]; train/loss: +0.006926; val/loss: +0.007917 [regression] (flags: code_changed, code_dirty) | 1.582463 |
| `qualifies` | `ana_20261203_3d1a55a2` | analysis (`exploratory`) | Across all 8 FLOPs-matched FineWeb-Edu LM runs (5,000 steps, 327.7M tokens, seq_len=512, bf16, L4 GPU): | - |
| `qualifies` | `ana_20261203_243a43ba` | analysis (`exploratory`) | Across the 2x3 value_source ablation (PostAggGated and Lifted-Cheb(d=2) x key/value/input, 5,000 steps, 327.7M tok): | - |

## Claim: FlashAttention-native separable feature-map lifting (M <= 4) recovers >=90% of Pre-Agg's gain on smooth pairwise tasks at Vanilla-class throughput (`clm_lifting_matches_preagg`)
**Status:** `active` | `agent_audited`
**Audit Note:** Audited all 6 linked Stage 1 runs and ana_20261201_6c8761e2: lifted MSE/R2 vs PreAgg-SiLU, Lifted-Poly caveat, and throughput notes match recorded evidence.

**Hypothesis:** Smooth bivariate interactions $\phi(\text{int}(a, b))$ have rapidly decaying singular values in their Hilbert-Schmidt expansion $\sum_m \xi_m(a)\psi_m(b)$. Packing a small feature-map dictionary $\psi(b_i)$ ($M \le 4$) into $V$ recovers almost all of Pre-Agg's pairwise nonlinearity inside standard Tensor-Core FlashAttention, whereas sharp threshold interactions (high numerical rank) should still favor exact $O(N^2 R)$ Pre-Agg.

**Evidence Synthesis & Caveats:**
Full 27-run sweep matrix summarized in [[ana_20261201_6c8761e2]] (commit `c17e4ac`):
- **Holds:** On FLOPs-matched `smooth_agg` (500 steps, seed 0), `Lifted-Neural(M=4)` ([[run_20261201_50f8e0e7]], $R^2=0.984$, MSE `0.0664`), `Lifted-Cheb(d=2)` ([[run_20261201_df3272aa]], $R^2=0.981$, MSE `0.0823`), and `Lifted-Fourier(F=2)` ([[run_20261201_6d2c78a8]], $R^2=0.976$, MSE `0.1035`) match or exceed exact `PreAgg-SiLU` (`0.0916`) at higher CPU throughput. `Lifted-Cheb(d=2)` ([[run_20261201_d8b3a486]], `0.0024`) and `Lifted-Neural(M=4)` ([[run_20261201_fc86b006]], `0.0027`) also beat `PreAgg-SiLU` (`0.0031`) on `threshold_agg`, and `Lifted-Cheb(d=2)` ([[run_20261201_a7d097f5]], `0.5427`) beats both `PreAgg-SiLU` (`0.5563`) and `GatedV-SiLU` (`0.5645`) on `copy_and_agg`.
- **Breaks:** `Lifted-Poly(d=2)` consistently trails `Lifted-Cheb(d=2)` and `Lifted-Neural(M=4)` (and regresses on `copy_and_agg`, MSE `0.5887`), showing bounded/learned feature maps outperform unbounded monomials. On non-copying tasks (`smooth_agg`, `threshold_agg`), `GatedV-SiLU` still beats all lifted variants.
- **Untested / Caveats:** Single seed (seed 0); wall-clock throughput parity must still be measured on GPU with FlashAttention-2/3 across sequence lengths $N \in [128, 4096]$.

| Relation | ID | Type / Control | Outcome / Summary | GPU hr |
| :--- | :--- | :--- | :--- | :--- |
| `supports` | `run_20261201_50f8e0e7` | run (`exploratory`) | synth/r2: +0.03395 [clear]; sys/flops_per_tok: +1024 [neutral]; sys/params: -768; sys/tok_per_sec: -5.63e+04 [regression]; train/loss: -0.1565; val/loss: -0.1448 [clear] (flags: code_dirty) | 0.001761 |
| `supports` | `run_20261201_df3272aa` | run (`exploratory`) | synth/r2: +0.03021 [clear]; sys/flops_per_tok: +1920 [neutral]; sys/params: +288; sys/tok_per_sec: -5.545e+04 [regression]; train/loss: -0.1381; val/loss: -0.1288 [clear] (flags: code_dirty) | 0.001751 |
| `supports` | `run_20261201_6d2c78a8` | run (`exploratory`) | synth/r2: +0.02525 [clear]; sys/flops_per_tok: +512 [neutral]; sys/params: -1344; sys/tok_per_sec: -6.874e+04 [regression]; train/loss: -0.1186; val/loss: -0.1077 [clear] (flags: code_dirty) | 0.001966 |
| `supports` | `run_20261201_d8b3a486` | run (`exploratory`) | synth/r2: +0.003601 [marginal]; sys/flops_per_tok: +1920 [neutral]; sys/params: +288; sys/tok_per_sec: -6.41e+04 [regression]; train/loss: -0.001202; val/loss: -0.00099 [marginal] (flags: code_dirty) | 0.001738 |
| `supports` | `run_20261201_fc86b006` | run (`exploratory`) | synth/r2: +0.002675 [marginal]; sys/flops_per_tok: +1024 [neutral]; sys/params: -768; sys/tok_per_sec: -5.694e+04 [regression]; train/loss: -0.001029; val/loss: -0.000735 [marginal] (flags: code_dirty) | 0.001638 |
| `supports` | `run_20261201_a7d097f5` | run (`exploratory`) | synth/r2: +0.002505 [marginal]; sys/flops_per_tok: -128 [marginal]; sys/params: -1248; sys/tok_per_sec: -6.773e+04 [regression]; train/loss: -0.02934; val/loss: -0.0137 [clear] (flags: code_dirty) | 0.002395 |
| `qualifies` | `ana_20261201_6c8761e2` | analysis (`exploratory`) | Across 27 FLOPs-matched CPU runs (smooth_agg, threshold_agg, copy_and_agg x 9 variants, 500 steps, seed 0): | - |

## Claim: Pre-Agg pairwise nonlinear value attention outperforms FLOPs- and param-matched Vanilla MHA and Post-Agg Query-Gating on multi-key conditional value extraction (`clm_preagg_beats_postagg_synthetic`)
**Status:** `active` | `agent_audited`
**Audit Note:** Audited all linked Stage 1 runs and ana_20261201_6c8761e2: metrics, Holds/Breaks (including GatedV-SiLU and copy_and_agg caveats), and single-seed limitations match recorded evidence.

**Hypothesis:** In Post-Agg Query-Gating, the nonlinearity $\phi$ sits outside $\sum_i \alpha_{ji}$, so the query only sees the first moment $\bar{b}_j = \sum_i \alpha_{ji} b_i$. When a query attends broadly over multiple keys and must aggregate a nonlinear function of each $(q_j, k_i)$ pair, moving $\phi$ inside $\sum_i \alpha_{ji}$ (Pre-Agg) strictly increases expressivity even with identical parameters.

**Evidence Synthesis & Caveats:**
Full 27-run sweep matrix summarized in [[ana_20261201_6c8761e2]] (commit `c17e4ac`):
- **Holds:** On FLOPs-matched `smooth_agg` (500 steps, seed 0), `PreAgg-SiLU` ([[run_20261201_775b70cf]], $R^2=0.979$, MSE `0.0916`) cuts validation MSE by 53% vs. `PostAggGated` (`0.1930`) and by 57% vs. `VanillaMHA` (`0.2112`). On `threshold_agg`, `PreAgg-SiLU` ([[run_20261201_8321096e]], MSE `0.0031`) slightly improves over `VanillaMHA` (`0.0034`) and `PostAggGated` (`0.0035`).
- **Breaks:** On multi-group `copy_and_agg` at 500 steps, `PostAggGated` ($R^2=0.901$, MSE `0.5409`) slightly edges out `PreAgg-SiLU` ($R^2=0.898$, MSE `0.5563`). Moreover, on `smooth_agg` and `threshold_agg`, the simpler query-independent `GatedV-SiLU` baseline (`0.0527` and `0.0020`) beats `PreAgg-SiLU` because `SiLU(v_i)` + SwiGLU FFN acts as a full-width separable lifting; however, on copying-sensitive `copy_and_agg`, `GatedV-SiLU` regresses below `VanillaMHA` (`0.5645` vs. `0.5564`) while `ResGatedV-SiLU` (`0.5552`) and `Lifted-Cheb(d=2)` (`0.5427`) preserve linear copying.
- **Untested / Caveats:** Single seed (seed 0) and 500 steps; needs multi-seed confirmation, longer training on `copy_and_agg`, and a truly high-rank non-separable pairwise task where `d_model` bottlenecks `GatedV-SiLU`.

| Relation | ID | Type / Control | Outcome / Summary | GPU hr |
| :--- | :--- | :--- | :--- | :--- |
| `supports` | `run_20261201_775b70cf` | run (`exploratory`) | synth/r2: +0.02804 [clear]; sys/flops_per_tok: +0 [neutral]; sys/params: -1472; sys/tok_per_sec: -7.372e+04 [regression]; train/loss: -0.1322; val/loss: -0.1196 [clear] (flags: code_dirty) | 0.002054 |
| `supports` | `run_20261201_8321096e` | run (`exploratory`) | synth/r2: +0.001037 [marginal]; sys/flops_per_tok: +0 [neutral]; sys/params: -1472; sys/tok_per_sec: -8.427e+04 [regression]; train/loss: -0.000359; val/loss: -0.000285 [marginal] (flags: code_dirty) | 0.002069 |
| `qualifies` | `ana_20261201_6c8761e2` | analysis (`exploratory`) | Across 27 FLOPs-matched CPU runs (smooth_agg, threshold_agg, copy_and_agg x 9 variants, 500 steps, seed 0): | - |

## Provenance Appendix
- **Generated:** `2026-12-03T21:07:58.047245Z` | **Repo commit:** `abdc1af` (dirty=True)

| ID | Type | Status | Commit / Hash | Details |
| :--- | :--- | :--- | :--- | :--- |
| `clm_lifted_improves_lm` | claim | active | `3115160e` | verification=agent_audited |
| `clm_lifting_matches_preagg` | claim | active | `66ff5356` | verification=agent_audited |
| `clm_preagg_beats_postagg_synthetic` | claim | active | `dcfddc1f` | verification=agent_audited |
| `run_20261201_04c594e3` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_04c594e3.yaml, gpu_h=0.001707 |
| `run_20261201_058e910e` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_058e910e.yaml, gpu_h=0.001464 |
| `run_20261201_07628dae` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_07628dae.yaml, gpu_h=0.002647 |
| `run_20261201_07f64a2d` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_07f64a2d.yaml, gpu_h=0.001178 |
| `run_20261201_095b4e68` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_095b4e68.yaml, gpu_h=0.001623 |
| `run_20261201_0989e524` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_0989e524.yaml, gpu_h=0.001649 |
| `run_20261201_2c5cd500` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_2c5cd500.yaml, gpu_h=0.001978 |
| `run_20261201_32c78cd7` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_32c78cd7.yaml, gpu_h=0.00151 |
| `run_20261201_416d734f` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_416d734f.yaml, gpu_h=0.001164 |
| `run_20261201_50f8e0e7` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_50f8e0e7.yaml, gpu_h=0.001761 |
| `run_20261201_5318ade4` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_5318ade4.yaml, gpu_h=0.001262 |
| `run_20261201_6297c7b4` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_6297c7b4.yaml, gpu_h=0.001661 |
| `run_20261201_6d2c78a8` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_6d2c78a8.yaml, gpu_h=0.001966 |
| `run_20261201_775b70cf` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_775b70cf.yaml, gpu_h=0.002054 |
| `run_20261201_8321096e` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_8321096e.yaml, gpu_h=0.002069 |
| `run_20261201_8b89ec58` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_8b89ec58.yaml, gpu_h=0.001715 |
| `run_20261201_8f2c6da3` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_8f2c6da3.yaml, gpu_h=0.003849 |
| `run_20261201_8ffecea0` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_8ffecea0.yaml, gpu_h=0.002254 |
| `run_20261201_964169fa` | run | final | `c17e4ac` | config=runs/configs/run_20261201_964169fa.yaml, gpu_h=0.001207 |
| `run_20261201_a59884d2` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_a59884d2.yaml, gpu_h=0.001637 |
| `run_20261201_a7d097f5` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_a7d097f5.yaml, gpu_h=0.002395 |
| `run_20261201_ace56df8` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_ace56df8.yaml, gpu_h=0.001143 |
| `run_20261201_ad68ed12` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_ad68ed12.yaml, gpu_h=0.0019 |
| `run_20261201_d5430bf9` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_d5430bf9.yaml, gpu_h=0.002397 |
| `run_20261201_d8b3a486` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_d8b3a486.yaml, gpu_h=0.001738 |
| `run_20261201_df3272aa` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_df3272aa.yaml, gpu_h=0.001751 |
| `run_20261201_fc86b006` | run | final | `c17e4ac` (dirty) | config=runs/configs/run_20261201_fc86b006.yaml, gpu_h=0.001638 |
| `run_20261202_1d255709` | run | final | `64065b2` | config=runs/configs/run_20261202_1d255709.yaml, gpu_h=1.388394 |
| `run_20261202_41b58a38` | run | final | `64065b2` (dirty) | config=runs/configs/run_20261202_41b58a38.yaml, gpu_h=1.411039 |
| `run_20261202_5cdc9ca4` | run | final | `64065b2` (dirty) | config=runs/configs/run_20261202_5cdc9ca4.yaml, gpu_h=1.399352 |
| `run_20261202_a4c083a4` | run | final | `64065b2` (dirty) | config=runs/configs/run_20261202_a4c083a4.yaml, gpu_h=1.511904 |
| `run_20261202_b4d70b63` | run | final | `64065b2` (dirty) | config=runs/configs/run_20261202_b4d70b63.yaml, gpu_h=1.577971 |
| `run_20261203_0df14740` | run | final | `64065b2` (dirty) | config=runs/configs/run_20261203_0df14740.yaml, gpu_h=3.62312 |
| `run_20261203_448a9655` | run | final | `64065b2` (dirty) | config=runs/configs/run_20261203_448a9655.yaml, gpu_h=1.506515 |
| `run_20261203_58d14520` | run | final | `64065b2` (dirty) | config=runs/configs/run_20261203_58d14520.yaml, gpu_h=3.683663 |
| `run_20261203_92ac2a47` | run | final | `64065b2` (dirty) | config=runs/configs/run_20261203_92ac2a47.yaml, gpu_h=1.549572 |
| `run_20261203_cdc24196` | run | final | `abdc1af` (dirty) | config=runs/configs/run_20261203_cdc24196.yaml, gpu_h=1.582463 |
| `run_20261203_e784c904` | run | final | `567405e` (dirty) | config=runs/configs/run_20261203_e784c904.yaml, gpu_h=1.57541 |
| `run_20261203_f7ce51a6` | run | final | `0754156` (dirty) | config=runs/configs/run_20261203_f7ce51a6.yaml, gpu_h=1.501902 |
| `ana_20261201_6c8761e2` | analysis:analysis | final | `c17e4ac` (dirty) | script=scripts/summarize_synth_sweep.py (tracked, sha=c2f6cc2a18f7a7b0) |
| `ana_20261203_243a43ba` | analysis:analysis | final | `abdc1af` (dirty) | script=scripts/summarize_vsrc_ablation.py (untracked, sha=8b9ea646c521d37e) |
| `ana_20261203_3d1a55a2` | analysis:analysis | final | `64065b2` (dirty) | script=scripts/summarize_lm_sweep.py (untracked, sha=45acc4bbe0bacc84) |
