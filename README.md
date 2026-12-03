# LAttenT — Lifted-Attention Transformer

Exploring **query-adaptive nonlinear value attention** in Transformers, comparing FlashAttention-native separable feature-map lifting against exact $O(N^2 R)$ pre-aggregation and FLOPs/parameter-matched baselines. This project also serves as a stress test for [contour](https://github.com/abefrandsen/contour) (framework and helper tools for empirical ML research) and [confluence](https://github.com/abefrandsen/confluence) (configuration system for building PyTorch models).

## Headline Findings

> Full evidence-grounded synthesis (39 runs, 3 tracked analyses, 3 `agent_audited` claims): **[Stage 2 Research Report](docs/reports/stage2/report.md)**.

1. **Query-adaptive value gating (`PostAggGated`) wins on FineWeb-Edu LM:** Across an 8-variant FLOPs-matched RoPE LM sweep (5,000 steps = 327.7M tokens, `seq_len=512`, ~78M total / ~26.5M non-embedding params, bf16 on NVIDIA L4), `PostAggGated` reaches **`val_loss = 3.9444` (PPL `51.65`)** — beating `VanillaMHA` (`3.9526`, PPL `52.07`) by **`-0.0081` nats** using slightly fewer params and FLOPs at **91.8% of Vanilla throughput** (`60.2k` vs. `65.6k tok/s`). A 2×3 `value_source` ablation (`key` / `value` / `input`) confirms `PostAggGated` wins across all three modes (`3.9444` / `3.9445` / `3.9460`), with zero-extra-KV-cache `key` and `value` matching within `0.0001` nats and slightly beating `input` (same pattern on `Lifted-Cheb(d=2)`: `3.9526` / `3.9525` / `3.9540`).
2. **Pre-aggregation & feature-map lifting do not beat `PostAggGated` at `seq_len=512`:** Neither FlashAttention-native lifting (`Lifted-Cheb(d=2)`: `3.9526`, `Lifted-Neural(M=4)`: `3.9538`) nor exact $O(N^2 R)$ pre-aggregation (`PreAgg-SiLU`/`PreAgg-ReLU`: `3.9534`) beat `PostAggGated` at 5,000 steps, though `Lifted-Neural(M=4)` briefly led early (steps 800–1,400, `-0.015` nats vs. `VanillaMHA`).
3. **FlashAttention-2 throughput parity validated:** Packing lifted features into $[v_i, \psi(b_i)]$ with `pad_qk_for_flash=True` runs natively on `FLASH_ATTENTION` at **57.7k–58.7k tok/s** — **2.3–2.4× faster** than exact $O(N^2 R)$ `PreAgg-*` (`24.7k–25.1k tok/s`) while matching its LM loss and matching/beating it on Stage 1 synthetic benchmarks (`smooth_agg`, `threshold_agg`, `copy_and_agg`).
4. **Destructive nonlinearity on $V$ (`GatedV-SiLU`) hurts real LM:** Applying `SiLU(v_i)` without a linear residual regresses by **`+0.0193` nats** (`3.9719`, peaking at `+0.073` around step 1,200 when copying/induction circuits form), directly confirming Stage 1's `copy_and_agg` prediction. Adding a linear residual (`ResGatedV-SiLU`, `3.9546`) restores copying with zero net gain over `VanillaMHA`.

| Variant | `d_ff` | Params | FLOPs/tok | Val Loss | Val PPL | Δ vs Vanilla | tok/s (L4) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`PostAggGated`** | **1472** | **78.1M** | **113.6M** | **3.9444** | **51.65** | **`-0.0081`** | **60,205** |
| `Lifted-Cheb(d=2)` | 1472 | 78.1M | 114.1M | 3.9526 | 52.07 | `0.0000` | 57,684 |
| `VanillaMHA` | 1536 | 78.8M | 114.5M | 3.9526 | 52.07 | `0.0000` | 65,560 |
| `PreAgg-SiLU` | 1408 | 77.3M | 113.6M | 3.9534 | 52.11 | `+0.0008` | 24,710 |
| `PreAgg-ReLU` | 1408 | 77.3M | 113.6M | 3.9534 | 52.11 | `+0.0008` | 25,123 |
| `Lifted-Neural(M=4)` | 1408 | 77.3M | 113.7M | 3.9538 | 52.13 | `+0.0012` | 58,741 |
| `ResGatedV-SiLU` | 1472 | 78.0M | 112.9M | 3.9546 | 52.17 | `+0.0020` | 64,508 |
| `GatedV-SiLU` | 1472 | 78.0M | 112.9M | 3.9719 | 53.08 | `+0.0193` | 65,047 |

![Stage 2 FineWeb-Edu LM: Δ Validation Loss vs. VanillaMHA](docs/reports/stage2/assets/lm_delta_val_curves.svg)

![Stage 2 FineWeb-Edu LM: Quality vs. Throughput Pareto Frontier](docs/reports/stage2/assets/lm_quality_vs_throughput.svg)

## Core Idea & Motivation

In standard scaled dot-product attention, $o_j = \sum_i \alpha_{ji} v_i$, the routing weights $\alpha_{ji}$ adapt to each $(q_j, k_i)$ pair, but the payload $v_i$ depends only on position $i$. A purely multilinear (CP low-rank) $(q_j, k_i) \mapsto v_{j,i}$ factors straight out of $\sum_i \alpha_{ji}$ and reduces to post-aggregation query gating.

To obtain genuine pairwise value adaptivity, we place a nonlinearity $\phi$ **inside** the attention sum over a unified bilinear-affine interaction $\mathrm{int}(a_j, b_i) = \gamma \odot (a_j \odot b_i) + (1 - \gamma) \odot (a_j + b_i) + c$:

$$o_j = \sum_{i=1}^N \alpha_{ji} v_i + T_3 \sum_{i=1}^N \alpha_{ji}\,\phi\big(\mathrm{int}(a_j, b_i)\big)$$

To recover standard Tensor-Core **FlashAttention** without materializing an $O(N^2 R)$ tensor, **LAttenT** approximates $\phi(\mathrm{int}(a, b)) \approx \langle \xi(a), \psi(b) \rangle$ using a finite-rank separable feature map (Polynomial, Chebyshev, Fourier, or learned Neural feature maps), concatenating $[v_i, \psi(b_i)]$ into a single `scaled_dot_product_attention` call. See [docs/motivation.md](docs/motivation.md) for the full derivation.

**Systems notes:**
- **FlashAttention-2 compatibility (`pad_qk_for_flash=True`):** Because FlashAttention-2 requires $d_{qk} = d_v$ (and multiple-of-8 head dims), `BaseAttention._sdpa` automatically zero-pads $q, k$ to match the expanded $[v_i, \psi(b_i)]$ width while preserving exact $1/\sqrt{d_{\mathrm{head}}}$ scaling — avoiding silent fallbacks to slower SDPA backends on Ampere/Blackwell GPUs.
- **Zero extra KV-cache footprint at inference:** With the default `value_source="key"`, $\psi(b_i) = \psi(T_2 k_i)$ is a pure function of the already-cached key $k_i$ and can be recomputed on-the-fly during decoding without expanding the KV cache.

### Controlled Comparison Ladder

All variants share a single Confluence `DictModule` config and are automatically matched on analytical forward FLOPs/token (or parameter count) by solving `d_ff`:

| Variant | Value Pathway | FlashAttention-Native? |
|---|---|---|
| `VanillaMHA` | $\sum_i \alpha_{ji} v_i$ | Yes |
| `GatedVMHA` | $\sum_i \alpha_{ji} \mathrm{SiLU}(v_i)$ | Yes |
| `ResGatedVMHA` | $\sum_i \alpha_{ji} (v_i + \beta \mathrm{SiLU}(v_i))$ | Yes |
| `PostAggGatedAttention` | $\sum_i \alpha_{ji} v_i + T_3 \phi(\mathrm{int}(a_j, \bar{b}_j))$ | Yes (`[v, b]`) |
| `LiftedValueAttention` | $\sum_i \alpha_{ji} v_i + T_3 \langle \xi(a_j), \sum_i \alpha_{ji} \psi(b_i) \rangle$ | Yes (`[v, psi(b)]`) |
| `PreAggNonlinearAttention` | $\sum_i \alpha_{ji} v_i + T_3 \sum_i \alpha_{ji} \phi(\mathrm{int}(a_j, b_i))$ | No ($O(N^2 R)$ oracle) |

## Project Layout

- `src/lifted_attention/lifting.py` — `UnifiedBilinearAffine` and separable liftings (`PolynomialLifting`, `ChebyshevLifting`, `FourierLifting`, `NeuralFeatureLifting`).
- `src/lifted_attention/attention.py` — All attention variants with optional RoPE (applied to routing $q, k$, while value factors $a_j, b_i$ are projected pre-RoPE).
- `src/lifted_attention/transformer.py` — Confluence-registered `TokenPosEmbedding`, `ContinuousPosEmbedding`, `SwiGLUFFN`, `GELUFFN`, `TransformerStack`, and `LMHead`.
- `src/lifted_attention/flops.py` & `experiment.py` — Analytical FLOPs/param counter, `solve_matched_d_ff`, and `DictModule` $\to$ `contour.Run` bridge.
- `src/lifted_attention/synthetic.py` & `train_synth.py` — Stage 1 CPU-friendly synthetic regression benchmarks (`smooth_agg`, `threshold_agg`, `copy_and_agg`).
- `src/lifted_attention/data_lm.py` & `train_lm.py` — Stage 2 FineWeb-Edu streaming pre-tokenization (`uint16` memmap) and GPU LM training harness.
- `configs/` — Base Confluence YAMLs (`synth_base.yaml`, `lm_base.yaml`, `model_base.yaml`).
- `contour/` — Versioned research state (goals, claims, runs, analyses).
- `docs/reports/stage2/report.md` — Evidence-grounded Contour research report covering Stage 1 synthetic sweeps and Stage 2 FineWeb-Edu LM results (see [Stage 2 Research Report](docs/reports/stage2/report.md)).

## Execution

### 1. Setup & Verification

```bash
uv sync                 # CPU / synthetic environment
uv sync --extra lm      # Adds datasets, tiktoken, numpy for FineWeb-Edu LM runs

uv run pytest
uv run contour check --strict
uv run contour brief
```

### 2. Stage 1 — CPU Synthetic Benchmarks

Runs all 9 FLOPs-matched variants on multi-coordinate regression tasks (`smooth_agg`, `threshold_agg`, or `copy_and_agg`):

```bash
uv run python -m lifted_attention.train_synth \
  --task smooth_agg --steps 500 --batch-size 128 --match-by flops
```

Pass `--log-contour --motivated-by clm_preagg_beats_postagg_synthetic clm_lifting_matches_preagg` to record runs directly in `contour/`.

### 3. Stage 2 — GPU Language Modeling (FineWeb-Edu)

```bash
# Stream and pre-tokenize a 500M-token FineWeb-Edu slice (~1 GB on disk)
uv run python -m lifted_attention.data_lm \
  --out-dir data/fineweb_edu_500m \
  --train-tokens 500000000 --val-tokens 5000000

# Run the FLOPs-matched RoPE LM comparison suite on GPU (~78M total / ~26.5M non-embedding params, seq_len=512)
uv run python -m lifted_attention.train_lm \
  --data-dir data/fineweb_edu_500m \
  --steps 5000 --batch-size 32 --grad-accum-steps 4 --seq-len 512 \
  --device cuda --precision bf16 --compile \
  --checkpoint-dir checkpoints/fineweb_500m \
  --log-contour --motivated-by clm_lifted_improves_lm
```

Use `--variants VanillaMHA GatedV-SiLU ResGatedV-SiLU Lifted-Cheb(d=2) PreAgg-ReLU` to run a subset of the ladder.
