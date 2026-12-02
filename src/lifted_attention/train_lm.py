"""GPU-ready (and CPU smoke-testable) FLOPs/param-matched LM training harness for FineWeb-Edu.

Usage examples:
    # 1. Prepare a 500M-token FineWeb-Edu slice (on GPU VM after `uv sync --extra lm`):
    uv run python -m lifted_attention.data_lm --out-dir data/fineweb_edu_500m

    # 2. Run the full FLOPs-matched LM comparison suite on GPU and log to Contour:
    uv run python -m lifted_attention.train_lm \\
        --data-dir data/fineweb_edu_500m \\
        --steps 5000 --batch-size 32 --grad-accum-steps 4 --seq-len 512 \\
        --device cuda --compile --log-contour \\
        --motivated-by clm_lifted_improves_lm

    # 3. Run a subset of variants:
    uv run python -m lifted_attention.train_lm \\
        --data-dir data/fineweb_edu_500m \\
        --variants VanillaMHA GatedV-SiLU ResGatedV-SiLU Lifted-Cheb(d=2) PreAgg-ReLU \\
        --steps 5000 --device cuda --log-contour
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from lifted_attention.data_lm import TokenBinDataset
from lifted_attention.experiment import build_model_and_config, open_contour_run
from lifted_attention.flops import ModelCost, solve_matched_d_ff
from lifted_attention.lifting import UnifiedBilinearAffine

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LM_YAML = REPO_ROOT / "configs" / "lm_base.yaml"
DEFAULT_CONTOUR_ROOT = REPO_ROOT / "contour"


@dataclass(frozen=True)
class LMTrainConfig:
    """Hyperparameters for autoregressive language model training."""

    seq_len: int = 512
    steps: int = 5000
    batch_size: int = 32
    grad_accum_steps: int = 4
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    warmup_steps: int = 200
    grad_clip: float = 1.0
    eval_interval: int = 250
    val_batches: int = 32
    log_interval: int = 50
    seed: int = 0
    device: str = "cuda"
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    compile_model: bool = False
    checkpoint_dir: str | None = None


@dataclass(frozen=True)
class LMTrainResult:
    """Summary metrics and metadata from one LM training run."""

    name: str
    d_ff: int
    cost: ModelCost
    final_train_loss: float
    final_val_loss: float
    best_val_loss: float
    final_val_ppl: float
    tok_per_sec: float
    elapsed_sec: float
    tokens_seen: int
    gamma_mean: float | None = None
    run_id: str | None = None


def _extract_gamma_mean(model: nn.Module) -> float | None:
    gammas: list[torch.Tensor] = []
    for mod in model.modules():
        if isinstance(mod, UnifiedBilinearAffine) and mod.gamma_logit is not None:
            gammas.append(torch.sigmoid(mod.gamma_logit.detach()).reshape(-1))
    if not gammas:
        return None
    return float(torch.cat(gammas).mean().item())


def _lr_multiplier(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


_DECAY_EXPLICIT_LEAF_NAMES = frozenset({"t1", "t2", "t3", "w_psi", "w_xi"})


def partition_weight_decay_params(
    model: nn.Module,
) -> tuple[list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]]]:
    """Partition trainable parameters into `(decay, no_decay)` lists.

    Only linear projection weight matrices (`nn.Linear.weight`) and explicit low-rank
    factor/lifting weight matrices (`t1`, `t2`, `t3`, `w_psi`, `w_xi`) receive weight
    decay. Gates (`gamma_logit`, `beta`), biases (`bias`, `b_psi`, `b_xi`, `query_bias`),
    basis/frequency scalars (`poly_weights`, `core`, `omega`, `phase`, `weights`),
    norms, and embeddings are excluded.
    """
    linear_weight_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, nn.Linear) and mod.weight.requires_grad:
            linear_weight_ids.add(id(mod.weight))

    decay: list[tuple[str, nn.Parameter]] = []
    no_decay: list[tuple[str, nn.Parameter]] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if id(p) in linear_weight_ids or leaf in _DECAY_EXPLICIT_LEAF_NAMES:
            decay.append((name, p))
        else:
            no_decay.append((name, p))
    return decay, no_decay


def _build_adamw(model: nn.Module, cfg: LMTrainConfig, device: torch.device) -> torch.optim.AdamW:
    """Configure AdamW with weight decay restricted to projection/factor weight matrices."""
    decay, no_decay = partition_weight_decay_params(model)
    groups = [
        {"params": [p for _, p in decay], "weight_decay": cfg.weight_decay},
        {"params": [p for _, p in no_decay], "weight_decay": 0.0},
    ]
    use_fused = device.type == "cuda"
    return torch.optim.AdamW(
        groups,
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        fused=use_fused,
    )


def detect_sdpa_backends(
    device: torch.device,
    *,
    dtype: torch.dtype,
    head_dim: int,
    v_dim: int,
    seq_len: int = 64,
    causal: bool = True,
) -> list[str]:
    """Probe which PyTorch SDPA backends can execute `(head_dim, v_dim)` on `device`."""
    if device.type != "cuda":
        return ["CPU_SDPA"]
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q = torch.randn(1, 1, seq_len, head_dim, device=device, dtype=dtype)
    k = torch.randn(1, 1, seq_len, head_dim, device=device, dtype=dtype)
    v = torch.randn(1, 1, seq_len, v_dim, device=device, dtype=dtype)
    available: list[str] = []
    for backend in (
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.CUDNN_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.MATH,
    ):
        try:
            with sdpa_kernel(backend):
                F.scaled_dot_product_attention(q, k, v, is_causal=causal)
            available.append(backend.name)
        except RuntimeError:
            pass
    return available


def _autocast_ctx(device: torch.device, precision: str) -> contextlib.AbstractContextManager[Any]:
    if device.type == "cuda":
        if precision == "bf16":
            return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if precision == "fp16":
            return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


@torch.no_grad()
def evaluate_lm(
    model: nn.Module,
    val_ds: TokenBinDataset,
    *,
    batch_size: int,
    seq_len: int,
    max_batches: int,
    device: torch.device,
    precision: str,
) -> float:
    """Evaluate mean cross-entropy loss on deterministic non-overlapping validation chunks."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    n_batches = 0

    with _autocast_ctx(device, precision):
        for x, y in val_ds.iter_deterministic_batches(
            batch_size=batch_size,
            seq_len=seq_len,
            max_batches=max_batches,
            device=device,
        ):
            logits = model(token_ids=x)["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            total_loss += float(loss.item())
            n_batches += 1

    if was_training:
        model.train()
    return total_loss / max(1, n_batches)


def train_lm_run(
    *,
    name: str,
    data_dir: str | Path,
    train_cfg: LMTrainConfig,
    overrides: Sequence[str] = (),
    yaml_path: str | Path = DEFAULT_LM_YAML,
    log_to_contour: bool = False,
    contour_root: str | Path = DEFAULT_CONTOUR_ROOT,
    parent_run_id: str | None = None,
    motivated_by: list[str] | None = None,
    verbose: bool = True,
) -> LMTrainResult:
    """Train one Confluence `DictModule` LM variant on `train.bin` / `val.bin`."""
    torch.manual_seed(train_cfg.seed)
    device = torch.device(train_cfg.device)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(train_cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_path = Path(data_dir)
    train_bin = data_path / "train.bin"
    val_bin = data_path / "val.bin"

    seq_overrides = [f"params.max_seq_len={train_cfg.seq_len}", *overrides]
    model, _, cost = build_model_and_config(
        yaml_path,
        overrides=seq_overrides,
        seq_len=train_cfg.seq_len,
        return_dict=True,
    )
    d_ff = int(model.config.params["d_ff"])
    model = model.to(device)

    if verbose and device.type == "cuda":
        amp_dtype = (
            torch.bfloat16
            if train_cfg.precision == "bf16"
            else (torch.float16 if train_cfg.precision == "fp16" else torch.float32)
        )
        head_dim = int(model.config.params["d_model"]) // int(model.config.params["n_heads"])
        # Probe effective SDPA dims (with pad_qk_for_flash=True, Q/K pad to match V)
        v_dim = head_dim
        for mod in model.modules():
            if hasattr(mod, "lifting") and hasattr(mod.lifting, "lifted_dim"):
                v_dim = ((head_dim + int(mod.lifting.lifted_dim) + 7) // 8) * 8
                break
            if hasattr(mod, "rank") and mod.__class__.__name__ == "PostAggGatedAttention":
                v_dim = ((head_dim + int(mod.rank) + 7) // 8) * 8
                break
        backends = detect_sdpa_backends(
            device, dtype=amp_dtype, head_dim=v_dim, v_dim=v_dim
        )
        print(
            f"  [{name}] CUDA SDPA backends (effective d_qk=d_v={v_dim}): {backends}",
            flush=True,
        )

    if train_cfg.compile_model:
        # Reset Dynamo's per-code-object cache between variants so consecutive DictModule
        # architectures don't share DictModule.forward's recompile_limit and fall back to eager.
        torch.compiler.reset()
        compiled_model: nn.Module = torch.compile(model)
    else:
        compiled_model = model
    optimizer = _build_adamw(model, train_cfg, device)
    use_scaler = device.type == "cuda" and train_cfg.precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    extra_config: dict[str, Any] = {
        "data": {"data_dir": str(data_path)},
        "train": asdict(train_cfg),
    }

    run_ctx = (
        open_contour_run(
            title=f"lm: {name}",
            model=model,
            cost=cost,
            extra_config=extra_config,
            parent=parent_run_id,
            motivated_by=motivated_by,
            root=contour_root,
        )
        if log_to_contour
        else None
    )

    tokens_per_step = train_cfg.batch_size * train_cfg.grad_accum_steps * train_cfg.seq_len
    best_val_loss = float("inf")
    final_train_loss = float("inf")
    final_val_loss = float("inf")
    tokens_seen = 0

    safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)
    metrics_path: Path | None = None
    if train_cfg.checkpoint_dir is not None:
        ckpt_dir = Path(train_cfg.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = ckpt_dir / f"{safe_name}.metrics.jsonl"

    with (
        TokenBinDataset(train_bin) as train_ds,
        TokenBinDataset(val_bin) as val_ds,
        (metrics_path.open("w", encoding="utf-8") if metrics_path is not None else contextlib.nullcontext()) as metrics_fp,
    ):
        train_gen = torch.Generator().manual_seed(train_cfg.seed + 1337)

        def _loop(contour_run: Any | None) -> tuple[float, float]:
            nonlocal best_val_loss, final_train_loss, final_val_loss, tokens_seen

            t0 = time.perf_counter()
            window_loss_sum = 0.0
            window_loss_cnt = 0
            compiled_model.train()
            for step in range(train_cfg.steps):
                lr_mult = _lr_multiplier(
                    step, train_cfg.steps, train_cfg.warmup_steps, train_cfg.min_lr_ratio
                )
                current_lr = train_cfg.lr * lr_mult
                for pg in optimizer.param_groups:
                    pg["lr"] = current_lr

                optimizer.zero_grad(set_to_none=True)
                accum_loss = 0.0
                for _ in range(train_cfg.grad_accum_steps):
                    x, y = train_ds.sample_batch(
                        train_cfg.batch_size,
                        train_cfg.seq_len,
                        generator=train_gen,
                        device=device,
                    )
                    with _autocast_ctx(device, train_cfg.precision):
                        logits = compiled_model(token_ids=x)["logits"]
                        loss = F.cross_entropy(
                            logits.reshape(-1, logits.size(-1)),
                            y.reshape(-1),
                        )
                        scaled_loss = loss / float(train_cfg.grad_accum_steps)
                    if use_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    accum_loss += float(loss.item()) / float(train_cfg.grad_accum_steps)

                grad_norm_t: torch.Tensor | None = None
                if train_cfg.grad_clip > 0:
                    if use_scaler:
                        scaler.unscale_(optimizer)
                    grad_norm_t = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), train_cfg.grad_clip
                    )

                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                final_train_loss = accum_loss
                window_loss_sum += accum_loss
                window_loss_cnt += 1
                tokens_seen += tokens_per_step

                is_last = step == train_cfg.steps - 1
                should_log = (
                    train_cfg.log_interval > 0 and (step + 1) % train_cfg.log_interval == 0
                )
                should_eval = (
                    train_cfg.eval_interval > 0 and (step + 1) % train_cfg.eval_interval == 0
                ) or is_last

                if should_log or should_eval:
                    elapsed_so_far = max(1e-6, time.perf_counter() - t0)
                    tps_so_far = float(tokens_seen) / elapsed_so_far
                    window_train_loss = window_loss_sum / max(1, window_loss_cnt)
                    window_loss_sum = 0.0
                    window_loss_cnt = 0

                    record: dict[str, Any] = {
                        "variant": name,
                        "step": step + 1,
                        "tokens_seen": tokens_seen,
                        "elapsed_sec": round(elapsed_so_far, 3),
                        "tok_per_sec": round(tps_so_far, 1),
                        "lr": current_lr,
                        "train_loss": round(final_train_loss, 6),
                        "train_loss_window": round(window_train_loss, 6),
                    }
                    if grad_norm_t is not None:
                        record["grad_norm"] = round(float(grad_norm_t.item()), 6)

                    if verbose and should_log:
                        print(
                            f"  [{name}] step {step + 1}/{train_cfg.steps} "
                            f"train_loss={final_train_loss:.4f} "
                            f"(win={window_train_loss:.4f}) "
                            f"tok/s={tps_so_far:,.0f}",
                            flush=True,
                        )

                    if should_eval:
                        val_loss = evaluate_lm(
                            compiled_model,
                            val_ds,
                            batch_size=train_cfg.batch_size,
                            seq_len=train_cfg.seq_len,
                            max_batches=train_cfg.val_batches,
                            device=device,
                            precision=train_cfg.precision,
                        )
                        final_val_loss = val_loss
                        if val_loss < best_val_loss:
                            best_val_loss = val_loss
                        val_ppl = math.exp(min(val_loss, 20.0))
                        gamma_step = _extract_gamma_mean(model)

                        record["val_loss"] = round(val_loss, 6)
                        record["val_ppl"] = round(val_ppl, 4)
                        if gamma_step is not None:
                            record["gamma_mean"] = round(gamma_step, 6)

                        if verbose:
                            g_note = f" gamma={gamma_step:.3f}" if gamma_step is not None else ""
                            print(
                                f"  [{name}] eval step {step + 1}/{train_cfg.steps} "
                                f"val_loss={val_loss:.4f} (ppl={val_ppl:.2f}){g_note}",
                                flush=True,
                            )

                        if contour_run is not None:
                            contour_run.track(
                                final_train_loss, name="loss", context={"subset": "train"}, step=step + 1
                            )
                            contour_run.track(
                                val_loss, name="loss", context={"subset": "val"}, step=step + 1
                            )

                    if metrics_fp is not None:
                        metrics_fp.write(json.dumps(record) + "\n")
                        metrics_fp.flush()

            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = max(1e-6, time.perf_counter() - t0)
            tok_per_sec = float(tokens_seen) / elapsed
            if contour_run is not None:
                contour_run.track(tok_per_sec, name="tok_per_sec", context={"subset": "sys"})
            return tok_per_sec, elapsed

        run_id: str | None = None
        if run_ctx is not None:
            with run_ctx as active_run:
                tok_per_sec, elapsed = _loop(active_run)
                gamma_now = _extract_gamma_mean(model)
                ppl_now = math.exp(min(final_val_loss, 20.0))
                g_str = f", gamma_mean={gamma_now:.2f}" if gamma_now is not None else ""
                active_run.set_takeaway(
                    f"lm ({name}): val_loss={final_val_loss:.4f} (best={best_val_loss:.4f}, "
                    f"ppl={ppl_now:.2f}), d_ff={d_ff}, params={cost.params:,}, "
                    f"flops/tok={cost.flops_per_token:,.0f}, tok/s={tok_per_sec:,.0f}{g_str}."
                )
                run_id = active_run.id
        else:
            tok_per_sec, elapsed = _loop(None)

    gamma_mean = _extract_gamma_mean(model)
    final_val_ppl = math.exp(min(final_val_loss, 20.0))

    if train_cfg.checkpoint_dir is not None:
        ckpt_dir = Path(train_cfg.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", name)
        torch.save(
            {"model_state_dict": model.state_dict(), "name": name, "d_ff": d_ff},
            ckpt_dir / f"{safe_name}.pt",
        )

    del compiled_model, model, optimizer, scaler
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    return LMTrainResult(
        name=name,
        d_ff=d_ff,
        cost=cost,
        final_train_loss=final_train_loss,
        final_val_loss=final_val_loss,
        best_val_loss=best_val_loss,
        final_val_ppl=final_val_ppl,
        tok_per_sec=tok_per_sec,
        elapsed_sec=elapsed,
        tokens_seen=tokens_seen,
        gamma_mean=gamma_mean,
        run_id=run_id,
    )


def default_lm_variant_specs(
    *,
    d_model: int = 512,
    n_heads: int = 8,
    n_layers: int = 8,
    rank: int = 8,
    vocab_size: int = 50304,
    interaction: str = "unified",
    value_source: str = "key",
) -> list[tuple[str, list[str]]]:
    """Return the Stage 2 LM comparison ladder of `(label, overrides)` pairs."""
    common = [
        f"params.vocab_size={vocab_size}",
        f"params.d_model={d_model}",
        f"params.n_heads={n_heads}",
        f"params.n_layers={n_layers}",
    ]
    adaptive_base = [
        *common,
        f"params.attn_params.rank={rank}",
        f"params.attn_params.value_source={value_source}",
    ]
    adaptive_int = [
        *adaptive_base,
        f"params.attn_params.interaction_mode={interaction}",
    ]
    return [
        ("VanillaMHA", [*common, "params.attn_type=VanillaMHA"]),
        ("GatedV-SiLU", [*common, "params.attn_type=GatedVMHA", "params.attn_params.activation=silu"]),
        ("ResGatedV-SiLU", [*common, "params.attn_type=ResGatedVMHA", "params.attn_params.activation=silu"]),
        ("PostAggGated", [*adaptive_int, "params.attn_type=PostAggGatedAttention"]),
        (
            "Lifted-Cheb(d=2)",
            [
                *adaptive_base,
                "params.attn_type=LiftedValueAttention",
                "params.attn_params.lifting_type=chebyshev",
                "params.attn_params.lifting_kwargs.degree=2",
            ],
        ),
        (
            "Lifted-Neural(M=4)",
            [
                *adaptive_base,
                "params.attn_type=LiftedValueAttention",
                "params.attn_params.lifting_type=neural",
                "params.attn_params.lifting_kwargs.basis_dim=4",
            ],
        ),
        (
            "PreAgg-SiLU",
            [
                *adaptive_int,
                "params.attn_type=PreAggNonlinearAttention",
                "params.attn_params.activation=silu",
            ],
        ),
        (
            "PreAgg-ReLU",
            [
                *adaptive_int,
                "params.attn_type=PreAggNonlinearAttention",
                "params.attn_params.activation=relu",
            ],
        ),
    ]


def run_lm_suite(
    *,
    data_dir: str | Path,
    train_cfg: LMTrainConfig,
    variants: Sequence[tuple[str, list[str]]] | None = None,
    base_d_ff: int = 1408,
    match_by: Literal["flops", "params", "none"] = "flops",
    yaml_path: str | Path = DEFAULT_LM_YAML,
    log_to_contour: bool = False,
    contour_root: str | Path = DEFAULT_CONTOUR_ROOT,
    motivated_by: list[str] | None = None,
    verbose: bool = True,
) -> list[LMTrainResult]:
    """Run a FLOPs- or param-matched LM comparison suite across LAttenT variants."""
    specs = list(variants) if variants is not None else default_lm_variant_specs()
    seq_ov = [f"params.max_seq_len={train_cfg.seq_len}"]
    multiple_of = 64 if base_d_ff >= 256 else 8

    ref_overrides: list[str] | None = None
    if match_by != "none":
        best_val = -1.0
        for _, ov in specs:
            cand_ov = [*seq_ov, *ov, f"params.d_ff={base_d_ff}"]
            _, _, c = build_model_and_config(
                yaml_path, overrides=cand_ov, seq_len=train_cfg.seq_len
            )
            metric = c.flops_per_token if match_by == "flops" else float(c.params)
            if metric > best_val:
                best_val = metric
                ref_overrides = cand_ov

    results: list[LMTrainResult] = []
    baseline_run_id: str | None = None

    for idx, (label, ov) in enumerate(specs):
        if match_by != "none" and ref_overrides is not None:
            matched_d_ff, _, _ = solve_matched_d_ff(
                yaml_path,
                candidate_overrides=[*seq_ov, *ov],
                reference_overrides=ref_overrides,
                seq_len=train_cfg.seq_len,
                match_by=match_by,
                multiple_of=multiple_of,
            )
            run_ov = [*ov, f"params.d_ff={matched_d_ff}"]
        else:
            run_ov = [*ov, f"params.d_ff={base_d_ff}"]

        res = train_lm_run(
            name=label,
            data_dir=data_dir,
            train_cfg=train_cfg,
            overrides=run_ov,
            yaml_path=yaml_path,
            log_to_contour=log_to_contour,
            contour_root=contour_root,
            parent_run_id=baseline_run_id if idx > 0 else None,
            motivated_by=motivated_by,
            verbose=verbose,
        )
        if idx == 0:
            baseline_run_id = res.run_id
        if verbose:
            print(
                f"[{idx + 1}/{len(specs)}] {res.name:<20s} "
                f"val_loss={res.final_val_loss:.4f} (ppl={res.final_val_ppl:.2f}) "
                f"d_ff={res.d_ff} tok/s={res.tok_per_sec:,.0f} ({res.elapsed_sec:.1f}s)",
                flush=True,
            )
        results.append(res)

    return results


def format_lm_results_table(results: Sequence[LMTrainResult]) -> str:
    """Format LM suite results into a compact markdown table."""
    header = (
        "| Variant | d_ff | Params | FLOPs/tok | Best Val Loss | Final Val Loss | Val PPL | tok/s | gamma |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    rows = [header, sep]
    for r in results:
        g_str = f"{r.gamma_mean:.2f}" if r.gamma_mean is not None else "-"
        rows.append(
            f"| {r.name} | {r.d_ff} | {r.cost.params:,} | {r.cost.flops_per_token:,.0f} "
            f"| {r.best_val_loss:.4f} | {r.final_val_loss:.4f} | {r.final_val_ppl:.2f} "
            f"| {r.tok_per_sec:,.0f} | {g_str} |"
        )
    return "\n".join(rows)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run FLOPs/param-matched LAttenT LM benchmarks.")
    p.add_argument("--data-dir", type=Path, default=Path("data/fineweb_edu_500m"))
    p.add_argument("--yaml", type=Path, default=DEFAULT_LM_YAML)
    p.add_argument("--vocab-size", type=int, default=50304)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-layers", type=int, default=8)
    p.add_argument("--d-ff", type=int, default=1408)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument(
        "--interaction",
        type=str,
        default="unified",
        choices=["unified", "multiplicative", "additive"],
    )
    p.add_argument(
        "--value-source",
        type=str,
        default="key",
        choices=["key", "value", "input"],
    )
    p.add_argument(
        "--match-by",
        type=str,
        default="flops",
        choices=["flops", "params", "none"],
    )
    p.add_argument("--variants", type=str, nargs="*", default=None)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--val-batches", type=int, default=32)
    p.add_argument("--log-interval", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    p.add_argument("--compile", action="store_true")
    p.add_argument("--checkpoint-dir", type=str, default=None)
    p.add_argument("--log-contour", action="store_true")
    p.add_argument("--contour-root", type=Path, default=DEFAULT_CONTOUR_ROOT)
    p.add_argument("--motivated-by", type=str, nargs="*", default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    all_specs = default_lm_variant_specs(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        rank=args.rank,
        vocab_size=args.vocab_size,
        interaction=args.interaction,
        value_source=args.value_source,
    )
    if args.variants:
        wanted = set(args.variants)
        specs = [(lbl, ov) for lbl, ov in all_specs if lbl in wanted]
        missing = wanted - {lbl for lbl, _ in specs}
        if missing:
            valid = [lbl for lbl, _ in all_specs]
            raise ValueError(f"Unknown variants {sorted(missing)}. Valid: {valid}")
    else:
        specs = all_specs

    train_cfg = LMTrainConfig(
        seq_len=args.seq_len,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        eval_interval=args.eval_interval,
        val_batches=args.val_batches,
        log_interval=args.log_interval,
        seed=args.seed,
        device=args.device,
        precision=args.precision,
        compile_model=args.compile,
        checkpoint_dir=args.checkpoint_dir,
    )
    results = run_lm_suite(
        data_dir=args.data_dir,
        train_cfg=train_cfg,
        variants=specs,
        base_d_ff=args.d_ff,
        match_by=args.match_by,
        yaml_path=args.yaml,
        log_to_contour=args.log_contour,
        contour_root=args.contour_root,
        motivated_by=args.motivated_by,
    )
    print(f"\n=== LM Suite ({args.data_dir}, match_by={args.match_by}, steps={train_cfg.steps}) ===")
    print(format_lm_results_table(results))


if __name__ == "__main__":
    main()
