"""CPU-friendly training and FLOPs/param-matched comparison harness for synthetic benchmarks.

Usage examples:
    # Quick comparison on smooth_agg (no Contour logging):
    python -m lifted_attention.train_synth --task smooth_agg --steps 500

    # Full FLOPs-matched comparison logged to Contour:
    python -m lifted_attention.train_synth --task smooth_agg --steps 1000 --log-contour

    # Sharp threshold cutoff task (tests separable feature-map numerical-rank boundary):
    python -m lifted_attention.train_synth --task threshold_agg --steps 1000 --log-contour
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from lifted_attention.experiment import build_model_and_config, open_contour_run
from lifted_attention.flops import ModelCost, solve_matched_d_ff
from lifted_attention.lifting import UnifiedBilinearAffine
from lifted_attention.train_lm import partition_weight_decay_params
from lifted_attention.synthetic import (
    SyntheticDataset,
    SyntheticTaskConfig,
    generate_synthetic_batch,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SYNTH_YAML = REPO_ROOT / "configs" / "synth_base.yaml"
DEFAULT_CONTOUR_ROOT = REPO_ROOT / "contour"


@dataclass(frozen=True)
class SynthTrainConfig:
    """Hyperparameters for synthetic benchmark training."""

    steps: int = 500
    batch_size: int = 128
    lr: float = 3e-3
    min_lr_ratio: float = 0.05
    weight_decay: float = 1e-2
    warmup_steps: int = 30
    grad_clip: float = 1.0
    val_samples: int = 1024
    val_batch_size: int = 256
    eval_interval: int = 100
    seed: int = 0
    val_seed: int = 9999
    device: str = "cpu"


@dataclass(frozen=True)
class SynthTrainResult:
    """Summary metrics and metadata from one synthetic training run."""

    name: str
    d_ff: int
    cost: ModelCost
    final_train_loss: float
    final_val_loss: float
    final_val_r2: float
    best_val_loss: float
    best_val_r2: float
    tok_per_sec: float
    elapsed_sec: float
    gamma_mean: float | None = None
    run_id: str | None = None


def _extract_gamma_mean(model: nn.Module) -> float | None:
    """Return mean learned mixing gate gamma in (0, 1) across UnifiedBilinearAffine modules."""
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


@torch.no_grad()
def evaluate_synthetic(
    model: nn.Module,
    val_dataset: SyntheticDataset,
    *,
    n_queries: int,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
) -> tuple[float, float]:
    """Evaluate MSE loss and R^2 on query positions of `val_dataset`."""
    was_training = model.training
    model.eval()

    total_sse = 0.0
    total_count = 0

    n = len(val_dataset)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        x = val_dataset.inputs[start:end].to(device)
        y = val_dataset.targets[start:end].to(device)

        preds = model(inputs=x)["logits"][:, -n_queries:, :]  # (B, Q, D_x)

        sse = F.mse_loss(preds, y, reduction="sum")
        total_sse += float(sse.item())
        total_count += y.numel()

    if was_training:
        model.train()

    mse = total_sse / max(1, total_count)
    target_var = float(val_dataset.targets.var(unbiased=False).item())
    r2 = 1.0 - (mse / max(target_var, 1e-12))
    return mse, r2


def _task_model_overrides(task_cfg: SyntheticTaskConfig) -> list[str]:
    return [
        f"params.in_dim={task_cfg.in_dim}",
        f"params.out_dim={task_cfg.out_dim}",
        f"params.max_seq_len={max(task_cfg.seq_len, 64)}",
    ]


def train_synthetic_run(
    *,
    name: str,
    task_cfg: SyntheticTaskConfig,
    train_cfg: SynthTrainConfig,
    overrides: Sequence[str] = (),
    yaml_path: str | Path = DEFAULT_SYNTH_YAML,
    val_dataset: SyntheticDataset | None = None,
    log_to_contour: bool = False,
    contour_root: str | Path = DEFAULT_CONTOUR_ROOT,
    parent_run_id: str | None = None,
    motivated_by: list[str] | None = None,
) -> SynthTrainResult:
    """Train a single Confluence `DictModule` variant on a synthetic benchmark."""
    torch.manual_seed(train_cfg.seed)
    device = torch.device(train_cfg.device)

    if val_dataset is None:
        val_dataset = SyntheticDataset(
            task_cfg,
            train_cfg.val_samples,
            seed=train_cfg.val_seed,
        )

    full_overrides = [*_task_model_overrides(task_cfg), *overrides]
    model, _, cost = build_model_and_config(
        yaml_path,
        overrides=full_overrides,
        seq_len=task_cfg.seq_len,
        return_dict=True,
    )
    d_ff = int(model.config.params["d_ff"])
    model = model.to(device)

    decay, no_decay = partition_weight_decay_params(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for _, p in decay], "weight_decay": train_cfg.weight_decay},
            {"params": [p for _, p in no_decay], "weight_decay": 0.0},
        ],
        lr=train_cfg.lr,
    )
    train_gen = torch.Generator().manual_seed(train_cfg.seed + 17)

    extra_config: dict[str, Any] = {
        "task": asdict(task_cfg),
        "train": asdict(train_cfg),
    }

    run_ctx = (
        open_contour_run(
            title=f"{task_cfg.task}: {name}",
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

    best_val_loss = float("inf")
    best_val_r2 = float("-inf")
    final_train_loss = float("inf")
    final_val_loss = float("inf")
    final_val_r2 = float("-inf")
    total_tokens = 0

    def _run_loop(contour_run: Any | None) -> tuple[float, float]:
        nonlocal best_val_loss, best_val_r2, final_train_loss
        nonlocal final_val_loss, final_val_r2, total_tokens

        t0 = time.perf_counter()
        model.train()
        for step in range(train_cfg.steps):
            lr_mult = _lr_multiplier(
                step, train_cfg.steps, train_cfg.warmup_steps, train_cfg.min_lr_ratio
            )
            for pg in optimizer.param_groups:
                pg["lr"] = train_cfg.lr * lr_mult

            x, y = generate_synthetic_batch(
                task_cfg,
                train_cfg.batch_size,
                generator=train_gen,
                device=device,
            )
            optimizer.zero_grad(set_to_none=True)
            preds = model(inputs=x)["logits"][:, -task_cfg.n_queries :, :]
            loss = F.mse_loss(preds, y)
            loss.backward()
            if train_cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            optimizer.step()

            final_train_loss = float(loss.item())
            total_tokens += train_cfg.batch_size * task_cfg.seq_len

            is_last = step == train_cfg.steps - 1
            if (train_cfg.eval_interval > 0 and (step + 1) % train_cfg.eval_interval == 0) or is_last:
                val_loss, val_r2 = evaluate_synthetic(
                    model,
                    val_dataset,
                    n_queries=task_cfg.n_queries,
                    batch_size=train_cfg.val_batch_size,
                    device=device,
                )
                final_val_loss = val_loss
                final_val_r2 = val_r2
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                if val_r2 > best_val_r2:
                    best_val_r2 = val_r2

                if contour_run is not None:
                    contour_run.track(
                        final_train_loss, name="loss", context={"subset": "train"}, step=step + 1
                    )
                    contour_run.track(
                        val_loss, name="loss", context={"subset": "val"}, step=step + 1
                    )
                    contour_run.track(
                        val_r2, name="r2", context={"subset": "synth"}, step=step + 1
                    )

        elapsed = max(1e-6, time.perf_counter() - t0)
        tok_per_sec = float(total_tokens) / elapsed
        if contour_run is not None:
            contour_run.track(tok_per_sec, name="tok_per_sec", context={"subset": "sys"})
        return tok_per_sec, elapsed

    run_id: str | None = None
    if run_ctx is not None:
        with run_ctx as active_run:
            tok_per_sec, elapsed = _run_loop(active_run)
            gamma_now = _extract_gamma_mean(model)
            g_note = f", gamma_mean={gamma_now:.2f}" if gamma_now is not None else ""
            active_run.set_takeaway(
                f"{task_cfg.task} ({name}): best R2={best_val_r2:.4f}, "
                f"final R2={final_val_r2:.4f}, val MSE={final_val_loss:.4f}, "
                f"d_ff={d_ff}, params={cost.params:,}, flops/tok={cost.flops_per_token:,.0f}, "
                f"tok/s={tok_per_sec:,.0f}{g_note}."
            )
            run_id = active_run.id
    else:
        tok_per_sec, elapsed = _run_loop(None)

    gamma_mean = _extract_gamma_mean(model)
    return SynthTrainResult(
        name=name,
        d_ff=d_ff,
        cost=cost,
        final_train_loss=final_train_loss,
        final_val_loss=final_val_loss,
        final_val_r2=final_val_r2,
        best_val_loss=best_val_loss,
        best_val_r2=best_val_r2,
        tok_per_sec=tok_per_sec,
        elapsed_sec=elapsed,
        gamma_mean=gamma_mean,
        run_id=run_id,
    )


def default_variant_specs(
    *,
    d_model: int = 64,
    n_heads: int = 4,
    n_layers: int = 1,
    rank: int = 8,
    interaction: str = "unified",
    value_source: str = "key",
) -> list[tuple[str, list[str]]]:
    """Return the standard LAttenT comparison ladder of `(label, overrides)` pairs."""
    common = [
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
            "Lifted-Poly(d=2)",
            [
                *adaptive_base,
                "params.attn_type=LiftedValueAttention",
                "params.attn_params.lifting_type=polynomial",
                "params.attn_params.lifting_kwargs.degree=2",
                f"params.attn_params.lifting_kwargs.interaction_mode={interaction}",
            ],
        ),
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
            "Lifted-Fourier(F=2)",
            [
                *adaptive_base,
                "params.attn_type=LiftedValueAttention",
                "params.attn_params.lifting_type=fourier",
                "params.attn_params.lifting_kwargs.n_freqs=2",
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
    ]


def run_synthetic_suite(
    *,
    task_cfg: SyntheticTaskConfig,
    train_cfg: SynthTrainConfig,
    variants: Sequence[tuple[str, list[str]]] | None = None,
    base_d_ff: int = 128,
    match_by: Literal["flops", "params", "none"] = "flops",
    yaml_path: str | Path = DEFAULT_SYNTH_YAML,
    log_to_contour: bool = False,
    contour_root: str | Path = DEFAULT_CONTOUR_ROOT,
    motivated_by: list[str] | None = None,
    verbose: bool = False,
) -> list[SynthTrainResult]:
    """Run a controlled FLOPs- or param-matched synthetic comparison across LAttenT variants."""
    specs = list(variants) if variants is not None else default_variant_specs()
    val_dataset = SyntheticDataset(
        task_cfg,
        train_cfg.val_samples,
        seed=train_cfg.val_seed,
    )
    task_ov = _task_model_overrides(task_cfg)

    ref_overrides: list[str] | None = None
    if match_by != "none":
        best_val = -1.0
        for _, ov in specs:
            cand_ov = [*task_ov, *ov, f"params.d_ff={base_d_ff}"]
            _, _, c = build_model_and_config(
                yaml_path, overrides=cand_ov, seq_len=task_cfg.seq_len
            )
            metric = c.flops_per_token if match_by == "flops" else float(c.params)
            if metric > best_val:
                best_val = metric
                ref_overrides = cand_ov

    results: list[SynthTrainResult] = []
    baseline_run_id: str | None = None

    for idx, (label, ov) in enumerate(specs):
        if match_by != "none" and ref_overrides is not None:
            matched_d_ff, _, _ = solve_matched_d_ff(
                yaml_path,
                candidate_overrides=[*task_ov, *ov],
                reference_overrides=ref_overrides,
                seq_len=task_cfg.seq_len,
                match_by=match_by,
                multiple_of=8,
            )
            run_ov = [*ov, f"params.d_ff={matched_d_ff}"]
        else:
            run_ov = [*ov, f"params.d_ff={base_d_ff}"]

        res = train_synthetic_run(
            name=label,
            task_cfg=task_cfg,
            train_cfg=train_cfg,
            overrides=run_ov,
            yaml_path=yaml_path,
            val_dataset=val_dataset,
            log_to_contour=log_to_contour,
            contour_root=contour_root,
            parent_run_id=baseline_run_id if idx > 0 else None,
            motivated_by=motivated_by,
        )
        if idx == 0:
            baseline_run_id = res.run_id
        if verbose:
            print(
                f"[{idx + 1}/{len(specs)}] {res.name:<20s} "
                f"R2={res.best_val_r2:.3f} MSE={res.final_val_loss:.4f} "
                f"({res.elapsed_sec:.1f}s)",
                flush=True,
            )
        results.append(res)

    return results


def format_results_table(results: Sequence[SynthTrainResult]) -> str:
    """Format suite results into a compact markdown table."""
    header = (
        "| Variant | d_ff | Params | FLOPs/tok | Best R2 | Final R2 | Val MSE | tok/s | gamma |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    rows = [header, sep]
    for r in results:
        g_str = f"{r.gamma_mean:.2f}" if r.gamma_mean is not None else "-"
        rows.append(
            f"| {r.name} | {r.d_ff} | {r.cost.params:,} | {r.cost.flops_per_token:,.0f} "
            f"| {r.best_val_r2:.3f} | {r.final_val_r2:.3f} | {r.final_val_loss:.4f} "
            f"| {r.tok_per_sec:,.0f} | {g_str} |"
        )
    return "\n".join(rows)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run CPU-friendly LAttenT synthetic benchmarks.")
    p.add_argument(
        "--task",
        type=str,
        default="smooth_agg",
        choices=["smooth_agg", "threshold_agg", "copy_and_agg"],
        help="Synthetic benchmark task.",
    )
    p.add_argument("--n-groups", type=int, default=1)
    p.add_argument("--items-per-group", type=int, default=8)
    p.add_argument("--n-queries", type=int, default=4)
    p.add_argument("--feat-dim", type=int, default=8)
    p.add_argument("--threshold-delta", type=float, default=0.0)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=1)
    p.add_argument("--d-ff", type=int, default=128)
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
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--val-samples", type=int, default=1024)
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--log-contour", action="store_true")
    p.add_argument("--contour-root", type=Path, default=DEFAULT_CONTOUR_ROOT)
    p.add_argument("--motivated-by", type=str, nargs="*", default=None)
    p.add_argument("--verbose", action="store_true", default=True)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    task_cfg = SyntheticTaskConfig(
        task=args.task,
        n_groups=args.n_groups,
        items_per_group=args.items_per_group,
        n_queries=args.n_queries,
        feat_dim=args.feat_dim,
        threshold_delta=args.threshold_delta,
    )
    train_cfg = SynthTrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        val_samples=args.val_samples,
        eval_interval=args.eval_interval,
        seed=args.seed,
        device=args.device,
    )
    specs = default_variant_specs(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        rank=args.rank,
        interaction=args.interaction,
        value_source=args.value_source,
    )
    results = run_synthetic_suite(
        task_cfg=task_cfg,
        train_cfg=train_cfg,
        variants=specs,
        base_d_ff=args.d_ff,
        match_by=args.match_by,
        log_to_contour=args.log_contour,
        contour_root=args.contour_root,
        motivated_by=args.motivated_by,
        verbose=args.verbose,
    )
    print(f"\n=== Synthetic Suite: {task_cfg.task} (match_by={args.match_by}, steps={train_cfg.steps}) ===")
    print(format_results_table(results))


if __name__ == "__main__":
    main()
