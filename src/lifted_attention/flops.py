"""Analytical FLOPs & parameter accounting plus automated d_ff matching for fair ablations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch.nn as nn
from confluence.torch import DictModule


@dataclass(frozen=True)
class ModelCost:
    """Summary of a model's parameter count and analytical forward FLOPs/token."""

    params: int
    trainable_params: int
    flops_per_token: float
    seq_len: int


def count_params(module: nn.Module, *, trainable_only: bool = False) -> int:
    """Count total (or trainable) parameters in a PyTorch module."""
    return sum(
        p.numel()
        for p in module.parameters()
        if (not trainable_only or p.requires_grad)
    )


def estimate_flops_per_token(module: nn.Module, seq_len: int) -> float:
    """Recursively estimate analytical forward FLOPs/token for a DictModule or nn.Module.

    Uses custom `.flops_per_token(seq_len)` hooks when present (avoiding double-counting
    their child submodules), and falls back to standard formulas for leaf `nn.Linear`.
    """
    if hasattr(module, "flops_per_token") and callable(module.flops_per_token):
        return float(module.flops_per_token(seq_len))

    children = list(module.children())
    if children:
        return sum(estimate_flops_per_token(child, seq_len) for child in children)

    if isinstance(module, nn.Linear):
        return float(2 * module.in_features * module.out_features)
    return 0.0


def measure_model_cost(module: nn.Module, seq_len: int) -> ModelCost:
    """Return parameter counts and analytical forward FLOPs/token."""
    return ModelCost(
        params=count_params(module, trainable_only=False),
        trainable_params=count_params(module, trainable_only=True),
        flops_per_token=estimate_flops_per_token(module, seq_len),
        seq_len=seq_len,
    )


def solve_matched_d_ff(
    yaml_path: str | Path,
    candidate_overrides: Sequence[str],
    reference_overrides: Sequence[str],
    seq_len: int,
    *,
    match_by: Literal["flops", "params"] = "flops",
    d_ff_param: str = "params.d_ff",
    multiple_of: int = 8,
    min_d_ff: int = 16,
    max_d_ff: int = 16384,
) -> tuple[int, ModelCost, ModelCost]:
    """Find the integer `d_ff` (multiple of `multiple_of`) so that the candidate model
    matches the reference model's analytical FLOPs/token or parameter count as closely as possible.

    Returns `(best_d_ff, candidate_cost, reference_cost)`.
    """
    ref_model = DictModule.from_yaml(yaml_path, overrides=list(reference_overrides))
    ref_cost = measure_model_cost(ref_model, seq_len)
    target_val = ref_cost.flops_per_token if match_by == "flops" else float(ref_cost.params)

    # Cost is strictly monotonic in d_ff, so binary search over multiples of `multiple_of`
    lo = max(1, min_d_ff // multiple_of)
    hi = max(lo, max_d_ff // multiple_of)

    def _eval(k: int) -> tuple[int, ModelCost, float]:
        d_ff = k * multiple_of
        ov = [*candidate_overrides, f"{d_ff_param}={d_ff}"]
        m = DictModule.from_yaml(yaml_path, overrides=ov)
        c = measure_model_cost(m, seq_len)
        v = c.flops_per_token if match_by == "flops" else float(c.params)
        return d_ff, c, v

    best: tuple[int, ModelCost, float] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        d_ff, cost, val = _eval(mid)
        if best is None or abs(val - target_val) < abs(best[2] - target_val):
            best = (d_ff, cost, val)
        if val < target_val:
            lo = mid + 1
        elif val > target_val:
            hi = mid - 1
        else:
            break

    assert best is not None
    return best[0], best[1], ref_cost
