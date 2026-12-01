"""CPU-friendly synthetic multi-coordinate regression benchmarks for LAttenT.

Two tasks with identical sequence format, exact zero group mean, and constant L2 norm
(antipodal pairing {+u, -u}), eliminating RMSNorm norm leakage and first-moment shortcuts:

1. `smooth_agg` (Smooth Conditional Multi-Key Aggregation):
   Target per query coordinate d in {1..D_x}:
       y_d = (1/K) sum_{k=1}^K (q_d * x_{g_q, k, d})^2
   - Tests VanillaMHA & PostAggGated (only see mean=0) vs. GatedV-SiLU (query-independent
     SiLU(v_i)) vs. LiftedValueAttention & PreAggNonlinearAttention.

2. `threshold_agg` (Threshold-Filtered Multi-Key Aggregation):
   Target per query coordinate d in {1..D_x}:
       y_d = (1/K) sum_{k=1}^K ReLU(x_{g_q, k, d} - q_d - delta)
   - Non-factorizable pairwise hinge (high numerical rank) testing query-independent
     GatedV-SiLU and low-degree Polynomial/Chebyshev lifting vs. Fourier/Neural feature
     maps and exact PreAgg-SiLU.
3. `copy_and_agg` (Signed Linear Copy + Pairwise Quadratic Aggregation):
   Multi-group task where each group g has a signed mean payload mu_g plus zero-mean
   antipodal fluctuations delta_{g,k}. Target per query coordinate d:
       y_d = mu_{g_q, d} + (1/K) sum_k (q_d * delta_{g_q, k, d})^2
   - Tests whether destructive nonlinearity on V (GatedV-SiLU) hurts signed linear
     copying relative to residual pathways (ResGatedV-SiLU, Lifted-*, PreAgg-SiLU).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch.utils.data import Dataset

SyntheticTaskName = Literal["smooth_agg", "threshold_agg", "copy_and_agg"]


@dataclass(frozen=True)
class SyntheticTaskConfig:
    """Configuration for synthetic multi-key conditional aggregation benchmarks."""

    task: SyntheticTaskName = "smooth_agg"
    n_groups: int = 1
    items_per_group: int = 8
    n_queries: int = 4
    feat_dim: int = 8
    zero_center_groups: bool = True
    constant_norm: bool = True
    threshold_delta: float = 0.0

    @property
    def context_len(self) -> int:
        return self.n_groups * self.items_per_group

    @property
    def seq_len(self) -> int:
        return self.context_len + self.n_queries

    @property
    def in_dim(self) -> int:
        # [group one-hot (n_groups), feature vector (feat_dim), is_query flag (1)]
        return self.n_groups + self.feat_dim + 1

    @property
    def out_dim(self) -> int:
        return self.feat_dim


def _sample_context_and_queries(
    cfg: SyntheticTaskConfig,
    batch_size: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample grouped context vectors, query vectors, and multi-coordinate targets.

    Returns:
        ctx_x:    (B, G, K, D_x) context feature vectors
        q_groups: (B, Q) int64 target group indices
        q_x:      (B, Q, D_x) query feature vectors
        targets:  (B, Q, D_x) float32 ground-truth pairwise aggregation vectors
    """
    bsz = batch_size
    g, k, q_cnt, d_x = cfg.n_groups, cfg.items_per_group, cfg.n_queries, cfg.feat_dim

    if cfg.constant_norm and cfg.zero_center_groups and k % 2 != 0:
        raise ValueError(
            f"items_per_group ({k}) must be even when both constant_norm and "
            "zero_center_groups are True (antipodal pairing)."
        )

    def _finalize_ctx(raw: torch.Tensor) -> torch.Tensor:
        if cfg.constant_norm:
            raw = raw / raw.norm(dim=-1, keepdim=True).clamp(min=1e-6) * (d_x**0.5)
        if cfg.zero_center_groups and not cfg.constant_norm:
            raw = raw - raw.mean(dim=2, keepdim=True)
        return raw

    sample_k = k // 2 if (cfg.constant_norm and cfg.zero_center_groups) else k

    if cfg.task == "smooth_agg":
        log_sigma = torch.rand((bsz, g, 1, d_x), generator=generator) * 2.4 - 1.2
        sigma = torch.exp(log_sigma)
        base_x = torch.randn((bsz, g, sample_k, d_x), generator=generator) * sigma
        base_x = _finalize_ctx(base_x)
        ctx_x = (
            torch.cat([base_x, -base_x], dim=2)
            if (cfg.constant_norm and cfg.zero_center_groups)
            else base_x
        )

        q_x = torch.randn((bsz, q_cnt, d_x), generator=generator)
        q_x = q_x / q_x.norm(dim=-1, keepdim=True).clamp(min=1e-6) * (d_x**0.5)
    elif cfg.task == "threshold_agg":
        base_x = torch.rand((bsz, g, sample_k, d_x), generator=generator) * 4.0 - 2.0
        base_x = _finalize_ctx(base_x)
        ctx_x = (
            torch.cat([base_x, -base_x], dim=2)
            if (cfg.constant_norm and cfg.zero_center_groups)
            else base_x
        )
        q_x = torch.rand((bsz, q_cnt, d_x), generator=generator) * 3.0 - 1.5
        if cfg.constant_norm:
            q_x = q_x / q_x.norm(dim=-1, keepdim=True).clamp(min=1e-6) * (d_x**0.5)
    elif cfg.task == "copy_and_agg":
        # Signed group payload mu_g (positive & negative) + zero-mean antipodal fluctuations
        mu = torch.randn((bsz, g, 1, d_x), generator=generator)
        log_sigma = torch.rand((bsz, g, 1, d_x), generator=generator) * 2.0 - 1.0
        sigma = torch.exp(log_sigma)
        base_d = torch.randn((bsz, g, sample_k, d_x), generator=generator) * sigma
        base_d = _finalize_ctx(base_d)
        delta = (
            torch.cat([base_d, -base_d], dim=2)
            if (cfg.constant_norm and cfg.zero_center_groups)
            else base_d
        )
        ctx_x = mu + delta
        q_x = torch.randn((bsz, q_cnt, d_x), generator=generator)
        q_x = q_x / q_x.norm(dim=-1, keepdim=True).clamp(min=1e-6) * (d_x**0.5)
    else:
        raise ValueError(f"Unknown synthetic task: {cfg.task!r}")

    if g == 1:
        q_groups = torch.zeros((bsz, q_cnt), dtype=torch.long)
    elif q_cnt == g:
        q_groups = torch.argsort(torch.rand((bsz, g), generator=generator), dim=-1)
    else:
        q_groups = torch.randint(0, g, (bsz, q_cnt), generator=generator)

    # Gather the target group's K items for each query: (B, Q, K, D_x)
    gather_idx = q_groups.unsqueeze(-1).unsqueeze(-1).expand(bsz, q_cnt, k, d_x)
    matched_x = torch.gather(ctx_x, dim=1, index=gather_idx)
    q_exp = q_x.unsqueeze(2)  # (B, Q, 1, D_x)

    if cfg.task == "smooth_agg":
        # Per-coordinate smooth quadratic interaction: (1/K) sum_k (q_d * x_{k,d})^2
        targets = ((q_exp * matched_x) ** 2).mean(dim=2)
    elif cfg.task == "threshold_agg":
        # Per-coordinate non-factorizable pairwise hinge: (1/K) sum_k ReLU(x_{k,d} - q_d - delta)
        targets = torch.relu(matched_x - q_exp - cfg.threshold_delta).mean(dim=2)
    elif cfg.task == "copy_and_agg":
        # Signed linear group mean copy + pairwise quadratic fluctuation aggregation
        group_mean = matched_x.mean(dim=2)  # (B, Q, D_x) == mu_{g_q}
        fluct = matched_x - group_mean.unsqueeze(2)
        targets = group_mean + ((q_exp * fluct) ** 2).mean(dim=2)
    else:
        raise ValueError(f"Unknown synthetic task: {cfg.task!r}")

    return ctx_x, q_groups, q_x, targets


def generate_synthetic_batch(
    cfg: SyntheticTaskConfig,
    batch_size: int,
    *,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a batch of `(inputs, targets)` tensors for a synthetic benchmark.

    Returns:
        inputs:  (B, seq_len, in_dim) float32 tensor
        targets: (B, n_queries, out_dim) float32 regression target tensor
    """
    bsz = batch_size
    g, k, q_cnt, d_x = cfg.n_groups, cfg.items_per_group, cfg.n_queries, cfg.feat_dim
    n_ctx = cfg.context_len

    ctx_x, q_groups, q_x, targets = _sample_context_and_queries(
        cfg, bsz, generator=generator
    )

    ctx_x_flat = ctx_x.reshape(bsz, n_ctx, d_x)
    ctx_group_ids = (
        torch.arange(g)
        .repeat_interleave(k)
        .unsqueeze(0)
        .expand(bsz, n_ctx)
    )
    perm = torch.argsort(torch.rand((bsz, n_ctx), generator=generator), dim=-1)
    ctx_x_shuf = torch.gather(
        ctx_x_flat, dim=1, index=perm.unsqueeze(-1).expand(bsz, n_ctx, d_x)
    )
    ctx_g_shuf = torch.gather(ctx_group_ids, dim=1, index=perm)

    ctx_g_oh = torch.nn.functional.one_hot(ctx_g_shuf, num_classes=g).to(torch.float32)
    ctx_flag = torch.zeros((bsz, n_ctx, 1), dtype=torch.float32)
    ctx_tokens = torch.cat([ctx_g_oh, ctx_x_shuf, ctx_flag], dim=-1)

    q_g_oh = torch.nn.functional.one_hot(q_groups, num_classes=g).to(torch.float32)
    q_flag = torch.ones((bsz, q_cnt, 1), dtype=torch.float32)
    q_tokens = torch.cat([q_g_oh, q_x, q_flag], dim=-1)

    inputs = torch.cat([ctx_tokens, q_tokens], dim=1)
    return inputs.to(device), targets.to(device)


class SyntheticDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Fixed deterministic synthetic dataset (ideal for held-out validation splits)."""

    def __init__(
        self,
        cfg: SyntheticTaskConfig,
        num_samples: int,
        *,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        gen = torch.Generator().manual_seed(seed)
        self.inputs, self.targets = generate_synthetic_batch(
            cfg, num_samples, generator=gen, device="cpu"
        )

    def __len__(self) -> int:
        return int(self.inputs.size(0))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[idx], self.targets[idx]
