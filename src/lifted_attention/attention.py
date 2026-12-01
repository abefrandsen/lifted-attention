"""Attention modules for LAttenT:
1. VanillaMHA               (Baseline 1)
2. PostAggGatedAttention    (Baseline 2: factorized query-gating)
3. LiftedValueAttention     (Proposed: FlashAttention-native separable feature-map lifting)
4. PreAggNonlinearAttention (Proposed: exact O(N^2 R) pairwise nonlinearity)
"""

from __future__ import annotations

import math
from typing import Any, Callable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from confluence.torch import register_component

from lifted_attention.lifting import (
    BaseLifting,
    InteractionMode,
    UnifiedBilinearAffine,
    build_lifting,
    get_activation,
)

ValueSource = Literal["key", "value", "input"]


class BaseAttention(nn.Module):
    """Shared Q/K/V/O projection and causal SDPA plumbing for all attention variants."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        causal: bool = True,
        bias: bool = False,
        use_rope: bool = False,
        rope_theta: float = 10000.0,
        pad_qk_for_flash: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        if use_rope and self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even when use_rope=True")
        self.dropout = dropout
        self.causal = causal
        self.use_rope = use_rope
        self.rope_theta = rope_theta
        self.pad_qk_for_flash = pad_qk_for_flash

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.resid_drop = nn.Dropout(dropout)

        if use_rope:
            inv_freq = 1.0 / (
                rope_theta
                ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
            )
            self.register_buffer("rope_inv_freq", inv_freq, persistent=False)
        else:
            self.register_buffer("rope_inv_freq", None, persistent=False)
        self._rope_cos_cache: torch.Tensor | None = None
        self._rope_sin_cache: torch.Tensor | None = None

    def _apply_rope(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply Rotary Positional Embeddings (RoPE) to routing (q, k) of shape (B, H, N, d)."""
        if not self.use_rope:
            return q, k
        seq_len = q.size(-2)
        if (
            self._rope_cos_cache is None
            or self._rope_sin_cache is None
            or self._rope_cos_cache.size(-2) < seq_len
            or self._rope_cos_cache.device != q.device
        ):
            assert self.rope_inv_freq is not None
            pos = torch.arange(seq_len, device=q.device, dtype=torch.float32)
            freqs = torch.outer(pos, self.rope_inv_freq.to(q.device))  # (N, d/2)
            self._rope_cos_cache = freqs.cos().view(1, 1, seq_len, -1)
            self._rope_sin_cache = freqs.sin().view(1, 1, seq_len, -1)

        cos = self._rope_cos_cache[:, :, :seq_len, :]
        sin = self._rope_sin_cache[:, :, :seq_len, :]

        def _rotate(t: torch.Tensor) -> torch.Tensor:
            orig_dtype = t.dtype
            t_f = t.float()
            t1, t2 = t_f[..., 0::2], t_f[..., 1::2]
            out = torch.stack([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)
            return out.flatten(-2).to(orig_dtype)

        return _rotate(q), _rotate(k)

    def _project_qkv(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq, d_model = x.shape
        qkv = self.qkv(x).view(bsz, seq, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

    def _merge_heads(self, y: torch.Tensor) -> torch.Tensor:
        bsz, nh, seq, hd = y.shape
        return y.transpose(1, 2).contiguous().view(bsz, seq, nh * hd)

    def _sdpa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q, k = self._apply_rope(q, k)
        drop_p = self.dropout if self.training else 0.0

        # FlashAttention-2 requires d_qk == d_v (and multiple-of-8 head dim).
        # When V is expanded with lifted features (d_v > d_qk), zero-pad Q and K
        # to match d_v (rounded up to a multiple of 8) while preserving exact
        # 1 / sqrt(head_dim) scaling so FlashAttention-2 runs natively without
        # silently falling back to slower backends.
        d_qk = q.size(-1)
        d_v = v.size(-1)
        scale = 1.0 / math.sqrt(self.head_dim)
        if self.pad_qk_for_flash and d_qk != d_v:
            target_d = ((max(d_qk, d_v) + 7) // 8) * 8
            if d_qk < target_d:
                q = F.pad(q, (0, target_d - d_qk))
                k = F.pad(k, (0, target_d - d_qk))
            if d_v < target_d:
                v = F.pad(v, (0, target_d - d_v))
        else:
            target_d = d_v

        if attn_mask is not None:
            if self.causal:
                seq = q.size(-2)
                causal_mask = torch.ones(
                    (seq, seq), dtype=torch.bool, device=q.device
                ).tril()
                if attn_mask.dtype == torch.bool:
                    mask = attn_mask & causal_mask
                else:
                    mask = attn_mask.masked_fill(~causal_mask, float("-inf"))
            else:
                mask = attn_mask
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=drop_p, is_causal=False, scale=scale
            )
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=drop_p, is_causal=self.causal, scale=scale
            )

        if target_d != d_v:
            out = out[..., :d_v]
        return out

    def flops_per_token(self, seq_len: int) -> float:
        """Analytical forward FLOPs per token for standard MHA."""
        d = self.d_model
        # QKV + O projections: 4 * 2 * D^2 = 8 D^2
        proj_flops = 8.0 * d * d
        # QK^T + AV matmuls: 2 * N * D + 2 * N * D = 4 N D
        attn_flops = 4.0 * seq_len * d
        rope_flops = 6.0 * d if self.use_rope else 0.0
        return proj_flops + attn_flops + rope_flops


@register_component("VanillaMHA")
class VanillaMHA(BaseAttention):
    """Baseline 1: Standard Multi-Head Attention using FlashAttention / SDPA."""

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        q, k, v = self._project_qkv(x)
        y = self._sdpa(q, k, v, attn_mask=attn_mask)
        return self.resid_drop(self.out_proj(self._merge_heads(y)))


@register_component("GatedVMHA")
class GatedVMHA(BaseAttention):
    """Baseline 1b: Standard MHA with an elementwise nonlinearity on V before SDPA.

        o_j = sum_i alpha_{ji} phi(v_i)

    Isolates query-independent nonlinear value lifting (zero extra params, O(ND) extra
    FLOPs, 100% FlashAttention-native) from query-adaptive pairwise value lifting.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        activation: str = "silu",
        dropout: float = 0.0,
        causal: bool = True,
        bias: bool = False,
        use_rope: bool = False,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            causal=causal,
            bias=bias,
            use_rope=use_rope,
            rope_theta=rope_theta,
        )
        self.activation_name = activation
        self.act_fn = get_activation(activation)

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        q, k, v = self._project_qkv(x)
        v = self.act_fn(v)
        y = self._sdpa(q, k, v, attn_mask=attn_mask)
        return self.resid_drop(self.out_proj(self._merge_heads(y)))

    def flops_per_token(self, seq_len: int) -> float:
        return super().flops_per_token(seq_len) + 2.0 * self.d_model


@register_component("ResGatedVMHA")
class ResGatedVMHA(BaseAttention):
    """Baseline 1c: Standard MHA with a residual elementwise nonlinearity on V before SDPA.

        v_eff = v_i + beta * phi(v_i),    o_j = sum_i alpha_{ji} v_eff

    Preserves the linear value copying pathway v_i (with beta initialized to `init_scale`,
    default 0.0 so step-0 behavior matches VanillaMHA while beta gets immediate non-zero
    gradients) while adding query-independent nonlinear value lifting at O(D) params/FLOPs.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        activation: str = "silu",
        init_scale: float = 0.0,
        dropout: float = 0.0,
        causal: bool = True,
        bias: bool = False,
        use_rope: bool = False,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            causal=causal,
            bias=bias,
            use_rope=use_rope,
            rope_theta=rope_theta,
        )
        self.activation_name = activation
        self.act_fn = get_activation(activation)
        self.beta = nn.Parameter(
            torch.full((1, n_heads, 1, self.head_dim), float(init_scale))
        )

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        q, k, v = self._project_qkv(x)
        v = v + self.beta * self.act_fn(v)
        y = self._sdpa(q, k, v, attn_mask=attn_mask)
        return self.resid_drop(self.out_proj(self._merge_heads(y)))

    def flops_per_token(self, seq_len: int) -> float:
        # Elementwise activation + scale + residual add: ~4 * D FLOPs/token
        return super().flops_per_token(seq_len) + 4.0 * self.d_model


class _AdaptiveFactorMixin(BaseAttention):
    """Shared rank-R factor projections T_1 (query), T_2 (key/val/input), T_3 (output)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rank: int = 8,
        value_source: ValueSource = "key",
        dropout: float = 0.0,
        causal: bool = True,
        bias: bool = False,
        zero_init_t3: bool = True,
        use_rope: bool = False,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            causal=causal,
            bias=bias,
            use_rope=use_rope,
            rope_theta=rope_theta,
        )
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")
        if value_source not in ("key", "value", "input"):
            raise ValueError(f"Unknown value_source {value_source!r}")

        self.rank = rank
        self.value_source: ValueSource = value_source

        scale = 1.0 / math.sqrt(self.head_dim)
        self.t1 = nn.Parameter(torch.randn(n_heads, self.head_dim, rank) * scale)
        if value_source == "input":
            self.t2_in = nn.Linear(d_model, n_heads * rank, bias=False)
            self.register_parameter("t2", None)
        else:
            self.t2 = nn.Parameter(torch.randn(n_heads, self.head_dim, rank) * scale)
            self.t2_in = None

        if zero_init_t3:
            self.t3 = nn.Parameter(torch.zeros(n_heads, rank, self.head_dim))
        else:
            self.t3 = nn.Parameter(
                torch.randn(n_heads, rank, self.head_dim) / math.sqrt(rank)
            )

    def _project_factors(
        self,
        x: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # a: (B, H, N, R)
        a = torch.einsum("bhnd,hdr->bhnr", q, self.t1)
        if self.value_source == "input":
            assert self.t2_in is not None
            bsz, seq, _ = x.shape
            b = self.t2_in(x).view(bsz, seq, self.n_heads, self.rank).transpose(1, 2)
        elif self.value_source == "value":
            assert self.t2 is not None
            b = torch.einsum("bhnd,hdr->bhnr", v, self.t2)
        else:
            assert self.t2 is not None
            b = torch.einsum("bhnd,hdr->bhnr", k, self.t2)
        return a, b

    def _factor_proj_flops_per_token(self) -> float:
        # T1(q): 2 * H * d * R = 2 D R
        # T3(z): 2 * H * R * d = 2 D R
        # T2: 2 * D * R (key/value) or 2 * D * (H * R) (input)
        t1_t3 = 4.0 * self.d_model * self.rank
        t2 = (
            2.0 * self.d_model * (self.n_heads * self.rank)
            if self.value_source == "input"
            else 2.0 * self.d_model * self.rank
        )
        return t1_t3 + t2


@register_component("PostAggGatedAttention")
class PostAggGatedAttention(_AdaptiveFactorMixin):
    """Baseline 2: Factorized Post-Aggregation Query-Gated Attention.

        b_bar_j = sum_i alpha_{ji} b_i
        o_j     = sum_i alpha_{ji} v_i + T_3 phi(int(a_j, b_bar_j))

    FlashAttention-native via a single SDPA call over [v_i, b_i].
    Shares the exact same parameters as PreAggNonlinearAttention.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rank: int = 8,
        interaction_mode: InteractionMode = "unified",
        activation: str = "silu",
        value_source: ValueSource = "key",
        dropout: float = 0.0,
        causal: bool = True,
        bias: bool = False,
        zero_init_t3: bool = True,
        use_rope: bool = False,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            rank=rank,
            value_source=value_source,
            dropout=dropout,
            causal=causal,
            bias=bias,
            zero_init_t3=zero_init_t3,
            use_rope=use_rope,
            rope_theta=rope_theta,
        )
        self.interaction = UnifiedBilinearAffine(n_heads, rank, mode=interaction_mode)
        self.activation_name = activation
        self.act_fn = get_activation(activation)

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        q, k, v = self._project_qkv(x)
        a, b = self._project_factors(x, q, k, v)

        # Single FlashAttention / SDPA call over concatenated [v, b]
        vb = torch.cat([v, b], dim=-1)
        agg = self._sdpa(q, k, vb, attn_mask=attn_mask)
        v_bar, b_bar = torch.split(agg, [self.head_dim, self.rank], dim=-1)

        z = self.act_fn(self.interaction(a, b_bar))
        adapt = torch.einsum("bhnr,hrd->bhnd", z, self.t3)
        y = v_bar + adapt
        return self.resid_drop(self.out_proj(self._merge_heads(y)))

    def flops_per_token(self, seq_len: int) -> float:
        base = super().flops_per_token(seq_len)
        proj = self._factor_proj_flops_per_token()
        # Extra SDPA AV matmul for R channels: 2 * N * H * R
        sdpa_extra = 2.0 * seq_len * self.n_heads * self.rank
        # Elementwise interaction + activation: ~6 * H * R
        elem = 6.0 * self.n_heads * self.rank
        return base + proj + sdpa_extra + elem


@register_component("LiftedValueAttention")
class LiftedValueAttention(_AdaptiveFactorMixin):
    """Proposed (FlashAttention-native): Separable Feature-Map Lifted Value Attention.

        psi_bar_j = sum_i alpha_{ji} psi(b_i)       (via single SDPA on [v_i, psi(b_i)])
        z_j       = readout(a_j, psi_bar_j)         (e.g. <xi(a_j), psi_bar_j>)
        o_j       = sum_i alpha_{ji} v_i + T_3 z_j
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rank: int = 8,
        lifting_type: str = "polynomial",
        lifting_kwargs: dict[str, Any] | None = None,
        value_source: ValueSource = "key",
        dropout: float = 0.0,
        causal: bool = True,
        bias: bool = False,
        zero_init_t3: bool = True,
        use_rope: bool = False,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            rank=rank,
            value_source=value_source,
            dropout=dropout,
            causal=causal,
            bias=bias,
            zero_init_t3=zero_init_t3,
            use_rope=use_rope,
            rope_theta=rope_theta,
        )
        self.lifting_type = lifting_type
        self.lifting: BaseLifting = build_lifting(
            lifting_type=lifting_type,
            n_heads=n_heads,
            rank=rank,
            **(lifting_kwargs or {}),
        )

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        q, k, v = self._project_qkv(x)
        a, b = self._project_factors(x, q, k, v)

        psi_k = self.lifting.lift_keys(b)  # (B, H, N, R * M)
        v_cat = torch.cat([v, psi_k], dim=-1)
        agg = self._sdpa(q, k, v_cat, attn_mask=attn_mask)
        v_bar, psi_bar = torch.split(
            agg, [self.head_dim, self.lifting.lifted_dim], dim=-1
        )

        z = self.lifting.readout(a, psi_bar)
        adapt = torch.einsum("bhnr,hrd->bhnd", z, self.t3)
        y = v_bar + adapt
        return self.resid_drop(self.out_proj(self._merge_heads(y)))

    def flops_per_token(self, seq_len: int) -> float:
        base = super().flops_per_token(seq_len)
        proj = self._factor_proj_flops_per_token()
        # Extra SDPA AV matmul for R * M lifted channels: 2 * N * H * R * M
        sdpa_extra = 2.0 * seq_len * self.n_heads * self.lifting.lifted_dim
        lift_flops = self.lifting.flops_per_token()
        return base + proj + sdpa_extra + lift_flops


@register_component("PreAggNonlinearAttention")
class PreAggNonlinearAttention(_AdaptiveFactorMixin):
    """Proposed (Exact Pairwise): Pre-Aggregation Nonlinear Value Attention.

        o_j = sum_i alpha_{ji} v_i + T_3 sum_i alpha_{ji} phi(int(a_j, b_i))

    Exact O(N^2 R) pairwise interaction before attention aggregation.
    Shares the exact same parameter structure as PostAggGatedAttention.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        rank: int = 8,
        interaction_mode: InteractionMode = "unified",
        activation: str = "silu",
        value_source: ValueSource = "key",
        dropout: float = 0.0,
        causal: bool = True,
        bias: bool = False,
        zero_init_t3: bool = True,
        use_rope: bool = False,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            rank=rank,
            value_source=value_source,
            dropout=dropout,
            causal=causal,
            bias=bias,
            zero_init_t3=zero_init_t3,
            use_rope=use_rope,
            rope_theta=rope_theta,
        )
        self.interaction = UnifiedBilinearAffine(n_heads, rank, mode=interaction_mode)
        self.activation_name = activation
        self.act_fn = get_activation(activation)
        self.attn_drop = nn.Dropout(dropout)

    def _compute_attn_weights(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q, k = self._apply_rope(q, k)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.causal:
            seq = q.size(-2)
            causal_mask = torch.ones(
                (seq, seq), dtype=torch.bool, device=q.device
            ).tril()
            scores = scores.masked_fill(~causal_mask, float("-inf"))
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attn_mask, float("-inf"))
            else:
                scores = scores + attn_mask
        attn = F.softmax(scores, dim=-1)
        return self.attn_drop(attn)

    def forward_with_pairwise_fn(
        self,
        x: torch.Tensor,
        pairwise_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute exact pre-aggregation with an arbitrary pairwise_fn(a_j, b_i) -> (B, H, N, N, R)."""
        q, k, v = self._project_qkv(x)
        a, b = self._project_factors(x, q, k, v)
        attn = self._compute_attn_weights(q, k, attn_mask=attn_mask)

        v_bar = torch.matmul(attn, v)
        phi_u = pairwise_fn(a.unsqueeze(3), b.unsqueeze(2))  # (B, H, N, N, R)
        z = torch.einsum("bhji,bhjir->bhjr", attn, phi_u)
        adapt = torch.einsum("bhnr,hrd->bhnd", z, self.t3)
        y = v_bar + adapt
        return self.resid_drop(self.out_proj(self._merge_heads(y)))

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.forward_with_pairwise_fn(
            x,
            lambda a_j, b_i: self.act_fn(self.interaction(a_j, b_i)),
            attn_mask=attn_mask,
        )

    def flops_per_token(self, seq_len: int) -> float:
        base = super().flops_per_token(seq_len)
        proj = self._factor_proj_flops_per_token()
        # Pairwise interaction + nonlinearity (~6 ops) + weighted sum (2 ops) per (j, i, h, r)
        # = 8 * N * H * R FLOPs per token
        pairwise = 8.0 * seq_len * self.n_heads * self.rank
        return base + proj + pairwise
