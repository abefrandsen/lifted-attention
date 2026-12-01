"""Modular Transformer components registered for `confluence.torch.DictModule`."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from confluence.torch import get_component_registry, register_component

# Ensure attention components are registered when this module is imported
import lifted_attention.attention  # noqa: F401


@register_component("RMSNorm")
class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


@register_component("TokenPosEmbedding")
class TokenPosEmbedding(nn.Module):
    """Token + optional learned positional embedding exposing `out_dim` for Confluence `$ref`."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_seq_len: int = 1024,
        use_pos_emb: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.out_dim = d_model
        self.max_seq_len = max_seq_len
        self.use_pos_emb = use_pos_emb

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model) if use_pos_emb else None
        self.drop = nn.Dropout(dropout)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq = token_ids.shape
        if seq > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq} exceeds max_seq_len {self.max_seq_len}"
            )
        h = self.tok_emb(token_ids)
        if self.pos_emb is not None:
            pos = torch.arange(seq, device=token_ids.device).unsqueeze(0).expand(bsz, seq)
            h = h + self.pos_emb(pos)
        return self.drop(h)

    def flops_per_token(self, seq_len: int) -> float:
        return float(self.d_model) if self.use_pos_emb else 0.0


@register_component("ContinuousPosEmbedding")
class ContinuousPosEmbedding(nn.Module):
    """Linear input projection + optional learned positional embedding for continuous sequences."""

    def __init__(
        self,
        in_dim: int,
        d_model: int,
        max_seq_len: int = 1024,
        use_pos_emb: bool = False,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model
        self.out_dim = d_model
        self.max_seq_len = max_seq_len
        self.use_pos_emb = use_pos_emb

        self.proj = nn.Linear(in_dim, d_model, bias=bias)
        self.pos_emb = nn.Embedding(max_seq_len, d_model) if use_pos_emb else None
        self.drop = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = inputs.shape
        if seq > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq} exceeds max_seq_len {self.max_seq_len}"
            )
        h = self.proj(inputs)
        if self.pos_emb is not None:
            pos = torch.arange(seq, device=inputs.device).unsqueeze(0).expand(bsz, seq)
            h = h + self.pos_emb(pos)
        return self.drop(h)

    def flops_per_token(self, seq_len: int) -> float:
        flops = 2.0 * self.in_dim * self.d_model
        if self.use_pos_emb:
            flops += float(self.d_model)
        return flops


@register_component("SwiGLUFFN")
class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=bias)
        self.w_down = nn.Linear(d_ff, d_model, bias=bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.w_down(F.silu(gate) * up))

    def flops_per_token(self, seq_len: int) -> float:
        # 3 matmuls of shape (D, d_ff): 3 * 2 * D * d_ff = 6 D d_ff
        return 6.0 * self.d_model * self.d_ff


@register_component("GELUFFN")
class GELUFFN(nn.Module):
    """Standard 2-layer GELU feed-forward network."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w_up = nn.Linear(d_model, d_ff, bias=bias)
        self.w_down = nn.Linear(d_ff, d_model, bias=bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.gelu(self.w_up(x))))

    def flops_per_token(self, seq_len: int) -> float:
        return 4.0 * self.d_model * self.d_ff


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer block with a registry-resolved attention core."""

    def __init__(
        self,
        d_model: int,
        attn_type: str,
        attn_params: dict[str, Any],
        d_ff: int,
        ffn_type: Literal["swiglu", "gelu"] = "swiglu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        reg = get_component_registry()
        if attn_type not in reg:
            raise ValueError(
                f"Unknown attn_type {attn_type!r}. Registered: {sorted(reg)}"
            )
        attn_cls = reg[attn_type]
        merged_attn_params = {"d_model": d_model, **attn_params}

        self.norm1 = RMSNorm(d_model)
        self.attn = attn_cls(**merged_attn_params)
        self.norm2 = RMSNorm(d_model)
        if ffn_type == "swiglu":
            self.ffn: nn.Module = SwiGLUFFN(d_model, d_ff, dropout=dropout)
        elif ffn_type == "gelu":
            self.ffn = GELUFFN(d_model, d_ff, dropout=dropout)
        else:
            raise ValueError(f"Unknown ffn_type {ffn_type!r}")

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask)
        x = x + self.ffn(self.norm2(x))
        return x

    def flops_per_token(self, seq_len: int) -> float:
        return self.attn.flops_per_token(seq_len) + self.ffn.flops_per_token(seq_len)


@register_component("TransformerStack")
class TransformerStack(nn.Module):
    """Stack of N identical Pre-RMSNorm Transformer blocks."""

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        attn_type: str = "VanillaMHA",
        attn_params: dict[str, Any] | None = None,
        d_ff: int = 512,
        ffn_type: Literal["swiglu", "gelu"] = "swiglu",
        dropout: float = 0.0,
        final_norm: bool = True,
    ) -> None:
        super().__init__()
        self.n_layers = n_layers
        self.d_model = d_model
        self.out_dim = d_model
        self.attn_type = attn_type

        params = dict(attn_params or {})
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    attn_type=attn_type,
                    attn_params=params,
                    d_ff=d_ff,
                    ffn_type=ffn_type,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm_f = RMSNorm(d_model) if final_norm else nn.Identity()

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, attn_mask=attn_mask)
        return self.norm_f(x)

    def flops_per_token(self, seq_len: int) -> float:
        return sum(block.flops_per_token(seq_len) for block in self.blocks)


@register_component("LMHead")
class LMHead(nn.Module):
    """Linear language modeling / classification head."""

    def __init__(self, in_features: int, vocab_size: int, bias: bool = False) -> None:
        super().__init__()
        self.in_features = in_features
        self.vocab_size = vocab_size
        self.proj = nn.Linear(in_features, vocab_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

    def flops_per_token(self, seq_len: int) -> float:
        return 2.0 * self.in_features * self.vocab_size
