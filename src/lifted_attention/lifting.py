"""Pairwise interaction and FlashAttention-native separable feature-map lifting modules."""

from __future__ import annotations

import math
from typing import Any, Callable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

InteractionMode = Literal["unified", "multiplicative", "additive"]


def get_activation(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return a scalar nonlinearity by name."""
    key = name.lower()
    if key == "silu":
        return F.silu
    if key == "gelu":
        return F.gelu
    if key == "relu":
        return F.relu
    if key == "tanh":
        return torch.tanh
    if key == "identity":
        return lambda x: x
    raise ValueError(
        f"Unknown activation {name!r}. Expected one of: silu, gelu, relu, tanh, identity."
    )


class UnifiedBilinearAffine(nn.Module):
    """Unified bilinear-affine pairwise interaction:

        int(a, b) = gamma * (a * b) + (1 - gamma) * (a + b) + bias

    where gamma = sigmoid(gamma_logit) in (0, 1) when mode == "unified",
    gamma = 1 when mode == "multiplicative", and gamma = 0 when mode == "additive".
    """

    def __init__(
        self,
        n_heads: int,
        rank: int,
        mode: InteractionMode = "unified",
        init_gamma_logit: float = 0.0,
    ) -> None:
        super().__init__()
        if mode not in ("unified", "multiplicative", "additive"):
            raise ValueError(f"Unknown interaction mode {mode!r}")
        self.n_heads = n_heads
        self.rank = rank
        self.mode: InteractionMode = mode

        if mode == "unified":
            self.gamma_logit = nn.Parameter(
                torch.full((n_heads, rank), float(init_gamma_logit))
            )
        else:
            self.register_parameter("gamma_logit", None)

        self.bias = nn.Parameter(torch.zeros(n_heads, rank))

    def gamma(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """Return effective mixing weight gamma of shape (H, R)."""
        if self.mode == "unified":
            assert self.gamma_logit is not None
            return torch.sigmoid(self.gamma_logit)
        val = 1.0 if self.mode == "multiplicative" else 0.0
        return torch.full((self.n_heads, self.rank), val, dtype=dtype, device=device)

    def linear_coeffs(
        self, a: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Express int(a, b) = p(a) * b + q(a), returning (p, q) matching a's shape."""
        # a: (B, H, N, R)
        g = self.gamma(a.dtype, a.device).view(1, self.n_heads, 1, self.rank)
        c = self.bias.view(1, self.n_heads, 1, self.rank)
        p = g * a + (1.0 - g)
        q = (1.0 - g) * a + c
        return p, q

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Compute int(a, b) for broadcastable (a, b) with H at dim=1 and R at dim=-1."""
        g = self.gamma(a.dtype, a.device)
        c = self.bias
        # Broadcast (H, R) to match a.ndim (4 for post-agg, 5 for pre-agg pairwise)
        view_shape = [1, self.n_heads] + [1] * (a.ndim - 3) + [self.rank]
        g = g.view(*view_shape)
        c = c.view(*view_shape)
        return g * (a * b) + (1.0 - g) * (a + b) + c


class BaseLifting(nn.Module):
    """Interface for FlashAttention-native key lifting psi(b) and query readout xi(a)."""

    n_heads: int
    rank: int
    basis_dim: int

    @property
    def lifted_dim(self) -> int:
        """Total extra channels packed into V per head: rank * basis_dim."""
        return self.rank * self.basis_dim

    def lift_keys(self, b: torch.Tensor) -> torch.Tensor:
        """Map b: (B, H, N, R) -> psi(b): (B, H, N, R * basis_dim)."""
        raise NotImplementedError

    def readout(self, a: torch.Tensor, agg_psi: torch.Tensor) -> torch.Tensor:
        """Combine query factor a: (B, H, N, R) with aggregated psi: (B, H, N, R * basis_dim)
        into z: (B, H, N, R).
        """
        raise NotImplementedError

    def flops_per_token(self) -> float:
        """Approximate extra FLOPs per token across all heads (excluding SDPA matmul)."""
        return float(4 * self.n_heads * self.rank * self.basis_dim)


class PolynomialLifting(BaseLifting):
    """Exact FlashAttention-native lifting for a degree-p polynomial phi(int(a, b)):

        phi(u) = w_0 + w_1 * u + w_2 * u^2 [+ w_3 * u^3]

    where u = int(a, b) = p(a) * b + q(a).
    Packs moments psi(b) = [b, b^2, ..., b^p] into V so standard SDPA computes
    M_k = E_{i ~ alpha_j}[b_i^k], then reconstructs E[phi(int(a_j, b_i))] exactly.
    """

    def __init__(
        self,
        n_heads: int,
        rank: int,
        degree: int = 2,
        interaction_mode: InteractionMode = "unified",
        normalize_inputs: bool = True,
        init_poly_weights: tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        if degree not in (1, 2, 3):
            raise ValueError(f"PolynomialLifting supports degree in {{1, 2, 3}}, got {degree}")
        self.n_heads = n_heads
        self.rank = rank
        self.degree = degree
        self.basis_dim = degree
        self.normalize_inputs = normalize_inputs
        self.interaction = UnifiedBilinearAffine(n_heads, rank, mode=interaction_mode)

        # Polynomial coefficients [w_0, w_1, ..., w_degree] per (head, rank)
        if init_poly_weights is not None:
            if len(init_poly_weights) != degree + 1:
                raise ValueError(
                    f"init_poly_weights must have length {degree + 1}, got {len(init_poly_weights)}"
                )
            init_w = torch.tensor(init_poly_weights, dtype=torch.float32)
        else:
            # Default: smooth SiLU-like quadratic/cubic around 0: 0.0 + 0.5*u + 0.25*u^2 [+ 0.0*u^3]
            defaults = [0.0, 0.5, 0.25, 0.0][: degree + 1]
            init_w = torch.tensor(defaults, dtype=torch.float32)
        self.poly_weights = nn.Parameter(
            init_w.view(1, 1, degree + 1).repeat(n_heads, rank, 1)
        )

    def _bound(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x) if self.normalize_inputs else x

    def lift_keys(self, b: torch.Tensor) -> torch.Tensor:
        b = self._bound(b)
        powers = [b]
        cur = b
        for _ in range(2, self.degree + 1):
            cur = cur * b
            powers.append(cur)
        # (B, H, N, degree, R) -> (B, H, N, degree * R)
        return torch.cat(powers, dim=-1)

    def readout(self, a: torch.Tensor, agg_psi: torch.Tensor) -> torch.Tensor:
        a = self._bound(a)
        p, q = self.interaction.linear_coeffs(a)
        moments = torch.split(agg_psi, self.rank, dim=-1)  # M_1, [M_2, [M_3]]

        # w[..., k] has shape (1, H, 1, R)
        w = [
            self.poly_weights[:, :, k].view(1, self.n_heads, 1, self.rank)
            for k in range(self.degree + 1)
        ]

        m1 = moments[0]
        eu1 = p * m1 + q
        out = w[0] + w[1] * eu1

        if self.degree >= 2:
            m2 = moments[1]
            eu2 = (p * p) * m2 + 2.0 * p * q * m1 + (q * q)
            out = out + w[2] * eu2

        if self.degree >= 3:
            m3 = moments[2]
            eu3 = (
                (p * p * p) * m3
                + 3.0 * (p * p) * q * m2
                + 3.0 * p * (q * q) * m1
                + (q * q * q)
            )
            out = out + w[3] * eu3

        return out

    def eval_explicit(self, u: torch.Tensor) -> torch.Tensor:
        """Evaluate the exact scalar polynomial phi(u) for testing equivalence."""
        view_shape = [1, self.n_heads] + [1] * (u.ndim - 3) + [self.rank]
        out = self.poly_weights[:, :, 0].view(*view_shape).expand_as(u)
        cur = u
        for k in range(1, self.degree + 1):
            out = out + self.poly_weights[:, :, k].view(*view_shape) * cur
            if k < self.degree:
                cur = cur * u
        return out


class ChebyshevLifting(BaseLifting):
    """Well-conditioned orthogonal Chebyshev basis lifting on tanh-bounded inputs:

        psi(b) = [T_1(b), T_2(b), ..., T_d(b)]
        xi(a)  = W_xi @ [1, T_1(a), ..., T_d(a)]

    with z_j = sum_m xi_m(a_j) * E[psi_m(b_i)] + bias(a_j).
    Every basis element stays in [-1, 1], avoiding monomial blowup.
    """

    def __init__(self, n_heads: int, rank: int, degree: int = 3) -> None:
        super().__init__()
        if degree < 1:
            raise ValueError(f"Chebyshev degree must be >= 1, got {degree}")
        self.n_heads = n_heads
        self.rank = rank
        self.degree = degree
        self.basis_dim = degree
        # Bilinear Chebyshev core: maps query basis [T_0(a)..T_d(a)] -> readout weights over [T_1(b)..T_d(b)]
        # Shape: (H, R, degree + 1, degree)
        self.core = nn.Parameter(
            torch.randn(n_heads, rank, degree + 1, degree) / math.sqrt(degree + 1)
        )
        # Constant-in-b term: maps [T_0(a)..T_d(a)] -> scalar offset per (H, R)
        self.query_bias = nn.Parameter(torch.zeros(n_heads, rank, degree + 1))

    @staticmethod
    def _cheb_basis(x: torch.Tensor, degree: int, include_t0: bool) -> torch.Tensor:
        """Compute Chebyshev polynomials [T_0?, T_1, ..., T_degree] of x in (-1, 1)."""
        t0 = torch.ones_like(x)
        t1 = x
        terms = [t0, t1] if include_t0 else [t1]
        prev2, prev1 = t0, t1
        for _ in range(2, degree + 1):
            cur = 2.0 * x * prev1 - prev2
            terms.append(cur)
            prev2, prev1 = prev1, cur
        return torch.stack(terms, dim=-1)  # (..., R, M)

    def lift_keys(self, b: torch.Tensor) -> torch.Tensor:
        b = torch.tanh(b)
        psi = self._cheb_basis(b, self.degree, include_t0=False)  # (B, H, N, R, d)
        bsz, nh, seq, r, d = psi.shape
        return psi.reshape(bsz, nh, seq, r * d)

    def readout(self, a: torch.Tensor, agg_psi: torch.Tensor) -> torch.Tensor:
        a = torch.tanh(a)
        bsz, nh, seq, _ = a.shape
        qa = self._cheb_basis(a, self.degree, include_t0=True)  # (B, H, N, R, d+1)
        psi_bar = agg_psi.view(bsz, nh, seq, self.rank, self.degree)  # (B, H, N, R, d)
        # xi(a): (B, H, N, R, d)
        xi = torch.einsum("bhnrk,hrkm->bhnrm", qa, self.core)
        out = (xi * psi_bar).sum(dim=-1)
        q_term = torch.einsum("bhnrk,hrk->bhnr", qa, self.query_bias)
        return out + q_term

    def flops_per_token(self) -> float:
        return float(2 * self.n_heads * self.rank * (self.degree + 1) * self.degree)


class FourierLifting(BaseLifting):
    """Exact shift-invariant Fourier lifting for f(a, b) = sum_k w_k cos(omega_k (a - b) + theta_k).

    Uses the trigonometric identity:
        cos(w(a - b) + th) = cos(wa + th) cos(wb) + sin(wa + th) sin(wb)
    so psi(b) = [cos(wb), sin(wb)] and xi(a) = [w cos(wa + th), w sin(wa + th)].
    """

    def __init__(self, n_heads: int, rank: int, n_freqs: int = 2) -> None:
        super().__init__()
        if n_freqs < 1:
            raise ValueError(f"n_freqs must be >= 1, got {n_freqs}")
        self.n_heads = n_heads
        self.rank = rank
        self.n_freqs = n_freqs
        self.basis_dim = 2 * n_freqs

        self.omega = nn.Parameter(torch.randn(n_heads, rank, n_freqs))
        self.phase = nn.Parameter(torch.zeros(n_heads, rank, n_freqs))
        self.weights = nn.Parameter(
            torch.full((n_heads, rank, n_freqs), 1.0 / math.sqrt(n_freqs))
        )

    def lift_keys(self, b: torch.Tensor) -> torch.Tensor:
        # b: (B, H, N, R) -> (B, H, N, R, K)
        ang = b.unsqueeze(-1) * self.omega.view(1, self.n_heads, 1, self.rank, self.n_freqs)
        psi = torch.cat([torch.cos(ang), torch.sin(ang)], dim=-1)  # (B, H, N, R, 2K)
        bsz, nh, seq, r, m = psi.shape
        return psi.reshape(bsz, nh, seq, r * m)

    def readout(self, a: torch.Tensor, agg_psi: torch.Tensor) -> torch.Tensor:
        bsz, nh, seq, _ = a.shape
        w_view = self.omega.view(1, self.n_heads, 1, self.rank, self.n_freqs)
        th_view = self.phase.view(1, self.n_heads, 1, self.rank, self.n_freqs)
        amp_view = self.weights.view(1, self.n_heads, 1, self.rank, self.n_freqs)

        ang = a.unsqueeze(-1) * w_view + th_view
        xi = torch.cat([amp_view * torch.cos(ang), amp_view * torch.sin(ang)], dim=-1)
        psi_bar = agg_psi.view(bsz, nh, seq, self.rank, self.basis_dim)
        return (xi * psi_bar).sum(dim=-1)

    def eval_explicit(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Evaluate exact pairwise sum_k w_k cos(omega_k (a_j - b_i) + phase_k) for testing."""
        # a: (B, H, N, 1, R), b: (B, H, 1, N, R)
        diff = (a - b).unsqueeze(-1)  # (B, H, N, N, R, 1)
        w_view = self.omega.view(1, self.n_heads, 1, 1, self.rank, self.n_freqs)
        th_view = self.phase.view(1, self.n_heads, 1, 1, self.rank, self.n_freqs)
        amp_view = self.weights.view(1, self.n_heads, 1, 1, self.rank, self.n_freqs)
        return (amp_view * torch.cos(diff * w_view + th_view)).sum(dim=-1)


class NeuralFeatureLifting(BaseLifting):
    """Learned neural feature-map lifting:

        psi(b) = phi(W_psi b + b_psi) in R^{R x M}
        xi(a)  = phi(W_xi  a + b_xi)  in R^{R x M}

    Directly learns separable nonlinear key/query feature maps aggregated by
    FlashAttention without fixing an analytic phi.
    """

    def __init__(
        self,
        n_heads: int,
        rank: int,
        basis_dim: int = 4,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        if basis_dim < 1:
            raise ValueError(f"basis_dim must be >= 1, got {basis_dim}")
        self.n_heads = n_heads
        self.rank = rank
        self.basis_dim = basis_dim
        self.act_fn = get_activation(activation)

        # Per-head linear lifting from R -> R * M, with nonlinearity
        self.w_psi = nn.Parameter(
            torch.randn(n_heads, rank, rank * basis_dim) / math.sqrt(rank)
        )
        self.b_psi = nn.Parameter(torch.zeros(n_heads, rank * basis_dim))

        self.w_xi = nn.Parameter(
            torch.randn(n_heads, rank, rank * basis_dim) / math.sqrt(rank)
        )
        self.b_xi = nn.Parameter(torch.zeros(n_heads, rank * basis_dim))

    def lift_keys(self, b: torch.Tensor) -> torch.Tensor:
        # b: (B, H, N, R) -> (B, H, N, R * M)
        out = torch.einsum("bhnr,hrm->bhnm", b, self.w_psi) + self.b_psi.view(
            1, self.n_heads, 1, -1
        )
        return self.act_fn(out)

    def readout(self, a: torch.Tensor, agg_psi: torch.Tensor) -> torch.Tensor:
        bsz, nh, seq, _ = a.shape
        xi = torch.einsum("bhnr,hrm->bhnm", a, self.w_xi) + self.b_xi.view(
            1, self.n_heads, 1, -1
        )
        xi = self.act_fn(xi).view(bsz, nh, seq, self.rank, self.basis_dim)
        psi_bar = agg_psi.view(bsz, nh, seq, self.rank, self.basis_dim)
        return (xi * psi_bar).sum(dim=-1) / math.sqrt(self.basis_dim)

    def flops_per_token(self) -> float:
        # Two per-head matmuls R -> R*M plus elementwise readout
        return float(4 * self.n_heads * self.rank * self.rank * self.basis_dim)


def build_lifting(
    lifting_type: str,
    n_heads: int,
    rank: int,
    **kwargs: Any,
) -> BaseLifting:
    """Factory for FlashAttention-native lifting modules."""
    key = lifting_type.lower()
    if key == "polynomial":
        return PolynomialLifting(n_heads=n_heads, rank=rank, **kwargs)
    if key == "chebyshev":
        return ChebyshevLifting(n_heads=n_heads, rank=rank, **kwargs)
    if key == "fourier":
        return FourierLifting(n_heads=n_heads, rank=rank, **kwargs)
    if key in ("neural", "neural_feature"):
        return NeuralFeatureLifting(n_heads=n_heads, rank=rank, **kwargs)
    raise ValueError(
        f"Unknown lifting_type {lifting_type!r}. "
        "Expected one of: polynomial, chebyshev, fourier, neural."
    )
