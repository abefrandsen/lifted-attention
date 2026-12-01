"""Mathematical equivalence, causality, parameter-parity, and gradient tests for LAttenT."""

from __future__ import annotations

import pytest
import torch

from lifted_attention.attention import (
    LiftedValueAttention,
    PostAggGatedAttention,
    PreAggNonlinearAttention,
    VanillaMHA,
)
from lifted_attention.flops import count_params
from lifted_attention.lifting import FourierLifting, PolynomialLifting


def _copy_qkv_out(src: VanillaMHA, dst: VanillaMHA) -> None:
    with torch.no_grad():
        dst.qkv.weight.copy_(src.qkv.weight)
        dst.out_proj.weight.copy_(src.out_proj.weight)


def _copy_adaptive_weights(src, dst) -> None:
    with torch.no_grad():
        dst.qkv.weight.copy_(src.qkv.weight)
        dst.out_proj.weight.copy_(src.out_proj.weight)
        dst.t1.copy_(src.t1)
        if src.t2 is not None and dst.t2 is not None:
            dst.t2.copy_(src.t2)
        if src.t2_in is not None and dst.t2_in is not None:
            dst.t2_in.weight.copy_(src.t2_in.weight)
        dst.t3.copy_(src.t3)


def test_zero_init_t3_matches_vanilla_mha() -> None:
    """With zero-initialized T_3, all adaptive variants start identical to VanillaMHA."""
    torch.manual_seed(0)
    x = torch.randn(2, 12, 32)
    vanilla = VanillaMHA(d_model=32, n_heads=4, causal=True).eval()
    ref_out = vanilla(x)

    variants = [
        PostAggGatedAttention(d_model=32, n_heads=4, rank=4, zero_init_t3=True).eval(),
        LiftedValueAttention(
            d_model=32, n_heads=4, rank=4, lifting_type="polynomial", zero_init_t3=True
        ).eval(),
        LiftedValueAttention(
            d_model=32, n_heads=4, rank=4, lifting_type="chebyshev", zero_init_t3=True
        ).eval(),
        LiftedValueAttention(
            d_model=32, n_heads=4, rank=4, lifting_type="fourier", zero_init_t3=True
        ).eval(),
        LiftedValueAttention(
            d_model=32, n_heads=4, rank=4, lifting_type="neural", zero_init_t3=True
        ).eval(),
        PreAggNonlinearAttention(d_model=32, n_heads=4, rank=4, zero_init_t3=True).eval(),
    ]
    for mod in variants:
        _copy_qkv_out(vanilla, mod)
        out = mod(x)
        assert torch.allclose(out, ref_out, atol=1e-5), f"{type(mod).__name__} diverged at zero init"


@pytest.mark.parametrize("mode", ["unified", "multiplicative", "additive"])
def test_identity_activation_postagg_equals_preagg(mode: str) -> None:
    """Factorization theorem: with linear phi=identity, Pre-Agg == Post-Agg identically."""
    torch.manual_seed(1)
    x = torch.randn(2, 16, 32)
    post = PostAggGatedAttention(
        d_model=32,
        n_heads=4,
        rank=6,
        interaction_mode=mode,
        activation="identity",
        zero_init_t3=False,
    ).eval()
    pre = PreAggNonlinearAttention(
        d_model=32,
        n_heads=4,
        rank=6,
        interaction_mode=mode,
        activation="identity",
        zero_init_t3=False,
    ).eval()
    _copy_adaptive_weights(post, pre)
    with torch.no_grad():
        if post.interaction.gamma_logit is not None:
            pre.interaction.gamma_logit.copy_(post.interaction.gamma_logit)
        pre.interaction.bias.copy_(post.interaction.bias)

    out_post = post(x)
    out_pre = pre(x)
    assert torch.allclose(out_post, out_pre, atol=1e-5)


def test_nonlinear_activation_postagg_differs_from_preagg() -> None:
    """With nonlinear phi=silu, Pre-Agg and Post-Agg are strictly distinct."""
    torch.manual_seed(2)
    x = torch.randn(2, 16, 32)
    post = PostAggGatedAttention(
        d_model=32, n_heads=4, rank=6, activation="silu", zero_init_t3=False
    ).eval()
    pre = PreAggNonlinearAttention(
        d_model=32, n_heads=4, rank=6, activation="silu", zero_init_t3=False
    ).eval()
    _copy_adaptive_weights(post, pre)
    with torch.no_grad():
        pre.interaction.gamma_logit.copy_(post.interaction.gamma_logit)
        pre.interaction.bias.copy_(post.interaction.bias)

    out_post = post(x)
    out_pre = pre(x)
    max_diff = (out_post - out_pre).abs().max().item()
    assert max_diff > 1e-3, f"Expected Pre-Agg != Post-Agg for SiLU, got max_diff={max_diff}"


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("mode", ["unified", "multiplicative", "additive"])
def test_polynomial_lifting_exact_equivalence_to_preagg(degree: int, mode: str) -> None:
    """FlashAttention-native PolynomialLifting must match explicit O(N^2 R) Pre-Agg exactly."""
    torch.manual_seed(3 + degree)
    x = torch.randn(2, 12, 32) * 0.5  # moderate scale for float32 cubic precision
    lifted = LiftedValueAttention(
        d_model=32,
        n_heads=4,
        rank=4,
        lifting_type="polynomial",
        lifting_kwargs={
            "degree": degree,
            "interaction_mode": mode,
            "normalize_inputs": False,
        },
        zero_init_t3=False,
    ).eval()
    assert isinstance(lifted.lifting, PolynomialLifting)
    with torch.no_grad():
        lifted.lifting.poly_weights.normal_(0.0, 0.4)
        lifted.lifting.interaction.bias.normal_(0.0, 0.3)
        if lifted.lifting.interaction.gamma_logit is not None:
            lifted.lifting.interaction.gamma_logit.normal_(0.0, 1.0)

    pre = PreAggNonlinearAttention(
        d_model=32, n_heads=4, rank=4, interaction_mode=mode, zero_init_t3=False
    ).eval()
    _copy_adaptive_weights(lifted, pre)

    out_lifted = lifted(x)
    out_pre = pre.forward_with_pairwise_fn(
        x,
        lambda a_j, b_i: lifted.lifting.eval_explicit(
            lifted.lifting.interaction(a_j, b_i)
        ),
    )
    assert torch.allclose(out_lifted, out_pre, atol=1e-4, rtol=1e-4)


def test_fourier_lifting_exact_equivalence_to_preagg() -> None:
    """FlashAttention-native FourierLifting must match explicit pairwise cosine sum exactly."""
    torch.manual_seed(7)
    x = torch.randn(2, 12, 32)
    lifted = LiftedValueAttention(
        d_model=32,
        n_heads=4,
        rank=4,
        lifting_type="fourier",
        lifting_kwargs={"n_freqs": 3},
        zero_init_t3=False,
    ).eval()
    assert isinstance(lifted.lifting, FourierLifting)

    pre = PreAggNonlinearAttention(
        d_model=32, n_heads=4, rank=4, zero_init_t3=False
    ).eval()
    _copy_adaptive_weights(lifted, pre)

    out_lifted = lifted(x)
    out_pre = pre.forward_with_pairwise_fn(x, lifted.lifting.eval_explicit)
    assert torch.allclose(out_lifted, out_pre, atol=1e-5)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: VanillaMHA(d_model=32, n_heads=4, causal=True),
        lambda: PostAggGatedAttention(d_model=32, n_heads=4, rank=4, causal=True, zero_init_t3=False),
        lambda: LiftedValueAttention(d_model=32, n_heads=4, rank=4, lifting_type="polynomial", causal=True, zero_init_t3=False),
        lambda: LiftedValueAttention(d_model=32, n_heads=4, rank=4, lifting_type="chebyshev", causal=True, zero_init_t3=False),
        lambda: LiftedValueAttention(d_model=32, n_heads=4, rank=4, lifting_type="fourier", causal=True, zero_init_t3=False),
        lambda: LiftedValueAttention(d_model=32, n_heads=4, rank=4, lifting_type="neural", causal=True, zero_init_t3=False),
        lambda: PreAggNonlinearAttention(d_model=32, n_heads=4, rank=4, causal=True, zero_init_t3=False),
    ],
)
def test_causality_no_future_leakage(factory) -> None:
    """Perturbing tokens after index t must not affect outputs at positions <= t."""
    torch.manual_seed(11)
    mod = factory().eval()
    x1 = torch.randn(2, 10, 32)
    x2 = x1.clone()
    x2[:, 5:, :] = torch.randn_like(x2[:, 5:, :])

    y1 = mod(x1)
    y2 = mod(x2)
    assert torch.allclose(y1[:, :5, :], y2[:, :5, :], atol=1e-5)


@pytest.mark.parametrize("value_source", ["key", "value", "input"])
@pytest.mark.parametrize("mode", ["unified", "multiplicative", "additive"])
def test_postagg_and_preagg_identical_param_counts(value_source: str, mode: str) -> None:
    """Post-Agg and Pre-Agg must have the exact same parameter count."""
    post = PostAggGatedAttention(
        d_model=64, n_heads=4, rank=8, value_source=value_source, interaction_mode=mode
    )
    pre = PreAggNonlinearAttention(
        d_model=64, n_heads=4, rank=8, value_source=value_source, interaction_mode=mode
    )
    assert count_params(post) == count_params(pre)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: VanillaMHA(d_model=32, n_heads=4),
        lambda: PostAggGatedAttention(d_model=32, n_heads=4, rank=4, zero_init_t3=False),
        lambda: LiftedValueAttention(d_model=32, n_heads=4, rank=4, lifting_type="polynomial", zero_init_t3=False),
        lambda: LiftedValueAttention(d_model=32, n_heads=4, rank=4, lifting_type="chebyshev", zero_init_t3=False),
        lambda: LiftedValueAttention(d_model=32, n_heads=4, rank=4, lifting_type="fourier", zero_init_t3=False),
        lambda: LiftedValueAttention(d_model=32, n_heads=4, rank=4, lifting_type="neural", zero_init_t3=False),
        lambda: PreAggNonlinearAttention(d_model=32, n_heads=4, rank=4, zero_init_t3=False),
    ],
)
def test_gradients_flow_to_all_parameters(factory) -> None:
    """Every parameter receives a finite gradient during backpropagation."""
    torch.manual_seed(13)
    mod = factory()
    x = torch.randn(2, 8, 32, requires_grad=True)
    loss = mod(x).pow(2).mean()
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, p in mod.named_parameters():
        assert p.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient for {name}"


def test_rope_zero_init_and_polynomial_exact_equivalence() -> None:
    """With use_rope=True, zero-init matches VanillaMHA(use_rope=True), and PolynomialLifting
    still matches explicit O(N^2 R) PreAggNonlinearAttention (factors projected pre-RoPE)."""
    torch.manual_seed(21)
    x = torch.randn(2, 12, 32)

    vanilla_no_rope = VanillaMHA(d_model=32, n_heads=4, causal=True, use_rope=False).eval()
    vanilla_rope = VanillaMHA(d_model=32, n_heads=4, causal=True, use_rope=True).eval()
    _copy_qkv_out(vanilla_no_rope, vanilla_rope)
    # RoPE should meaningfully change outputs vs. no-RoPE
    assert not torch.allclose(vanilla_no_rope(x), vanilla_rope(x), atol=1e-3)

    # Zero-init adaptive variants with RoPE match VanillaMHA(use_rope=True)
    ref_out = vanilla_rope(x)
    for mod in [
        PostAggGatedAttention(d_model=32, n_heads=4, rank=4, zero_init_t3=True, use_rope=True).eval(),
        LiftedValueAttention(d_model=32, n_heads=4, rank=4, lifting_type="chebyshev", zero_init_t3=True, use_rope=True).eval(),
        PreAggNonlinearAttention(d_model=32, n_heads=4, rank=4, zero_init_t3=True, use_rope=True).eval(),
    ]:
        _copy_qkv_out(vanilla_rope, mod)
        assert torch.allclose(mod(x), ref_out, atol=1e-5)

    # Exact algebraic equivalence of PolynomialLifting(degree=2) vs. explicit PreAgg under RoPE
    lifted = LiftedValueAttention(
        d_model=32, n_heads=4, rank=4, lifting_type="polynomial",
        lifting_kwargs={"degree": 2, "normalize_inputs": False},
        zero_init_t3=False, use_rope=True,
    ).eval()
    pre = PreAggNonlinearAttention(
        d_model=32, n_heads=4, rank=4, zero_init_t3=False, use_rope=True
    ).eval()
    _copy_adaptive_weights(lifted, pre)
    assert isinstance(lifted.lifting, PolynomialLifting)
    out_lifted = lifted(x)
    out_pre = pre.forward_with_pairwise_fn(
        x,
        lambda a_j, b_i: lifted.lifting.eval_explicit(
            lifted.lifting.interaction(a_j, b_i)
        ),
    )
    assert torch.allclose(out_lifted, out_pre, atol=1e-4, rtol=1e-4)


def test_rope_preserves_causality() -> None:
    """Changing future tokens must not alter earlier positions when use_rope=True."""
    torch.manual_seed(22)
    x1 = torch.randn(2, 10, 32)
    x2 = x1.clone()
    x2[:, 5:, :] = torch.randn_like(x2[:, 5:, :])

    for mod in [
        VanillaMHA(d_model=32, n_heads=4, causal=True, use_rope=True).eval(),
        LiftedValueAttention(d_model=32, n_heads=4, rank=4, lifting_type="chebyshev", zero_init_t3=False, causal=True, use_rope=True).eval(),
        PreAggNonlinearAttention(d_model=32, n_heads=4, rank=4, zero_init_t3=False, causal=True, use_rope=True).eval(),
    ]:
        assert torch.allclose(mod(x1)[:, :5, :], mod(x2)[:, :5, :], atol=1e-5)


def test_pad_qk_for_flash_is_mathematically_exact() -> None:
    """Zero-padding Q/K to match expanded V width with explicit 1/sqrt(head_dim) scale
    must produce identical outputs to unpadded mismatched-dim SDPA."""
    torch.manual_seed(33)
    x = torch.randn(2, 10, 32)
    m_pad = LiftedValueAttention(
        d_model=32, n_heads=4, rank=5, lifting_type="chebyshev",
        lifting_kwargs={"degree": 2}, zero_init_t3=False, causal=True,
    ).eval()
    m_raw = LiftedValueAttention(
        d_model=32, n_heads=4, rank=5, lifting_type="chebyshev",
        lifting_kwargs={"degree": 2}, zero_init_t3=False, causal=True,
    ).eval()
    m_raw.load_state_dict(m_pad.state_dict())
    m_pad.pad_qk_for_flash = True
    m_raw.pad_qk_for_flash = False
    assert torch.allclose(m_pad(x), m_raw(x), atol=1e-5)
