"""Integration tests for Confluence DictModule configs, FLOPs matching, and Contour logging."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
from confluence.torch import DictModule
from contour import ContourGraph, compare_runs, find_check_issues

from lifted_attention.experiment import build_model_and_config, open_contour_run
from lifted_attention.flops import solve_matched_d_ff

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_YAML = REPO_ROOT / "configs" / "model_base.yaml"
CONTOUR_YAML = REPO_ROOT / "contour" / "contour.yaml"


@pytest.mark.parametrize(
    "overrides",
    [
        [],
        ["params.attn_type=PostAggGatedAttention", "params.attn_params.rank=4"],
        [
            "params.attn_type=LiftedValueAttention",
            "params.attn_params.rank=4",
            "params.attn_params.lifting_type=polynomial",
        ],
        [
            "params.attn_type=LiftedValueAttention",
            "params.attn_params.rank=4",
            "params.attn_params.lifting_type=chebyshev",
        ],
        [
            "params.attn_type=LiftedValueAttention",
            "params.attn_params.rank=4",
            "params.attn_params.lifting_type=fourier",
        ],
        [
            "params.attn_type=LiftedValueAttention",
            "params.attn_params.rank=4",
            "params.attn_params.lifting_type=neural",
        ],
        [
            "params.attn_type=PreAggNonlinearAttention",
            "params.attn_params.rank=4",
            "params.attn_params.activation=silu",
        ],
    ],
)
def test_confluence_dictmodule_builds_and_runs_all_variants(overrides: list[str]) -> None:
    """Confluence DictModule instantiates all LAttenT variants cleanly from one base YAML."""
    tiny_overrides = [
        "params.vocab_size=64",
        "params.max_seq_len=32",
        "params.d_model=32",
        "params.n_heads=4",
        "params.n_layers=2",
        "params.d_ff=64",
        *overrides,
    ]
    model = DictModule.from_yaml(BASE_YAML, overrides=tiny_overrides)
    tokens = torch.randint(0, 64, (2, 16))
    logits = model(tokens)
    assert logits.shape == (2, 16, 64)
    logits.pow(2).mean().backward()


@pytest.mark.parametrize("match_by", ["flops", "params"])
def test_solve_matched_d_ff_matches_baseline_to_preagg(match_by: str) -> None:
    """Auto-matcher adjusts VanillaMHA's d_ff to match PreAggNonlinearAttention within <3%."""
    common = [
        "params.vocab_size=64",
        "params.max_seq_len=128",
        "params.d_model=64",
        "params.n_heads=4",
        "params.n_layers=2",
    ]
    ref_overrides = [
        *common,
        "params.d_ff=192",
        "params.attn_type=PreAggNonlinearAttention",
        "params.attn_params.rank=8",
    ]
    cand_overrides = [*common, "params.attn_type=VanillaMHA"]

    d_ff, cand_cost, ref_cost = solve_matched_d_ff(
        BASE_YAML,
        candidate_overrides=cand_overrides,
        reference_overrides=ref_overrides,
        seq_len=128,
        match_by=match_by,
        multiple_of=8,
    )
    assert d_ff >= 192
    if match_by == "flops":
        rel_err = abs(cand_cost.flops_per_token - ref_cost.flops_per_token) / ref_cost.flops_per_token
    else:
        rel_err = abs(cand_cost.params - ref_cost.params) / ref_cost.params
    assert rel_err < 0.03, f"Relative {match_by} mismatch too large: {rel_err:.4f}"


def test_contour_run_logging_and_compare_roundtrip(tmp_path: Path) -> None:
    """End-to-end test: Confluence config -> Contour Run -> sidecar YAML -> compare_runs & check."""
    contour_dir = tmp_path / "contour"
    contour_dir.mkdir()
    shutil.copy(CONTOUR_YAML, contour_dir / "contour.yaml")

    base_ov = [
        "params.vocab_size=64",
        "params.max_seq_len=32",
        "params.d_model=32",
        "params.n_heads=4",
        "params.n_layers=2",
        "params.d_ff=64",
    ]
    m_base, _, c_base = build_model_and_config(BASE_YAML, overrides=base_ov, seq_len=32)
    with open_contour_run(
        title="VanillaMHA smoke baseline",
        model=m_base,
        cost=c_base,
        extra_config={"train": {"lr": 1e-3, "steps": 10}},
        root=contour_dir,
    ) as r_base:
        r_base.track(2.50, name="loss", context={"subset": "val"})

    lift_ov = [
        *base_ov,
        "params.attn_type=LiftedValueAttention",
        "params.attn_params.rank=4",
        "params.attn_params.lifting_type=chebyshev",
    ]
    m_lift, _, c_lift = build_model_and_config(BASE_YAML, overrides=lift_ov, seq_len=32)
    with open_contour_run(
        title="LiftedValueAttention (Chebyshev) smoke",
        model=m_lift,
        cost=c_lift,
        extra_config={"train": {"lr": 1e-3, "steps": 10}},
        parent=r_base.id,
        root=contour_dir,
    ) as r_lift:
        r_lift.track(2.40, name="loss", context={"subset": "val"})

    assert r_base.path is not None and r_base.path.exists()
    assert r_lift.path is not None and r_lift.path.exists()
    assert (contour_dir / "runs" / "configs" / f"{r_lift.id}.yaml").exists()

    graph = ContourGraph(contour_dir)
    diff = compare_runs(graph, r_base.id, r_lift.id)
    assert diff["verdict"] in ("win", "tradeoff")
    assert any("attn_type" in k for k in diff["config_diff"])

    issues = find_check_issues(graph)
    errors = [i for i in issues if i.severity == "error"]
    assert not errors, f"Unexpected Tier-1 Contour errors: {errors}"


def test_repo_contour_state_has_no_errors() -> None:
    """Verify the repository's own contour/ directory passes Tier-1 & Tier-2 checks."""
    contour_dir = REPO_ROOT / "contour"
    graph = ContourGraph(contour_dir)
    issues = find_check_issues(graph)
    assert not issues, f"Contour check issues in repo state: {issues}"
