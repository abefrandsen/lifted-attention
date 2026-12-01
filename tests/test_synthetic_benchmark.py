"""Tests for CPU-friendly synthetic regression benchmarks, Confluence config, and harness."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch
from contour import ContourGraph, compare_runs, find_check_issues

from lifted_attention.synthetic import (
    SyntheticDataset,
    SyntheticTaskConfig,
    generate_synthetic_batch,
)
from lifted_attention.train_synth import (
    DEFAULT_CONTOUR_ROOT,
    DEFAULT_SYNTH_YAML,
    SynthTrainConfig,
    default_variant_specs,
    format_results_table,
    run_synthetic_suite,
)


@pytest.mark.parametrize("task", ["smooth_agg", "threshold_agg"])
def test_synthetic_data_shapes_variance_and_invariants(task: str) -> None:
    cfg = SyntheticTaskConfig(
        task=task,  # type: ignore[arg-type]
        n_groups=1,
        items_per_group=8,
        n_queries=4,
        feat_dim=8,
        zero_center_groups=True,
        constant_norm=True,
    )
    ds = SyntheticDataset(cfg, num_samples=256, seed=42)
    assert ds.inputs.shape == (256, cfg.seq_len, cfg.in_dim)
    assert ds.targets.shape == (256, cfg.n_queries, cfg.out_dim)
    assert ds.targets.dtype == torch.float32

    # Targets should have meaningful non-degenerate variance
    assert float(ds.targets.var().item()) > 1e-3

    # Verify context tokens have is_query=0 and query tokens have is_query=1
    assert torch.all(ds.inputs[:, : cfg.context_len, -1] == 0.0)
    assert torch.all(ds.inputs[:, cfg.context_len :, -1] == 1.0)

    # Verify exact zero-centering per group and constant L2 norm per context token
    ctx = ds.inputs[:16, : cfg.context_len, :]
    g_oh = ctx[:, :, : cfg.n_groups]  # (B, N_ctx, G)
    feats = ctx[:, :, cfg.n_groups : cfg.n_groups + cfg.feat_dim]  # (B, N_ctx, D_x)
    group_sums = torch.einsum("bng,bnd->bgd", g_oh, feats)
    assert torch.allclose(group_sums, torch.zeros_like(group_sums), atol=1e-5)
    norms = feats.norm(dim=-1)
    assert torch.allclose(norms, torch.full_like(norms, cfg.feat_dim**0.5), atol=1e-5)


def test_copy_and_agg_shapes_and_signed_mean() -> None:
    cfg = SyntheticTaskConfig(
        task="copy_and_agg",
        n_groups=4,
        items_per_group=4,
        n_queries=4,
        feat_dim=8,
        zero_center_groups=True,
        constant_norm=True,
    )
    ds = SyntheticDataset(cfg, num_samples=128, seed=7)
    assert ds.inputs.shape == (128, cfg.seq_len, cfg.in_dim)
    assert ds.targets.shape == (128, cfg.n_queries, cfg.out_dim)
    # Signed targets should span both negative and positive values
    assert float(ds.targets.min().item()) < -1.0
    assert float(ds.targets.max().item()) > 1.0


def test_synthetic_generation_is_deterministic() -> None:
    cfg = SyntheticTaskConfig(task="smooth_agg")
    x1, y1 = generate_synthetic_batch(cfg, 16, generator=torch.Generator().manual_seed(99))
    x2, y2 = generate_synthetic_batch(cfg, 16, generator=torch.Generator().manual_seed(99))
    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)


def test_synthetic_suite_flops_matched_and_contour_logged(tmp_path: Path) -> None:
    contour_dir = tmp_path / "contour"
    contour_dir.mkdir()
    shutil.copy(DEFAULT_CONTOUR_ROOT / "contour.yaml", contour_dir / "contour.yaml")

    task_cfg = SyntheticTaskConfig(
        task="smooth_agg", n_groups=1, items_per_group=8, n_queries=4, feat_dim=8
    )
    train_cfg = SynthTrainConfig(
        steps=2,
        batch_size=32,
        val_samples=64,
        val_batch_size=32,
        eval_interval=2,
        seed=0,
    )
    all_specs = default_variant_specs(d_model=32, n_heads=4, n_layers=1, rank=4)

    results = run_synthetic_suite(
        task_cfg=task_cfg,
        train_cfg=train_cfg,
        variants=all_specs,
        base_d_ff=64,
        match_by="flops",
        yaml_path=DEFAULT_SYNTH_YAML,
        log_to_contour=True,
        contour_root=contour_dir,
    )
    assert len(results) == len(all_specs)

    ref_flops = results[-1].cost.flops_per_token
    for r in results:
        rel_err = abs(r.cost.flops_per_token - ref_flops) / ref_flops
        assert rel_err < 0.06, f"FLOPs mismatch for {r.name}: {rel_err:.4f}"
        assert r.run_id is not None
        assert r.final_val_loss >= 0.0
        assert r.tok_per_sec > 0.0

    table = format_results_table(results)
    assert "VanillaMHA" in table
    assert "GatedV-SiLU" in table
    assert "ResGatedV-SiLU" in table
    assert "PreAgg-SiLU" in table

    graph = ContourGraph(contour_dir)
    diff = compare_runs(graph, results[0].run_id, results[1].run_id)
    assert "verdict" in diff
    issues = find_check_issues(graph)
    assert not issues, f"Unexpected Contour check issues: {issues}"
