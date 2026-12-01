"""End-to-end CPU tests for the Stage 2 FineWeb-Edu LM data loader and training harness."""

from __future__ import annotations

import shutil
from pathlib import Path

import torch
from contour import ContourGraph, compare_runs, find_check_issues

from lifted_attention.data_lm import TokenBinDataset, write_uint16_bin
from lifted_attention.train_lm import (
    DEFAULT_CONTOUR_ROOT,
    DEFAULT_LM_YAML,
    LMTrainConfig,
    default_lm_variant_specs,
    format_lm_results_table,
    run_lm_suite,
)


def test_uint16_token_bin_roundtrip_and_next_token_shift(tmp_path: Path) -> None:
    tokens = torch.arange(512, dtype=torch.long) % 256
    bin_path = tmp_path / "train.bin"
    n_written = write_uint16_bin(bin_path, tokens)
    assert n_written == 512

    with TokenBinDataset(bin_path) as ds:
        assert len(ds) == 512

        # Random batch sampling is deterministic with generator & shifted by 1
        x1, y1 = ds.sample_batch(4, 16, generator=torch.Generator().manual_seed(7))
        x2, y2 = ds.sample_batch(4, 16, generator=torch.Generator().manual_seed(7))
        assert torch.equal(x1, x2)
        assert torch.equal(y1, y2)
        assert x1.shape == (4, 16)
        assert y1.shape == (4, 16)
        assert torch.equal(x1[:, 1:], y1[:, :-1])

        # Deterministic non-overlapping validation chunks
        val_batches = list(ds.iter_deterministic_batches(batch_size=4, seq_len=16, max_batches=3))
        assert len(val_batches) == 3
        vx, vy = val_batches[0]
        assert torch.equal(vx[0], tokens[:16])
        assert torch.equal(vy[0], tokens[1:17])


def test_lm_suite_flops_matched_contour_and_checkpoint_cpu_smoke(tmp_path: Path) -> None:
    # Write synthetic uint16 train.bin / val.bin
    data_dir = tmp_path / "data"
    gen = torch.Generator().manual_seed(0)
    write_uint16_bin(data_dir / "train.bin", torch.randint(0, 128, (4096,), generator=gen))
    write_uint16_bin(data_dir / "val.bin", torch.randint(0, 128, (1024,), generator=gen))

    contour_dir = tmp_path / "contour"
    contour_dir.mkdir()
    shutil.copy(DEFAULT_CONTOUR_ROOT / "contour.yaml", contour_dir / "contour.yaml")
    ckpt_dir = tmp_path / "checkpoints"

    specs = default_lm_variant_specs(
        d_model=32, n_heads=4, n_layers=2, rank=4, vocab_size=128
    )
    train_cfg = LMTrainConfig(
        seq_len=32,
        steps=2,
        batch_size=4,
        grad_accum_steps=2,
        warmup_steps=1,
        eval_interval=2,
        val_batches=2,
        log_interval=0,
        seed=0,
        device="cpu",
        precision="fp32",
        checkpoint_dir=str(ckpt_dir),
    )

    results = run_lm_suite(
        data_dir=data_dir,
        train_cfg=train_cfg,
        variants=specs,
        base_d_ff=64,
        match_by="flops",
        yaml_path=DEFAULT_LM_YAML,
        log_to_contour=True,
        contour_root=contour_dir,
        verbose=False,
    )
    assert len(results) == len(specs)

    ref_flops = results[-1].cost.flops_per_token
    for r in results:
        rel_err = abs(r.cost.flops_per_token - ref_flops) / ref_flops
        assert rel_err < 0.06, f"FLOPs mismatch for {r.name}: {rel_err:.4f}"
        assert r.run_id is not None
        assert r.final_val_loss > 0.0
        assert r.final_val_ppl > 1.0
        assert r.tokens_seen == train_cfg.steps * train_cfg.batch_size * train_cfg.grad_accum_steps * train_cfg.seq_len

    # Checkpoints saved
    assert len(list(ckpt_dir.glob("*.pt"))) == len(specs)

    table = format_lm_results_table(results)
    assert "VanillaMHA" in table
    assert "ResGatedV-SiLU" in table
    assert "Lifted-Cheb(d=2)" in table
    assert "PreAgg-ReLU" in table

    # Contour graph & strict check (zero errors AND zero todo-placeholder warnings)
    graph = ContourGraph(contour_dir)
    diff = compare_runs(graph, results[0].run_id, results[4].run_id)
    assert "verdict" in diff
    issues = find_check_issues(graph)
    assert not issues, f"Unexpected Contour check issues: {issues}"
