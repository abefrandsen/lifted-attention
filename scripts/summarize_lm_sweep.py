"""Summarize Stage 2 FineWeb-Edu LM sweep runs into a tracked Contour Analysis node."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import yaml
from contour import Analysis, ContourGraph


def _extract_gamma(run_path: Path | None) -> str:
    if run_path is None or not run_path.exists():
        return "-"
    m = re.search(r"gamma_mean=([0-9]+(?:\.[0-9]+)?)", run_path.read_text(encoding="utf-8"))
    return m.group(1) if m else "-"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Roll up Stage 2 FineWeb-Edu LM runs into a tracked Contour Analysis."
    )
    parser.add_argument("--contour-root", type=Path, default=Path("contour"))
    args = parser.parse_args()

    g = ContourGraph(args.contour_root)
    lm_runs = {
        rid: node
        for rid, node in sorted(g.runs.items())
        if node.title.startswith("lm:") and node.status == "final"
    }
    if not lm_runs:
        raise SystemExit("No finished Stage 2 LM runs found in contour/runs/.")

    variant_order = [
        "VanillaMHA",
        "GatedV-SiLU",
        "ResGatedV-SiLU",
        "PostAggGated",
        "Lifted-Cheb(d=2)",
        "Lifted-Neural(M=4)",
        "PreAgg-SiLU",
        "PreAgg-ReLU",
    ]

    by_variant: dict[str, tuple[str, dict[str, float | int | str]]] = {}
    for rid, node in lm_runs.items():
        variant = node.title.split(":", 1)[1].strip()
        cfg = yaml.safe_load((args.contour_root / node.config_path).read_text(encoding="utf-8"))
        d_ff = int(cfg["model"]["params"]["d_ff"])
        val_loss = float(node.metrics["val/loss"])
        by_variant[variant] = (
            rid,
            {
                "d_ff": d_ff,
                "params": int(node.metrics["sys/params"]),
                "flops": float(node.metrics["sys/flops_per_tok"]),
                "val_loss": val_loss,
                "val_ppl": math.exp(min(val_loss, 20.0)),
                "tok_per_sec": float(node.metrics["sys/tok_per_sec"]),
                "gamma": _extract_gamma(node.path),
            },
        )

    ordered = [v for v in variant_order if v in by_variant] + [
        v for v in sorted(by_variant) if v not in variant_order
    ]
    vanilla_val = (
        float(by_variant["VanillaMHA"][1]["val_loss"]) if "VanillaMHA" in by_variant else None
    )

    with Analysis(
        title="Stage 2 FineWeb-Edu LM 8-Variant FLOPs-Matched Sweep Summary (5K steps, 327.7M tok)",
        subjects=sorted(lm_runs.keys()),
        motivated_by=["clm_lifted_improves_lm"],
        script=__file__,
        root=args.contour_root,
    ) as ana:
        ana.set_takeaway(
            "Across all 8 FLOPs-matched FineWeb-Edu LM runs (5,000 steps, 327.7M tokens, seq_len=512, bf16, L4 GPU):\n"
            "PostAggGated wins outright (val_loss=3.9444, PPL=51.65, -0.0081 nats vs VanillaMHA's 3.9526) with fewer params/FLOPs at 91.8% Vanilla throughput (60.2k tok/s).\n"
            "FlashAttention-native Lifted-Cheb(d=2) (3.9526, 57.7k tok/s) and Lifted-Neural(M=4) (3.9538, 58.7k tok/s) run 2.3-2.4x faster than exact PreAgg-SiLU/ReLU (3.9534, ~25k tok/s), but none of the pre-agg/lifted variants beat PostAggGated or VanillaMHA at 5K steps.\n"
            "GatedV-SiLU regresses (+0.0193 nats, 3.9719), confirming Stage 1's copy_and_agg finding; ResGatedV-SiLU (3.9546) restores copying with no gain over VanillaMHA."
        )
        ana_path = ana.path
        ana_id = ana.id

    if ana_path is not None and ana_path.exists():
        lines = [
            "Full FLOPs-matched 8-variant FineWeb-Edu LM table (5,000 steps = 327.7M tokens, `seq_len=512`, `bf16`, `torch.compile`, NVIDIA L4):",
            "",
            "| Variant | Run | `d_ff` | Params | FLOPs/tok | Val Loss | Val PPL | Δ vs Vanilla | tok/s | Learned $\\gamma$ |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for v in ordered:
            rid, m = by_variant[v]
            delta = (
                f"{float(m['val_loss']) - vanilla_val:+.4f}"
                if vanilla_val is not None
                else "-"
            )
            lines.append(
                f"| {v} | [[{rid}]] | {m['d_ff']} | {int(m['params']):,} | {float(m['flops']):,.0f} "
                f"| {float(m['val_loss']):.4f} | {float(m['val_ppl']):.2f} | {delta} "
                f"| {float(m['tok_per_sec']):,.0f} | {m['gamma']} |"
            )
        txt = ana_path.read_text(encoding="utf-8")
        txt = txt.replace(
            "## Findings & Observations\n-",
            "## Findings & Observations\n" + "\n".join(lines),
        )
        ana_path.write_text(txt, encoding="utf-8")

    print(f"Created tracked Analysis: {ana_id} ({ana_path})")


if __name__ == "__main__":
    main()
