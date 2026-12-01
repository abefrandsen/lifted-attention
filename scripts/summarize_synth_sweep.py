"""Summarize Stage 1 synthetic sweep runs into a tracked Contour Analysis node."""

from __future__ import annotations

import argparse
from pathlib import Path

from contour import Analysis, ContourGraph


def main() -> None:
    parser = argparse.ArgumentParser(description="Roll up Stage 1 synthetic runs into a Contour Analysis.")
    parser.add_argument("--contour-root", type=Path, default=Path("contour"))
    args = parser.parse_args()

    g = ContourGraph(args.contour_root)
    synth_runs = {
        rid: node
        for rid, node in sorted(g.runs.items())
        if any(node.title.startswith(f"{t}:") for t in ("smooth_agg", "threshold_agg", "copy_and_agg"))
    }
    if not synth_runs:
        raise SystemExit("No Stage 1 synthetic runs found in contour/runs/.")

    # Organize by variant -> task -> (run_id, val_mse, r2)
    matrix: dict[str, dict[str, tuple[str, float, float]]] = {}
    for rid, node in synth_runs.items():
        task, variant = [s.strip() for s in node.title.split(":", 1)]
        val_mse = float(node.metrics.get("val/loss", float("nan")))
        r2 = float(node.metrics.get("synth/r2", float("nan")))
        matrix.setdefault(variant, {})[task] = (rid, val_mse, r2)

    variant_order = [
        "VanillaMHA",
        "GatedV-SiLU",
        "ResGatedV-SiLU",
        "PostAggGated",
        "Lifted-Poly(d=2)",
        "Lifted-Cheb(d=2)",
        "Lifted-Fourier(F=2)",
        "Lifted-Neural(M=4)",
        "PreAgg-SiLU",
    ]
    ordered = [v for v in variant_order if v in matrix] + [
        v for v in sorted(matrix) if v not in variant_order
    ]

    with Analysis(
        title="Stage 1 Synthetic 3-Task x 9-Variant FLOPs-Matched Sweep Summary",
        subjects=sorted(synth_runs.keys()),
        motivated_by=["clm_preagg_beats_postagg_synthetic", "clm_lifting_matches_preagg"],
        script=__file__,
        root=args.contour_root,
    ) as ana:
        ana.set_takeaway(
            "Across 27 FLOPs-matched CPU runs (smooth_agg, threshold_agg, copy_and_agg x 9 variants, 500 steps, seed 0):\n"
            "Lifted-Cheb(d=2) is the strongest all-rounder (beats PreAgg-SiLU on all 3 tasks while preserving signed linear copying).\n"
            "GatedV-SiLU wins smooth_agg and threshold_agg via SiLU(v_i) + SwiGLU FFN, but regresses below VanillaMHA on copy_and_agg.\n"
            "ResGatedV-SiLU restores copying on copy_and_agg while avoiding destructive nonlinearity on V."
        )
        ana_path = ana.path
        ana_id = ana.id

    if ana_path is not None and ana_path.exists():
        lines = [
            "Full FLOPs-matched 3-task x 9-variant matrix (Val MSE, 500 steps, seed 0):",
            "",
            "| Variant | `smooth_agg` (MSE) | `threshold_agg` (MSE) | `copy_and_agg` (MSE) |",
            "|---|---|---|---|",
        ]
        for v in ordered:
            cells = []
            for t in ("smooth_agg", "threshold_agg", "copy_and_agg"):
                if t in matrix[v]:
                    rid, mse, _ = matrix[v][t]
                    cells.append(f"[[{rid}]] ({mse:.4f})")
                else:
                    cells.append("-")
            lines.append(f"| {v} | {cells[0]} | {cells[1]} | {cells[2]} |")
        txt = ana_path.read_text()
        txt = txt.replace("## Findings & Observations\n-", "## Findings & Observations\n" + "\n".join(lines))
        ana_path.write_text(txt)

    print(f"Created tracked Analysis: {ana_id} ({ana_path})")


if __name__ == "__main__":
    main()
