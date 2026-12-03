"""Generate crisp, zero-dependency SVG figures for the Stage 2 FineWeb-Edu LM report.

Reads live/final `*.metrics.jsonl` files from `--metrics-dir` and writes:
  1. `lm_delta_val_curves.svg`      — Δ Val Loss vs. VanillaMHA across training steps
  2. `lm_quality_vs_throughput.svg` — Final Val Loss vs. GPU Throughput (tok/s) Pareto plot
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

VARIANT_ORDER = [
    "VanillaMHA",
    "GatedV-SiLU",
    "ResGatedV-SiLU",
    "PostAggGated",
    "Lifted-Cheb(d=2)",
    "Lifted-Neural(M=4)",
    "PreAgg-SiLU",
    "PreAgg-ReLU",
]

PALETTE: dict[str, str] = {
    "VanillaMHA": "#475569",        # slate-600
    "GatedV-SiLU": "#dc2626",       # red-600
    "ResGatedV-SiLU": "#0891b2",    # cyan-600
    "PostAggGated": "#16a34a",      # green-600 (winner)
    "Lifted-Cheb(d=2)": "#2563eb",  # blue-600
    "Lifted-Neural(M=4)": "#7c3aed",# violet-600
    "PreAgg-SiLU": "#d97706",       # amber-600
    "PreAgg-ReLU": "#ea580c",       # orange-600
}


def load_metrics(metrics_dir: Path) -> dict[str, list[dict[str, Any]]]:
    by_variant: dict[str, list[dict[str, Any]]] = {}
    for p in sorted(metrics_dir.glob("*.metrics.jsonl")):
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            continue
        by_variant[str(rows[0]["variant"])] = rows
    ordered = {v: by_variant[v] for v in VARIANT_ORDER if v in by_variant}
    for v in sorted(by_variant):
        if v not in ordered:
            ordered[v] = by_variant[v]
    return ordered


def render_delta_val_svg(series: dict[str, list[dict[str, Any]]]) -> str:
    if "VanillaMHA" not in series:
        raise ValueError("VanillaMHA metrics required for Δ Val Loss plot.")

    van_val = {int(r["step"]): float(r["val_loss"]) for r in series["VanillaMHA"] if "val_loss" in r}
    W, H = 860, 420
    pad_l, pad_r, pad_t, pad_b = 74, 218, 48, 56
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    plotted: dict[str, list[tuple[int, float]]] = {}
    all_x: list[int] = []
    all_y: list[float] = []
    for v, rows in series.items():
        pts = [
            (int(r["step"]), float(r["val_loss"]) - van_val[int(r["step"])])
            for r in rows
            if "val_loss" in r and int(r["step"]) in van_val
        ]
        if pts:
            plotted[v] = pts
            all_x.extend(x for x, _ in pts)
            all_y.extend(y for _, y in pts)

    min_x, max_x = min(all_x), max(all_x)
    min_y = min(min(all_y), -0.020) - 0.006
    max_y = max(max(all_y), 0.075) + 0.008

    def sx(x: float) -> float:
        return pad_l + (x - min_x) / max(max_x - min_x, 1) * pw

    def sy(y: float) -> float:
        return pad_t + ph - (y - min_y) / max(max_y - min_y, 1e-6) * ph

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }",
        "  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }",
        "</style>",
        f'<rect x="0" y="0" width="{W}" height="{H}" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>',
        f'<text x="{pad_l}" y="24" font-size="15" font-weight="700" fill="#0f172a">Stage 2 FineWeb-Edu LM: Δ Validation Loss vs. VanillaMHA</text>',
        f'<text x="{pad_l}" y="40" font-size="11.5" fill="#64748b">5,000 steps (327.7M tok), seq_len=512, bf16, FLOPs-matched on NVIDIA L4 — lower (negative) is better</text>',
    ]

    # Horizontal grid + y ticks
    y_ticks = [-0.02, 0.0, 0.02, 0.04, 0.06, 0.08]
    for yv in y_ticks:
        if yv < min_y - 1e-6 or yv > max_y + 1e-6:
            continue
        yp = sy(yv)
        is_zero = abs(yv) < 1e-9
        stroke = "#334155" if is_zero else "#e2e8f0"
        sw = "1.4" if is_zero else "1"
        dash = "" if is_zero else ' stroke-dasharray="3 3"'
        out.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{W - pad_r}" y2="{yp:.1f}" stroke="{stroke}" stroke-width="{sw}"{dash}/>')
        lbl = f"{yv:+.2f}" if not is_zero else "0.00"
        out.append(f'<text x="{pad_l - 10}" y="{yp + 4:.1f}" text-anchor="end" font-size="11.5" class="mono" fill="#475569">{lbl}</text>')

    # Vertical grid + x ticks
    for xv in [200, 1000, 2000, 3000, 4000, 5000]:
        if xv < min_x or xv > max_x:
            continue
        xp = sx(xv)
        out.append(f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{H - pad_b}" stroke="#f1f5f9" stroke-width="1"/>')
        out.append(f'<text x="{xp:.1f}" y="{H - pad_b + 18}" text-anchor="middle" font-size="11.5" class="mono" fill="#475569">{xv:,}</text>')

    # Axis labels
    out.append(f'<text x="{pad_l + pw / 2:.1f}" y="{H - 12}" text-anchor="middle" font-size="12" fill="#334155">Training Step (65,536 tok/step · eval every 200 steps)</text>')
    out.append(f'<text x="18" y="{pad_t + ph / 2:.1f}" text-anchor="middle" font-size="12" fill="#334155" transform="rotate(-90 18 {pad_t + ph / 2:.1f})">Δ Val Loss (nats vs. VanillaMHA)</text>')

    # Shaded "better than Vanilla" region
    y0 = sy(0.0)
    out.append(f'<rect x="{pad_l}" y="{y0:.1f}" width="{pw}" height="{H - pad_b - y0:.1f}" fill="#16a34a" fill-opacity="0.045"/>')

    # Curves
    for v, pts in plotted.items():
        if v == "VanillaMHA":
            continue
        color = PALETTE.get(v, "#334155")
        is_preagg = v.startswith("PreAgg-")
        sw = "2.8" if v == "PostAggGated" else ("2.2" if v in ("GatedV-SiLU", "Lifted-Neural(M=4)") else "1.8")
        dash = ' stroke-dasharray="6 3"' if is_preagg else ""
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
        out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"{dash}/>')
        lx, ly = pts[-1]
        out.append(f'<circle cx="{sx(lx):.1f}" cy="{sy(ly):.1f}" r="3.4" fill="{color}" stroke="#ffffff" stroke-width="1"/>')

    # Key annotations
    if "GatedV-SiLU" in plotted:
        gx, gy = max(plotted["GatedV-SiLU"], key=lambda t: t[1])
        out.append(f'<circle cx="{sx(gx):.1f}" cy="{sy(gy):.1f}" r="3.6" fill="#dc2626"/>')
        out.append(f'<text x="{sx(gx) + 8:.1f}" y="{sy(gy) + 4:.1f}" font-size="11" font-weight="600" fill="#b91c1c">GatedV-SiLU peak {gy:+.3f} (step {gx})</text>')

    if "Lifted-Neural(M=4)" in plotted:
        nx, ny = min(plotted["Lifted-Neural(M=4)"], key=lambda t: t[1])
        out.append(f'<circle cx="{sx(nx):.1f}" cy="{sy(ny):.1f}" r="3.6" fill="#7c3aed"/>')
        out.append(f'<text x="{sx(nx) + 8:.1f}" y="{sy(ny) + 12:.1f}" font-size="11" font-weight="600" fill="#6d28d9">Lifted-Neural early lead {ny:+.3f} (step {nx})</text>')

    if "PostAggGated" in plotted:
        px, py = plotted["PostAggGated"][-1]
        out.append(f'<text x="{sx(px) - 8:.1f}" y="{sy(py) + 16:.1f}" text-anchor="end" font-size="11" font-weight="700" fill="#15803d">PostAggGated {py:+.4f} (winner)</text>')

    # Right-side legend sorted by final Δ
    legend_x = W - pad_r + 14
    legend_items = sorted(
        [(v, plotted[v][-1][1]) for v in plotted],
        key=lambda t: t[1],
    )
    out.append(f'<text x="{legend_x}" y="{pad_t + 6}" font-size="11.5" font-weight="700" fill="#0f172a">Final Δ (step 5K)</text>')
    for idx, (v, dy) in enumerate(legend_items):
        ly = pad_t + 26 + idx * 24
        color = PALETTE.get(v, "#334155")
        dash = ' stroke-dasharray="4 2"' if v.startswith("PreAgg-") else ""
        sw = "2.6" if v == "PostAggGated" else "2.0"
        out.append(f'<line x1="{legend_x}" y1="{ly - 4}" x2="{legend_x + 18}" y2="{ly - 4}" stroke="{color}" stroke-width="{sw}"{dash}/>')
        fw = "700" if v == "PostAggGated" else "500"
        out.append(f'<text x="{legend_x + 24}" y="{ly}" font-size="11" font-weight="{fw}" fill="#1e293b">{html.escape(v)}</text>')
        out.append(f'<text x="{W - 10}" y="{ly}" text-anchor="end" font-size="10.5" class="mono" fill="#475569">{dy:+.4f}</text>')

    out.append("</svg>")
    return "\n".join(out) + "\n"


def render_pareto_svg(series: dict[str, list[dict[str, Any]]]) -> str:
    W, H = 860, 400
    pad_l, pad_r, pad_t, pad_b = 76, 145, 48, 56
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    points: list[tuple[str, float, float]] = []
    for v, rows in series.items():
        vals = [r for r in rows if "val_loss" in r]
        if not vals:
            continue
        last = vals[-1]
        points.append((v, float(last["tok_per_sec"]), float(last["val_loss"])))

    min_x, max_x = 20000.0, 70000.0
    min_y, max_y = 3.940, 3.976

    def sx(x: float) -> float:
        return pad_l + (x - min_x) / (max_x - min_x) * pw

    def sy(y: float) -> float:
        return pad_t + ph - (y - min_y) / (max_y - min_y) * ph

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }",
        "  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }",
        "</style>",
        f'<rect x="0" y="0" width="{W}" height="{H}" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>',
        f'<text x="{pad_l}" y="24" font-size="15" font-weight="700" fill="#0f172a">Stage 2 FineWeb-Edu LM: Quality vs. Throughput Pareto Frontier</text>',
        f'<text x="{pad_l}" y="40" font-size="11.5" fill="#64748b">Final validation loss vs. GPU throughput (NVIDIA L4, bf16, torch.compile) — bottom-right is better</text>',
    ]

    # Cluster callout boxes
    fa_x1, fa_x2 = sx(55500), sx(67500)
    pa_x1, pa_x2 = sx(22500), sx(28500)
    out.append(f'<rect x="{fa_x1:.1f}" y="{pad_t + 6}" width="{fa_x2 - fa_x1:.1f}" height="{ph - 12}" rx="6" fill="#2563eb" fill-opacity="0.045" stroke="#bfdbfe" stroke-dasharray="4 3"/>')
    out.append(f'<text x="{(fa_x1 + fa_x2) / 2:.1f}" y="{pad_t + 22}" text-anchor="middle" font-size="11" font-weight="600" fill="#1d4ed8">FlashAttention-Native (57.7k–65.6k tok/s)</text>')

    out.append(f'<rect x="{pa_x1:.1f}" y="{pad_t + 6}" width="{pa_x2 - pa_x1:.1f}" height="{ph - 12}" rx="6" fill="#d97706" fill-opacity="0.05" stroke="#fde68a" stroke-dasharray="4 3"/>')
    out.append(f'<text x="{(pa_x1 + pa_x2) / 2:.1f}" y="{pad_t + 22}" text-anchor="middle" font-size="11" font-weight="600" fill="#b45309">O(N²R) Oracle (~25k)</text>')

    # Grid lines
    for yv in [3.940, 3.945, 3.950, 3.955, 3.960, 3.965, 3.970, 3.975]:
        yp = sy(yv)
        out.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{W - pad_r}" y2="{yp:.1f}" stroke="#e2e8f0" stroke-dasharray="3 3"/>')
        out.append(f'<text x="{pad_l - 10}" y="{yp + 4:.1f}" text-anchor="end" font-size="11.5" class="mono" fill="#475569">{yv:.3f}</text>')

    for xv in [20000, 30000, 40000, 50000, 60000, 70000]:
        xp = sx(xv)
        out.append(f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{H - pad_b}" stroke="#f1f5f9"/>')
        out.append(f'<text x="{xp:.1f}" y="{H - pad_b + 18}" text-anchor="middle" font-size="11.5" class="mono" fill="#475569">{xv // 1000}k</text>')

    out.append(f'<text x="{pad_l + pw / 2:.1f}" y="{H - 12}" text-anchor="middle" font-size="12" fill="#334155">Training Throughput (tokens / sec on NVIDIA L4)</text>')
    out.append(f'<text x="18" y="{pad_t + ph / 2:.1f}" text-anchor="middle" font-size="12" fill="#334155" transform="rotate(-90 18 {pad_t + ph / 2:.1f})">Final Validation Loss (nats, lower is better)</text>')

    # Pareto frontier (min val_loss, max tok/s): sort by tok/s desc, keep strictly improving val_loss
    frontier: list[tuple[str, float, float]] = []
    best_loss = float("inf")
    for item in sorted(points, key=lambda t: -t[1]):
        if item[2] < best_loss:
            frontier.append(item)
            best_loss = item[2]
    if len(frontier) >= 2:
        fd = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (_, x, y) in enumerate(frontier))
        out.append(f'<path d="{fd}" fill="none" stroke="#16a34a" stroke-width="2" stroke-dasharray="5 3" opacity="0.85"/>')

    # Hand-tuned clean label offsets (dx, dy, anchor) so zero labels overlap
    offsets: dict[str, tuple[float, float, str]] = {
        "PostAggGated": (-10, 4, "end"),
        "VanillaMHA": (10, 14, "start"),
        "Lifted-Cheb(d=2)": (-10, 14, "end"),
        "Lifted-Neural(M=4)": (-10, -8, "end"),
        "ResGatedV-SiLU": (10, -6, "start"),
        "GatedV-SiLU": (-10, 4, "end"),
        "PreAgg-SiLU": (10, -9, "start"),
        "PreAgg-ReLU": (10, 15, "start"),
    }

    for v, x, y in points:
        color = PALETTE.get(v, "#334155")
        cx, cy = sx(x), sy(y)
        r = 6.5 if v == "PostAggGated" else 5.2
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>')
        dx, dy, anchor = offsets.get(v, (10, 4, "start"))
        fw = "700" if v == "PostAggGated" else "600"
        out.append(
            f'<text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anchor}" '
            f'font-size="11.5" font-weight="{fw}" fill="#0f172a">'
            f'{html.escape(v)} <tspan class="mono" font-weight="400" fill="#475569">({y:.4f})</tspan></text>'
        )

    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage 2 LM report SVGs.")
    parser.add_argument("--metrics-dir", type=Path, default=Path("checkpoints/fineweb_500m"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/reports/stage2/assets"))
    args = parser.parse_args()

    series = load_metrics(args.metrics_dir)
    if not series:
        raise SystemExit(f"No *.metrics.jsonl files found in {args.metrics_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    delta_path = args.out_dir / "lm_delta_val_curves.svg"
    pareto_path = args.out_dir / "lm_quality_vs_throughput.svg"

    delta_path.write_text(render_delta_val_svg(series), encoding="utf-8")
    pareto_path.write_text(render_pareto_svg(series), encoding="utf-8")
    print(f"Wrote {delta_path}")
    print(f"Wrote {pareto_path}")


if __name__ == "__main__":
    main()
