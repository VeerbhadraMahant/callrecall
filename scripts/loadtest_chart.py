"""Chart load-test results and extrapolate replicas needed for a target rate.

Usage: uv run python scripts/loadtest_chart.py [--dir reports/loadtest] [--slo-ms 100]

Writes <dir>/throughput_latency.svg and prints the extrapolation. Plain SVG, no dependencies.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

TARGET_RPS = 10_000
MAX_ERROR = 0.001


def load_results(d: Path) -> list[dict]:
    runs = [json.loads(p.read_text(encoding="utf-8-sig")) for p in sorted(d.glob("r*_*.json"))]
    for r in runs:
        r["replicas"] = int(r["replicas"])  # PowerShell may serialise it as a string
    return runs


def sustainable(runs: list[dict], slo_ms: float = 100.0, max_error: float = MAX_ERROR):
    """Per scenario: (replicas, achieved_rps) of the passing run with the most replicas, then
    the highest rate. A run passes when p99 <= slo, errors <= max_error and nothing was dropped
    (the target rate was actually reached)."""
    best: dict[str, tuple[int, float]] = {}
    for r in runs:
        if r["p99_ms"] > slo_ms or r["error_rate"] > max_error or r.get("dropped", 0) > 0:
            continue
        cand = (r["replicas"], r["achieved_rps"])
        if r["scenario"] not in best or cand > best[r["scenario"]]:
            best[r["scenario"]] = cand
    return best


def extrapolate(runs: list[dict], slo_ms: float = 100.0, target: int = TARGET_RPS) -> dict:
    """scenario -> {per_replica_rps, replicas_for_target}. An extrapolation assuming linear
    scaling, not a measurement; absent when no run met the SLO."""
    return {sc: {"per_replica_rps": rps / n, "replicas_for_target": math.ceil(target / (rps / n))}
            for sc, (n, rps) in sustainable(runs, slo_ms).items()}


def svg(runs: list[dict], w: int = 720, h: int = 420) -> str:
    """Achieved rps (x) vs p50 (solid) and p99 (dashed) latency (y), one colour per
    scenario/replica-count series."""
    series: dict[tuple, list[dict]] = defaultdict(list)
    for r in runs:
        series[(r["scenario"], r["replicas"])].append(r)
    xmax = max([r["achieved_rps"] for r in runs] + [1]) * 1.05
    ymax = max([r["p99_ms"] for r in runs] + [1]) * 1.05
    L, R, T, B = 60, 20, 20, 50
    px = lambda x: L + x / xmax * (w - L - R)
    py = lambda y: h - B - y / ymax * (h - T - B)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf", "#7f7f7f"]
    o = [(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
          f'font-family="sans-serif" font-size="11">'),
         f'<rect width="{w}" height="{h}" fill="white"/>',
         f'<line x1="{L}" y1="{h-B}" x2="{w-R}" y2="{h-B}" stroke="black"/>',
         f'<line x1="{L}" y1="{T}" x2="{L}" y2="{h-B}" stroke="black"/>',
         f'<text x="{w/2}" y="{h-10}" text-anchor="middle">achieved requests/s</text>',
         (f'<text x="14" y="{h/2}" transform="rotate(-90 14 {h/2})" text-anchor="middle">'
          f'latency ms (solid p50, dashed p99)</text>')]
    for i in range(5):
        xv, yv = xmax * i / 4, ymax * i / 4
        o.append(f'<text x="{px(xv):.0f}" y="{h-B+14}" text-anchor="middle">{xv:.0f}</text>')
        o.append(f'<text x="{L-6}" y="{py(yv)+4:.0f}" text-anchor="end">{yv:.0f}</text>')
    for i, (key, rs) in enumerate(sorted(series.items())):
        c = colors[i % len(colors)]
        rs.sort(key=lambda r: r["achieved_rps"])
        for field, dash in (("p50_ms", ""), ("p99_ms", ' stroke-dasharray="4 3"')):
            pts = " ".join(f"{px(r['achieved_rps']):.1f},{py(r[field]):.1f}" for r in rs)
            o.append(f'<polyline points="{pts}" fill="none" stroke="{c}"{dash}/>')
            o += [f'<circle cx="{px(r["achieved_rps"]):.1f}" cy="{py(r[field]):.1f}" r="2.5" '
                  f'fill="{c}"/>' for r in rs]
        o.append(f'<text x="{L+10}" y="{T+14+14*i}" fill="{c}">{key[0]}, {key[1]} replica(s)</text>')
    return "\n".join(o + ["</svg>"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="reports/loadtest")
    ap.add_argument("--slo-ms", type=float, default=100.0, help="p99 SLO for sustainable rate")
    a = ap.parse_args()
    runs = load_results(Path(a.dir))
    if not runs:
        raise SystemExit(f"no results in {a.dir}")
    out = Path(a.dir) / "throughput_latency.svg"
    out.write_text(svg(runs), encoding="utf-8")
    print(f"wrote {out}")
    ext = extrapolate(runs, a.slo_ms)
    for sc in sorted({r["scenario"] for r in runs}):
        e = ext.get(sc)
        if e is None:
            print(f"{sc}: no run met p99 <= {a.slo_ms} ms with errors <= {MAX_ERROR:.1%}")
        else:
            print(f"{sc}: measured {e['per_replica_rps']:.0f} rps per replica under the SLO; "
                  f"EXTRAPOLATION (assumes linear scaling, not measured): "
                  f"{e['replicas_for_target']} replicas for {TARGET_RPS} rps")


if __name__ == "__main__":
    main()
