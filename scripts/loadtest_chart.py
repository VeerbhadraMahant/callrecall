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
    """Skips files without replicas/pipeline (e.g. foreign JSON) rather than failing."""
    runs = []
    for p in sorted(d.glob("r*_*.json")):
        r = json.loads(p.read_text(encoding="utf-8-sig"))
        if "replicas" not in r:
            continue
        r["replicas"] = int(r["replicas"])  # PowerShell may serialise it as a string
        r.setdefault("pipeline", None)
        runs.append(r)
    return runs


def passes(r: dict, slo_ms: float, max_error: float) -> bool:
    """Strict: p99 must be under the SLO and errors under the limit, with the target reached."""
    return (r["achieved_rps"] > 0 and r["p99_ms"] < slo_ms and r["error_rate"] < max_error
            and r.get("dropped", 0) == 0)


def sustainable(runs: list[dict], slo_ms: float = 100.0, max_error: float = MAX_ERROR) -> dict:
    """Per (scenario, pipeline): the passing run with the most replicas, then the highest rate.
    Adds `highest_tested` (the best run is also the highest rate tested for that replica count,
    so its rps is a lower bound, not saturation)."""
    best: dict[tuple, dict] = {}
    for r in runs:
        if not passes(r, slo_ms, max_error):
            continue
        k = (r["scenario"], r["pipeline"])
        if k not in best or (r["replicas"], r["achieved_rps"]) > (
                best[k]["replicas"], best[k]["achieved_rps"]):
            best[k] = r
    for (sc, pipe), r in best.items():
        top = max(x["target_rps"] for x in runs if (x["scenario"], x["pipeline"],
                                                    x["replicas"]) == (sc, pipe, r["replicas"]))
        r["highest_tested"] = r["target_rps"] >= top
    return best


def extrapolate(runs: list[dict], slo_ms: float = 100.0, target: int = TARGET_RPS) -> dict:
    """(scenario, pipeline) -> per-replica rps, replicas for target, source run, scaling
    efficiency rps(N) / (N x rps(1)) per passing replica count. An extrapolation assuming linear
    scaling, not a measurement; absent when no run met the SLO."""
    out = {}
    for key, r in sustainable(runs, slo_ms).items():
        n, rps = r["replicas"], r["achieved_rps"]
        peak = {}  # replicas -> best passing rps
        for x in runs:
            if (x["scenario"], x["pipeline"]) == key and passes(x, slo_ms, MAX_ERROR):
                peak[x["replicas"]] = max(peak.get(x["replicas"], 0), x["achieved_rps"])
        eff = {m: v / (m * peak[1]) for m, v in sorted(peak.items())} if 1 in peak and len(
            peak) > 1 else {}
        out[key] = {"per_replica_rps": rps / n, "replicas_for_target": math.ceil(target * n / rps),
                    "from_replicas": n, "from_rps": rps, "lower_bound": r["highest_tested"],
                    "efficiency": eff}
    return out


def svg(runs: list[dict], slo_ms: float = 100.0, w: int = 720, h: int = 440) -> str:
    """Achieved rps (x) vs p50 (solid) and p99 (dashed) latency (y), one colour per
    scenario/pipeline/replica-count series, with the SLO line."""
    series: dict[tuple, list[dict]] = defaultdict(list)
    for r in runs:
        series[(r["scenario"], r["pipeline"], r["replicas"])].append(r)
    xmax = max([r["achieved_rps"] for r in runs] + [1]) * 1.05
    ymax = max([r["p99_ms"] for r in runs] + [slo_ms, 1]) * 1.05
    L, R, T, B = 60, 20, 20, 62
    def px(x): return L + x / xmax * (w - L - R)
    def py(y): return h - B - y / ymax * (h - T - B)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf", "#7f7f7f"]
    o = [(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
          f'font-family="sans-serif" font-size="11">'),
         f'<rect width="{w}" height="{h}" fill="white"/>',
         f'<line x1="{L}" y1="{h-B}" x2="{w-R}" y2="{h-B}" stroke="black"/>',
         f'<line x1="{L}" y1="{T}" x2="{L}" y2="{h-B}" stroke="black"/>',
         f'<text x="{w/2}" y="{h-30}" text-anchor="middle">achieved requests/s</text>',
         (f'<text x="14" y="{h/2}" transform="rotate(-90 14 {h/2})" text-anchor="middle">'
          f'latency ms (solid p50, dashed p99)</text>'),
         (f'<line x1="{L}" y1="{py(slo_ms):.1f}" x2="{w-R}" y2="{py(slo_ms):.1f}" '
          f'stroke="#999" stroke-dasharray="2 2"/>'),
         f'<text x="{w-R-4}" y="{py(slo_ms)-3:.1f}" text-anchor="end" fill="#666">p99 SLO {slo_ms:g} ms</text>',
         (f'<text x="{w/2}" y="{h-8}" text-anchor="middle" fill="#444">measured on one laptop; k6, '
          f'nginx and API share it; replica counts beyond measured are an extrapolation</text>')]
    for i in range(5):
        xv, yv = xmax * i / 4, ymax * i / 4
        o.append(f'<text x="{px(xv):.0f}" y="{h-B+14}" text-anchor="middle">{xv:.0f}</text>')
        o.append(f'<text x="{L-6}" y="{py(yv)+4:.0f}" text-anchor="end">{yv:.0f}</text>')
    for i, (key, rs) in enumerate(sorted(series.items(), key=str)):
        c = colors[i % len(colors)]
        rs.sort(key=lambda r: r["achieved_rps"])
        for field, dash in (("p50_ms", ""), ("p99_ms", ' stroke-dasharray="4 3"')):
            pts = " ".join(f"{px(r['achieved_rps']):.1f},{py(r[field]):.1f}" for r in rs)
            o.append(f'<polyline points="{pts}" fill="none" stroke="{c}"{dash}/>')
            o += [f'<circle cx="{px(r["achieved_rps"]):.1f}" cy="{py(r[field]):.1f}" r="2.5" '
                  f'fill="{c}"/>' for r in rs]
        pipe = {True: "pipeline on", False: "pipeline off"}.get(key[1], "pipeline ?")
        o.append(f'<text x="{L+10}" y="{T+14+14*i}" fill="{c}">'
                 f'{key[0]}, {pipe}, {key[2]} replica(s)</text>')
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
    out.write_text(svg(runs, a.slo_ms), encoding="utf-8")
    print(f"wrote {out}")
    ext = extrapolate(runs, a.slo_ms)
    for sc, pipe in sorted({(r["scenario"], r["pipeline"]) for r in runs}, key=str):
        e = ext.get((sc, pipe))
        tag = f"{sc}, pipeline={pipe}"
        if e is None:
            print(f"{tag}: no run met p99 < {a.slo_ms} ms with errors < {MAX_ERROR:.1%}")
            continue
        print(f"{tag}: {e['per_replica_rps']:.0f} rps per replica, from the "
              f"{e['from_replicas']}-replica run at {e['from_rps']:.0f} rps; EXTRAPOLATION "
              f"(assumes linear scaling, not measured): {e['replicas_for_target']} replicas "
              f"for {TARGET_RPS} rps")
        if e["from_replicas"] == 1:
            print("  WARNING: based on a single replica; scaling is untested")
        if e["lower_bound"]:
            print("  WARNING: best run is also the highest rate tested, so this is a lower "
                  "bound on capacity, not saturation")
        if e["efficiency"]:
            print("  scaling efficiency rps(N)/(N*rps(1)): "
                  + ", ".join(f"{n}={v:.0%}" for n, v in e["efficiency"].items()))


if __name__ == "__main__":
    main()
