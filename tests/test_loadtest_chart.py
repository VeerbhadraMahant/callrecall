import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "loadtest_chart", Path(__file__).parents[1] / "scripts" / "loadtest_chart.py")
chart = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chart)


def run(n, rps, p99, err=0.0, dropped=0, sc="cached"):
    return {"scenario": sc, "replicas": n, "achieved_rps": rps, "p50_ms": p99 / 3,
            "p99_ms": p99, "error_rate": err, "dropped": dropped, "target_rps": rps}


def test_extrapolation_uses_passing_runs_only():
    runs = [run(1, 500, 40), run(1, 900, 300), run(2, 800, 60), run(2, 1500, 90, err=0.01),
            run(2, 1200, 80, dropped=5)]
    ext = chart.extrapolate(runs, slo_ms=100)
    assert ext["cached"]["per_replica_rps"] == 400  # 2 replicas, 800 rps
    assert ext["cached"]["replicas_for_target"] == 25


def test_no_passing_run_gives_no_extrapolation():
    assert chart.extrapolate([run(1, 100, 500)]) == {}


def test_svg_has_series():
    out = chart.svg([run(1, 100, 30), run(1, 200, 50)])
    assert out.startswith("<svg") and out.count("<polyline") == 2
