import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "loadtest_chart", Path(__file__).parents[1] / "scripts" / "loadtest_chart.py")
chart = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(chart)


def run(n, rps, p99, err=0.0, dropped=0, sc="cached", pipe=True, target=None):
    return {"scenario": sc, "replicas": n, "pipeline": pipe, "achieved_rps": rps,
            "p50_ms": p99 / 3, "p99_ms": p99, "error_rate": err, "dropped": dropped,
            "target_rps": target or rps}


def test_extrapolation_uses_passing_runs_only():
    runs = [run(1, 500, 40), run(1, 900, 300), run(2, 800, 60), run(2, 1500, 90, err=0.01),
            run(2, 1200, 80, dropped=5)]
    e = chart.extrapolate(runs, slo_ms=100)[("cached", True)]
    assert e["per_replica_rps"] == 400 and e["replicas_for_target"] == 25
    assert e["from_replicas"] == 2 and e["from_rps"] == 800


def test_empty_and_no_passing_run():
    assert chart.extrapolate([]) == {}
    assert chart.extrapolate([run(1, 100, 500)]) == {}
    assert "<svg" in chart.svg([])


def test_zero_rps_is_skipped():
    assert chart.extrapolate([run(1, 0, 5)]) == {}


def test_scenarios_separate():
    runs = [run(1, 500, 40, sc="cached"), run(1, 50, 40, sc="uncached")]
    ext = chart.extrapolate(runs)
    assert ext[("cached", True)]["per_replica_rps"] == 500
    assert ext[("uncached", True)]["per_replica_rps"] == 50


def test_pipeline_separate():
    runs = [run(1, 500, 40, pipe=True), run(1, 300, 40, pipe=False)]
    ext = chart.extrapolate(runs)
    assert ext[("cached", True)]["per_replica_rps"] == 500
    assert ext[("cached", False)]["per_replica_rps"] == 300
    out = chart.svg(runs)
    assert "pipeline on" in out and "pipeline off" in out


def test_slo_boundary_is_strict():
    assert chart.extrapolate([run(1, 100, 100.0)], slo_ms=100) == {}
    assert chart.extrapolate([run(1, 100, 99.9)], slo_ms=100) != {}
    assert chart.extrapolate([run(1, 100, 10, err=chart.MAX_ERROR)]) == {}


def test_lower_bound_and_efficiency():
    runs = [run(1, 100, 10, target=100), run(1, 200, 10, target=200),
            run(2, 300, 10, target=300), run(2, 400, 10, target=400)]
    e = chart.extrapolate(runs)[("cached", True)]
    assert e["lower_bound"] is True  # best run is the highest rate tested
    assert e["efficiency"] == {1: 1.0, 2: 1.0}
    runs.append(run(2, 500, 900, target=500))  # higher rate tested but fails the SLO
    assert chart.extrapolate(runs)[("cached", True)]["lower_bound"] is False


def test_load_results_skips_files_without_replicas(tmp_path):
    (tmp_path / "r1_a.json").write_text(json.dumps(run(1, 10, 5)))
    (tmp_path / "r2_b.json").write_text(json.dumps({"foo": 1}))
    assert len(chart.load_results(tmp_path)) == 1
