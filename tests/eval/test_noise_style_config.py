import json
from pathlib import Path

from callrecall.eval import cli

BASE = Path(__file__).parents[2] / "data" / "eval" / "baseline.json"


def test_missing_noise_style_is_uniform():
    old = {"mode": "hybrid", "field": "question", "noise_wer": 0.1, "noise_seed": 1}
    new = {**old, "noise_style": "uniform"}
    assert cli.run_config(old) == cli.run_config(new)
    assert cli.run_config({**old, "noise_style": "table"}) != cli.run_config(new)


def test_shipped_baseline_still_comparable():
    base = json.loads(BASE.read_text(encoding="utf-8"))
    report = {"config": {**base["config"], "noise_style": "uniform"}}
    assert cli.config_mismatch(report, base) == []


def test_noise_table_key_defaults_to_none():
    old = {"mode": "hybrid", "field": "question", "noise_wer": 0.1, "noise_seed": 1}
    assert cli.run_config(old) == cli.run_config({**old, "noise_table": None})
    assert cli.run_config({**old, "noise_table": "t.json"}) != cli.run_config(old)
