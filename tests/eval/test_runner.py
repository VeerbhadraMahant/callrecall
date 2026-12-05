import json
import subprocess
import sys

import pytest

from callrecall.config import Settings
from callrecall.db import create_pool
from callrecall.eval import cli as eval_cli
from callrecall.eval import runner


def _turn(tid, gold, query):
    return {"turn_id": tid, "fact_id": "F", "type": "t", "question": query, "standalone": query,
            "gold": {"source_path": gold[0], "section": gold[1]}, "answer": "x",
            "answer_text": "x"}


@pytest.fixture
def scens(chunks):
    return [
        {"scenario_id": "S01", "kind": "drug", "patient_id": None, "turns": [
            _turn("S01-T1", chunks[0][:2], "formulary entry hydroxyzine tier"),
            _turn("S01-T2", chunks[1][:2], "formulary entry hydralazine tier"),
            _turn("S01-T3", ("nope.pdf", "none"), "zzzunknown")]},
        {"scenario_id": "S02", "kind": "clinic", "patient_id": None, "turns": [
            _turn("S02-T1", chunks[2][:2], "office hours monday friday")]},
    ]


@pytest.fixture
async def pool(harness_db_url):
    p = await create_pool(harness_db_url)
    await p.wait(timeout=10)
    yield p
    await p.close()


@pytest.fixture
def run(pool, scens, embedder):
    async def _run(**kw):
        return await runner.run_eval(pool, scens, field="question", embedder=embedder,
                                     settings=Settings(), **{"mode": "hybrid", **kw})
    return _run


async def test_hybrid_end_to_end(run, chunks):
    rep = await run()
    rows = {r["turn_id"]: r for r in rep["turns"]}
    assert rows["S01-T1"]["gold_rank"] == 1 and rows["S01-T2"]["gold_rank"] == 1
    assert rows["S02-T1"]["gold_rank"] == 1
    assert rows["S01-T3"]["gold_rank"] is None
    assert rows["S01-T1"]["position"] == "first" and rows["S01-T2"]["position"] == "followup"
    assert rows["S01-T1"]["top5"][0] == list(chunks[0][:2])
    o = rep["aggregates"]["overall"]
    assert o["n"] == 4 and o["recall@1"] == 0.75 and o["mrr@10"] == 0.75
    assert set(rep["aggregates"]["latency_ms"]) >= {"median", "p95"}
    assert rep["config"]["mode"] == "hybrid" and rep["config"]["k_values"] == [1, 3, 5, 10]
    assert "answers" not in rep["aggregates"]
    json.dumps(rep)


@pytest.mark.parametrize("mode", ["keyword", "dense"])
async def test_other_modes(run, mode):
    rep = await run(mode=mode)
    assert rep["aggregates"]["overall"]["recall@5"] >= 0.5


async def test_transform_gets_turn_id_and_replaces_query(run):
    seen = []

    def transform(text, turn_id):
        seen.append(turn_id)
        return "appeals denial filed" if turn_id == "S01-T1" else text

    rep = await run(transform=transform)
    assert seen == ["S01-T1", "S01-T2", "S01-T3", "S02-T1"]
    r = rep["turns"][0]
    assert r["query"] == "appeals denial filed" and r["gold_rank"] != 1


async def test_transcripts(run, scens):
    ids = {t["turn_id"]: "office hours monday friday" for s in scens for t in s["turns"]}
    rep = await run(transcripts=ids)
    assert {r["query"] for r in rep["turns"]} == {"office hours monday friday"}
    del ids["S02-T1"]
    del ids["S01-T3"]
    with pytest.raises(ValueError, match="S01-T3, S02-T1"):
        await run(transcripts=ids)


async def test_answers(run):
    async def answer_fn(question, hits):
        return {"text": "t", "citations": [1], "abstained": False, "latency_ms": 4.0}

    def score_fn(result, hits, gold_answer, gold_in_hits):
        return {"cited_valid": True, "supported": None, "correct": gold_in_hits,
                "abstained_correctly": None}

    rep = await run(answers=(answer_fn, score_fn))
    a = rep["aggregates"]["answers"]
    assert a["cited_valid"] == 1.0 and a["supported"] is None and a["correct"] == 0.75
    assert a["latency_ms"]["median"] == 4.0
    assert rep["turns"][0]["answer"]["text"] == "t"


def test_turn_seed_is_stable_and_per_turn():
    assert runner.turn_seed(1, "S01-T1") == runner.turn_seed(1, "S01-T1")
    assert runner.turn_seed(1, "S01-T1") != runner.turn_seed(1, "S01-T2")
    assert runner.turn_seed(1, "S01-T1") != runner.turn_seed(2, "S01-T1")


def test_check_function():
    rep = {"aggregates": {"overall": {"recall@1": 0.5, "mrr@10": 0.7}}}
    assert eval_cli.check(rep, {"recall@1": 0.5, "mrr@10": 0.7}, 0.02) == []
    assert len(eval_cli.check(rep, {"recall@1": 0.6, "mrr@10": 0.8}, 0.02)) == 2


async def test_cli_baseline_check_table_generate(run, tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    rep = reports / "r.json"
    rep.write_text(json.dumps(await run(config_extra={"noise_wer": 0.0})), encoding="utf-8")
    base = tmp_path / "b.json"

    def cli(*args):
        return subprocess.run([sys.executable, "-m", "callrecall", "eval", *args], check=False,
                              capture_output=True, text=True, encoding="utf-8")

    assert cli("baseline", "--report", str(rep), "--out", str(base)).returncode == 0
    assert set(json.loads(base.read_text())) == {
        "recall@1", "recall@3", "recall@5", "recall@10", "mrr@10"}
    assert cli("check", "--report", str(rep), "--baseline", str(base)).returncode == 0
    tight = json.loads(base.read_text())
    tight["recall@1"] = 0.99
    base.write_text(json.dumps(tight))
    bad = cli("check", "--report", str(rep), "--baseline", str(base), "--tolerance", "0.02")
    assert bad.returncode == 1 and "recall@1" in bad.stdout and "mrr@10" not in bad.stdout
    ok = cli("check", "--report", str(rep), "--baseline", str(base), "--tolerance", "0.5")
    assert ok.returncode == 0
    t = cli("table", str(reports / "*.json"))
    assert t.returncode == 0 and "| r | hybrid | question |" in t.stdout
    out = tmp_path / "s.jsonl"
    gen = cli("generate", "--facts", "data/corpus/facts.jsonl", "--out", str(out), "--seed", "7")
    assert gen.returncode == 0 and "50 scenarios" in gen.stdout
