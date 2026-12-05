import json
import subprocess
import sys

import pytest

from callrecall.config import Settings
from callrecall.db import create_pool
from callrecall.eval import cli as eval_cli
from callrecall.eval import runner


def _turn(tid, golds, query, drug=None):
    return {"turn_id": tid, "fact_id": "F", "type": "t", "question": query, "standalone": query,
            "drug": drug, "golds": [{"source_path": p, "section": s} for p, s in golds],
            "answer": "x", "answer_text": "x"}


@pytest.fixture
def scens(chunks):
    return [
        {"scenario_id": "S01", "kind": "drug", "lookalike": True, "patient_id": None, "turns": [
            _turn("S01-T1", [chunks[0][:2]], "formulary entry hydroxyzine tier", "hydroxyzine"),
            # primary gold is wrong but the equivalent (second) gold is the right chunk
            _turn("S01-T2", [("nope.pdf", "x"), chunks[1][:2]], "formulary entry hydralazine tier",
                  "hydralazine"),
            _turn("S01-T3", [("nope.pdf", "none")], "zzzunknown")]},
        {"scenario_id": "S02", "kind": "clinic", "lookalike": False, "patient_id": None,
         "turns": [_turn("S02-T1", [chunks[2][:2]], "office hours monday friday")]},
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
    assert rows["S01-T1"]["gold_rank"] == 1 and rows["S01-T2"]["gold_rank"] == 1  # any gold counts
    assert rows["S02-T1"]["gold_rank"] == 1
    assert rows["S01-T3"]["gold_rank"] is None
    assert rows["S01-T1"]["position"] == "first" and rows["S01-T2"]["position"] == "followup"
    assert rows["S01-T1"]["top5"][0] == list(chunks[0][:2])
    assert rows["S01-T2"]["lookalike"] and rows["S01-T2"]["drug"] == "hydralazine"
    assert not rows["S02-T1"]["lookalike"]
    o = rep["aggregates"]["overall"]
    assert o["n"] == 4 and o["recall@1"] == 0.75 and o["mrr@10"] == 0.75
    by = rep["aggregates"]["by_lookalike"]
    assert by["lookalike"]["n"] == 3 and by["other"]["recall@1"] == 1.0
    lat = rep["aggregates"]["latency"]
    for k in ("embed_ms", "search_ms", "total_ms"):
        assert set(lat[k]) == {"median", "p95"}
    assert lat["model_load_s"] >= 0 and lat["embed_batch_ms"] > 0
    assert rows["S01-T1"]["total_ms"] >= rows["S01-T1"]["search_ms"]
    assert rep["config"]["mode"] == "hybrid" and rep["config"]["k_values"] == [1, 3, 5, 10]
    assert "answers" not in rep["aggregates"]
    json.dumps(rep)


@pytest.mark.parametrize("mode", ["keyword", "dense"])
async def test_other_modes(run, mode):
    rep = await run(mode=mode)
    assert rep["aggregates"]["overall"]["recall@5"] >= 0.5
    if mode == "keyword":  # nothing is embedded
        assert rep["aggregates"]["latency"]["embed_ms"]["median"] < 1.0


async def test_rerank_mode_with_fake_reranker(run):
    class Rev:
        def score(self, query, texts):
            return [float(len(t)) for t in texts]

    rep = await run(mode="rerank", reranker=Rev())
    assert rep["aggregates"]["overall"]["n"] == 4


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
    ids["S99-T1"] = "stray"
    with pytest.warns(UserWarning, match="S99-T1"):
        rep = await run(transcripts=ids)
    assert rep["config"]["field"] == "transcript" and rep["config"]["extra_transcript_ids"] == 1
    assert {r["query"] for r in rep["turns"]} == {"office hours monday friday"}
    del ids["S99-T1"], ids["S02-T1"], ids["S01-T3"]
    with pytest.raises(ValueError, match="S01-T3, S02-T1"):
        await run(transcripts=ids)


async def test_answers_denominators_and_gold(run):
    seen = []

    async def answer_fn(question, hits):
        abst = question == "zzzunknown"
        return {"text": "t", "citations": [] if abst else [1], "abstained": abst,
                "latency_ms": 4.0}

    def score_fn(result, hits, gold_answer, gold_in_hits, gold=None, **kw):
        seen.append(gold)
        return {"cited_valid": None if result["abstained"] else True, "supported": None,
                "correct": gold_in_hits, "abstained_correctly": None}

    rep = await run(answers=(answer_fn, score_fn))
    a = rep["aggregates"]["answers"]
    assert (a["n"], a["n_answered"], a["n_abstained"]) == (4, 3, 1)
    assert a["metrics"]["cited_valid"] == {"mean": 1.0, "n": 3}
    assert a["metrics"]["supported"] == {"mean": None, "n": 0}
    assert a["metrics"]["correct"] == {"mean": 0.75, "n": 4}
    assert a["correct_answered"] == {"mean": 1.0, "n": 3}
    assert a["latency_ms"]["median"] == 4.0
    assert rep["turns"][0]["answer"]["text"] == "t"
    assert seen[1][1]["source_path"] == "policies/a.pdf"  # the full golds list is passed


def test_turn_seed_is_stable_and_per_turn():
    assert runner.turn_seed(1, "S01-T1") == runner.turn_seed(1, "S01-T1")
    assert runner.turn_seed(1, "S01-T1") != runner.turn_seed(1, "S01-T2")
    assert runner.turn_seed(1, "S01-T1") != runner.turn_seed(2, "S01-T1")


def _report(**over):
    cfg = {"mode": "hybrid", "field": "question", "noise_wer": 0.0, "noise_seed": 1,
           "transcripts": None}
    return {"config": {**cfg, **over},
            "aggregates": {"overall": {"recall@1": 0.5, "mrr@10": 0.7}}}


def test_check_function():
    rep = _report()
    assert eval_cli.check(rep, {"recall@1": 0.5, "mrr@10": 0.7}, 0.02) == []
    assert len(eval_cli.check(rep, {"recall@1": 0.6, "mrr@10": 0.8}, 0.02)) == 2


def test_check_epsilon_and_missing():
    rep = _report()
    base = {"metrics": {"recall@1": 0.52, "mrr@10": 0.7}}
    assert eval_cli.check(rep, base, 0.02) == []  # a drop of exactly the tolerance passes
    assert len(eval_cli.check(rep, {"metrics": {"recall@1": 0.521}}, 0.02)) == 1
    msgs = eval_cli.check(rep, {"metrics": {"recall@3": 0.4}}, 0.02)
    assert "recall@3: missing or None" in msgs[0]
    rep["aggregates"]["overall"]["mrr@10"] = None
    assert "mrr@10: missing or None" in eval_cli.check(rep, {"metrics": {"mrr@10": 0.1}}, 0.02)[0]


def test_config_mismatch():
    base = {"config": eval_cli.run_config(_report()["config"]), "metrics": {}}
    assert eval_cli.config_mismatch(_report(), base) == []
    assert eval_cli.config_mismatch(_report(noise_seed=9), base) == []  # no noise: seed ignored
    assert eval_cli.config_mismatch(_report(mode="keyword"), base)
    assert eval_cli.config_mismatch(_report(field="standalone"), base)
    assert eval_cli.config_mismatch(_report(noise_wer=0.1), base)
    assert eval_cli.config_mismatch(_report(transcripts="t.jsonl"), base)
    assert eval_cli.config_mismatch(_report(mode="keyword"), {"a": 1}) == []  # legacy baseline


async def test_cli_baseline_check_table_generate(run, tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    rep = reports / "r.json"
    rep.write_text(json.dumps(await run(config_extra={"noise_wer": 0.0})), encoding="utf-8")
    other = reports / "k.json"
    other.write_text(json.dumps(await run(mode="keyword", config_extra={"noise_wer": 0.0})),
                     encoding="utf-8")
    base = tmp_path / "b.json"

    def cli(*args):
        return subprocess.run([sys.executable, "-m", "callrecall", "eval", *args], check=False,
                              capture_output=True, text=True, encoding="utf-8")

    assert cli("baseline", "--report", str(rep), "--out", str(base)).returncode == 0
    saved = json.loads(base.read_text())
    assert set(saved["metrics"]) == {"recall@1", "recall@3", "recall@5", "recall@10", "mrr@10"}
    assert saved["config"]["mode"] == "hybrid" and saved["config"]["field"] == "question"
    assert cli("check", "--report", str(rep), "--baseline", str(base)).returncode == 0
    mismatch = cli("check", "--report", str(other), "--baseline", str(base))
    assert mismatch.returncode == 2 and "not comparable" in mismatch.stderr
    saved["metrics"]["recall@1"] = 0.99
    base.write_text(json.dumps(saved))
    bad = cli("check", "--report", str(rep), "--baseline", str(base), "--tolerance", "0.02")
    assert bad.returncode == 1 and "recall@1" in bad.stdout and "mrr@10" not in bad.stdout
    ok = cli("check", "--report", str(rep), "--baseline", str(base), "--tolerance", "0.5")
    assert ok.returncode == 0
    t = cli("table", str(reports / "*.json"))
    assert t.returncode == 0 and "| r | hybrid | question |" in t.stdout
    out = tmp_path / "s.jsonl"
    gen = cli("generate", "--facts", "data/corpus/facts.jsonl", "--out", str(out), "--seed", "7")
    assert gen.returncode == 0 and "50 scenarios" in gen.stdout
    assert "distinct facts" in gen.stdout and "alternate golds" in gen.stdout


async def test_fixes_chain_in_order_with_per_call_history(run):
    calls = []

    async def upper(q, history):
        calls.append(("upper", q, history))
        return q.upper()

    async def tag(q, history):
        calls.append(("tag", q, history))
        return q + " X"

    rep = await run(fixes=[upper, tag])
    rows = {r["turn_id"]: r for r in rep["turns"]}
    assert rows["S01-T1"]["heard"] == "formulary entry hydroxyzine tier"
    assert rows["S01-T1"]["query"] == "FORMULARY ENTRY HYDROXYZINE TIER X"
    # history holds earlier final queries of the same call only, and resets per call
    assert calls[2] == ("upper", "formulary entry hydralazine tier",
                        ["FORMULARY ENTRY HYDROXYZINE TIER X"])
    assert calls[-2] == ("upper", "office hours monday friday", [])
    assert rows["S01-T1"]["fix_ms"] >= 0
    assert rows["S01-T1"]["total_ms"] >= rows["S01-T1"]["fix_ms"]
    assert set(rep["aggregates"]["latency"]["fix_ms"]) == {"median", "p95"}


async def test_no_fixes_leaves_query_unchanged(run):
    rep = await run()
    assert all(r["query"] == r["heard"] for r in rep["turns"])


def test_fixes_are_part_of_run_config():
    base = {"config": {"mode": "hybrid", "field": "standalone"}, "metrics": {}}
    rep = {"config": {"mode": "hybrid", "field": "standalone", "fixes": ["phonetic"]}}
    assert eval_cli.config_mismatch(rep, base) == ["fixes: report ['phonetic'], baseline []"]
    rep["config"]["fixes"] = []
    assert eval_cli.config_mismatch(rep, base) == []


def test_unknown_fix_is_rejected():
    with pytest.raises(KeyError):
        runner.load_fixes(["nope"], None)