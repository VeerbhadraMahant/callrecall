import json
from pathlib import Path

import pytest

from callrecall.eval import scenarios

FACTS = Path(__file__).resolve().parents[2] / "data" / "corpus" / "facts.jsonl"
pytestmark = pytest.mark.skipif(not FACTS.exists(), reason="corpus facts not generated")


@pytest.fixture(scope="module")
def generated():
    return scenarios.generate(FACTS, seed=7)


def test_deterministic(generated):
    assert scenarios.generate(FACTS, seed=7) == generated
    assert scenarios.generate(FACTS, seed=8) != generated


def test_shape(generated):
    assert len(generated) == 50
    assert {s["kind"] for s in generated} == {
        "patient", "drug", "procedure", "plan", "clinic", "appeal"}
    for s in generated:
        assert 4 <= len(s["turns"]) <= 6
        assert [t["turn_id"] for t in s["turns"]] == [
            f"{s['scenario_id']}-T{i}" for i in range(1, len(s["turns"]) + 1)]
        assert (s["patient_id"] is not None) == (s["kind"] == "patient")
    assert sum(len(s["turns"]) for s in generated) >= 230
    assert sum(s["lookalike"] for s in generated) >= 4


def test_gold_matches_facts_and_all_types_covered(generated):
    facts = {}
    for line in FACTS.read_text(encoding="utf-8").splitlines():
        f = json.loads(line)
        facts[f["fact_id"]] = f
    turns = [t for s in generated for t in s["turns"]]
    for t in turns:
        f = facts[t["fact_id"]]
        assert t["type"] == f["type"]
        assert t["gold"] == {"source_path": f["source_path"], "section": f["section"]}
        assert (t["answer"], t["answer_text"]) == (f["answer"], f["answer_text"])
    assert {t["type"] for t in turns} == {f["type"] for f in facts.values()}


def test_first_turn_is_fully_specified(generated):
    for s in generated:
        q = s["turns"][0]["question"]
        for pronoun in ("that plan", "that insurer", "the same drug", "the patient"):
            assert pronoun not in q
        assert s["turns"][0]["standalone"].lower().rstrip("?") in q


def test_committed_file_is_current(generated, tmp_path):
    out = tmp_path / "s.jsonl"
    scenarios.write(generated, out)
    committed = Path(__file__).resolve().parents[2] / "data" / "eval" / "scenarios.jsonl"
    if committed.exists():
        assert committed.read_text(encoding="utf-8") == out.read_text(encoding="utf-8")
