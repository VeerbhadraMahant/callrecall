import json
from pathlib import Path

import pytest

from callrecall.eval import scenarios
from callrecall.eval.golds import Golds

ROOT = Path(__file__).resolve().parents[2]
FACTS = ROOT / "data" / "corpus" / "facts.jsonl"
pytestmark = pytest.mark.skipif(not FACTS.exists(), reason="corpus facts not generated")


@pytest.fixture(scope="module")
def generated():
    return scenarios.generate(FACTS, seed=7)


@pytest.fixture(scope="module")
def facts():
    return {f["fact_id"]: f for f in map(json.loads, FACTS.read_text(encoding="utf-8").splitlines())}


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


def test_gold_matches_facts_and_all_types_covered(generated, facts):
    turns = [t for s in generated for t in s["turns"]]
    for t in turns:
        f = facts[t["fact_id"]]
        assert t["type"] == f["type"]
        assert t["golds"][0] == {"source_path": f["source_path"], "section": f["section"]}
        assert (t["answer"], t["answer_text"]) == (f["answer"], f["answer_text"])
    assert {t["type"] for t in turns} == {f["type"] for f in facts.values()}


def test_no_fact_or_patient_reused(generated):
    ids = [t["fact_id"] for s in generated for t in s["turns"]]
    assert len(ids) == len(set(ids))
    pids = [s["patient_id"] for s in generated if s["patient_id"]]
    assert len(pids) == len(set(pids)) == 11
    sm = scenarios.summary(generated)
    assert sm["distinct_facts"] == len(ids) and sm["distinct_sections"] >= 170


def test_spread_across_plans_and_drugs(generated, facts):
    plans = {facts[t["fact_id"]]["entities"].get("plan") for s in generated for t in s["turns"]}
    drugs = {t["drug"] for s in generated for t in s["turns"] if t["drug"]}
    assert len(plans - {None}) == 7 and len(drugs) >= 20


def test_alternates_are_equivalent_and_strict(generated, facts):
    alts = [(t, facts[t["fact_id"]]) for s in generated for t in s["turns"]
            if len(t["golds"]) > 1]
    assert {f["type"] for _, f in alts} <= {"drug_prior_auth", "pa_submission_method"} | {
        "procedure_prior_auth", "pa_turnaround", "pa_required_documents"}
    assert any(f["type"] == "drug_prior_auth" for _, f in alts)
    assert any(f["type"] == "pa_submission_method" for _, f in alts)
    for t, f in alts:
        for g in t["golds"][1:]:
            if f["type"] == "drug_prior_auth":
                # the equivalent is the insurer's drug rules section for the same drug
                assert g["source_path"].startswith("prior_auth/") and g["source_path"].endswith(
                    "-drugs.md")
                assert g["section"].lower().startswith(f["entities"]["drug"].lower())
                assert f["entities"]["insurer"].split()[0].lower() in g["source_path"]


def test_rule_b_rejects_other_plan_or_answer():
    section = {"source_path": "pa/x.md", "section": "drugx",
               "text": "ins rules\ndrugx\nby plan: - ins gold ppo: prior authorization required "
                       "- ins silver ppo: prior authorization not required".lower()}
    fact = {"fact_id": "1", "type": "drug_prior_auth", "answer": "Yes", "answer_text": "",
            "entities": {"drug": "drugx", "insurer": "Ins", "plan": "Ins Gold PPO"},
            "source_path": "p.pdf", "section": "6.1"}
    other_plan = {**fact, "fact_id": "2", "entities": {**fact["entities"], "plan": "Ins Silver PPO"}}
    other_drug = {**fact, "fact_id": "3", "entities": {**fact["entities"], "drug": "drugy"}}
    no = {**fact, "fact_id": "4", "answer": "No"}
    g = Golds([fact, other_plan, other_drug, no], [section])
    assert len(g.of(fact)) == 2
    assert len(g.of(other_plan)) == 1  # Silver says "not required", fact says "Yes"
    assert len(g.of(other_drug)) == 1
    assert len(g.of(no)) == 1  # Gold says "required", fact says "No"


def test_rule_a_same_type_entities_answer():
    a = {"fact_id": "1", "type": "pa_submission_method", "answer": "portal", "answer_text": "p",
         "entities": {"insurer": "I"}, "source_path": "a.md", "section": "How"}
    b = {**a, "fact_id": "2", "source_path": "b.md"}
    c = {**a, "fact_id": "3", "source_path": "c.md", "answer": "fax"}
    g = Golds([a, b, c], [])
    assert [x["source_path"] for x in g.of(a)] == ["a.md", "b.md"]


def test_first_turn_is_fully_specified(generated):
    for s in generated:
        q = s["turns"][0]["question"]
        for pronoun in ("that plan", "that insurer", "the same drug", "the patient"):
            assert pronoun not in q
        assert s["turns"][0]["standalone"].lower().rstrip("?") in q


def test_committed_file_is_current(generated, tmp_path):
    out = tmp_path / "s.jsonl"
    scenarios.write(generated, out)
    committed = ROOT / "data" / "eval" / "scenarios.jsonl"
    if committed.exists():
        assert committed.read_text(encoding="utf-8") == out.read_text(encoding="utf-8")
