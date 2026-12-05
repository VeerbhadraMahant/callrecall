import pytest

from callrecall.eval import metrics

GOLD = {"source_path": "a.pdf", "section": "S1"}
ALT = {"source_path": "b.md", "section": "T"}


def hit(path, section):
    return {"source_path": path, "metadata": {"section": section}}


def test_relevance_needs_path_and_section():
    assert metrics.is_relevant(hit("a.pdf", "S1"), [GOLD])
    assert metrics.is_relevant(hit("a.pdf", "S1"), GOLD)  # a bare dict is accepted
    assert not metrics.is_relevant(hit("a.pdf", "S2"), [GOLD])
    assert not metrics.is_relevant(hit("b.pdf", "S1"), [GOLD])


def test_any_gold_matches():
    assert metrics.is_relevant(hit("b.md", "T"), [GOLD, ALT])
    assert not metrics.is_relevant(hit("b.md", "T"), [GOLD])


def test_gold_rank():
    hits = [hit("a.pdf", "S2"), hit("b.pdf", "S1"), hit("a.pdf", "S1")]
    assert metrics.gold_rank(hits, [GOLD]) == 3
    assert metrics.gold_rank(hits, [GOLD, {"source_path": "b.pdf", "section": "S1"}]) == 2
    assert metrics.gold_rank(hits[:2], [GOLD]) is None


def test_aggregate_hand_computed():
    # ranks 1, 3, 12 (beyond 10), None
    a = metrics.aggregate([1, 3, 12, None])
    assert a["n"] == 4
    assert a["recall@1"] == 0.25
    assert a["recall@3"] == 0.5
    assert a["recall@5"] == 0.5
    assert a["recall@10"] == 0.5
    assert a["mrr@10"] == pytest.approx((1 + 1 / 3) / 4)


def test_empty_aggregate():
    assert metrics.aggregate([])["recall@1"] is None


def test_grouping():
    rows = [
        {"gold_rank": 1, "type": "x", "kind": "k1", "position": "first", "lookalike": True},
        {"gold_rank": None, "type": "y", "kind": "k1", "position": "followup",
         "lookalike": False},
        {"gold_rank": 2, "type": "x", "kind": "k2", "position": "followup", "lookalike": False},
    ]
    agg = metrics.aggregates(rows)
    assert agg["overall"]["recall@1"] == pytest.approx(1 / 3)
    assert agg["by_type"]["x"]["n"] == 2 and agg["by_type"]["x"]["mrr@10"] == 0.75
    assert agg["by_kind"]["k1"]["recall@10"] == 0.5
    assert agg["by_position"]["followup"]["recall@3"] == 0.5
    assert agg["by_position"]["first"]["recall@1"] == 1.0
    assert agg["by_lookalike"]["lookalike"]["n"] == 1
    assert agg["by_lookalike"]["other"]["mrr@10"] == 0.25
