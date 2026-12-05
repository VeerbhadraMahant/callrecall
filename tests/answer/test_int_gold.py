from callrecall.answer import score_answer


def test_int_gold_answer_is_scored():
    hits = [{"text": "Refills remaining: 2", "source_path": "p.md", "metadata": {"section": "s"}}]
    res = {"text": "You have 2 refills left [1].", "citations": [1], "invalid_citations": [],
           "memory_citations": [], "invalid_memory_citations": [], "abstained": False}
    out = score_answer(res, hits, 2, True, gold={"source_path": "p.md", "section": "s"})
    assert out["correct"] and out["supported"] and out["cited_gold"]
