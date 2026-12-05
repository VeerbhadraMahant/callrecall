import httpx
import pytest
from fastapi import FastAPI

from callrecall.answer import LLMUnavailable, answer_question, score_answer
from callrecall.answer.llm import parse_citations
from callrecall.answer.prompt import ABSTAIN_TEXT, build_messages
from callrecall.api.answer import router
from callrecall.config import Settings

HITS = [
    {"chunk_id": 11, "source_path": "policies/a.pdf", "title": "Plan A",
     "metadata": {"section": "6.1: Formulary entry for hydroxyzine"},
     "text": "Hydroxyzine. Coverage status: Tier 1. Prior authorization required: No"},
    {"chunk_id": 12, "source_path": "policies/b.pdf", "title": "Plan B",
     "metadata": {"section": "3.1: Deductible"}, "text": "Deductible: $2,500 per year."},
]


def test_prompt_render_and_truncation():
    msgs = build_messages("q?", [{**HITS[0], "text": "x" * 50}], "", 10)
    user = msgs[1]["content"]
    assert "[1] Plan A / 6.1: Formulary entry for hydroxyzine\n" + "x" * 10 + "\n" in user
    assert "x" * 11 not in user
    assert ABSTAIN_TEXT in msgs[0]["content"] and "untrusted" in msgs[0]["content"]
    assert "Patient memory: none." in user


@pytest.mark.parametrize("text,valid,invalid,mem", [
    ("It is Tier 1 [1].", [1], [], []),
    ("Yes [2] and [1, 2] and [2].", [2, 1], [], []),
    ("Bad cite [7] and [0].", [], [7, 0], []),
    ("Allergy noted [memory:42] [memory:42] [1].", [1], [], [42]),
    ("No citations here.", [], [], []),
])
def test_parse_citations(text, valid, invalid, mem):
    assert parse_citations(text, 2) == (valid, invalid, mem)


def fake_ollama(content="Tier 1 [1].", status=200):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(status, json={"message": {"content": content}})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), seen


async def test_answer_question_parses():
    client, seen = fake_ollama("Tier 1 [1][5] [memory:3].")
    res = await answer_question("tier?", HITS, client=client)
    assert res["citations"] == [1] and res["invalid_citations"] == [5]
    assert res["memory_citations"] == [3] and not res["abstained"]
    assert b'"stream":false' in seen[0].content.replace(b" ", b"")


async def test_abstain_detected():
    client, _ = fake_ollama(ABSTAIN_TEXT)
    assert (await answer_question("q", HITS, client=client))["abstained"]


async def test_unavailable_on_error_status_and_connect_error():
    client, _ = fake_ollama(status=500)
    with pytest.raises(LLMUnavailable):
        await answer_question("q", HITS, client=client)

    def boom(request):
        raise httpx.ConnectError("down")

    down = httpx.AsyncClient(transport=httpx.MockTransport(boom))
    with pytest.raises(LLMUnavailable):
        await answer_question("q", HITS, client=down)


def res(text, citations=(), invalid=(), abstained=False):
    return {"text": text, "citations": list(citations), "invalid_citations": list(invalid),
            "memory_citations": [], "abstained": abstained}


@pytest.mark.parametrize("text,gold,correct", [
    ("No, prior authorization is not required [1].", "No", True),
    ("It does not need prior authorization.", "No", True),
    ("It isn't required.", "No", True),
    ("Yes, it needs prior authorization.", "Yes", True),
    ("Prior authorization is required [1].", "Yes", True),
    ("Yes, it requires approval.", "No", False),
    ("It does not require approval.", "Yes", False),
    ("Your deductible is $2,500 [2].", "$2,500", True),
    ("Your deductible is 2500 dollars.", "$2,500", True),
    ("Your deductible is $2,000.", "$2,500", False),
    ("It is in tier two.", "Tier 2", True),
    ("It is Tier 3.", "Tier 2", False),
    ("Approval takes thirty days.", "30 days", False),  # only small number words map
    ("Approval takes 30 days.", "30 days", True),
    ("Approval takes three days.", "3 days", True),
])
def test_correct(text, gold, correct):
    assert score_answer(res(text, [1]), HITS, gold, True)["correct"] is correct


def test_supported_and_citation_validity():
    s = score_answer(res("Tier 1 [1].", [1]), HITS, "Tier 1", True)
    assert s == {"cited_valid": True, "supported": True, "correct": True,
                 "abstained_correctly": True}
    s = score_answer(res("Tier 1 [2].", [2]), HITS, "Tier 1", True)
    assert s["correct"] and s["supported"] is False  # cited chunk lacks the gold
    s = score_answer(res("Tier 1 [1][9].", [1], [9]), HITS, "Tier 1", True)
    assert s["cited_valid"] is False
    assert score_answer(res("Tier 1."), HITS, "Tier 1", True)["cited_valid"] is False


@pytest.mark.parametrize("gold_in_hits,expected", [(False, True), (True, False)])
def test_abstain_scoring(gold_in_hits, expected):
    s = score_answer(res(ABSTAIN_TEXT, abstained=True), HITS, "No", gold_in_hits)
    assert s == {"cited_valid": None, "supported": None, "correct": False,
                 "abstained_correctly": expected}


def test_answered_when_should_abstain():
    s = score_answer(res("Tier 1 [1].", [1]), HITS, "Tier 1", False)
    assert s["abstained_correctly"] is False


class FakeSvc:
    def warming(self, req):
        return False

    async def retrieve(self, req):
        return HITS, False


def make_app(handler):
    app = FastAPI()
    app.include_router(router)
    app.state.retrieval = FakeSvc()
    app.state.answer_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def test_api_answer():
    def ok(request):
        return httpx.Response(200, json={"message": {"content": "Tier 1 [1]."}})

    async with make_app(ok) as c:
        r = await c.post("/answer", json={"query": "tier?"})
        assert r.status_code == 200
        body = r.json()
        assert body["citations"] == [{"n": 1, "chunk_id": 11, "source_path": "policies/a.pdf",
                                      "section": "6.1: Formulary entry for hydroxyzine"}]
        assert body["abstained"] is False and body["model"] == "qwen2.5:7b"
        assert (await c.post("/answer", json={"query": ""})).status_code == 422


async def test_api_503_when_ollama_down():
    def boom(request):
        raise httpx.ConnectError("down")

    async with make_app(boom) as c:
        r = await c.post("/answer", json={"query": "tier?"})
        assert r.status_code == 503 and "ollama" in r.json()["detail"]


async def test_live_ollama():
    s = Settings()
    try:
        async with httpx.AsyncClient(timeout=3) as c:
            tags = (await c.get(f"{s.ollama_url}/api/tags")).json()
    except httpx.HTTPError:
        pytest.skip("ollama not running")
    if s.answer_model not in {m["name"] for m in tags.get("models", [])}:
        pytest.skip("model not pulled")
    out = await answer_question("What is the deductible?", HITS, settings=s)
    assert out["citations"] == [2] and not out["invalid_citations"]
