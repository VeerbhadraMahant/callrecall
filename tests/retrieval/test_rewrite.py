import json

import httpx
import pytest

from callrecall.config import Settings
from callrecall.retrieval.rewrite import carryover_fix, llm_fix

FACTS = [
    {"entities": {"insurer": "Cedarline Mutual", "plan": "Cedarline Mutual Select PPO"}},
    {"entities": {"insurer": "Cedarline Mutual", "plan": "Cedarline Mutual Essential HMO"}},
    {"entities": {"drug": "Advair"}},
    {"entities": {"drug": "Celebrex", "procedure": "MRI of the knee"}},
    {"entities": {"patient": "Taylor Mockerson", "clinic": "Willowbrook Family Clinic"}},
]


@pytest.fixture
def facts(tmp_path):
    p = tmp_path / "facts.jsonl"
    p.write_text("\n".join(json.dumps(f) for f in FACTS), encoding="utf-8")
    return p


async def test_first_turn_unchanged(facts):
    fix = carryover_fix(None, facts=facts)
    assert await fix("does it need prior auth", []) == "does it need prior auth"


async def test_per_kind_carryover_most_recent_wins(facts):
    fix = carryover_fix(None, facts=facts)
    hist = ["is Advair covered on Cedarline Mutual Select PPO", "what about Celebrex",
            "MRI of the knee for Taylor Mockerson"]
    out = await fix("does it need prior auth", hist)
    assert out == ("does it need prior auth Cedarline Mutual Select PPO Celebrex "
                   "MRI of the knee Taylor Mockerson")


async def test_longest_match_beats_insurer(facts):
    fix = carryover_fix(None, facts=facts)
    out = await fix("and the deductible on that", ["Cedarline Mutual Select PPO details"])
    assert out.endswith("Cedarline Mutual Select PPO")
    assert "Cedarline Mutual Select PPO Cedarline Mutual" not in out  # insurer not added twice


async def test_no_duplication_when_present(facts):
    fix = carryover_fix(None, gated=False, facts=facts)
    q = "is Celebrex covered on Cedarline Mutual Essential HMO"
    assert await fix(q, ["Advair on Cedarline Mutual Select PPO"]) == q


async def test_topic_shift_uses_latest_plan(facts):
    fix = carryover_fix(None, facts=facts)
    out = await fix("is it covered", ["Advair on Cedarline Mutual Select PPO",
                                      "now Cedarline Mutual Essential HMO"])
    assert "Essential HMO" in out and "Select PPO" not in out


async def test_gate(facts):
    hist = ["Advair question"]
    assert await carryover_fix(None, facts=facts)("what is the copay", hist) == "what is the copay"
    ungated = carryover_fix(None, gated=False, facts=facts)
    assert await ungated("what is the copay", hist) == "what is the copay Advair"


def _llm(handler):
    return llm_fix(Settings(), transport=httpx.MockTransport(handler))


def _ok(text):
    return lambda req: httpx.Response(200, json={"message": {"content": text}})


async def test_llm_success_and_empty_history_skips_model():
    calls = []

    def h(req):
        calls.append(req)
        return httpx.Response(200, json={"message": {"content": "Does Advair need prior auth?"}})

    fix = _llm(h)
    assert await fix("does it need prior auth", []) == "does it need prior auth"
    assert not calls
    assert await fix("does it need prior auth", ["is Advair covered"]) == (
        "Does Advair need prior auth?")


@pytest.mark.parametrize("raw", ['"Does Advair need prior auth?"',
                                 "Rewritten question: Does Advair need prior auth?",
                                 "Rewritten question: \"Does Advair need prior auth?\""])
async def test_llm_strips_wrapping(raw):
    assert await _llm(_ok(raw))("does it need prior auth", ["is Advair covered"]) == (
        "Does Advair need prior auth?")


@pytest.mark.parametrize("raw", [
    "Here's the rewritten question:\nDoes Advair need prior auth?",
    "Sure! Does Advair need prior auth?",
    "Here is the standalone question:\n\n\"Does Advair need prior auth?\"\n",
])
async def test_llm_preamble_stripped(raw):
    assert await _llm(_ok(raw))("does it need prior auth", ["is Advair covered"]) == (
        "Does Advair need prior auth?")


async def test_llm_keeps_trailing_apostrophe():
    out = await _llm(_ok("What is the copay for patients'"))("copay for patients", ["x y"])
    assert out == "What is the copay for patients'"


async def test_llm_request_shape():
    seen = []

    def h(req):
        seen.append(req)
        return httpx.Response(200, json={"message": {"content": "Does Advair need prior auth?"}})

    s = Settings()
    await llm_fix(s, transport=httpx.MockTransport(h))("does it need prior auth",
                                                         ["is Advair covered"])
    body = json.loads(seen[0].content)
    assert str(seen[0].url) == f"{s.ollama_url}/api/chat"
    assert body["model"] == s.answer_model and body["options"]["temperature"] == 0
    assert body["stream"] is False and "is Advair covered" in body["messages"][-1]["content"]
    assert "does it need prior auth" in body["messages"][-1]["content"]


def _timeout(req):
    raise httpx.ReadTimeout("slow")


def _connect_error(req):
    raise httpx.ConnectError("refused")


def _truncated(req):
    return httpx.Response(200, json={"message": {"content": "Does Advair need prior"},
                                     "done_reason": "length"})


async def test_carryover_case_punctuation_word_boundaries(facts):
    fix = carryover_fix(None, facts=facts)
    out = await fix("does it need prior auth", ["is ADVAIR. covered on Cedarline Mutual Select PPOs"])
    assert "Select PPO" not in out and out.endswith("Advair")  # PPOs is not the PPO plan
    assert "Cedarline Mutual" in out  # the insurer is still found
    out = await fix("does it need prior auth", ["is advair, covered?"])
    assert out.endswith("Advair")


@pytest.mark.parametrize("handler", [
    lambda req: httpx.Response(500),
    _timeout,
    _connect_error,
    _truncated,
    _ok("   "),
    _ok("Sure thing"),
    _ok("x" * 500),
    lambda req: httpx.Response(200, json={"oops": 1}),
])
async def test_llm_fallbacks_warn(handler):
    with pytest.warns(UserWarning, match="fell back"):
        assert await _llm(handler)("what about it", ["is Advair covered"]) == "what about it"
