import re
import time

import httpx

from callrecall.answer.grounding import strip_citations
from callrecall.answer.prompt import build_messages
from callrecall.config import Settings

_CITE = re.compile(r"\[(\d+(?:\s*[,\-–]\s*\d+)*)\]")
_MEM = re.compile(r"\[memory:(\d+)\]")
_MEM_ANY = re.compile(r"\s*\[memory:([^\]]*)\]")
_CHARS_PER_TOKEN = 3.5
_ABSTAINS = {"i dont have that information", "i do not have that information",
             "sorry i dont have that information", "sorry i do not have that information"}


class LLMUnavailable(RuntimeError):
    """Ollama unreachable, timed out, or returned an error."""


def parse_citations(text: str, n_hits: int) -> tuple[list[int], list[int], list[int]]:
    """(valid, invalid, memory) citation numbers, each deduped in order of appearance.
    Ranges ([1-3], [1–3]) expand; any id outside 1..n_hits is invalid."""
    valid: list[int] = []
    invalid: list[int] = []
    for m in _CITE.finditer(text):
        for part in m.group(1).split(","):
            ends = [int(x) for x in re.split(r"[-–]", part)]
            ids = (list(range(ends[0], ends[1] + 1)) if len(ends) == 2
                   and 0 <= ends[1] - ends[0] <= 100 else ends)
            for num in ids:
                bucket = valid if 1 <= num <= n_hits else invalid
                if num not in bucket:
                    bucket.append(num)
    memory = list(dict.fromkeys(int(x) for x in _MEM.findall(text)))
    return valid, invalid, memory


def is_abstain(text: str) -> bool:
    """True only when the whole reply (citation markers removed) is a refusal."""
    t = strip_citations(text).lower().replace("’", "'").replace("'", "")
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", t).split()) in _ABSTAINS


async def answer_question(question: str, hits: list[dict], memory: str = "", *,
                          settings: Settings | None = None,
                          client: httpx.AsyncClient | None = None) -> dict:
    s = settings or Settings()
    budget = int(_CHARS_PER_TOKEN * max(0, s.answer_num_ctx - s.answer_max_tokens - 256))
    messages, dropped = build_messages(question, hits, memory, s.answer_chunk_chars, budget)
    n_used = len(hits) - dropped
    body = {"model": s.answer_model, "stream": False, "keep_alive": "10m",
            "messages": messages,
            "options": {"temperature": s.answer_temperature, "num_predict": s.answer_max_tokens,
                        "num_ctx": s.answer_num_ctx}}
    t0 = time.perf_counter()
    try:
        if client is None:
            async with httpx.AsyncClient(timeout=s.answer_timeout_s) as c:
                r = await c.post(f"{s.ollama_url}/api/chat", json=body)
        else:
            r = await client.post(f"{s.ollama_url}/api/chat", json=body,
                                  timeout=s.answer_timeout_s)
    except httpx.HTTPError as exc:
        raise LLMUnavailable(f"ollama unreachable: {type(exc).__name__}") from None
    if r.status_code != 200:
        raise LLMUnavailable(f"ollama returned HTTP {r.status_code}")
    try:
        content = r.json()["message"]["content"]
    except (ValueError, KeyError, TypeError, AttributeError):
        content = None
    if not isinstance(content, str):
        raise LLMUnavailable("ollama returned a malformed response")
    text = content.strip()
    latency_ms = (time.perf_counter() - t0) * 1000
    supplied = set(_MEM.findall(memory))
    tags = [t.strip() for t in _MEM_ANY.findall(text)]
    mem = [int(t) for t in dict.fromkeys(tags) if t in supplied]
    bad_mem = list(dict.fromkeys(t for t in tags if t not in supplied))
    text = _MEM_ANY.sub(lambda m: m.group(0) if m.group(1).strip() in supplied else "", text)
    text = text.strip()
    valid, invalid, _ = parse_citations(text, n_used)
    return {"text": text, "citations": valid, "invalid_citations": invalid,
            "memory_citations": mem, "invalid_memory_citations": bad_mem,
            "abstained": is_abstain(text), "sources_dropped": dropped,
            "latency_ms": latency_ms, "model": s.answer_model}
