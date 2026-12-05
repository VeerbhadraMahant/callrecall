import re
import time

import httpx

from callrecall.answer.prompt import ABSTAIN_TEXT, build_messages
from callrecall.config import Settings

_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_MEM = re.compile(r"\[memory:(\d+)\]")
_MEM_ANY = re.compile(r"\s*\[memory:([^\]]*)\]")


class LLMUnavailable(RuntimeError):
    """Ollama unreachable, timed out, or returned an error."""


def parse_citations(text: str, n_hits: int) -> tuple[list[int], list[int], list[int]]:
    """(valid, invalid, memory) citation numbers, each deduped in order of appearance."""
    valid: list[int] = []
    invalid: list[int] = []
    for m in _CITE.finditer(text):
        for num in (int(x) for x in m.group(1).split(",")):
            bucket = valid if 1 <= num <= n_hits else invalid
            if num not in bucket:
                bucket.append(num)
    memory = list(dict.fromkeys(int(x) for x in _MEM.findall(text)))
    return valid, invalid, memory


def is_abstain(text: str) -> bool:
    t = text.strip().lower().replace("’", "'")
    return t.startswith(ABSTAIN_TEXT.lower().rstrip("."))


async def answer_question(question: str, hits: list[dict], memory: str = "", *,
                          settings: Settings | None = None,
                          client: httpx.AsyncClient | None = None) -> dict:
    s = settings or Settings()
    body = {"model": s.answer_model, "stream": False, "keep_alive": "10m",
            "messages": build_messages(question, hits, memory, s.answer_chunk_chars),
            "options": {"temperature": s.answer_temperature, "num_predict": s.answer_max_tokens}}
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
        text = r.json()["message"]["content"].strip()
    except (ValueError, KeyError, TypeError):
        raise LLMUnavailable("ollama returned a malformed response") from None
    latency_ms = (time.perf_counter() - t0) * 1000
    supplied = set(_MEM.findall(memory))
    tags = [t.strip() for t in _MEM_ANY.findall(text)]
    mem = [int(t) for t in dict.fromkeys(tags) if t in supplied]
    bad_mem = list(dict.fromkeys(t for t in tags if t not in supplied))
    text = _MEM_ANY.sub(lambda m: m.group(0) if m.group(1).strip() in supplied else "", text)
    text = text.strip()
    valid, invalid, _ = parse_citations(text, len(hits))
    return {"text": text, "citations": valid, "invalid_citations": invalid,
            "memory_citations": mem,
            "invalid_memory_citations": bad_mem, "abstained": is_abstain(text),
            "latency_ms": latency_ms, "model": s.answer_model}
