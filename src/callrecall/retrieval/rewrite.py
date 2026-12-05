"""Query rewrites that use earlier turns of the same call (see eval.runner.FIXES).

Each factory takes settings and returns `async fix(query, history) -> query`; history holds the
earlier turns' final queries, oldest first. Only query text and history are used.
"""

import json
import re
import warnings
from pathlib import Path

import httpx

from callrecall.noise.lexicon import DEFAULT_FACTS
from callrecall.noise.wer import normalize_words

KINDS = ("plan", "insurer", "drug", "procedure", "clinic", "patient")
# Words that point back at something said earlier in the call.
_REFERS = re.compile(
    r"\b(it|its|that|this|those|these|they|them|their|same|the (patient|plan|drug|medication|"
    r"procedure|insurer|insurance|clinic|member))\b")


def _load_names(facts) -> dict[tuple[str, ...], tuple[str, str]]:
    names: dict[tuple[str, ...], tuple[str, str]] = {}
    for line in Path(facts).read_text(encoding="utf-8").splitlines():
        if line.strip():
            for kind, name in json.loads(line).get("entities", {}).items():
                if kind in KINDS:
                    names[tuple(normalize_words(str(name)))] = (kind, str(name))
    return names


def _mentions(words: list[str], names: dict, longest: int) -> list[tuple[str, str]]:
    """(kind, name) per non-overlapping match, left to right, longest match first."""
    out, i = [], 0
    while i < len(words):
        for n in range(min(longest, len(words) - i), 0, -1):
            hit = names.get(tuple(words[i:i + n]))
            if hit:
                out.append(hit)
                i += n
                break
        else:
            i += 1
    return out


def carryover_fix(settings=None, *, gated: bool = True, facts=DEFAULT_FACTS):
    """Append the latest earlier-mentioned name of each kind the query does not mention.
    gated: only when the query refers back ("it", "that plan", "the patient", ...)."""
    names = _load_names(facts)
    longest = max(map(len, names))

    async def fix(query: str, history: list[str]) -> str:
        if not history:
            return query
        words = normalize_words(query)
        if gated and not _REFERS.search(" ".join(words)):
            return query
        have = {k for k, _ in _mentions(words, names, longest)}
        text = " " + " ".join(words) + " "
        extra: dict[str, str] = {}
        for past in reversed(history):
            for kind, name in reversed(_mentions(normalize_words(past), names, longest)):
                if kind not in have and kind not in extra and \
                        f" {' '.join(normalize_words(name))} " not in text:
                    extra[kind] = name
        add = [extra[k] for k in KINDS if k in extra]
        return " ".join([query.rstrip(), *add]) if add else query

    return fix


_SYSTEM = (
    "You rewrite a caller's latest question on a healthcare phone call into one standalone "
    "question. Use the caller's earlier questions to name the plan, drug, procedure, clinic or "
    "patient that the latest question refers to. Keep the meaning. Do not answer. "
    "Output only the question.")
_PREFIX = re.compile(r"^\s*(?:rewritten|standalone|rewrite|new)?\s*(?:question|query)?\s*:\s*",
                     re.IGNORECASE)


def _clean(text: str) -> str:
    text = text.strip().split("\n", 1)[0]
    if ":" in text[:30]:
        text = _PREFIX.sub("", text)
    return text.strip().strip("\"'`").strip()


def llm_fix(settings, *, transport=None):
    client = httpx.AsyncClient(timeout=settings.answer_timeout_s, transport=transport)

    async def fix(query: str, history: list[str]) -> str:
        if not history:
            return query
        prompt = ("Earlier questions:\n" + "\n".join(f"- {h}" for h in history)
                  + f"\n\nLatest question: {query}")
        body = {"model": settings.answer_model, "stream": False, "keep_alive": "10m",
                "messages": [{"role": "system", "content": _SYSTEM},
                             {"role": "user", "content": prompt}],
                "options": {"temperature": 0, "num_predict": 64, "num_ctx": 2048}}
        try:
            r = await client.post(f"{settings.ollama_url}/api/chat", json=body)
            r.raise_for_status()
            out = _clean(r.json()["message"]["content"])
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
            warnings.warn(f"llm-rewrite fell back to the original query: {type(exc).__name__}",
                          stacklevel=2)
            return query
        if not out or len(out) > 3 * max(len(query), len(history[-1])):
            warnings.warn("llm-rewrite fell back to the original query: bad output",
                          stacklevel=2)
            return query
        return out

    return fix
