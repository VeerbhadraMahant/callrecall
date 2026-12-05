"""Word normalization, alignment and word error rate."""

import re
from collections.abc import Iterable

from rapidfuzz.distance import Levenshtein

# amounts ("$2,500", "3.5") or words with inner apostrophes
_TOKEN = re.compile(r"\$?\d[\d,]*(?:\.\d+)?|[a-z]+(?:'[a-z]+)*")

Op = tuple[str, str | None, str | None]  # (equal|sub|del|ins, ref word, hyp word)


def normalize_words(text: str) -> list[str]:
    """Lowercase, strip punctuation; digits and $ amounts stay as single tokens."""
    return [t.replace(",", "") for t in _TOKEN.findall(text.lower())]


def align(ref: list[str], hyp: list[str]) -> list[Op]:
    ops: list[Op] = []
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(ref, hyp):
        if tag == "equal":
            ops += [("equal", ref[i], hyp[j]) for i, j in zip(range(i1, i2), range(j1, j2))]
        elif tag == "replace":
            ops += [("sub", ref[i], hyp[j]) for i, j in zip(range(i1, i2), range(j1, j2))]
        elif tag == "delete":
            ops += [("del", ref[i], None) for i in range(i1, i2)]
        else:
            ops += [("ins", None, hyp[j]) for j in range(j1, j2)]
    return ops


def word_error_rate(ref: str, hyp: str) -> float:
    r, h = normalize_words(ref), normalize_words(hyp)
    if not r:
        return float(len(h) > 0)
    return Levenshtein.distance(r, h) / len(r)


def corpus_wer(pairs: Iterable[tuple[str, str]]) -> float:
    """Total errors over total reference words (not the mean of per-pair rates)."""
    errors = words = 0
    for ref, hyp in pairs:
        r, h = normalize_words(ref), normalize_words(hyp)
        errors += Levenshtein.distance(r, h)
        words += len(r)
    return errors / words if words else 0.0
