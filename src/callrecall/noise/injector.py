"""Inject synthetic speech-to-text errors into text at a target word error rate."""

import hashlib
import random
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import jellyfish
from rapidfuzz import fuzz, process

from callrecall.noise.confusions import DEFAULT_TABLE, ROOT, ConfusionTable, is_entity
from callrecall.noise.lexicon import lexicon_words, load_lexicon
from callrecall.noise.wer import normalize_words

DEFAULT_RATIOS = {"sub": 0.7, "del": 0.2, "ins": 0.1}
FILLERS = ("uh", "um")
SPLIT_PROB = 0.15  # chance a long word is replaced by a sound-alike split
_COMMON = ["the", "be", "to", "of", "and", "a", "in", "that", "have", "it", "for", "not", "on", "with", "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we", "say", "her", "she", "or", "an", "will", "my", "one", "all", "would", "there", "their", "what", "so", "up", "out", "if", "about", "who", "get", "which", "go", "me", "when", "make", "can", "like", "time", "no", "just", "him", "know", "take", "people", "into", "year", "your", "good", "some", "could", "them", "see", "other", "than", "then", "now", "look", "only", "come", "its", "over", "think", "also", "back", "after", "use", "two", "how", "our", "work", "first", "well", "way", "even", "new", "want", "because", "any", "these", "give", "day", "most", "us", "need", "insurance", "doctor", "patient", "appointment", "coverage", "pay", "plan", "prescription", "refill", "pharmacy", "deductible", "copay", "visit", "claim", "approved", "denied", "referral", "specialist", "hospital", "emergency", "medication", "dose", "tablet", "daily", "phone", "number", "call", "office", "hours", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "cost", "covered", "benefit", "appeal", "member", "provider", "network", "authorization", "approval", "requires", "required", "before", "month", "week", "annual", "limit", "maximum", "tier", "generic", "brand", "clinic", "nurse", "test", "scan", "blood", "pressure", "pain", "allergy", "rash", "cough", "fever"]


@lru_cache(maxsize=1)
def _resources() -> tuple[frozenset[str], list[str], dict[str, list[str]]]:
    """(medical words, vocabulary, phonetic key -> words)."""
    medical = frozenset(lexicon_words(load_lexicon()))
    vocab = set(_COMMON) | medical
    counts: dict[str, int] = defaultdict(int)
    for f in (ROOT / "data" / "corpus").rglob("*.md"):
        for w in normalize_words(f.read_text(encoding="utf-8", errors="ignore")):
            if w.isalpha() and len(w) >= 3:
                counts[w] += 1
    vocab |= {w for w, n in counts.items() if n >= 2}
    index: dict[str, list[str]] = defaultdict(list)
    for w in sorted(vocab):  # sorted: set order depends on PYTHONHASHSEED
        for key in sorted({jellyfish.metaphone(w), jellyfish.nysiis(w)}):
            index[key].append(w)
    return medical, sorted(vocab), index


@lru_cache(maxsize=4096)
def _phonetic_neighbours(word: str) -> tuple[tuple[str, float], ...]:
    _, vocab, index = _resources()
    keys = {jellyfish.metaphone(word), jellyfish.nysiis(word)}
    cands = sorted({c for k in keys for c in index.get(k, ())} - {word})
    scored = {c: fuzz.ratio(word, c) for c in cands}
    scored = {c: s for c, s in scored.items() if s >= 40}
    if not scored:
        scored = {c: s for c, s, _ in process.extract(word, vocab, scorer=fuzz.ratio, limit=6,
                                                      score_cutoff=55) if c != word}
    return tuple(sorted(scored.items()))


@lru_cache(maxsize=2)
def _default_table(path: str) -> ConfusionTable | None:
    return ConfusionTable.load(path) if Path(path).exists() else None


_TOKEN_RE = re.compile(r"^([^\w$]*)(.*?)([^\w]*)$", re.DOTALL)


def _fit_case(core: str, new: str) -> str:
    if len(core) > 1 and core.isupper():
        return new.upper()
    return new[:1].upper() + new[1:] if core[:1].isupper() else new


def _pick(rng: random.Random, weighted: list[tuple[str, float]]) -> str:
    return rng.choices([w for w, _ in weighted], [s for _, s in weighted])[0]


def _substitute(core: str, rng: random.Random, table: ConfusionTable | None,
                budget: int) -> tuple[str, int] | None:
    """Return (replacement text, error cost) or None when no substitute exists."""
    w = core.lower()
    if any(ch.isdigit() for ch in core):
        digits = [i for i, ch in enumerate(core) if ch.isdigit()]
        i = rng.choice(digits)
        return core[:i] + rng.choice([d for d in "0123456789" if d != core[i]]) + core[i + 1:], 1
    if table:
        opts = [(h, float(n), 1) for h, n in sorted(table.subs.get(w, {}).items())]
        if budget >= 2:
            opts += [(h, float(n), len(h.split())) for h, n in sorted(table.splits.get(w, {}).items())
                     if len(h.split()) <= budget]
        if opts:
            h, _, cost = rng.choices(opts, [o[1] for o in opts])[0]
            return _fit_case(core, h), cost
    if len(w) >= 8 and w.isalpha() and budget >= 2 and rng.random() < SPLIT_PROB:
        pos = rng.randint(3, len(w) - 3)
        return _fit_case(core, f"{w[:pos]} {w[pos:]}"), 2
    near = _phonetic_neighbours(w)
    if not near:
        return None
    return _fit_case(core, _pick(rng, [(c, s * s) for c, s in near])), 1


def _fit_probs(rates: dict[int, float], costs: dict[int, float], target: float
               ) -> dict[int, float]:
    """Probabilities proportional to `rates` (clamped at 1, clamped mass redistributed) whose
    expected errors, sum(p * cost), equal `target`."""
    def total(k: float) -> float:
        return sum(min(1.0, k * r) * costs[i] for i, r in rates.items())

    if target >= total(1e9):
        return {i: 1.0 for i in rates}
    lo, hi = 0.0, 1.0
    while total(hi) < target:
        hi *= 2
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if total(mid) < target else (lo, mid)
    return {i: min(1.0, hi * r) for i, r in rates.items()}


def inject(text: str, *, wer: float, seed: int, table: ConfusionTable | None = None,
           medical_bias: float = 2.0, style: str = "uniform") -> str:
    """Corrupt text so its expected word error rate against the original is `wer`.

    Deterministic for a given (text, wer, seed, table). Roughly 70% substitutions, 20% deletions
    and 10% filler insertions unless the table supplies its own ratios.
    style="uniform": words from the medical lexicon are `medical_bias` times as likely to be hit.
    style="table": each word is hit in proportion to its error rate in the table's real
    transcripts (entity words far more than common ones); substitutions use observed
    confusions when the table has them, else phonetic neighbours.
    """
    if style not in ("uniform", "table"):
        raise ValueError(f"unknown noise style {style!r}")
    tokens = text.split()
    total_words = len(normalize_words(text))
    elig = [i for i, t in enumerate(tokens) if len(normalize_words(t)) == 1]
    if wer <= 0 or not elig:
        return text
    table = table or _default_table(str(DEFAULT_TABLE))
    ratios = table.ratios() if table else DEFAULT_RATIOS
    medical = _resources()[0]
    rng = random.Random(hashlib.sha256(f"{seed}\0{wer}\0{text}".encode()).digest())

    target = wer * total_words
    budget = int(target) + (rng.random() < target - int(target))
    if style == "table":
        # Each word is hit independently with its learned error rate (backed off to the
        # entity/other class rate), scaled by wer / the table's own overall rate. Unlike the
        # uniform budget this lets entity-heavy questions take more errors, as real STT does;
        # the expected overall rate over a corpus still follows `wer`.
        if not table or not table.cls:
            raise ValueError("style='table' needs a confusion table built with per-word rates")
        rates = {i: table.error_rate(normalize_words(tokens[i])[0], is_entity(
            tokens[i].strip(".,;:!?\"'()"), i, medical)) for i in elig}
        sub_share = ratios["sub"]
        costs = {i: 1 + sub_share * table.extra_words(normalize_words(tokens[i])[0])
                 for i in elig}
        weights = _fit_probs(rates, costs, target)
        budget = len(tokens) + 1  # not binding: multi-word splits allowed
    else:
        weights = {i: medical_bias if tokens[i].lower().strip(".,;:!?\"'()") in medical else 1.0
                   for i in elig}
    remaining = sum(weights.values())
    out: list[str] = []
    for i, tok in enumerate(tokens):
        if i not in weights or budget <= 0:
            out.append(tok)
            continue
        p = weights[i] if style == "table" else min(1.0, budget * weights[i] / remaining)
        remaining -= weights[i]
        if rng.random() >= p:
            out.append(tok)
            continue
        pre, core, suf = _TOKEN_RE.match(tok).groups()
        op = rng.choices(["sub", "del", "ins"], [ratios[k] for k in ("sub", "del", "ins")])[0]
        if op == "sub":
            sub = _substitute(core, rng, table, budget)
            if sub is None:
                op = "del"
            else:
                out.append(pre + sub[0] + suf)
                budget -= sub[1]
                continue
        if op == "del":
            budget -= 1
        else:  # ins: filler before the word
            out += [rng.choice(FILLERS), tok]
            budget -= 1
    return " ".join(out)
