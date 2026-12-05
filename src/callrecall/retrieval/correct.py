"""Query correction for misheard entity names (ASR errors) before search.

Vocabulary is the corpus only: lexicon entries and words, plus the words that appear in the corpus
documents and facts file. Nothing is learned from ASR transcripts or the confusions file.

A candidate span is 1 to 3 adjacent query words (whitespace-separated). Spans made only of known
corpus words, or shorter than 4 letters, are left alone. Otherwise the span (spaces removed) is
scored against every lexicon word and entry; the best canonical term wins only if it clears the
threshold and beats the best different term by a margin. Close calls (hydroxyzine vs hydralazine)
are left unchanged.
"""

import re
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import jellyfish
from rapidfuzz import fuzz, process

from callrecall.noise.confusions import ROOT
from callrecall.noise.lexicon import lexicon_words, load_lexicon
from callrecall.noise.wer import normalize_words

CORPUS = ROOT / "data" / "corpus"
FUZZY_MIN, FUZZY_MARGIN = 0.85, 0.08
PHONETIC_MIN, PHONETIC_MARGIN = 0.85, 0.08
LETTER_MIN, SHORT_LETTER_MIN, LEN_RATIO = 0.6, 0.8, 1.35
MIN_LETTERS, MAX_WORDS = 4, 3

_STOP = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "did", "for", "from",
    "has", "have", "how", "i", "if", "in", "is", "it", "me", "my", "no", "not", "of", "on", "or",
    "our", "so", "that", "the", "this", "to", "was", "we", "what", "when", "where", "which", "who",
    "why", "will", "with", "would", "you", "your", "there", "they", "them", "then", "than", "also",
    "any", "all", "but", "out", "up", "about",
})
_WORD = re.compile(r"[A-Za-z]+(?:'[a-z]+)?")


@lru_cache(maxsize=1)
def corpus_words(root: Path = CORPUS) -> frozenset[str]:
    words: set[str] = set()
    for p in list(root.rglob("*.md")) + [root / "facts.jsonl"]:
        if p.exists():
            words.update(normalize_words(p.read_text(encoding="utf-8")))
    return frozenset(words)


def _targets() -> tuple[list[str], list[str]]:
    """(match keys, canonical spellings): lexicon entries and their single words."""
    entries = load_lexicon()
    canon = {e.lower(): e for e in entries}
    for e in entries:  # single words keep the entry's own casing
        for tok in _WORD.findall(e):
            if tok.lower() in lexicon_words([e]):
                canon.setdefault(tok.lower(), tok)
    keys = [re.sub(r"[^a-z]", "", c.lower()) for c in canon.values()]
    return keys, list(canon.values())


def _metaphone(s: str) -> str:
    return jellyfish.metaphone(s)


def _nysiis(s: str) -> str:
    return jellyfish.nysiis(s)


def _make_fix(codes: list[callable], threshold: float, margin: float):
    keys, canon = _targets()
    entry_keys = {"".join(normalize_words(e)) for e in load_lexicon()}
    known = corpus_words() | {w.lower() for w in lexicon_words(load_lexicon())}
    # one index per code function: (target codes, code function)
    indexes = [([c(k) for k in keys], c) for c in codes]

    @lru_cache(maxsize=4096)
    def best(span: str) -> tuple[float, str] | None:
        """(score, canonical) of the clear winner for a span, or None."""
        # canonical -> (combined score, code score). Combined = mean of code and letter similarity,
        # so a phonetic match that the spelling contradicts is not a clear win. Candidates just
        # under the threshold still count as rivals for the margin test.
        top: dict[str, tuple[float, float]] = {}
        for tcodes, c in indexes:
            for _, code, i in process.extract(c(span), tcodes, scorer=fuzz.ratio, limit=4,
                                              score_cutoff=(threshold - 0.1) * 100):
                letters = fuzz.ratio(span, keys[i])
                # short targets collide with common words (does/dose), so they need a closer match
                floor = SHORT_LETTER_MIN if len(keys[i]) < 7 else LETTER_MIN
                if letters >= floor * 100 and 1 / LEN_RATIO <= len(span) / len(keys[i]) <= LEN_RATIO:
                    cur = (((code + letters) / 200), code / 100)
                    if cur > top.get(canon[i], (0.0, 0.0)):
                        top[canon[i]] = cur
        ranked = sorted(top.items(), key=lambda kv: -kv[1][0])
        if not ranked or ranked[0][1][1] < threshold:
            return None
        if len(ranked) > 1 and ranked[0][1][0] - ranked[1][1][0] < margin:
            return None
        return ranked[0][1][0], ranked[0][0]

    def correct(query: str) -> str:
        toks = list(_WORD.finditer(query))
        cands = []  # (score, first token, last token, canonical)
        for i in range(len(toks)):
            for n in range(1, min(MAX_WORDS, len(toks) - i) + 1):
                grp = toks[i:i + n]
                if any(query[a.end():b.start()].strip() for a, b in pairwise(grp)):
                    break
                words = [t.group().lower() for t in grp]
                joined = "".join(words).replace("'", "")
                # possessives and plurals of known words are known too
                if len(joined) < MIN_LETTERS or all(
                        w.removesuffix("'s").removesuffix("s") in known or w in known
                        for w in words):
                    continue
                # a span may not start or end on a function word: that only glues a neighbour
                # onto a name ("does it" -> density)
                if n > 1 and {words[0], words[-1]} & _STOP:
                    continue
                # nor extend an entry that is already spelled right ("cedarline mutual cover")
                if n > 1 and {"".join(words[:-1]), "".join(words[1:])} & entry_keys:
                    continue
                if (hit := best(joined)) and hit[1].lower() != " ".join(words):
                    cands.append((hit[0], i, i + n - 1, hit[1]))
        taken, picks = set(), []
        for _, a, b, fix in sorted(cands, key=lambda c: -c[0]):
            if taken.isdisjoint(range(a, b + 1)):
                taken.update(range(a, b + 1))
                picks.append((a, b, fix))
        out, last = [], 0
        for a, b, fix in sorted(picks):
            out += [query[last:toks[a].start()], fix]
            last = toks[b].end()
        return "".join(out) + query[last:] if out else query

    async def fix(query: str, history: list[str]) -> str:
        return correct(query)

    return fix


def fuzzy_fix(settings):
    """Edit similarity on the letters themselves."""
    return _make_fix([str.lower], FUZZY_MIN, FUZZY_MARGIN)


def phonetic_fix(settings):
    """Edit similarity on metaphone and NYSIIS codes (best of the two)."""
    return _make_fix([_metaphone, _nysiis], PHONETIC_MIN, PHONETIC_MARGIN)
