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
from collections.abc import Callable
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import jellyfish
from rapidfuzz import fuzz, process

from callrecall.noise.confusions import ROOT
from callrecall.noise.lexicon import lexicon_words, load_lexicon
from callrecall.noise.wer import normalize_words

CORPUS = ROOT / "data" / "corpus"
DEFAULT_VOCAB_MODEL = "BAAI/bge-small-en-v1.5"
# Person-name cues: what follows is a name, never an entity. Strong cues always apply (ASR text is
# lowercase); weak cues ("this is", "i am") apply only if the next token is capitalised or the
# next two tokens are both unknown, so "i am on hydroxazine" is still corrected. Bare "for" is
# capitalised-only.
_STRONG_CUES = frozenset({("patient",), ("dr",), ("mr",), ("mrs",), ("ms",), ("member",),
                          ("named",), ("name", "is")})
_WEAK_CUES = frozenset({("this", "is"), ("i", "am"), ("i'm",), ("calling", "for")})
_CAP_CUES = frozenset({("for",)})
FUZZY_MIN, FUZZY_MARGIN = 0.85, 0.08
PHONETIC_MIN, PHONETIC_MARGIN = 0.85, 0.08
LETTER_MIN, SHORT_LETTER_MIN, LEN_RATIO = 0.6, 0.8, 1.35
MIN_LETTERS, MAX_WORDS = 4, 3
SPAN_KNOWN_MIN = 0.9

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


@lru_cache(maxsize=2)
def common_words(model: str = DEFAULT_VOCAB_MODEL) -> frozenset[str]:
    """Whole-word tokens (4+ letters) of the embedding model's cached WordPiece vocabulary.

    Zero-dependency stand-in for an English word list. Offline only. Fails closed: without it
    ordinary words ("yesterday") would be rewritten to drug names, so a missing vocabulary is an
    error, not a silent downgrade.
    """
    try:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(model, "vocab.txt", local_files_only=True)
        words = (ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines())
    except (ImportError, OSError) as e:
        raise RuntimeError(
            f"query correction needs the vocabulary of embedding model {model!r} in the local "
            "HF cache; load the model once (e.g. run an embed or any eval with network access) "
            "and retry") from e
    return frozenset(w for w in words if len(w) >= MIN_LETTERS and w.isascii() and w.isalpha())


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


def _make_fix(settings, codes: list[Callable[[str], str]], threshold: float, margin: float):
    keys, canon = _targets()
    entry_keys = {"".join(normalize_words(e)) for e in load_lexicon()}
    corpus_known = corpus_words() | {w.lower() for w in lexicon_words(load_lexicon())}
    known = corpus_known | common_words(getattr(settings, "embed_model", DEFAULT_VOCAB_MODEL))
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

    def is_known(w: str) -> bool:
        """Corpus word, lexicon word or common English (plurals and possessives included)."""
        return w in known or w.removesuffix("'s").removesuffix("s") in known

    def after_cue(query: str, toks: list, i: int) -> bool:
        """Token i starts a person's name: right after a name cue (see _STRONG_CUES)."""
        cue = None
        for k in (1, 2):  # cue length in tokens
            if i >= k and not query[toks[i - 1].end():toks[i].start()].strip(" .,"):
                words = tuple(t.group().lower() for t in toks[i - k:i])
                if words in _STRONG_CUES | _WEAK_CUES | _CAP_CUES:
                    cue = words
                    break
        if cue is None:
            return False
        if cue in _STRONG_CUES:
            return True
        if toks[i].group()[0].isupper():
            return True
        # weak cue, lowercase text: a name is two tokens in a row that are neither function words
        # nor corpus words (common English like "hydra" does not count as known here)
        return (cue in _WEAK_CUES and i + 1 < len(toks)
                and all(w not in _STOP and w not in corpus_known
                        for w in (toks[i].group().lower(), toks[i + 1].group().lower())))

    def correct(query: str) -> str:
        toks = list(_WORD.finditer(query))
        cands = []  # (score, first token, last token, canonical, joined letters)
        for i in range(len(toks)):
            if after_cue(query, toks, i):
                continue
            for n in range(1, min(MAX_WORDS, len(toks) - i) + 1):
                grp = toks[i:i + n]
                if any(query[a.end():b.start()].strip() for a, b in pairwise(grp)):
                    break
                words = [t.group().lower() for t in grp]
                joined = "".join(words).replace("'", "")
                if len(joined) < MIN_LETTERS or (n == 1 and is_known(words[0])):
                    continue
                # a span may not start or end on a function word: that only glues a neighbour
                # onto a name ("does it" -> density)
                if n > 1 and {words[0], words[-1]} & _STOP:
                    continue
                # nor extend an entry that is already spelled right ("cedarline mutual cover")
                if n > 1 and {"".join(words[:-1]), "".join(words[1:])} & entry_keys:
                    continue
                hit = best(joined)
                if not hit or hit[1].lower() == " ".join(words):
                    continue
                key = re.sub(r"[^a-z]", "", hit[1].lower())
                # a known word inside the span must be part of the name it becomes
                # ("predniselone dose" must keep "dose"; "harbaugh view" -> Harborview is fine),
                # unless the whole span is a near-exact match ("tore vastatin")
                if hit[0] < SPAN_KNOWN_MIN and any(
                        w not in _STOP and is_known(w) and w not in key for w in words):
                    continue
                # a span of only real words is acceptable only as a split compound
                if n > 1 and all(is_known(w) or w in _STOP for w in words) and joined != key:
                    continue
                cands.append((hit[0], i, i + n - 1, hit[1], joined))
        taken, picks = set(), []
        for _, a, b, fix, joined in sorted(cands, key=lambda c: -c[0]):
            if taken.isdisjoint(range(a, b + 1)):
                taken.update(range(a, b + 1))
                picks.append((a, b, fix, joined))
        out, last = [], 0
        for a, b, fix, joined in sorted(picks):
            # "a tor vastatin" -> "atorvastatin": the article is part of the misheard name
            if (a > 0 and toks[a - 1].group().lower() in ("a", "an") and fix[0].lower() == "a"
                    and not query[toks[a - 1].end():toks[a].start()].strip()
                    and (h := best(toks[a - 1].group().lower() + joined)) and h[1] == fix
                    and toks[a - 1].start() >= last):
                a -= 1
            out += [query[last:toks[a].start()], fix]
            last = toks[b].end()
        return ("".join(out) + query[last:]) if out else query

    async def fix(query: str, history: list[str]) -> str:
        return correct(query)

    return fix


def fuzzy_fix(settings):
    """Edit similarity on the letters themselves."""
    return _make_fix(settings, [str.lower], FUZZY_MIN, FUZZY_MARGIN)


def phonetic_fix(settings):
    """Edit similarity on metaphone and NYSIIS codes (best of the two)."""
    return _make_fix(settings, [_metaphone, _nysiis], PHONETIC_MIN, PHONETIC_MARGIN)
