"""Confusion table learned from (reference, transcript) pairs."""

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from callrecall.noise.wer import Op, align, normalize_words

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TABLE = ROOT / "data" / "noise" / "confusions.json"


def _blocks(ops: list[Op]) -> list[tuple[list[str], list[str]]]:
    """Maximal runs of non-equal ops as (ref words, hyp words)."""
    out: list[tuple[list[str], list[str]]] = []
    cur: tuple[list[str], list[str]] | None = None
    for tag, r, h in ops:
        if tag == "equal":
            cur = None
            continue
        if cur is None:
            cur = ([], [])
            out.append(cur)
        if r is not None:
            cur[0].append(r)
        if h is not None:
            cur[1].append(h)
    return out


def is_entity(core: str, idx: int, medical: frozenset[str]) -> bool:
    """Entity-like token: a lexicon word, or capitalised anywhere but the first position."""
    return core.lower() in medical or (idx > 0 and core[:1].isupper() and core.isalpha())


@lru_cache(maxsize=1)
def _medical() -> frozenset[str]:
    from callrecall.noise.lexicon import lexicon_words, load_lexicon

    return frozenset(lexicon_words(load_lexicon()))


def _entity_words(ref: str) -> set[str]:
    out = set()
    for i, tok in enumerate(ref.split()):
        ws = normalize_words(tok)
        if len(ws) == 1 and is_entity(tok.strip(".,;:!?\"'()"), i, _medical()):
            out.add(ws[0])
    return out


def _counters(m: dict) -> dict[str, Counter]:
    return {k: Counter(v) for k, v in m.items()}


@dataclass
class ConfusionTable:
    subs: dict[str, Counter] = field(default_factory=dict)  # ref word -> hyp word
    splits: dict[str, Counter] = field(default_factory=dict)  # ref word -> "hyp1 hyp2 ..."
    merges: dict[str, Counter] = field(default_factory=dict)  # "ref1 ref2" -> hyp word
    dels: Counter = field(default_factory=Counter)
    ins: Counter = field(default_factory=Counter)
    ops: Counter = field(default_factory=Counter)  # equal/sub/del/ins word-level totals
    correct: Counter = field(default_factory=Counter)  # ref word -> times heard correctly
    errs: Counter = field(default_factory=Counter)  # ref word -> times sub'd or deleted
    cls: dict[str, list[int]] = field(default_factory=dict)  # "ent"/"other" -> [errors, total]

    def add_pair(self, ref: str, hyp: str) -> None:
        ops = align(normalize_words(ref), normalize_words(hyp))
        self.ops.update(tag for tag, _, _ in ops)
        ents = _entity_words(ref)
        for tag, r, _ in ops:
            if r is None:
                continue
            (self.correct if tag == "equal" else self.errs)[r] += 1
            c = self.cls.setdefault("ent" if r in ents else "other", [0, 0])
            c[0] += tag != "equal"
            c[1] += 1
        for rw, hw in _blocks(ops):
            if len(rw) == 1 and len(hw) >= 2:
                self.splits.setdefault(rw[0], Counter())[" ".join(hw)] += 1
            elif len(rw) >= 2 and len(hw) == 1:
                self.merges.setdefault(" ".join(rw), Counter())[hw[0]] += 1
            else:
                n = min(len(rw), len(hw))
                for a, b in zip(rw[:n], hw[:n]):
                    self.subs.setdefault(a, Counter())[b] += 1
                self.dels.update(rw[n:])
                self.ins.update(hw[n:])

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[str, str]]) -> "ConfusionTable":
        t = cls()
        for ref, hyp in pairs:
            t.add_pair(ref, hyp)
        return t

    def ratios(self) -> dict[str, float]:
        """Share of sub/del/ins among errors; the default 70/20/10 when no errors seen."""
        errs = {k: self.ops[k] for k in ("sub", "del", "ins")}
        total = sum(errs.values())
        if not total:
            return {"sub": 0.7, "del": 0.2, "ins": 0.1}
        return {k: v / total for k, v in errs.items()}

    def extra_words(self, word: str) -> float:
        """Expected extra errors when substituting `word`: a split adds words. Observed splits
        for the word, else the injector's random split chance for long alphabetic words."""
        subs, splits = sum(self.subs.get(word, {}).values()), self.splits.get(word, {})
        n = sum(splits.values())
        if n:
            return sum(c * (len(h.split()) - 1) for h, c in splits.items()) / (n + subs)
        return 0.15 if not subs and len(word) >= 8 and word.isalpha() else 0.0

    def base_rate(self) -> float:
        """Overall word error rate of the transcripts the per-word counts came from."""
        e = sum(v[0] for v in self.cls.values())
        n = sum(v[1] for v in self.cls.values())
        return e / n if n else 0.1

    def error_rate(self, word: str, ent: bool) -> float:
        """P(word is misheard): its own record blended with its class rate (backoff weight 1)."""
        c = self.cls.get("ent" if ent else "other")
        if c is None or not c[1]:
            c = [sum(v[0] for v in self.cls.values()), sum(v[1] for v in self.cls.values())]
        prior = c[0] / c[1] if c[1] else 0.1
        e, n = self.errs[word], self.errs[word] + self.correct[word]
        return (e + prior) / (n + 1)

    def to_dict(self) -> dict:
        return {
            "correct": dict(self.correct),
            "errs": dict(self.errs),
            "cls": self.cls,
            "subs": {k: dict(v) for k, v in self.subs.items()},
            "splits": {k: dict(v) for k, v in self.splits.items()},
            "merges": {k: dict(v) for k, v in self.merges.items()},
            "dels": dict(self.dels),
            "ins": dict(self.ins),
            "ops": dict(self.ops),
        }

    def save(self, path: str | Path = DEFAULT_TABLE) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=1, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path = DEFAULT_TABLE) -> "ConfusionTable":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(_counters(d["subs"]), _counters(d["splits"]), _counters(d["merges"]),
                   Counter(d["dels"]), Counter(d["ins"]), Counter(d["ops"]),
                   Counter(d.get("correct", {})), Counter(d.get("errs", {})), d.get("cls", {}))
