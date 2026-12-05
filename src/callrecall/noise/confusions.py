"""Confusion table learned from (reference, transcript) pairs."""

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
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

    def add_pair(self, ref: str, hyp: str) -> None:
        ops = align(normalize_words(ref), normalize_words(hyp))
        self.ops.update(tag for tag, _, _ in ops)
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

    def to_dict(self) -> dict:
        return {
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
                   Counter(d["dels"]), Counter(d["ins"]), Counter(d["ops"]))
