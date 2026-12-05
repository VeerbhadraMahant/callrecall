"""Medical lexicon: entity names from the gold facts."""

import json
from pathlib import Path

from callrecall.noise.confusions import ROOT
from callrecall.noise.wer import normalize_words

DEFAULT_LEXICON = ROOT / "data" / "noise" / "medical_lexicon.txt"
DEFAULT_FACTS = ROOT / "data" / "corpus" / "facts.jsonl"
KINDS = ("drug", "procedure", "plan", "insurer", "clinic")
_STOP = {"with", "and", "the", "without", "for", "of"}


def build_lexicon(facts: str | Path = DEFAULT_FACTS, out: str | Path = DEFAULT_LEXICON) -> int:
    names: set[str] = set()
    for line in Path(facts).read_text(encoding="utf-8").splitlines():
        if line.strip():
            ents = json.loads(line).get("entities", {})
            names.update(str(ents[k]) for k in KINDS if k in ents)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("\n".join(sorted(names, key=str.lower)) + "\n", encoding="utf-8")
    return len(names)


def load_lexicon(path: str | Path = DEFAULT_LEXICON) -> list[str]:
    p = Path(path)
    if not p.exists():
        return []
    return [x for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def lexicon_words(entries: list[str]) -> set[str]:
    """Single words of the lexicon entries worth biasing (no short or function words)."""
    return {w for e in entries for w in normalize_words(e)
            if len(w) > 3 and w not in _STOP and w.isalpha()}
