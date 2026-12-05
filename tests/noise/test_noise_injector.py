import random
import re
from pathlib import Path

import pytest

from callrecall.noise import inject
from callrecall.noise.confusions import ConfusionTable
from callrecall.noise.lexicon import DEFAULT_LEXICON, build_lexicon, load_lexicon
from callrecall.noise.wer import corpus_wer

CORPUS = Path(__file__).resolve().parents[2] / "data" / "corpus"
SENT = "Please refill my hydroxyzine prescription at the Northbridge Health pharmacy today"


def _sentences(n=300):
    out = []
    for f in sorted(CORPUS.rglob("*.md")):
        for s in re.split(r"(?<=[.?!])\s+", f.read_text(encoding="utf-8")):
            if 8 <= len(s.split()) <= 30 and "|" not in s and "#" not in s:
                out.append(s)
    random.Random(1).shuffle(out)
    return out[:n]


def test_determinism_and_identity():
    assert inject(SENT, wer=0.0, seed=1) == SENT
    assert inject(SENT, wer=0.3, seed=5) == inject(SENT, wer=0.3, seed=5)
    assert len({inject(SENT, wer=0.3, seed=s) for s in range(20)}) > 5


@pytest.mark.skipif(not CORPUS.exists(), reason="corpus not generated")
@pytest.mark.parametrize("target", [0.05, 0.1, 0.2, 0.3])
def test_rate_matches_target(target):
    sents = _sentences()
    assert len(sents) >= 250
    got = corpus_wer((s, inject(s, wer=target, seed=i)) for i, s in enumerate(sents))
    assert abs(got - target) < 0.02


def test_table_candidates_used():
    t = ConfusionTable.from_pairs([("hydroxyzine", "hydra zine")] * 5)
    outs = " ".join(inject("hydroxyzine hydroxyzine", wer=1.0, seed=s, table=t)
                    for s in range(30))
    assert "hydra zine" in outs


@pytest.mark.skipif(not (CORPUS / "facts.jsonl").exists(), reason="facts missing")
def test_medical_bias(tmp_path):
    assert build_lexicon(out=tmp_path / "lex.txt") > 20
    if not DEFAULT_LEXICON.exists():
        pytest.skip("committed lexicon missing")
    med = next(e for e in load_lexicon() if " " not in e).lower()
    text = f"call the office and ask about {med} before the next visit tomorrow morning please"

    def hit(bias):
        return sum(med not in inject(text, wer=0.1, seed=s, medical_bias=bias).lower().split()
                   for s in range(400))

    assert hit(6.0) > hit(1.0) * 1.5


def test_deterministic_across_hash_seeds():
    import json
    import os
    import subprocess
    import sys

    sents = _sentences(50) or [SENT + f" number {i}" for i in range(50)]
    code = ("import json,sys\n"
            "from callrecall.noise import inject\n"
            "ss=json.load(sys.stdin)\n"
            "print(json.dumps([inject(s,wer=0.3,seed=i) for i,s in enumerate(ss)]))")
    outs = []
    for hs in ("1", "2", "3"):
        r = subprocess.run([sys.executable, "-c", code], input=json.dumps(sents),
                           env={**os.environ, "PYTHONHASHSEED": hs},
                           capture_output=True, text=True, check=True)
        outs.append(r.stdout)
    assert outs[0] == outs[1] == outs[2]


def test_function_not_shadowed_by_module():
    import callrecall.noise as n
    from callrecall.noise import injector

    assert callable(n.inject) and injector.inject is n.inject
