import json
from pathlib import Path

import pytest

from callrecall.noise import inject
from callrecall.noise.confusions import ConfusionTable

TEXTS = [
    "What insurance plan is Taylor Mockerson on?",
    "Does Stonegate Internal Medicine accept Northbridge Health Silver PPO for new patients?",
    "How many refills are left on the lisinopril prescription for 250 mg once daily?",
    "Is prior authorization required for a knee MRI under the Harborview Care Basic HMO plan?",
]
GOLDEN = json.loads((Path(__file__).parent / "golden_uniform.json").read_text(encoding="utf-8-sig"))


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_uniform_is_byte_identical_to_pre_style_output(key):
    i, wer, seed = key.split("|")
    want = GOLDEN[key]
    assert inject(TEXTS[int(i)], wer=float(wer), seed=int(seed)) == want
    assert inject(TEXTS[int(i)], wer=float(wer), seed=int(seed), style="uniform") == want


def _table():
    pairs = [("take Zyrtec daily for the rash", "take zirtek daily for the rash")] * 3
    pairs += [("take it daily for the rash", "take it daily for the rash")] * 20
    return ConfusionTable.from_pairs(pairs)


def test_table_style_concentrates_on_entities():
    t = _table()
    text = "take Zyrtec daily for the rash"
    hits = {"Zyrtec": 0, "other": 0}
    for seed in range(200):
        out = inject(text, wer=0.17, seed=seed, table=t, style="table").lower().split()
        hits["Zyrtec" if "zyrtec" not in out else "other"] += 1
    assert hits["Zyrtec"] > 150  # one word of six is hit; table style picks the entity


def test_table_style_deterministic_and_validated():
    t = _table()
    a = inject(TEXTS[1], wer=0.2, seed=3, table=t, style="table")
    assert a == inject(TEXTS[1], wer=0.2, seed=3, table=t, style="table")
    with pytest.raises(ValueError):
        inject(TEXTS[1], wer=0.2, seed=3, style="bogus")
    with pytest.raises(ValueError):
        inject(TEXTS[1], wer=0.2, seed=3, table=ConfusionTable(), style="table")


def test_rates_roundtrip_and_old_format(tmp_path):
    t = _table()
    t.save(tmp_path / "t.json")
    assert ConfusionTable.load(tmp_path / "t.json").error_rate("zyrtec", True) == \
        t.error_rate("zyrtec", True)
    d = json.loads((tmp_path / "t.json").read_text())
    for k in ("correct", "errs", "cls"):
        d.pop(k)
    (tmp_path / "old.json").write_text(json.dumps(d))
    assert not ConfusionTable.load(tmp_path / "old.json").cls


@pytest.mark.parametrize("style", ["uniform", "table"])
@pytest.mark.parametrize("wer", [0.05, 0.1, 0.2])
def test_achieved_wer_matches_target(style, wer):
    from callrecall.noise.wer import corpus_wer

    pairs = [(t, inject(t, wer=wer, seed=s, style=style)) for t in TEXTS for s in range(100)]
    assert corpus_wer(pairs) == pytest.approx(wer, rel=0.10)
