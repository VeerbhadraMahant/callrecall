import pytest

from callrecall.noise.confusions import ConfusionTable
from callrecall.noise.wer import align, corpus_wer, normalize_words, word_error_rate


def test_normalize_keeps_digits_and_amounts():
    assert normalize_words("The copay is $2,500, not 30.50 -- OK!") == [
        "the", "copay", "is", "$2500", "not", "30.50", "ok"]
    assert normalize_words("Don't") == ["don't"]


def test_align_ops():
    ops = align(["a", "b", "c"], ["a", "x", "c", "d"])
    assert ops == [("equal", "a", "a"), ("sub", "b", "x"), ("equal", "c", "c"),
                   ("ins", None, "d")]
    assert ("del", "b", None) in align(["a", "b"], ["a"])


def test_wer_hand_cases():
    assert word_error_rate("the cat sat", "the cat sat") == 0
    assert word_error_rate("the cat sat", "the hat sat") == pytest.approx(1 / 3)
    assert word_error_rate("the cat sat", "the cat") == pytest.approx(1 / 3)
    assert word_error_rate("a b", "a b c d") == 1.0
    assert word_error_rate("", "x") == 1.0


def test_corpus_wer_weights_by_length():
    pairs = [("a b c d", "a b c x"), ("e", "z")]
    assert corpus_wer(pairs) == pytest.approx(2 / 5)


def test_confusion_table_split_merge_sub(tmp_path):
    t = ConfusionTable.from_pairs([
        ("take hydroxyzine daily", "take hydra zine daily"),
        ("take hydroxyzine daily", "take hydra zine daily"),
        ("need preauth now", "need pre auth now"),
        ("the pre auth form", "the preauth form"),
        ("my drug is advair", "my drug is advil"),
        ("call the clinic", "call clinic"),
        ("call now", "call uh now"),
    ])
    assert t.splits["hydroxyzine"]["hydra zine"] == 2
    assert t.splits["preauth"]["pre auth"] == 1
    assert t.merges["pre auth"]["preauth"] == 1
    assert t.subs["advair"]["advil"] == 1
    assert t.dels["the"] == 1 and t.ins["uh"] == 1
    assert sum(t.ratios().values()) == pytest.approx(1.0)
    f = tmp_path / "t.json"
    t.save(f)
    assert ConfusionTable.load(f).to_dict() == t.to_dict()


def test_ratios_default_when_empty():
    assert ConfusionTable().ratios() == {"sub": 0.7, "del": 0.2, "ins": 0.1}
