import asyncio

import pytest

from callrecall.retrieval.correct import fuzzy_fix, phonetic_fix


@pytest.fixture(scope="module")
def fixes():
    return {"phonetic": phonetic_fix(None), "fuzzy": fuzzy_fix(None)}


def run(fix, q):
    return asyncio.run(fix(q, []))


@pytest.mark.parametrize("name", ["phonetic", "fuzzy"])
@pytest.mark.parametrize("bad,good", [
    ("Is hydroxazine covered?", "Is hydroxyzine covered?"),
    ("what is predisone used for", "what is prednisone used for"),
])
def test_misspelled_drug(fixes, name, bad, good):
    assert run(fixes[name], bad) == good


def test_phonetic_cedarline(fixes):
    out = run(fixes["phonetic"], "Does Setterline Mutual cover it?")
    assert out == "Does Cedarline Mutual cover it?"


@pytest.mark.parametrize("name", ["phonetic", "fuzzy"])
def test_multiword_span(fixes, name):
    assert run(fixes[name], "the harbor view clinic") == "the Harborview clinic"


def test_phonetic_multiword_span(fixes):
    assert run(fixes["phonetic"], "the Harbaugh view clinic") == "the Harborview clinic"


@pytest.mark.parametrize("name", ["phonetic", "fuzzy"])
@pytest.mark.parametrize("q", [
    "Is hydroxyzine covered? Also hydralazine, Celebrex and Celexa.",
    "Does Cedarline Mutual cover a screening colonoscopy at Harborview Care?",
    "which clinic is registered with the plan",
    "what about the family doctor",
])
def test_clean_query_unchanged(fixes, name, q):
    assert run(fixes[name], q) == q


@pytest.mark.parametrize("name", ["phonetic", "fuzzy"])
def test_ambiguous_lookalike_left_alone(fixes, name):
    # exactly as close to hydroxyzine as to hydralazine: no clear winner
    q = "is hydroazine covered"
    assert run(fixes[name], q) == q


@pytest.mark.parametrize("name", ["phonetic", "fuzzy"])
def test_short_common_word_not_corrected(fixes, name):
    q = "does it have a dose limit"
    assert run(fixes[name], q) == q
