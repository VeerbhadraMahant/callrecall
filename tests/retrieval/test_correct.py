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
@pytest.mark.parametrize("q", [
    "predniselone dose",
    "my predniselone dose please",
])
def test_known_neighbour_word_is_kept(fixes, name, q):
    # the misspelling is too close to prednisone/prednisolone to call, but "dose" must survive
    assert "dose" in run(fixes[name], q)


@pytest.mark.parametrize("name", ["phonetic", "fuzzy"])
def test_known_neighbour_kept_when_corrected(fixes, name):
    assert run(fixes[name], "my predisone dose please") == "my prednisone dose please"


@pytest.mark.parametrize("name", ["phonetic", "fuzzy"])
@pytest.mark.parametrize("q,want", [
    ("is a tor vastatin covered", "is atorvastatin covered"),
    ("a tore vastatin", "atorvastatin"),
    ("is a hydroxazine covered", "is a hydroxyzine covered"),  # real article kept
])
def test_leading_article_not_doubled(fixes, name, q, want):
    assert run(fixes[name], q) == want


@pytest.mark.parametrize("name", ["phonetic", "fuzzy"])
@pytest.mark.parametrize("q", [
    "I saw her yesterday", "see a dentist soon", "yesterday dentist", "the dentist said so",
])
def test_ordinary_english_untouched(fixes, name, q):
    assert run(fixes[name], q) == q


@pytest.mark.parametrize("name", ["phonetic", "fuzzy"])
@pytest.mark.parametrize("q", [
    "patient Hydra Lazar", "Dr Hydra Lazar called", "member Hydra Lazar", "for Hydra Lazar",
])
def test_person_name_after_cue_untouched(fixes, name, q):
    assert run(fixes[name], q) == q


@pytest.mark.parametrize("name", ["phonetic", "fuzzy"])
@pytest.mark.parametrize("q", [
    "patient hydra lazar",
    "this is Hydra Lazar calling",
    "I am Hydra Lazar",
    "my name is Hydra Lazar",
    "my name is hydra lazar",
    "i'm Hydra Lazar",
    "calling for Hydra Lazar",
    "i am hydra lazar",
    "this is hydra lazar calling",
])
def test_person_name_cues(fixes, name, q):
    assert run(fixes[name], q) == q


@pytest.mark.parametrize("name", ["phonetic", "fuzzy"])
@pytest.mark.parametrize("bad,good", [
    ("i am on hydroxazine", "i am on hydroxyzine"),
    ("this is hydroxazine covered", "this is hydroxyzine covered"),
    ("i'm taking hydroxazine", "i'm taking hydroxyzine"),
])
def test_weak_cue_does_not_block_drug_correction(fixes, name, bad, good):
    assert run(fixes[name], bad) == good


def test_missing_vocab_fails_closed():
    class S:
        embed_model = "no-such-org/not-a-cached-model"

    for factory in (phonetic_fix, fuzzy_fix):
        with pytest.raises(RuntimeError, match="no-such-org/not-a-cached-model"):
            factory(S())


def test_name_rule_is_cue_based(fixes):
    # the same lexicon-like text without a name cue is still corrected
    assert run(fixes["phonetic"], "is hydroxazine covered") == "is hydroxyzine covered"


@pytest.mark.parametrize("name", ["phonetic", "fuzzy"])
@pytest.mark.parametrize("bad,good", [
    ("  is   selebrex,  covered?! ", "  is   Celebrex,  covered?! "),
    ("what is predisolone for", "what is prednisolone for"),
    ("is celexa ok", "is celexa ok"),
])
def test_clear_margin_lookalikes(fixes, name, bad, good):
    # surrounding text, spacing and punctuation stay byte-identical
    assert run(fixes[name], bad) == good


@pytest.mark.parametrize("name", ["phonetic", "fuzzy"])
@pytest.mark.parametrize("q", ["", "   ", "?!...", "éè 中文 café", "\n\t"])
def test_degenerate_input(fixes, name, q):
    assert run(fixes[name], q) == q


@pytest.mark.parametrize("name", ["phonetic", "fuzzy"])
def test_ambiguous_celebrex_celexa_left_alone(fixes, name):
    q = "is celbexa covered"
    out = run(fixes[name], q)
    assert out in (q, "is Celebrex covered", "is Celexa covered")  # never a wrong third term


@pytest.mark.parametrize("name", ["phonetic", "fuzzy"])
def test_short_common_word_not_corrected(fixes, name):
    q = "does it have a dose limit"
    assert run(fixes[name], q) == q
