import json
from pathlib import Path

from callrecall.ingest.generate import generate_corpus
from callrecall.ingest.parse import parse_markdown, parse_pdf

COMMITTED = Path(__file__).resolve().parents[2] / "data" / "corpus"


def _files(root: Path) -> dict[str, bytes]:
    return {f.relative_to(root).as_posix(): f.read_bytes() for f in root.rglob("*") if f.is_file()}


def _facts(root: Path) -> list[dict]:
    return [json.loads(x) for x in (root / "facts.jsonl").read_text("utf-8").splitlines()]


def test_same_seed_is_byte_identical(tmp_path, corpus_dir):
    generate_corpus(tmp_path / "again", seed=7)
    assert _files(tmp_path / "again") == _files(corpus_dir)


def test_different_seed_differs(tmp_path, corpus_dir):
    generate_corpus(tmp_path / "other", seed=8)
    assert _files(tmp_path / "other")["facts.jsonl"] != _files(corpus_dir)["facts.jsonl"]


def test_committed_corpus_matches_generator(corpus_dir):
    assert _files(COMMITTED) == _files(corpus_dir)


def test_corpus_size_and_variation(corpus_dir):
    facts = _facts(corpus_dir)
    docs = [f for f in corpus_dir.rglob("*") if f.suffix in (".md", ".pdf") and f.name != "README.md"]
    assert 60 <= len(docs) <= 100
    # the same drug must differ across plans so retrieval has to get the plan right
    tiers: dict[str, set] = {}
    for f in facts:
        if f["type"] == "formulary_tier":
            tiers.setdefault(f["entities"]["drug"], set()).add(f["answer"])
    assert sum(len(v) > 1 for v in tiers.values()) >= 20
    pa = {(f["entities"]["drug"], f["answer"]) for f in facts if f["type"] == "drug_prior_auth"}
    assert any((d, "Yes") in pa and (d, "No") in pa for d in tiers)


def test_facts_point_at_real_text(corpus_dir):
    cache: dict[str, dict] = {}
    facts = _facts(corpus_dir)
    assert len({f["fact_id"] for f in facts}) == len(facts) > 1000
    for f in facts:
        path = corpus_dir / f["source_path"]
        assert path.exists(), f["source_path"]
        if f["source_path"] not in cache:
            sections = (
                parse_pdf(path) if path.suffix == ".pdf"
                else parse_markdown(path.read_text(encoding="utf-8"))
            )[2]
            cache[f["source_path"]] = {h: b for h, b, _ in sections}
        body = cache[f["source_path"]].get(f["section"])
        assert body is not None, (f["fact_id"], f["section"])
        assert f["answer_text"] in body, f
