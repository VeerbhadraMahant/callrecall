import itertools

from callrecall.ingest.parse import MAX_WORDS, OVERLAP, chunk_document, split_words


def test_short_text_is_one_chunk():
    words = ["w"] * MAX_WORDS
    assert split_words(words) == [words]


def test_long_text_splits_with_overlap():
    words = [f"w{i}" for i in range(1000)]
    parts = split_words(words)
    assert len(parts) > 2
    assert all(150 <= len(p) <= MAX_WORDS for p in parts)
    for a, b in itertools.pairwise(parts):
        assert a[-OVERLAP:] == b[:OVERLAP]
    assert parts[0][0] == "w0" and parts[-1][-1] == "w999"


def test_markdown_chunks_are_self_describing(tmp_path):
    f = tmp_path / "doc.md"
    long_body = " ".join(f"word{i}" for i in range(800))
    f.write_text(
        "---\ndoc_type: clinic_faq\nclinic: demo\n---\n\n# Demo FAQ\n\nIntro text.\n\n"
        f"## Office hours\n\nOpen nine to five.\n\n## Long section\n\n{long_body}\n",
        encoding="utf-8",
    )
    doc, chunks = chunk_document(f, "doc.md")
    assert doc["doc_type"] == "clinic_faq" and doc["title"] == "Demo FAQ"
    assert [c["metadata"]["section"] for c in chunks[:2]] == ["Demo FAQ", "Office hours"]
    assert chunks[1]["text"].startswith("Demo FAQ\nOffice hours\n\nOpen nine")
    assert chunks[1]["metadata"]["clinic"] == "demo" and "page" not in chunks[1]["metadata"]
    long_chunks = [c for c in chunks if c["metadata"]["section"] == "Long section"]
    assert len(long_chunks) > 1
    assert [c["ord"] for c in chunks] == list(range(len(chunks)))


def test_pdf_chunks_carry_page_and_plan(corpus_dir):
    path = corpus_dir / "policies" / "northbridge-gold-ppo.pdf"
    doc, chunks = chunk_document(path, "policies/northbridge-gold-ppo.pdf")
    assert doc["doc_type"] == "policy" and doc["title"].startswith("Northbridge Health Gold PPO")
    assert {c["metadata"]["plan"] for c in chunks} == {"northbridge-gold-ppo"}
    assert max(c["metadata"]["page"] for c in chunks) > 1
    hit = [c for c in chunks if c["metadata"]["section"].startswith("6.") and "Humalog" in c["text"]]
    assert hit and hit[0]["text"].startswith(doc["title"])


def test_chunker_version_changes_content_digest(tmp_path, monkeypatch):
    from callrecall.ingest import parse

    f = tmp_path / "doc.md"
    f.write_text("---\ndoc_type: faq\n---\n\n# T\n\nbody\n", encoding="utf-8")
    a = chunk_document(f, "doc.md")[0]["metadata"]["content_sha256"]
    monkeypatch.setattr(parse, "CHUNKER_VERSION", parse.CHUNKER_VERSION + 1)
    assert chunk_document(f, "doc.md")[0]["metadata"]["content_sha256"] != a
