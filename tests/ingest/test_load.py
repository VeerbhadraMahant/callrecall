import os
import subprocess
import sys

import psycopg
import pytest

from callrecall.ingest.load import ingest
from callrecall.ingest.parse import IngestError, chunk_document


def _counts(url):
    with psycopg.connect(url) as conn:
        return (
            conn.execute("select count(*) from documents").fetchone()[0],
            conn.execute("select count(*) from chunks").fetchone()[0],
            conn.execute("select count(*) from chunks where embedding is not null").fetchone()[0],
        )


def test_ingest_round_trip_is_idempotent(corpus_dir, ingest_db_url):
    first = ingest(corpus_dir, ingest_db_url)
    docs, chunks = first["ingested"], first["chunks"]
    assert first["skipped"] == first["replaced"] == 0
    assert docs >= 60 and 1000 <= chunks <= 3000
    assert _counts(ingest_db_url) == (docs, chunks, 0)
    again = ingest(corpus_dir, ingest_db_url)
    assert again == {"ingested": 0, "skipped": docs, "replaced": 0, "chunks": 0}
    assert _counts(ingest_db_url) == (docs, chunks, 0)
    with psycopg.connect(ingest_db_url) as conn:
        meta = conn.execute(
            "select metadata from chunks where metadata->>'plan' = 'northbridge-gold-ppo' "
            "and metadata->>'section' like '6.%%Humalog%%'"
        ).fetchone()[0]
    assert meta["doc_type"] == "policy" and meta["insurer"] == "northbridge" and meta["page"] >= 1


def test_reingest_keeps_embeddings_and_replaces_only_changed(corpus_dir, ingest_db_url, tmp_path):
    import shutil

    root = tmp_path / "c"
    shutil.copytree(corpus_dir, root)
    n = ingest(root, ingest_db_url)["ingested"]
    with psycopg.connect(ingest_db_url) as conn:
        conn.execute("update chunks set embedding = array_fill(0.5::real, array[384])::vector")
    assert _counts(ingest_db_url)[2] == _counts(ingest_db_url)[1]
    assert ingest(root, ingest_db_url)["skipped"] == n
    assert _counts(ingest_db_url)[2] == _counts(ingest_db_url)[1]

    changed = next(f for f in sorted(root.rglob("*.md")) if f.name != "README.md")
    changed.write_text(changed.read_text(encoding="utf-8") + "\n\nAn extra sentence.\n",
                       encoding="utf-8")
    res = ingest(root, ingest_db_url)
    assert (res["skipped"], res["replaced"], res["ingested"]) == (n - 1, 1, 0)
    docs, chunks, embedded = _counts(ingest_db_url)
    assert docs == n and 0 < chunks - embedded < 10


@pytest.mark.parametrize(
    "text, msg",
    [
        ("---\nclinic: demo\n---\n\n# T\n\nbody\n", "missing doc_type"),
        ("---\ndoc_type clinic_faq\n---\n\n# T\n\nbody\n", "malformed front matter"),
    ],
)
def test_bad_front_matter_names_the_file_and_exits_nonzero(tmp_path, ingest_db_url, text, msg):
    (tmp_path / "bad.md").write_text(text, encoding="utf-8")
    with pytest.raises(IngestError, match=f"bad.md: .*{msg}"):
        chunk_document(tmp_path / "bad.md", "bad.md")
    r = subprocess.run(
        [sys.executable, "-m", "callrecall", "ingest", str(tmp_path)],
        env={**os.environ, "DATABASE_URL": ingest_db_url}, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=120, check=False,
    )
    assert r.returncode != 0 and "ingest failed: bad.md" in r.stderr and "Traceback" not in r.stderr
