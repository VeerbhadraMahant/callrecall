import psycopg

from callrecall.ingest.load import ingest


def _counts(url):
    with psycopg.connect(url) as conn:
        return (
            conn.execute("select count(*) from documents").fetchone()[0],
            conn.execute("select count(*) from chunks").fetchone()[0],
            conn.execute("select count(*) from chunks where embedding is not null").fetchone()[0],
        )


def test_ingest_round_trip_is_idempotent(corpus_dir, ingest_db_url):
    docs, chunks = ingest(corpus_dir, ingest_db_url)
    assert docs >= 60 and 1000 <= chunks <= 3000
    assert _counts(ingest_db_url) == (docs, chunks, 0)
    assert ingest(corpus_dir, ingest_db_url) == (docs, chunks)
    assert _counts(ingest_db_url) == (docs, chunks, 0)
    with psycopg.connect(ingest_db_url) as conn:
        meta = conn.execute(
            "select metadata from chunks where metadata->>'plan' = 'northbridge-gold-ppo' "
            "and metadata->>'section' like '6.%%Humalog%%'"
        ).fetchone()[0]
    assert meta["doc_type"] == "policy" and meta["insurer"] == "northbridge" and meta["page"] >= 1
