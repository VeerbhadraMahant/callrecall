import psycopg

from callrecall.cli import migrate


def test_migrate_idempotent(test_db_url):
    assert migrate(test_db_url) == []  # fixture already applied everything
    assert migrate(test_db_url) == []


def test_core_schema(test_db_url):
    with psycopg.connect(test_db_url) as conn:
        assert conn.execute("select 1 from pg_extension where extname = 'vector'").fetchone()
        cols = {}
        for t, c in conn.execute(
            "select table_name, column_name from information_schema.columns "
            "where table_schema = 'public' and table_name in ('documents', 'chunks')"
        ):
            cols.setdefault(t, set()).add(c)
        idx = " ".join(r[0] for r in conn.execute("select indexdef from pg_indexes"))
    assert {"id", "source_path", "doc_type", "title", "metadata", "created_at"} <= cols["documents"]
    assert {"id", "document_id", "ord", "text", "tsv", "embedding", "metadata"} <= cols["chunks"]
    assert "USING gin (tsv)" in idx
    assert "USING hnsw (embedding vector_cosine_ops)" in idx
    assert "(document_id)" in idx
