import re

import psycopg
import pytest

ATTR = (
    "select format_type(atttypid, atttypmod), attgenerated from pg_attribute "
    "where attrelid = 'chunks'::regclass and attname = %s"
)


@pytest.fixture
def conn(migrated_db_url):
    with psycopg.connect(migrated_db_url, autocommit=True) as c:
        yield c


def test_extension_and_tables(conn):
    assert conn.execute("select 1 from pg_extension where extname = 'vector'").fetchone()
    for table in ("documents", "chunks"):
        assert conn.execute("select to_regclass(%s)", (table,)).fetchone()[0] is not None


def test_embedding_column_is_fixed_dim_vector(conn):
    typname = conn.execute(ATTR, ("embedding",)).fetchone()[0]
    match = re.fullmatch(r"(vector|halfvec)\((\d+)\)", typname)
    assert match and int(match.group(2)) > 0, typname


def test_tsv_is_stored_generated(conn):
    assert conn.execute(ATTR, ("tsv",)).fetchone()[1] == "s"


def test_indexes(conn):
    defs = [
        r[0]
        for r in conn.execute(
            "select pg_get_indexdef(indexrelid) from pg_index where indrelid = 'chunks'::regclass"
        )
    ]
    assert any("USING hnsw" in d and "embedding" in d for d in defs), defs
    assert any("USING gin" in d and "tsv" in d for d in defs), defs


def test_chunks_cascade_from_documents(conn):
    row = conn.execute(
        "select 1 from pg_constraint where conrelid = 'chunks'::regclass "
        "and confrelid = 'documents'::regclass and contype = 'f' and confdeltype = 'c'"
    ).fetchone()
    assert row
