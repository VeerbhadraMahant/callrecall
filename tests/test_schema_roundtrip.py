import os
import subprocess
import sys

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

ADMIN_URL = os.environ.get(
    "CALLRECALL_TEST_ADMIN_URL",
    f"postgresql://callrecall:callrecall@localhost:{os.environ.get('DB_PORT', '5433')}/callrecall",
)
DB = os.environ.get("CALLRECALL_TEST_DB", "callrecall_test") + "_roundtrip"


@pytest.fixture(scope="module")
def conn():
    with psycopg.connect(ADMIN_URL, autocommit=True) as admin:
        admin.execute(sql.SQL("drop database if exists {} with (force)").format(sql.Identifier(DB)))
        admin.execute(sql.SQL("create database {}").format(sql.Identifier(DB)))
        url = make_conninfo(ADMIN_URL, dbname=DB)
        env = {**os.environ, "DATABASE_URL": url}
        subprocess.run([sys.executable, "-m", "callrecall", "migrate"], env=env, check=True)
        with psycopg.connect(url, autocommit=True) as c:
            yield c
        admin.execute(sql.SQL("drop database if exists {} with (force)").format(sql.Identifier(DB)))


def _vec(dim: int, hot: int) -> str:
    return "[" + ",".join("1" if i == hot else "0" for i in range(dim)) + "]"


def test_round_trip_and_cascade(conn):
    dim = conn.execute(
        "select atttypmod from pg_attribute where attrelid = 'chunks'::regclass "
        "and attname = 'embedding'"
    ).fetchone()[0]
    doc = conn.execute(
        "insert into documents (source_path, doc_type, title) values ('rt', 'policy', 't') "
        "returning id"
    ).fetchone()[0]
    conn.execute(
        "insert into chunks (document_id, ord, text, embedding) values "
        "(%s, 0, 'prior authorization is required for imaging', %s::vector), "
        "(%s, 1, 'office hours are nine to five', %s::vector)",
        (doc, _vec(dim, 0), doc, _vec(dim, 1)),
    )
    nearest = conn.execute(
        "select ord from chunks order by embedding <=> %s::vector limit 1", (_vec(dim, 1),)
    ).fetchone()[0]
    assert nearest == 1
    hits = conn.execute(
        "select ord from chunks where tsv @@ plainto_tsquery('english', 'prior authorization')"
    ).fetchall()
    assert hits == [(0,)]
    conn.execute("delete from documents where id = %s", (doc,))
    assert conn.execute("select count(*) from chunks").fetchone()[0] == 0
