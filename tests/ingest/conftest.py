import os
import subprocess
import sys

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from callrecall.ingest.generate import generate_corpus

ADMIN_URL = os.environ.get(
    "CALLRECALL_TEST_ADMIN_URL",
    f"postgresql://callrecall:callrecall@localhost:{os.environ.get('DB_PORT', '5433')}/callrecall",
)
INGEST_DB = os.environ.get("CALLRECALL_TEST_DB", "callrecall_test") + "_ingest"


@pytest.fixture(scope="session")
def corpus_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("corpus")
    generate_corpus(out, seed=7)
    return out


@pytest.fixture
def ingest_db_url():
    def drop():
        with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
            conn.execute(
                sql.SQL("drop database if exists {} with (force)").format(sql.Identifier(INGEST_DB))
            )

    drop()
    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        conn.execute(sql.SQL("create database {}").format(sql.Identifier(INGEST_DB)))
    url = make_conninfo(ADMIN_URL, dbname=INGEST_DB)
    result = subprocess.run(
        [sys.executable, "-m", "callrecall", "migrate"], env={**os.environ, "DATABASE_URL": url},
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    yield url
    drop()
