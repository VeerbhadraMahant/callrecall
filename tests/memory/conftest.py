import os
import subprocess
import sys
import uuid

import psycopg
import pytest
import pytest_asyncio
from psycopg import sql
from psycopg.conninfo import make_conninfo

ADMIN_URL = os.environ.get(
    "CALLRECALL_TEST_ADMIN_URL",
    f"postgresql://callrecall:callrecall@localhost:{os.environ.get('DB_PORT', '5433')}/callrecall",
)
DB_NAME = os.environ.get("CALLRECALL_TEST_DB", "callrecall_test") + "_memory"


def migrate(url: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "callrecall", "migrate"],
        check=False, env={**os.environ, "DATABASE_URL": url}, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=120,
    )


def _drop() -> None:
    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        conn.execute(sql.SQL("drop database if exists {} with (force)").format(sql.Identifier(DB_NAME)))


@pytest.fixture(scope="session")
def db_url():
    _drop()
    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        conn.execute(sql.SQL("create database {}").format(sql.Identifier(DB_NAME)))
    url = make_conninfo(ADMIN_URL, dbname=DB_NAME)
    result = migrate(url)
    assert result.returncode == 0, result.stderr
    yield url
    _drop()


@pytest_asyncio.fixture
async def pool(db_url):
    from callrecall.db import create_pool

    p = await create_pool(db_url)
    await p.wait()
    yield p
    await p.close()


@pytest.fixture
def run_migrate():
    return migrate


@pytest.fixture
def pid():
    """A fresh patient id per test, so tests share one database without interfering."""
    return f"p-{uuid.uuid4().hex[:8]}"
