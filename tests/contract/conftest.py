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
TEST_DB = os.environ.get("CALLRECALL_TEST_DB", "callrecall_test")


def _drop(name: str) -> None:
    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        conn.execute(sql.SQL("drop database if exists {} with (force)").format(sql.Identifier(name)))


def _create(name: str) -> str:
    _drop(name)
    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        conn.execute(sql.SQL("create database {}").format(sql.Identifier(name)))
    return make_conninfo(ADMIN_URL, dbname=name)


def _run_cli(db_url: str, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "DATABASE_URL": db_url}
    return subprocess.run(
        [sys.executable, "-m", "callrecall", *args],
        check=False, env=env, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=120,
    )


@pytest.fixture
def run_cli():
    return _run_cli


@pytest.fixture
def empty_db_url():
    url = _create(f"{TEST_DB}_empty")
    yield url
    _drop(f"{TEST_DB}_empty")


@pytest.fixture(scope="session")
def migrated_db_url():
    url = _create(TEST_DB)
    result = _run_cli(url, "migrate")
    assert result.returncode == 0, result.stderr
    yield url
    _drop(TEST_DB)
