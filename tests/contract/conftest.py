import psycopg
import pytest
from psycopg import sql

from callrecall.cli import migrate
from callrecall.config import Settings

TEST_DB = "callrecall_test"


@pytest.fixture(scope="session")
def test_db_url() -> str:
    base = Settings().database_url
    admin_url, _, _ = base.rpartition("/")
    with psycopg.connect(base, autocommit=True) as conn:
        if not conn.execute("select 1 from pg_database where datname = %s", (TEST_DB,)).fetchone():
            conn.execute(sql.SQL("create database {}").format(sql.Identifier(TEST_DB)))
    url = f"{admin_url}/{TEST_DB}"
    migrate(url)
    return url
