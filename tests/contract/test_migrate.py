import psycopg
from conftest import run_cli


def _count(url: str) -> int:
    with psycopg.connect(url) as conn:
        return conn.execute("select count(*) from schema_migrations").fetchone()[0]


def test_migrate_is_idempotent(empty_db_url):
    first = run_cli(empty_db_url, "migrate")
    assert first.returncode == 0, first.stderr
    with psycopg.connect(empty_db_url) as conn:
        names = {r[0] for r in conn.execute("select filename from schema_migrations")}
    assert "001_core.sql" in names
    count = _count(empty_db_url)

    second = run_cli(empty_db_url, "migrate")
    assert second.returncode == 0, second.stderr
    assert _count(empty_db_url) == count
