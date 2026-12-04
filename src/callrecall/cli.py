import argparse
from pathlib import Path

import psycopg

from callrecall.config import Settings

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "db" / "migrations"


def migrate(database_url: str | None = None) -> list[str]:
    """Apply pending migrations in filename order; return the files applied."""
    applied = []
    with psycopg.connect(database_url or Settings().database_url, autocommit=True) as conn:
        conn.execute(
            "create table if not exists schema_migrations ("
            "filename text primary key, applied_at timestamptz default now())"
        )
        done = {r[0] for r in conn.execute("select filename from schema_migrations")}
        for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            if path.name in done:
                continue
            with conn.transaction():
                conn.execute(path.read_text(encoding="utf-8"))
                conn.execute("insert into schema_migrations (filename) values (%s)", (path.name,))
            applied.append(path.name)
    return applied


def main() -> None:
    parser = argparse.ArgumentParser(prog="callrecall")
    parser.add_subparsers(dest="cmd", required=True).add_parser("migrate")
    parser.parse_args()
    applied = migrate()
    print(f"applied: {', '.join(applied)}" if applied else "no pending migrations")
