import argparse
import hashlib
import sys
from importlib import resources

import psycopg

from callrecall.config import Settings

LOCK_ID = 727_352_001  # arbitrary constant; serializes concurrent `migrate` runs


def _digest(text: str) -> str:
    return hashlib.sha256(text.replace("\r\n", "\n").encode()).hexdigest()


def migrate(database_url: str | None = None) -> list[str]:
    """Apply pending migrations in filename order; return the files applied."""
    files = sorted(
        (f for f in resources.files("callrecall").joinpath("migrations").iterdir()
         if f.name.endswith(".sql")),
        key=lambda f: f.name,
    )
    if not files:
        raise RuntimeError("no migration files found in callrecall/migrations")
    applied = []
    with psycopg.connect(database_url or Settings().database_url, autocommit=True) as conn:
        conn.execute("select pg_advisory_lock(%s)", (LOCK_ID,))  # released on close
        conn.execute(
            "create table if not exists schema_migrations ("
            "filename text primary key, applied_at timestamptz default now())"
        )
        conn.execute("alter table schema_migrations add column if not exists sha256 text")
        done = dict(conn.execute("select filename, sha256 from schema_migrations"))
        for f in files:
            sql = f.read_text(encoding="utf-8")
            digest = _digest(sql)
            if f.name in done:
                if done[f.name] not in (None, digest):
                    raise RuntimeError(f"applied migration {f.name} was modified")
                continue
            with conn.transaction():
                conn.execute(sql)
                conn.execute(
                    "insert into schema_migrations (filename, sha256) values (%s, %s)",
                    (f.name, digest),
                )
            applied.append(f.name)
        # rows recorded before checksums existed
        for f in files:
            conn.execute(
                "update schema_migrations set sha256 = %s where filename = %s and sha256 is null",
                (_digest(f.read_text(encoding="utf-8")), f.name),
            )
    return applied


def main() -> None:
    parser = argparse.ArgumentParser(prog="callrecall")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("migrate")
    sub.add_parser("download-models")
    embed = sub.add_parser("embed")
    embed.add_argument("--batch-size", type=int, default=Settings().embed_batch_size)
    gen = sub.add_parser("generate-corpus")
    gen.add_argument("--out", default="data/corpus")
    gen.add_argument("--seed", type=int, default=7)
    ing = sub.add_parser("ingest")
    ing.add_argument("path", nargs="?", default="data/corpus")
    serve = sub.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--workers", type=int, default=1)
    # --- noise subcommand group ---
    from callrecall.noise.cli import add_parsers as add_noise_parsers

    add_noise_parsers(sub)
    # --- end noise ---
    # --- eval harness ---
    from callrecall.eval.cli import add_parser as add_eval_parser

    add_eval_parser(sub)
    # --- end eval harness ---
    args = parser.parse_args()
    if args.cmd == "noise":
        from callrecall.noise.cli import run as run_noise

        return run_noise(args)
    if args.cmd == "eval":
        from callrecall.eval.cli import dispatch as eval_dispatch

        sys.exit(eval_dispatch(args))
    if args.cmd == "migrate":
        try:
            applied = migrate()
        except (psycopg.Error, RuntimeError, OSError) as exc:
            sys.exit(f"migrate failed: {exc}")
        print(f"applied: {', '.join(applied)}" if applied else "no pending migrations")
    elif args.cmd == "download-models":
        from callrecall.retrieval.embed import BgeEmbedder, CrossEncoderReranker

        s = Settings()
        BgeEmbedder(s.embed_model).load()
        CrossEncoderReranker(s.rerank_model).load()
        print(f"models ready: {s.embed_model}, {s.rerank_model}")
    elif args.cmd == "embed":
        from pgvector.psycopg import register_vector

        from callrecall.retrieval.embed import BgeEmbedder, embed_missing

        s = Settings()
        try:
            with psycopg.connect(s.database_url) as conn:
                register_vector(conn)
                done, total = embed_missing(
                    conn, BgeEmbedder(s.embed_model, args.batch_size), args.batch_size)
        except (psycopg.Error, OSError) as exc:
            sys.exit(f"embed failed: {exc}")
        print(f"embedded {done} chunks; {total} chunks total")
    elif args.cmd == "generate-corpus":
        from callrecall.ingest.generate import generate_corpus

        stats = generate_corpus(args.out, args.seed)
        print(f"generated {stats['documents']} documents and {stats['facts']} facts in {args.out}")
    elif args.cmd == "ingest":
        from callrecall.ingest.load import ingest
        from callrecall.ingest.parse import IngestError

        try:
            n = ingest(args.path)
        except (IngestError, psycopg.Error, OSError) as exc:
            sys.exit(f"ingest failed: {exc}")
        print(f"ingested {n['ingested']}, skipped {n['skipped']}, replaced {n['replaced']} "
              f"documents; {n['chunks']} chunks written")
    else:
        import uvicorn

        uvicorn.run(
            "callrecall.api.app:app",
            host=args.host,
            port=args.port,
            workers=args.workers,
            loop="callrecall.loop:loop_factory",
        )
