"""Write documents and chunks to Postgres; chunks.embedding stays NULL."""

from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from callrecall.config import Settings
from callrecall.ingest.parse import chunk_document


def ingest(path: str | Path = "data/corpus", database_url: str | None = None) -> tuple[int, int]:
    """Replace each source file's document and chunks in one transaction; return (docs, chunks)."""
    root = Path(path)
    files = sorted(f for f in root.rglob("*") if f.suffix in (".md", ".pdf") and f.name != "README.md")
    n_chunks = 0
    with psycopg.connect(database_url or Settings().database_url) as conn:
        for f in files:
            doc, chunks = chunk_document(f, f.relative_to(root).as_posix())
            conn.execute("delete from documents where source_path = %s", (doc["source_path"],))
            doc_id = conn.execute(
                "insert into documents (source_path, doc_type, title, metadata) "
                "values (%s, %s, %s, %s) returning id",
                (doc["source_path"], doc["doc_type"], doc["title"], Jsonb(doc["metadata"])),
            ).fetchone()[0]
            with conn.cursor() as cur:
                cur.executemany(
                    "insert into chunks (document_id, ord, text, metadata) values (%s, %s, %s, %s)",
                    [(doc_id, c["ord"], c["text"], Jsonb(c["metadata"])) for c in chunks],
                )
            n_chunks += len(chunks)
    return len(files), n_chunks
