import os
import re
import zlib

import numpy as np
import psycopg
import pytest
from pgvector.psycopg import register_vector
from psycopg import sql
from psycopg.conninfo import make_conninfo

from callrecall.cli import migrate

ADMIN_URL = os.environ.get(
    "CALLRECALL_TEST_ADMIN_URL",
    f"postgresql://callrecall:callrecall@localhost:{os.environ.get('DB_PORT', '5433')}/callrecall",
)
DB_NAME = os.environ.get("CALLRECALL_TEST_DB", "callrecall_test") + "_evalharness"

# (source_path, section, text)
CHUNKS = [
    ("policies/a.pdf", "6.1: Formulary entry for hydroxyzine",
     "Formulary entry for hydroxyzine. Coverage status: Tier 1. Prior authorization required: No"),
    ("policies/a.pdf", "6.2: Formulary entry for hydralazine",
     "Formulary entry for hydralazine. Coverage status: Tier 2. Prior authorization required: Yes"),
    ("clinics/c.md", "Office hours", "Office hours Monday to Friday 8:00 am to 5:00 pm"),
    ("appeals/n.md", "Filing deadline", "Appeals must be filed within 180 days of the denial"),
]


class FakeEmbedder:
    """Hashed bag of words; shared tokens give similar vectors."""

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(384, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[zlib.crc32(tok.encode()) % 384] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_queries(self, texts):
        return np.stack([self._vec(t) for t in texts])

    embed_passages = embed_queries


@pytest.fixture
def chunks():
    return CHUNKS


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture(scope="session")
def harness_db_url():
    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        conn.execute(sql.SQL("drop database if exists {} with (force)").format(
            sql.Identifier(DB_NAME)))
        conn.execute(sql.SQL("create database {}").format(sql.Identifier(DB_NAME)))
    url = make_conninfo(ADMIN_URL, dbname=DB_NAME)
    migrate(url)
    emb = FakeEmbedder()
    with psycopg.connect(url) as conn:
        register_vector(conn)
        for i, (path, section, text) in enumerate(CHUNKS):
            doc_id = conn.execute(
                "insert into documents (source_path, doc_type, title) values (%s, 'kb', %s) "
                "on conflict (source_path) do update set title = excluded.title returning id",
                (path, path)).fetchone()[0]
            conn.execute(
                "insert into chunks (document_id, ord, text, metadata, embedding) "
                "values (%s, %s, %s, %s::jsonb, %s)",
                (doc_id, i, text, f'{{"section": "{section}"}}', emb.embed_passages([text])[0]))
    yield url
    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        conn.execute(sql.SQL("drop database if exists {} with (force)").format(
            sql.Identifier(DB_NAME)))
