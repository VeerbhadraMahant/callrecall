import threading
from typing import Protocol

import numpy as np

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    """Rows are L2-normalized float32. The query prefix applies to queries only."""

    def embed_queries(self, texts: list[str]) -> np.ndarray: ...

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class BgeEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 256):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(self.model_name, device=_device())
                if model.device.type == "cuda":
                    model.half()
                self._model = model
        return self._model

    def _encode(self, texts: list[str]) -> np.ndarray:
        out = self.load().encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
        return out.astype(np.float32)

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode([QUERY_PREFIX + t for t in texts])

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base"):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name, device=_device())
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        scores = self.load().predict([(query, t) for t in texts], show_progress_bar=False)
        return [float(s) for s in scores]


def embed_missing(conn, embedder: Embedder, batch_size: int = 256) -> tuple[int, int]:
    """Fill NULL chunk embeddings; return (embedded_now, total_chunks). Safe to re-run."""
    done = 0
    while True:
        rows = conn.execute(
            "select id, text from chunks where embedding is null order by id limit %s",
            (batch_size,),
        ).fetchall()
        if not rows:
            break
        vecs = embedder.embed_passages([r[1] for r in rows])
        with conn.cursor() as cur:
            cur.executemany(
                "update chunks set embedding = %s where id = %s",
                [(v, r[0]) for v, r in zip(vecs, rows, strict=True)],
            )
        conn.commit()
        done += len(rows)
    total = conn.execute("select count(*) from chunks").fetchone()[0]
    return done, total
