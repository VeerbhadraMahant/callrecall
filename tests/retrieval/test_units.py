import asyncio
import threading

import numpy as np
import pytest

from callrecall.retrieval.batcher import QueryBatcher
from callrecall.retrieval.cache import LRUCache, normalize
from callrecall.retrieval.search import rrf


class FakeEmbedder:
    def __init__(self):
        self.calls: list[list[str]] = []
        self.threads: set[int] = set()

    def embed_queries(self, texts):
        self.calls.append(list(texts))
        self.threads.add(threading.get_ident())
        return np.array([[float(len(t)), float(t.count("a"))] for t in texts], dtype=np.float32)

    def embed_passages(self, texts):
        return self.embed_queries(texts)


def test_rrf_scores_and_order():
    out = rrf([[1, 2, 3], [3, 1]], k=60)
    scores = dict(out)
    assert scores[1] == pytest.approx(1 / 61 + 1 / 62)
    assert scores[3] == pytest.approx(1 / 63 + 1 / 61)
    assert [c for c, _ in out] == [1, 3, 2]


def test_rrf_single_list_preserves_order():
    assert [c for c, _ in rrf([[7, 5, 9]])] == [7, 5, 9]


async def test_batcher_batches_concurrent_calls_and_maps_results():
    emb = FakeEmbedder()
    b = QueryBatcher(emb, max_size=64, max_wait_ms=50)
    texts = ["a" * i for i in range(1, 21)]
    vecs = await asyncio.gather(*(b.embed(t) for t in texts))
    await b.close()
    assert len(emb.calls) < len(texts)
    assert max(len(c) for c in emb.calls) > 1
    for t, v in zip(texts, vecs, strict=True):
        assert v[0] == len(t)
    assert threading.get_ident() not in emb.threads  # model ran off the event loop thread
    assert b.requests == 20


async def test_batcher_respects_max_size():
    emb = FakeEmbedder()
    b = QueryBatcher(emb, max_size=4, max_wait_ms=50)
    await asyncio.gather(*(b.embed(f"q{i}") for i in range(10)))
    await b.close()
    assert max(len(c) for c in emb.calls) <= 4


async def test_batcher_error_reaches_callers_and_worker_survives():
    class Boom(FakeEmbedder):
        def embed_queries(self, texts):
            if "bad" in texts:
                raise RuntimeError("boom")
            return super().embed_queries(texts)

    b = QueryBatcher(Boom(), max_wait_ms=1)
    with pytest.raises(RuntimeError):
        await b.embed("bad")
    assert (await b.embed("ok")).shape == (2,)
    await b.close()


def test_cache_lru_eviction_and_counters():
    c = LRUCache(2)
    assert c.get("a") is None
    c.put("a", 1)
    c.put("b", 2)
    assert c.get("a") == 1  # a is now most recent
    c.put("c", 3)  # evicts b
    assert c.get("b") is None
    assert c.get("c") == 3
    assert c.stats() == {"hits": 2, "misses": 2, "size": 2, "maxsize": 2}


def test_cache_disabled_and_normalize():
    c = LRUCache(0)
    c.put("a", 1)
    assert c.get("a") is None
    assert normalize("  Hello   WORLD ") == "hello world"
