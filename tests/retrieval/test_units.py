import asyncio
import threading

import numpy as np
import pytest

from callrecall.retrieval.batcher import (
    BatcherBusy,
    BatcherClosed,
    BatcherTimeout,
    QueryBatcher,
)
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


async def test_batcher_wrong_row_count_fails_callers_and_worker_survives():
    class Short(FakeEmbedder):
        def embed_queries(self, texts):
            out = super().embed_queries(texts)
            return out[:-1] if "short" in texts else out

    b = QueryBatcher(Short(), max_wait_ms=1)
    with pytest.raises(RuntimeError):
        await b.embed("short")
    assert (await b.embed("ok")).shape == (2,)
    await b.close()


async def test_batcher_restarts_dead_worker():
    b = QueryBatcher(FakeEmbedder(), max_wait_ms=1)
    await b.embed("x")
    b._task.cancel()
    await asyncio.gather(b._task, return_exceptions=True)
    assert (await b.embed("y")).shape == (2,)
    await b.close()


async def test_batcher_close_fails_queued_and_inflight():
    started = threading.Event()
    release = threading.Event()

    class Slow(FakeEmbedder):
        def embed_queries(self, texts):
            started.set()
            release.wait(5)
            return super().embed_queries(texts)

    b = QueryBatcher(Slow(), max_size=1, max_wait_ms=1)
    tasks = [asyncio.create_task(b.embed(f"q{i}")) for i in range(5)]
    while not started.is_set():
        await asyncio.sleep(0.01)
    await b.close()
    release.set()
    for r in await asyncio.gather(*tasks, return_exceptions=True):
        assert isinstance(r, BatcherClosed)


async def test_batcher_full_queue_rejects():
    release = threading.Event()

    class Slow(FakeEmbedder):
        def embed_queries(self, texts):
            release.wait(5)
            return super().embed_queries(texts)

    b = QueryBatcher(Slow(), max_size=1, max_wait_ms=1, queue_max=2)
    first = asyncio.create_task(b.embed("a"))
    await asyncio.sleep(0.1)  # worker now holds "a" in flight
    queued = [asyncio.create_task(b.embed(f"q{i}")) for i in range(2)]
    await asyncio.sleep(0.05)
    with pytest.raises(BatcherBusy):
        await b.embed("overflow")
    release.set()
    await asyncio.gather(first, *queued)
    await b.close()


async def test_batcher_timeout():
    release = threading.Event()

    class Slow(FakeEmbedder):
        def embed_queries(self, texts):
            release.wait(5)
            return super().embed_queries(texts)

    b = QueryBatcher(Slow(), max_wait_ms=1, timeout_s=0.1)
    with pytest.raises(BatcherTimeout):
        await b.embed("slow")
    release.set()
    assert (await b.embed("fast")).shape == (2,)
    await b.close()


async def test_batcher_embed_after_close_raises():
    b = QueryBatcher(FakeEmbedder())
    await b.embed("x")
    await b.close()
    with pytest.raises(BatcherClosed):
        await b.embed("y")
    assert b._task is None


async def test_embedder_timeout_error_is_a_model_error_not_batcher_timeout():
    class Boom(FakeEmbedder):
        def embed_queries(self, texts):
            raise TimeoutError("model hung")

    b = QueryBatcher(Boom(), max_wait_ms=1, timeout_s=5)
    with pytest.raises(TimeoutError) as ei:
        await b.embed("x")
    assert not isinstance(ei.value, BatcherTimeout) and "model hung" in str(ei.value)
    await b.close()


def test_cache_returns_isolated_copies():
    c = LRUCache(2)
    v = [{"a": {"b": 1}}]
    c.put("k", v)
    v[0]["a"]["b"] = 2
    got = c.get("k")
    assert got == [{"a": {"b": 1}}]
    got[0]["a"]["b"] = 3
    assert c.get("k") == [{"a": {"b": 1}}]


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
