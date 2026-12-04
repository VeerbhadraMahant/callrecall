import asyncio
import time

import httpx
import pytest
from fastapi import FastAPI

from callrecall.api.retrieve import RetrievalService, RetrieveRequest
from callrecall.api.retrieve import router as retrieve_router
from callrecall.config import Settings
from callrecall.db import create_pool
from callrecall.retrieval.embed import BgeEmbedder
from callrecall.retrieval.search import Stages, search


@pytest.fixture(scope="module")
def embedder():
    e = BgeEmbedder()
    e.load()  # tests that are not about cold start must not hit the warming-up gate
    return e


@pytest.fixture
async def pool(retrieval_db_url):
    p = await create_pool(retrieval_db_url)
    await p.wait(timeout=10)
    yield p
    await p.close()


async def top(pool, embedder, query, stages=None, k=3, **kw):
    qvec = embedder.embed_queries([query])[0]
    return await search(pool, query, qvec=qvec, stages=stages or Stages(), k=k, **kw)


async def test_exact_code_match(pool, embedder):
    res = await top(pool, embedder, "45378")
    assert res[0]["source_path"] == "kb/billing-colonoscopy.md"
    assert res[0]["keyword_rank"] == 1
    kw = await top(pool, embedder, "45378", Stages(dense=False, fusion=False))
    assert kw[0]["source_path"] == "kb/billing-colonoscopy.md"
    assert kw[0]["dense_rank"] is None


async def test_paraphrase_only_dense_catches(pool, embedder):
    q = "should I skip breakfast before my cholesterol screening"
    kw = await top(pool, embedder, q, Stages(dense=False, fusion=False))
    assert kw == []  # no lexical overlap with the target chunk
    dn = await top(pool, embedder, q, Stages(keyword=False, fusion=False))
    assert dn[0]["source_path"] == "kb/lab-prep.md"
    hy = await top(pool, embedder, q)
    assert hy[0]["source_path"] == "kb/lab-prep.md"
    assert hy[0]["dense_rank"] == 1 and hy[0]["keyword_rank"] is None
    assert hy[0]["rrf_score"] is not None and hy[0]["metadata"]["section"] == "main"


async def test_semantic_query(pool, embedder):
    res = await top(pool, embedder, "where can I park when I visit")
    assert res[0]["source_path"] == "kb/clinic-hours.md"
    assert res[0]["title"] == "Clinic hours"


async def test_keyword_or_mode_survives_filler_words(pool):
    q = "uh metformin with meals"
    kw = Stages(dense=False, fusion=False)
    assert await search(pool, q, stages=kw, keyword_op="and") == []
    res = await search(pool, q, stages=kw, keyword_op="or")
    assert res[0]["source_path"] == "kb/metformin.md"
    assert await search(pool, "the of", stages=kw) == []  # empty tsquery matches nothing


async def test_per_call_overrides(pool, embedder):
    q = "refill"
    qvec = embedder.embed_queries([q])[0]
    res = await search(pool, q, qvec=qvec, k=10, n=2, ef_search=8, rrf_k=1)
    assert 0 < len(res) <= 4  # n=2 per stage caps the fused candidate set
    assert res[0]["rrf_score"] <= 2 / 2  # rrf_k=1 gives at most 1/2 per stage


async def test_pipeline_and_plain_paths_agree(pool, embedder):
    for q in ("45378", "uh metformin with meals", "where can I park when I visit",
              "prescription refill pharmacy"):
        a = await top(pool, embedder, q, k=6, pipeline=True)
        b = await top(pool, embedder, q, k=6, pipeline=False)
        assert [(r["chunk_id"], r["score"]) for r in a] == [(r["chunk_id"], r["score"]) for r in b]
        assert len(a) > 1


async def test_or_keyword_not_double_stemmed(pool):
    # 'agreed' -> 'agre'; stemming that lexeme again gives 'agr', which matches nothing
    kw = Stages(dense=False, fusion=False)
    res = await search(pool, "uh agreed payment", stages=kw, keyword_op="or")
    assert res[0]["source_path"] == "kb/payment-plan.md"
    res = await search(pool, "agreed", stages=kw, keyword_op="or")
    assert [r["source_path"] for r in res] == ["kb/payment-plan.md"]


async def test_content_sha256_not_in_result_metadata(pool):
    async with pool.connection() as conn:
        await conn.execute(
            "update documents set metadata = '{\"content_sha256\": \"x\", \"tag\": \"t\"}' "
            "where source_path = 'kb/metformin.md'")
    try:
        res = await search(pool, "metformin", stages=Stages(dense=False, fusion=False))
        assert res[0]["metadata"]["tag"] == "t" and "content_sha256" not in res[0]["metadata"]
    finally:
        async with pool.connection() as conn:
            await conn.execute(
                "update documents set metadata = '{}' where source_path = 'kb/metformin.md'")


@pytest.mark.parametrize("kw", [
    {"n": 0}, {"n": 1001}, {"m": 0}, {"ef_search": 0}, {"ef_search": 1001}, {"k": 0}])
async def test_search_bounds(pool, kw):
    with pytest.raises(ValueError):
        await search(pool, "metformin", stages=Stages(dense=False, fusion=False), **kw)


async def test_search_uses_passed_settings(pool):
    res = await search(pool, "the clinic parking building", k=5,
                       stages=Stages(dense=False, fusion=False), settings=Settings(candidates_n=1))
    assert len(res) == 1


async def test_cache_hits_are_isolated_from_caller_mutation(pool, embedder):
    svc = RetrievalService(pool, Settings(warmup=False), embedder=embedder)
    req = RetrieveRequest(query="Procedure code 45378", k=2)
    first, _ = await svc.retrieve(req)
    first[0]["text"] = "mutated"
    first[0]["metadata"]["x"] = 1
    second, cached = await svc.retrieve(req)
    assert cached and second[0]["text"] != "mutated" and "x" not in second[0]["metadata"]
    second[0]["metadata"]["y"] = 1
    third, _ = await svc.retrieve(req)
    assert "y" not in third[0]["metadata"]
    await svc.close()


async def test_cold_start_fast_503_then_ready(pool, embedder):
    class SlowLoad:
        loaded = False

        def load(self):
            time.sleep(0.5)
            self.loaded = True

        def embed_queries(self, texts):
            return embedder.embed_queries(texts)

    slow = SlowLoad()
    app = FastAPI()
    app.include_router(retrieve_router)
    app.state.retrieval = RetrievalService(pool, Settings(warmup=False), embedder=slow)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        t0 = time.monotonic()
        r = await c.post("/retrieve", json={"query": "metformin"})
        assert r.status_code == 503 and r.json()["detail"] == "warming up"
        assert r.headers["retry-after"] == "2" and time.monotonic() - t0 < 0.4
        assert (await c.get("/retrieve/stats")).json()["ready"]["embedder"] is False
        kw = await c.post("/retrieve", json={"query": "metformin", "mode": "keyword"})
        assert kw.status_code == 200  # keyword mode needs no model
        for _ in range(40):
            await asyncio.sleep(0.1)
            if (await c.get("/retrieve/stats")).json()["ready"]["embedder"]:
                break
        r = await c.post("/retrieve", json={"query": "metformin"})
        assert r.status_code == 200
    await app.state.retrieval.close()


async def test_invalid_stage_combos(pool, embedder):
    with pytest.raises(ValueError):
        await top(pool, embedder, "x", Stages(fusion=False))
    with pytest.raises(ValueError):
        await top(pool, embedder, "x", Stages(keyword=False, dense=False))


async def test_api_retrieve_and_stats(pool, embedder):
    app = FastAPI()
    app.include_router(retrieve_router)
    app.state.retrieval = RetrievalService(pool, Settings(warmup=False), embedder=embedder)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        body = {"query": "Procedure code 45378", "k": 2}
        r = await c.post("/retrieve", json=body)
        assert r.status_code == 200 and r.json()["cached"] is False
        assert r.json()["results"][0]["source_path"] == "kb/billing-colonoscopy.md"
        assert len(r.json()["results"]) == 2
        r2 = await c.post("/retrieve", json={**body, "query": "  procedure CODE 45378 "})
        assert r2.json()["results"] == r.json()["results"] and r2.json()["cached"] is True
        r_nc = await c.post("/retrieve", json={**body, "cache": False})
        assert r_nc.json()["cached"] is False
        r3 = await c.post("/retrieve", json={**body, "mode": "keyword"})
        assert r3.json()["results"][0]["dense_rank"] is None
        stats = (await c.get("/retrieve/stats")).json()
        assert stats["cache"]["hits"] == 1 and stats["cache"]["misses"] == 2
        assert stats["batcher"]["requests"] == 2
        assert (await c.post("/retrieve", json={"query": "", "k": 2})).status_code == 422
    await app.state.retrieval.close()
