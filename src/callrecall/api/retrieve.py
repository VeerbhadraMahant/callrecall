import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from callrecall.config import Settings
from callrecall.retrieval.batcher import BatcherBusy, BatcherClosed, BatcherTimeout, QueryBatcher
from callrecall.retrieval.cache import LRUCache, normalize
from callrecall.retrieval.embed import BgeEmbedder, CrossEncoderReranker, Embedder, Reranker
from callrecall.retrieval.search import Stages, search

router = APIRouter()
log = logging.getLogger(__name__)


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=50)
    rerank: bool = False
    mode: Literal["hybrid", "keyword", "dense"] = "hybrid"
    cache: bool = True  # evals pass false so cached results never contaminate measurements


class RetrievalService:
    """Models load lazily on first use (in a thread), and warm() preloads them in the
    background at startup. Startup never blocks on the model, so /health stays fast and the
    app comes up even when weights are not yet downloaded."""

    def __init__(self, pool, settings: Settings, embedder: Embedder | None = None,
                 reranker: Reranker | None = None):
        self.pool = pool
        self.s = settings
        self.embedder = embedder or BgeEmbedder(settings.embed_model, settings.embed_batch_size)
        self.reranker = reranker or CrossEncoderReranker(settings.rerank_model)
        # one worker each, so a slow rerank can never starve query embedding
        self.embed_pool = ThreadPoolExecutor(1, thread_name_prefix="embed")
        self.rerank_pool = ThreadPoolExecutor(1, thread_name_prefix="rerank")
        self.batcher = QueryBatcher(
            self.embedder, settings.batch_max_size, settings.batch_max_wait_ms,
            settings.batch_queue_max, settings.batch_timeout_s, self.embed_pool)
        self.cache = LRUCache(settings.cache_size)
        self._loads: dict[int, asyncio.Future] = {}

    @staticmethod
    def _loaded(model) -> bool:
        return getattr(model, "loaded", True)  # models without a load step count as ready

    def _load(self, model, pool) -> asyncio.Future:
        """Start loading in the model's own thread, once; a failed load may be retried."""
        fut = self._loads.get(id(model))
        if fut is None or (fut.done() and not self._loaded(model)):
            fut = asyncio.get_running_loop().run_in_executor(pool, model.load)
            fut.add_done_callback(
                lambda f: f.cancelled() or not f.exception() or log.error(
                    "model load failed: %r", f.exception()))
            self._loads[id(model)] = fut
        return fut

    def warm(self) -> None:
        for enabled, model, pool in ((self.s.warmup, self.embedder, self.embed_pool),
                                     (self.s.warmup_rerank, self.reranker, self.rerank_pool)):
            if enabled and hasattr(model, "load"):
                self._load(model, pool)

    def warming(self, req: RetrieveRequest) -> bool:
        """True while a model this request needs is not loaded; kicks off the load. Used by the
        HTTP path to fail fast instead of queueing behind a slow first load."""
        pending = False
        needs_dense = req.mode != "keyword"
        for needed, model, pool in ((needs_dense, self.embedder, self.embed_pool),
                                    (req.rerank, self.reranker, self.rerank_pool)):
            if needed and not self._loaded(model):
                self._load(model, pool)
                pending = True
        return pending

    async def close(self) -> None:
        loads = list(self._loads.values())
        for t in loads:
            t.cancel()
        await asyncio.gather(*loads, return_exceptions=True)
        await self.batcher.close()
        self.embed_pool.shutdown(wait=False, cancel_futures=True)
        self.rerank_pool.shutdown(wait=False, cancel_futures=True)

    async def retrieve(self, req: RetrieveRequest, *, n: int | None = None, m: int | None = None,
                       ef_search: int | None = None, rrf_k: int | None = None,
                       keyword_op: str | None = None,
                       stages: Stages | None = None) -> tuple[list[dict], bool]:
        """Returns (results, cached). Keyword overrides and stages replace Settings/mode."""
        if stages is None:
            stages = Stages(keyword=req.mode != "dense", dense=req.mode != "keyword",
                            fusion=req.mode == "hybrid", rerank=req.rerank)
        key = (normalize(req.query), req.k, stages, n, m, ef_search, rrf_k, keyword_op)
        if req.cache:
            hit = self.cache.get(key)
            if hit is not None:
                return hit, True
        if stages.dense and not self._loaded(self.embedder):
            await self._load(self.embedder, self.embed_pool)  # in-process callers just wait
        qvec = await self.batcher.embed(req.query) if stages.dense else None
        results = await search(
            self.pool, req.query, qvec=qvec, stages=stages, k=req.k,
            n=self.s.candidates_n if n is None else n,
            m=self.s.rerank_m if m is None else m,
            ef_search=self.s.ef_search if ef_search is None else ef_search,
            rrf_k=60 if rrf_k is None else rrf_k,
            keyword_op=keyword_op or self.s.keyword_op, pipeline=self.s.search_pipeline,
            settings=self.s, reranker=self.reranker, rerank_executor=self.rerank_pool,
        )
        if req.cache:
            self.cache.put(key, results)
        return results, False

    def stats(self) -> dict:
        b = self.batcher
        return {"ready": {"embedder": self._loaded(self.embedder),
                          **({"reranker": self._loaded(self.reranker)}
                             if self.s.warmup_rerank else {})},
                "cache": self.cache.stats(),
                "batcher": {"batches": b.batches, "requests": b.requests,
                            "max_batch_seen": b.max_batch_seen}}


@router.post("/retrieve")
async def retrieve(req: RetrieveRequest, request: Request):
    svc = request.app.state.retrieval
    if svc.warming(req):
        raise HTTPException(503, "warming up", headers={"Retry-After": "2"})
    try:
        results, cached = await svc.retrieve(req)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (BatcherBusy, BatcherTimeout, BatcherClosed) as exc:
        log.warning("retrieval shed: %r", exc)
        raise HTTPException(503, "retrieval busy, retry shortly",
                            headers={"Retry-After": "1"}) from exc
    except Exception as exc:
        log.exception("retrieval failed")
        raise HTTPException(status_code=503, detail="retrieval unavailable") from exc
    return {"query": req.query, "mode": req.mode, "rerank": req.rerank, "cached": cached,
            "results": results}


@router.get("/retrieve/stats")
async def retrieve_stats(request: Request):
    return request.app.state.retrieval.stats()
