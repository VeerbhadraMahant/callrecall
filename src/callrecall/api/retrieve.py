import asyncio
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from callrecall.config import Settings
from callrecall.retrieval.batcher import QueryBatcher
from callrecall.retrieval.cache import LRUCache, normalize
from callrecall.retrieval.embed import BgeEmbedder, CrossEncoderReranker, Embedder, Reranker
from callrecall.retrieval.search import Stages, search

router = APIRouter()


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=50)
    rerank: bool = False
    mode: Literal["hybrid", "keyword", "dense"] = "hybrid"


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
        self.batcher = QueryBatcher(self.embedder, settings.batch_max_size,
                                    settings.batch_max_wait_ms)
        self.cache = LRUCache(settings.cache_size)
        self._warm: asyncio.Task | None = None

    def warm(self) -> None:
        if self.s.warmup and hasattr(self.embedder, "load"):
            self._warm = asyncio.get_running_loop().create_task(
                asyncio.to_thread(self.embedder.load))

    async def close(self) -> None:
        if self._warm:
            self._warm.cancel()
            await asyncio.gather(self._warm, return_exceptions=True)
        await self.batcher.close()

    async def retrieve(self, req: RetrieveRequest) -> list[dict]:
        key = (normalize(req.query), req.k, req.rerank, req.mode)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        dense = req.mode != "keyword"
        qvec = await self.batcher.embed(req.query) if dense else None
        results = await search(
            self.pool, req.query, qvec=qvec,
            stages=Stages(keyword=req.mode != "dense", dense=dense,
                          fusion=req.mode == "hybrid", rerank=req.rerank),
            k=req.k, n=self.s.candidates_n, m=self.s.rerank_m, ef_search=self.s.ef_search,
            reranker=self.reranker,
        )
        self.cache.put(key, results)
        return results

    def stats(self) -> dict:
        b = self.batcher
        return {"cache": self.cache.stats(),
                "batcher": {"batches": b.batches, "requests": b.requests,
                            "max_batch_seen": b.max_batch_seen}}


@router.post("/retrieve")
async def retrieve(req: RetrieveRequest, request: Request):
    try:
        results = await request.app.state.retrieval.retrieve(req)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"retrieval failed: {exc!r}") from exc
    return {"query": req.query, "mode": req.mode, "rerank": req.rerank, "results": results}


@router.get("/retrieve/stats")
async def retrieve_stats(request: Request):
    return request.app.state.retrieval.stats()
