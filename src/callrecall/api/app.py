import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request

from callrecall.api.answer import router as answer_router
from callrecall.api.memory import router as memory_router
from callrecall.api.retrieve import RetrievalService
from callrecall.api.retrieve import router as retrieve_router
from callrecall.config import Settings
from callrecall.db import create_pool

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pool = await create_pool()
    app.state.retrieval = RetrievalService(app.state.pool, Settings())
    app.state.retrieval.warm()
    app.state.answer_settings = Settings()
    app.state.answer_client = httpx.AsyncClient(timeout=app.state.answer_settings.answer_timeout_s)
    yield
    await app.state.answer_client.aclose()
    await app.state.retrieval.close()
    await app.state.pool.close()


app = FastAPI(title="CallRecall", lifespan=lifespan)
app.include_router(memory_router)
app.include_router(retrieve_router)
app.include_router(answer_router)


@app.get("/health")
async def health(request: Request):
    try:
        async with request.app.state.pool.connection(timeout=2) as conn:
            await conn.execute("select 1")
    except Exception as exc:
        log.warning("health check failed: %r", exc)
        raise HTTPException(status_code=503, detail="db unreachable") from exc
    return {"status": "ok", "db": True}
