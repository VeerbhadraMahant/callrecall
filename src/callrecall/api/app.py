import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from callrecall.api.memory import router as memory_router
from callrecall.db import create_pool

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pool = await create_pool()
    yield
    await app.state.pool.close()


app = FastAPI(title="CallRecall", lifespan=lifespan)
app.include_router(memory_router)


@app.get("/health")
async def health(request: Request):
    try:
        async with request.app.state.pool.connection(timeout=2) as conn:
            await conn.execute("select 1")
    except Exception as exc:
        log.warning("health check failed: %r", exc)
        raise HTTPException(status_code=503, detail="db unreachable") from exc
    return {"status": "ok", "db": True}
