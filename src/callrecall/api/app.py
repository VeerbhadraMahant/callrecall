from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from callrecall.db import create_pool


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pool = await create_pool()
    yield
    await app.state.pool.close()


app = FastAPI(title="CallRecall", lifespan=lifespan)


@app.get("/health")
async def health():
    try:
        async with app.state.pool.connection() as conn:
            await conn.execute("select 1")
    except Exception as exc:
        raise HTTPException(status_code=503, detail="db unreachable") from exc
    return {"status": "ok", "db": True}
