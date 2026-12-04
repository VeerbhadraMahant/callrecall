import httpx

from callrecall.api.app import app
from callrecall.db import create_pool


async def test_health_ok(test_db_url):
    app.state.pool = await create_pool(test_db_url)
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            resp = await client.get("/health")
    finally:
        await app.state.pool.close()
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "db": True}
