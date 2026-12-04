import httpx
import pytest_asyncio

from callrecall.api.app import app


@pytest_asyncio.fixture
async def client(pool):
    app.state.pool = pool
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        yield c


async def test_api_flow(client, pid):
    base = f"/patients/{pid}/memory"
    r = await client.post(base, json={"key": "medication", "value": "metformin", "source": "call-1"})
    assert r.status_code == 201
    mid = r.json()["id"]
    r = await client.post(f"{base}/{mid}/correct", json={"value": "metformin 1000mg", "reason": "dose"})
    assert r.status_code == 201
    new = r.json()
    # superseded entry is gone from active, present in history
    got = (await client.get(base, params={"keys": ["medication"]})).json()
    assert [e["id"] for e in got] == [new["id"]]
    hist = (await client.get(f"{base}/history", params={"key": "medication"})).json()
    assert [e["id"] for e in hist] == [mid, new["id"]]
    assert (await client.post(f"{base}/{mid}/retract", json={"reason": "x"})).status_code == 409
    r = await client.post(f"{base}/{new['id']}/retract", json={"reason": "stopped"})
    assert r.status_code == 200 and r.json()["end_kind"] == "retracted"
    assert (await client.get(base)).json() == []
    old = "2000-01-01T00:00:00Z"
    assert (await client.get(base, params={"as_of": old})).json() == []


async def test_api_validation(client, pid):
    base = f"/patients/{pid}/memory"
    assert (await client.post(base, json={"key": "Bad Key", "value": "v"})).status_code == 422
    assert (await client.post(base, json={"key": "allergy", "value": ""})).status_code == 422
    assert (await client.post(f"{base}/1/retract", json={})).status_code == 422
    assert (await client.get(base, params={"as_of": "not-a-date"})).status_code == 422


async def test_api_cross_patient_404(client, pid):
    theirs = (await client.post(f"/patients/{pid}-other/memory",
                                json={"key": "allergy", "value": "latex"})).json()
    mine = f"/patients/{pid}/memory"
    r = await client.post(f"{mine}/{theirs['id']}/correct", json={"value": "x", "reason": "r"})
    assert r.status_code == 404
    assert (await client.post(f"{mine}/{theirs['id']}/retract", json={"reason": "r"})).status_code == 404
    assert (await client.get(mine)).json() == []
    assert (await client.get(f"{mine}/history", params={"key": "allergy"})).json() == []
    assert (await client.get(f"/patients/{pid}-other/memory")).json()[0]["id"] == theirs["id"]


async def test_health_unchanged(client):
    r = await client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "db": True}
