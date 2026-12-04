from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import AwareDatetime, BaseModel, Field

from callrecall import memory as mem

router = APIRouter(prefix="/patients/{patient_id}/memory", tags=["memory"])

Key = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
Text = Annotated[str, Field(min_length=1, max_length=2000)]


class RememberIn(BaseModel):
    key: Key
    value: Text
    source: Text = "manual"
    actor: Text = "system"
    expires_at: AwareDatetime | None = None


class CorrectIn(BaseModel):
    value: Text
    reason: Text
    source: Text = "manual"
    actor: Text = "system"
    expires_at: AwareDatetime | None = None


class RetractIn(BaseModel):
    reason: Text
    actor: Text = "system"


def _pool(request: Request):
    return request.app.state.pool


async def _guard(coro):
    try:
        return await coro
    except mem.EntryNotFound as exc:
        raise HTTPException(status_code=404, detail="memory entry not found") from exc
    except mem.EntryEnded as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("")
async def get_active(
    patient_id: str, request: Request,
    keys: Annotated[list[Key] | None, Query()] = None,
    as_of: AwareDatetime | None = None,
):
    return await mem.active(_pool(request), patient_id, keys=keys, as_of=as_of)


@router.post("", status_code=201)
async def post_remember(patient_id: str, body: RememberIn, request: Request):
    return await mem.remember(_pool(request), patient_id, **body.model_dump())


@router.get("/history")
async def get_history(patient_id: str, key: Key, request: Request):
    return await mem.history(_pool(request), patient_id, key)


@router.post("/{entry_id}/correct", status_code=201)
async def post_correct(patient_id: str, entry_id: int, body: CorrectIn, request: Request):
    return await _guard(mem.correct(_pool(request), patient_id, entry_id, **body.model_dump()))


@router.post("/{entry_id}/retract")
async def post_retract(patient_id: str, entry_id: int, body: RetractIn, request: Request):
    return await _guard(mem.retract(_pool(request), patient_id, entry_id, **body.model_dump()))
