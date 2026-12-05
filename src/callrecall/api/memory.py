from datetime import UTC, datetime
from typing import Annotated

import psycopg
from fastapi import APIRouter, HTTPException, Path, Query, Request
from pydantic import AfterValidator, AwareDatetime, BaseModel, Field

from callrecall import memory as mem

router = APIRouter(prefix="/patients/{patient_id}/memory", tags=["memory"])

Key = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
Text = Annotated[str, Field(min_length=1, max_length=2000)]
EntryId = Annotated[int, Path(ge=1, le=2**63 - 1)]  # bigint range


def _future(v: datetime) -> datetime:
    if v <= datetime.now(UTC):
        raise ValueError("expires_at must be in the future")
    return v


Future = Annotated[AwareDatetime, AfterValidator(_future)]


class RememberIn(BaseModel):
    key: Key
    value: Text
    source: Text = "manual"
    actor: Text = "system"
    expires_at: Future | None = None


class CorrectIn(BaseModel):
    value: Text
    reason: Text
    source: Text = "manual"
    actor: Text = "system"
    expires_at: Future | None = None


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
    except psycopg.errors.CheckViolation as exc:
        raise HTTPException(status_code=422, detail="value rejected by a database constraint") from exc
    except psycopg.errors.ForeignKeyViolation as exc:
        raise HTTPException(status_code=409, detail="conflicts with an existing entry") from exc


@router.get("")
async def get_active(
    patient_id: str, request: Request,
    keys: Annotated[list[Key] | None, Query()] = None,
    as_of: AwareDatetime | None = None,
):
    return await mem.active(_pool(request), patient_id, keys=keys, as_of=as_of)


@router.post("", status_code=201)
async def post_remember(patient_id: str, body: RememberIn, request: Request):
    return await _guard(mem.remember(_pool(request), patient_id, **body.model_dump()))


@router.get("/history")
async def get_history(patient_id: str, key: Key, request: Request):
    return await mem.history(_pool(request), patient_id, key)


@router.post("/{entry_id}/correct", status_code=201)
async def post_correct(patient_id: str, entry_id: EntryId, body: CorrectIn, request: Request):
    return await _guard(mem.correct(_pool(request), patient_id, entry_id, **body.model_dump()))


@router.post("/{entry_id}/retract")
async def post_retract(patient_id: str, entry_id: EntryId, body: RetractIn, request: Request):
    return await _guard(mem.retract(_pool(request), patient_id, entry_id, **body.model_dump()))
