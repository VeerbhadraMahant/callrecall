import logging
import time
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from callrecall.answer import LLMUnavailable, answer_question
from callrecall.api.retrieve import RetrieveRequest
from callrecall.config import Settings
from callrecall.memory.store import context_block
from callrecall.retrieval.batcher import BatcherBusy, BatcherClosed, BatcherTimeout

router = APIRouter()
log = logging.getLogger(__name__)


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=50)
    mode: Literal["hybrid", "keyword", "dense"] = "hybrid"
    rerank: bool = False
    patient_id: str | None = None


@router.post("/answer")
async def answer(req: AnswerRequest, request: Request):
    svc = request.app.state.retrieval
    rreq = RetrieveRequest(query=req.query, k=req.k, mode=req.mode, rerank=req.rerank)
    if svc.warming(rreq):
        raise HTTPException(503, "warming up", headers={"Retry-After": "2"})
    t0 = time.perf_counter()
    try:
        hits, _ = await svc.retrieve(rreq)
    except (BatcherBusy, BatcherTimeout, BatcherClosed) as exc:
        log.warning("retrieval shed: %r", exc)
        raise HTTPException(503, "retrieval busy, retry shortly",
                            headers={"Retry-After": "1"}) from exc
    except Exception as exc:
        log.exception("retrieval failed")
        raise HTTPException(503, "retrieval unavailable") from exc
    retrieval_ms = (time.perf_counter() - t0) * 1000
    memory = ""
    if req.patient_id:
        memory = await context_block(request.app.state.pool, req.patient_id)
    state = request.app.state
    try:
        res = await answer_question(
            req.query, hits, memory, settings=getattr(state, "answer_settings", None) or Settings(),
            client=getattr(state, "answer_client", None))
    except LLMUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    return {
        "answer": res["text"],
        "citations": [{"n": n, "chunk_id": hits[n - 1]["chunk_id"],
                       "source_path": hits[n - 1]["source_path"],
                       "section": (hits[n - 1].get("metadata") or {}).get("section")}
                      for n in res["citations"]],
        "memory_citations": res["memory_citations"], "abstained": res["abstained"],
        "retrieval_ms": retrieval_ms, "llm_ms": res["latency_ms"], "model": res["model"],
    }
