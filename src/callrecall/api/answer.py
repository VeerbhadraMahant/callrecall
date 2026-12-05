import logging
import time
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from callrecall.answer import LLMUnavailable, answer_question
from callrecall.api.retrieve import RetrieveRequest
from callrecall.memory.store import context_block
from callrecall.retrieval.batcher import BatcherBusy, BatcherClosed, BatcherTimeout

router = APIRouter()
log = logging.getLogger(__name__)


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=8)  # more sources would overflow the LLM context
    mode: Literal["hybrid", "keyword", "dense"] = "hybrid"
    rerank: bool = False
    patient_id: str | None = Field(default=None, max_length=64)


@router.post("/answer")
async def answer(req: AnswerRequest, request: Request):
    svc = request.app.state.retrieval
    rreq = RetrieveRequest(query=req.query, k=req.k, mode=req.mode, rerank=req.rerank)
    if svc.warming(rreq):
        raise HTTPException(503, "warming up", headers={"Retry-After": "2"})
    t0 = time.perf_counter()
    try:
        hits, _ = await svc.retrieve(rreq)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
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
        try:
            memory = await context_block(request.app.state.pool, req.patient_id)
        except Exception as exc:
            log.exception("memory lookup failed")
            raise HTTPException(503, "patient memory unavailable") from exc
    state = request.app.state
    try:
        res = await answer_question(req.query, hits, memory, settings=state.answer_settings,
                                    client=state.answer_client)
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
        "sources_dropped": res.get("sources_dropped", 0),
    }
