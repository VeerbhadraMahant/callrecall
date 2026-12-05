"""Run scenarios through in-process search() and report retrieval (and optional answer) metrics."""

import json
import subprocess
import time
import zlib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from callrecall.eval import metrics
from callrecall.retrieval.search import Stages, search

MODES = {
    "hybrid": Stages(),
    "keyword": Stages(dense=False, fusion=False),
    "dense": Stages(keyword=False, fusion=False),
    "rerank": Stages(rerank=True),
}
ANSWER_KEYS = ("cited_valid", "supported", "correct", "abstained_correctly")
ANSWER_HITS = 5


def turn_seed(noise_seed: int, turn_id: str) -> int:
    return zlib.crc32(f"{noise_seed}:{turn_id}".encode())


def load_transcripts(path: str | Path) -> dict[str, str]:
    with open(path, encoding="utf-8") as fh:
        return {r["id"]: r["transcript"] for r in map(json.loads, filter(str.strip, fh))}


def _latency(ms: list[float]) -> dict:
    return {"median": float(np.median(ms)), "p95": float(np.percentile(ms, 95))} if ms else {}


def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], check=False, capture_output=True,
                           text=True, timeout=5)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


async def run_eval(pool, scenarios: list[dict], *, mode: str, field: str, embedder=None,
                   reranker=None, settings=None, transform=None, transcripts: dict | None = None,
                   answers=None, config_extra: dict | None = None) -> dict:
    """transform(text, turn_id) -> text applies noise to the chosen field; transcripts (turn_id ->
    text) replace the question outright and are never transformed. answers is an optional
    (answer_question, score_answer) pair."""
    stages = MODES[mode]
    turns = [(s, t, i) for s in scenarios for i, t in enumerate(s["turns"])]
    if transcripts is not None:
        missing = [t["turn_id"] for _, t, _ in turns if t["turn_id"] not in transcripts]
        if missing:
            raise ValueError(f"transcripts missing {len(missing)} turn ids: {', '.join(missing)}")
        queries = [transcripts[t["turn_id"]] for _, t, _ in turns]
    else:
        queries = [(transform(t[field], t["turn_id"]) if transform else t[field])
                   for _, t, _ in turns]
    qvecs = [None] * len(queries)
    embed_ms = 0.0
    if stages.dense:
        t0 = time.perf_counter()
        qvecs = list(embedder.embed_queries(queries))  # one batch for every query
        embed_ms = (time.perf_counter() - t0) * 1000
    if stages.rerank and hasattr(reranker, "load"):
        reranker.load()

    rows, search_ms, answer_ms = [], [], []
    for (s, t, i), q, qv in zip(turns, queries, qvecs, strict=True):
        t0 = time.perf_counter()
        hits = await search(pool, q, qvec=qv, stages=stages, k=max(metrics.KS), reranker=reranker,
                            settings=settings)
        ms = (time.perf_counter() - t0) * 1000
        search_ms.append(ms)
        rank = metrics.gold_rank(hits, t["gold"])
        row = {"turn_id": t["turn_id"], "query": q, "type": t["type"], "kind": s["kind"],
               "position": "first" if i == 0 else "followup", "gold_rank": rank,
               "top5": [[h["source_path"], (h["metadata"] or {}).get("section")]
                        for h in hits[:5]], "latency_ms": ms}
        if answers:
            answer_fn, score_fn = answers
            top = hits[:ANSWER_HITS]
            res = await answer_fn(q, top)
            row["answer"] = {"text": res.get("text"), "citations": res.get("citations"),
                             "abstained": res.get("abstained"), "latency_ms": res.get("latency_ms"),
                             **score_fn(res, top, t["answer"],
                                        rank is not None and rank <= ANSWER_HITS)}
            if res.get("latency_ms") is not None:
                answer_ms.append(res["latency_ms"])
        rows.append(row)

    agg = metrics.aggregates(rows)
    agg["latency_ms"] = _latency(search_ms) | {"embed_batch_total": embed_ms}
    if answers:
        ans = {"n": len(rows)}
        for key in ANSWER_KEYS:
            vals = [r["answer"][key] for r in rows if r["answer"].get(key) is not None]
            ans[key] = sum(vals) / len(vals) if vals else None
        ans["latency_ms"] = _latency(answer_ms)
        agg["answers"] = ans
    s = settings
    config = {"mode": mode, "field": field, "k_values": list(metrics.KS),
              "git_commit": _git_commit(), "timestamp": datetime.now(UTC).isoformat(),
              "models": {"embed": getattr(s, "embed_model", None),
                         "rerank": getattr(s, "rerank_model", None),
                         "answer": getattr(s, "answer_model", None) if answers else None},
              **(config_extra or {})}
    return {"config": config, "aggregates": agg, "turns": rows}
