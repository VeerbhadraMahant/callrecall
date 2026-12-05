"""Run scenarios through in-process search() and report retrieval (and optional answer) metrics."""

import json
import subprocess
import time
import warnings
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

# Query fixes, applied in the order given after noise/transcripts and before search. Each entry
# is "module:factory"; factory(settings) returns `async fix(query, history) -> query`, where
# history is the earlier turns' final (already fixed) queries in the same call, oldest first.
FIXES = {
    "carryover": "callrecall.retrieval.rewrite:carryover_fix",
    "llm-rewrite": "callrecall.retrieval.rewrite:llm_fix",
    "phonetic": "callrecall.retrieval.correct:phonetic_fix",
    "fuzzy": "callrecall.retrieval.correct:fuzzy_fix",
}


def load_fixes(names: list[str], settings) -> list:
    import importlib

    out = []
    for name in names:
        mod, func = FIXES[name].split(":")
        out.append(getattr(importlib.import_module(mod), func)(settings))
    return out


def turn_seed(noise_seed: int, turn_id: str) -> int:
    return zlib.crc32(f"{noise_seed}:{turn_id}".encode())


def load_transcripts(path: str | Path) -> dict[str, str]:
    with open(path, encoding="utf-8") as fh:
        return {r["id"]: r["transcript"] for r in map(json.loads, filter(str.strip, fh))}


def _stats(ms: list[float]) -> dict:
    return {"median": float(np.median(ms)), "p95": float(np.percentile(ms, 95))} if ms else {}


def _mean(vals: list) -> dict:
    return {"mean": sum(vals) / len(vals) if vals else None, "n": len(vals)}


def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], check=False, capture_output=True,
                           text=True, timeout=5)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _answer_aggregates(rows: list[dict], answer_ms: list[float]) -> dict:
    answered = [r for r in rows if not r["answer"].get("abstained")]
    out = {"n": len(rows), "n_answered": len(answered), "n_abstained": len(rows) - len(answered),
           "metrics": {k: _mean([r["answer"][k] for r in rows if r["answer"].get(k) is not None])
                       for k in ANSWER_KEYS},
           "correct_answered": _mean([r["answer"]["correct"] for r in answered
                                      if r["answer"].get("correct") is not None]),
           "cited_gold": _mean([r["answer"]["cited_gold"] for r in answered
                                if r["answer"].get("cited_gold") is not None]),
           "latency_ms": _stats(answer_ms)}
    return out


async def run_eval(pool, scenarios: list[dict], *, mode: str, field: str, embedder=None,
                   reranker=None, settings=None, transform=None, transcripts: dict | None = None,
                   answers=None, fixes: list | None = None,
                   config_extra: dict | None = None) -> dict:
    """transform(text, turn_id) -> text applies noise to the chosen field; transcripts (turn_id ->
    text) replace the question outright and are never transformed. fixes (see FIXES) then run in
    order on each query; their time is fix_ms and counts in total_ms. answers is an optional
    (answer_question, score_answer) pair; score_answer also gets gold=<golds list>."""
    stages = MODES[mode]
    turns = [(s, t, i) for s in scenarios for i, t in enumerate(s["turns"])]
    if transcripts is not None:
        ids = {t["turn_id"] for _, t, _ in turns}
        missing = [t["turn_id"] for _, t, _ in turns if t["turn_id"] not in transcripts]
        if missing:
            raise ValueError(f"transcripts missing {len(missing)} turn ids: {', '.join(missing)}")
        extra = sorted(set(transcripts) - ids)
        if extra:
            warnings.warn(f"{len(extra)} transcript ids match no turn: {', '.join(extra[:10])}",
                          stacklevel=2)
        queries = [transcripts[t["turn_id"]] for _, t, _ in turns]
        field = "transcript"
    else:
        extra = []
        queries = [(transform(t[field], t["turn_id"]) if transform else t[field])
                   for _, t, _ in turns]

    t0 = time.perf_counter()  # model load and first-call cost, kept out of the timed loop
    if stages.dense:
        embedder.embed_queries(["warm up"])
    if stages.rerank:
        if hasattr(reranker, "load"):
            reranker.load()
        reranker.score("warm up", ["warm up"])
    model_load_s = time.perf_counter() - t0
    embed_batch_ms = 0.0
    if stages.dense:  # throughput figure only; the timed loop embeds one query at a time
        t0 = time.perf_counter()
        embedder.embed_queries(queries)
        embed_batch_ms = (time.perf_counter() - t0) * 1000

    rows, embed_ms, search_ms, total_ms, answer_ms, fix_ms = [], [], [], [], [], []
    history: list[str] = []
    for (s, t, i), q in zip(turns, queries, strict=True):
        if i == 0:
            history = []
        heard = q
        tf = time.perf_counter()
        for fix in fixes or []:
            q = await fix(q, list(history))
        history.append(q)
        t0 = time.perf_counter()
        fix_ms.append((t0 - tf) * 1000)
        qv = embedder.embed_queries([q])[0] if stages.dense else None
        t1 = time.perf_counter()
        hits = await search(pool, q, qvec=qv, stages=stages, k=max(metrics.KS), reranker=reranker,
                            settings=settings)
        t2 = time.perf_counter()
        embed_ms.append((t1 - t0) * 1000)
        search_ms.append((t2 - t1) * 1000)
        total_ms.append((t2 - tf) * 1000)
        rank = metrics.gold_rank(hits, t["golds"])
        row = {"turn_id": t["turn_id"], "query": q, "heard": heard, "type": t["type"],
               "kind": s["kind"],
               "lookalike": bool(s.get("lookalike")), "drug": t.get("drug"),
               "position": "first" if i == 0 else "followup", "gold_rank": rank,
               "top5": [[h["source_path"], (h["metadata"] or {}).get("section")]
                        for h in hits[:5]],
               "fix_ms": fix_ms[-1], "embed_ms": embed_ms[-1], "search_ms": search_ms[-1],
               "total_ms": total_ms[-1]}
        if answers:
            answer_fn, score_fn = answers
            top = hits[:ANSWER_HITS]
            res = await answer_fn(q, top)
            scores = score_fn(res, top, t["answer"], rank is not None and rank <= ANSWER_HITS,
                              gold=t["golds"])
            row["answer"] = {"text": res.get("text"), "citations": res.get("citations"),
                             "abstained": res.get("abstained"), "latency_ms": res.get("latency_ms"),
                             **scores}
            if res.get("latency_ms") is not None:
                answer_ms.append(res["latency_ms"])
        rows.append(row)

    agg = metrics.aggregates(rows)
    agg["latency"] = {"fix_ms": _stats(fix_ms), "embed_ms": _stats(embed_ms),
                      "search_ms": _stats(search_ms),
                      "total_ms": _stats(total_ms), "embed_batch_ms": embed_batch_ms,
                      "model_load_s": model_load_s}
    if answers:
        agg["answers"] = _answer_aggregates(rows, answer_ms)
    s = settings
    config = {"mode": mode, "field": field, "k_values": list(metrics.KS),
              "git_commit": _git_commit(), "timestamp": datetime.now(UTC).isoformat(),
              "extra_transcript_ids": len(extra),
              "models": {"embed": getattr(s, "embed_model", None),
                         "rerank": getattr(s, "rerank_model", None),
                         "answer": getattr(s, "answer_model", None) if answers else None},
              **(config_extra or {})}
    return {"config": config, "aggregates": agg, "turns": rows}
