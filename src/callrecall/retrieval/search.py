import asyncio
from concurrent.futures import Executor
from contextlib import nullcontext
from dataclasses import dataclass

from callrecall.config import Settings
from callrecall.retrieval.embed import Reranker

_KW_QUERY = {
    "and": "plainto_tsquery('english', %s)",
    # OR over the lexemes plainto_tsquery produces; the bare ::tsquery cast does not stem them
    # a second time. An empty query matches nothing.
    "or": "replace(plainto_tsquery('english', %s)::text, ' & ', ' | ')::tsquery",
}

# Rank ids first and join for detail after the limit, so wide rows are never carried.
_DETAIL = """
select c.id, top.score, c.document_id, d.source_path, d.title, d.doc_type, c.ord,
       (d.metadata - 'content_sha256') || c.metadata as metadata, c.text
from top join chunks c on c.id = top.id join documents d on d.id = c.document_id
order by top.score desc, c.id
"""

KEYWORD_SQL = {
    op: f"""
with q as (select {expr} as q),
top as (
    select c.id, ts_rank_cd(c.tsv, q.q) as score
    from chunks c, q
    where c.tsv @@ q.q
    order by score desc, c.id
    limit %s
)
{_DETAIL}"""
    for op, expr in _KW_QUERY.items()
}

DENSE_SQL = """
with top as (
    select id, 1 - (embedding <=> %s) as score
    from chunks
    where embedding is not null
    order by embedding <=> %s
    limit %s
)"""+_DETAIL


@dataclass(frozen=True)
class Stages:
    """Per-stage switches for ablations. fusion=False needs exactly one candidate stage on."""

    keyword: bool = True
    dense: bool = True
    fusion: bool = True
    rerank: bool = False


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion over ranked id lists (best first); returns (id, score) best first."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])  # stable: ties keep first-seen order


_fallback: Settings | None = None


def _fallback_settings() -> Settings:
    global _fallback
    if _fallback is None:
        _fallback = Settings()
    return _fallback


async def _fetch_candidates(pool, query, qvec, stages, n, ef_search, keyword_op, pipeline):
    """One connection, one transaction; pipelined it is at most 2 round trips."""
    async with (pool.connection() as conn, conn.pipeline() if pipeline else nullcontext(),
                conn.transaction()):
        if stages.dense:
            # Transaction-local, so pooled connections never leak it. Must be >= n or the
            # HNSW scan returns fewer than n rows.
            await conn.execute(
                "select set_config('hnsw.ef_search', %s, true)", (str(max(ef_search, n)),))
        kw = await conn.execute(KEYWORD_SQL[keyword_op], (query, n)) if stages.keyword else None
        dn = await conn.execute(DENSE_SQL, (qvec, qvec, n)) if stages.dense else None
        return (await kw.fetchall() if kw else []), (await dn.fetchall() if dn else [])


async def search(
    pool,
    query: str,
    *,
    qvec=None,
    stages: Stages = Stages(),
    k: int = 5,
    n: int | None = None,
    m: int | None = None,
    ef_search: int | None = None,
    rrf_k: int = 60,
    keyword_op: str | None = None,
    pipeline: bool | None = None,
    reranker: Reranker | None = None,
    rerank_executor: Executor | None = None,
    settings: Settings | None = None,
) -> list[dict]:
    """n, m, ef_search, keyword_op and pipeline default to `settings` (else a module-level
    Settings, created on first use); every one is a per-call override. The effective ef_search
    is raised to n when lower."""
    d = settings or _fallback_settings()
    n = d.candidates_n if n is None else n
    m = d.rerank_m if m is None else m
    ef_search = d.ef_search if ef_search is None else ef_search
    keyword_op = keyword_op or d.keyword_op
    pipeline = d.search_pipeline if pipeline is None else pipeline
    if not 1 <= n <= 1000:
        raise ValueError("n must be between 1 and 1000")
    if m < 1:
        raise ValueError("m must be >= 1")
    if not 1 <= ef_search <= 1000:  # pgvector caps hnsw.ef_search at 1000
        raise ValueError("ef_search must be between 1 and 1000")
    if k < 1:
        raise ValueError("k must be >= 1")
    if keyword_op not in KEYWORD_SQL:
        raise ValueError("keyword_op must be 'or' or 'and'")
    if not (stages.keyword or stages.dense):
        raise ValueError("at least one of keyword/dense must be enabled")
    if stages.dense and qvec is None:
        raise ValueError("dense stage needs a query vector")
    if stages.rerank and reranker is None:
        raise ValueError("rerank stage needs a reranker")
    if stages.keyword and stages.dense and not stages.fusion:
        raise ValueError("fusion=False is only defined when a single stage is enabled")

    kw_rows, dn_rows = await _fetch_candidates(
        pool, query, qvec, stages, n, ef_search, keyword_op, pipeline)
    rows = {r[0]: r for r in dn_rows} | {r[0]: r for r in kw_rows}
    kw_run = [(r[0], float(r[1])) for r in kw_rows]
    dn_run = [(r[0], float(r[1])) for r in dn_rows]
    kw_rank = {cid: i for i, (cid, _) in enumerate(kw_run, start=1)}
    dn_rank = {cid: i for i, (cid, _) in enumerate(dn_run, start=1)}
    kw_score, dn_score = dict(kw_run), dict(dn_run)

    rrf_score: dict[int, float] = {}
    if stages.fusion:
        fused = rrf([[c for c, _ in kw_run], [c for c, _ in dn_run]], rrf_k)
        rrf_score = dict(fused)
        order = [c for c, _ in fused]
    else:
        order = [c for c, _ in (kw_run or dn_run)]

    keep = max(k, m) if stages.rerank else k
    order = order[:keep]
    if not order:
        return []

    results = []
    for cid in order:
        r = rows[cid]
        results.append({
            "chunk_id": cid, "document_id": r[2], "source_path": r[3], "title": r[4],
            "doc_type": r[5], "ord": r[6], "metadata": r[7], "text": r[8],
            "keyword_rank": kw_rank.get(cid), "keyword_score": kw_score.get(cid),
            "dense_rank": dn_rank.get(cid), "dense_score": dn_score.get(cid),
            "rrf_score": rrf_score.get(cid),
            "rerank_rank": None, "rerank_score": None,
        })

    if stages.rerank:
        scores = await asyncio.get_running_loop().run_in_executor(
            rerank_executor, reranker.score, query, [r["text"] for r in results])
        for r, s in zip(results, scores, strict=True):
            r["rerank_score"] = s
        results.sort(key=lambda r: -r["rerank_score"])
        for i, r in enumerate(results, start=1):
            r["rerank_rank"] = i

    for r in results:
        r["score"] = next(
            v for v in (r["rerank_score"], r["rrf_score"], r["keyword_score"], r["dense_score"])
            if v is not None
        )
    return results[:k]
