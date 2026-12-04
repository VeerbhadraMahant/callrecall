import asyncio
from dataclasses import dataclass

from callrecall.retrieval.embed import Reranker

KEYWORD_SQL = """
select c.id, ts_rank_cd(c.tsv, q) as score
from chunks c, websearch_to_tsquery('english', %s) q
where c.tsv @@ q
order by score desc, c.id
limit %s
"""

DENSE_SQL = """
select id, 1 - (embedding <=> %s) as score
from chunks
order by embedding <=> %s
limit %s
"""

DETAIL_SQL = """
select c.id, c.document_id, d.source_path, d.title, d.doc_type, c.ord,
       d.metadata || c.metadata as metadata, c.text
from chunks c join documents d on d.id = c.document_id
where c.id = any(%s)
"""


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


async def _keyword(pool, query: str, n: int) -> list[tuple[int, float]]:
    async with pool.connection() as conn:
        cur = await conn.execute(KEYWORD_SQL, (query, n))
        return [(r[0], float(r[1])) for r in await cur.fetchall()]


async def _dense(pool, qvec, n: int, ef_search: int) -> list[tuple[int, float]]:
    async with pool.connection() as conn, conn.transaction():
        # SET LOCAL scopes ef_search to this transaction, so pooled connections never leak it.
        # It must be >= n or the HNSW scan returns fewer than n rows.
        await conn.execute("select set_config('hnsw.ef_search', %s, true)", (str(max(ef_search, n)),))
        cur = await conn.execute(DENSE_SQL, (qvec, qvec, n))
        return [(r[0], float(r[1])) for r in await cur.fetchall()]


async def search(
    pool,
    query: str,
    *,
    qvec=None,
    stages: Stages = Stages(),
    k: int = 5,
    n: int = 50,
    m: int = 20,
    ef_search: int = 64,
    rrf_k: int = 60,
    reranker: Reranker | None = None,
) -> list[dict]:
    if not (stages.keyword or stages.dense):
        raise ValueError("at least one of keyword/dense must be enabled")
    if stages.dense and qvec is None:
        raise ValueError("dense stage needs a query vector")
    if stages.rerank and reranker is None:
        raise ValueError("rerank stage needs a reranker")
    if stages.keyword and stages.dense and not stages.fusion:
        raise ValueError("fusion=False is only defined when a single stage is enabled")

    jobs = []
    if stages.keyword:
        jobs.append(_keyword(pool, query, n))
    if stages.dense:
        jobs.append(_dense(pool, qvec, n, ef_search))
    runs = await asyncio.gather(*jobs)  # keyword and dense run on separate connections
    kw_run = runs[0] if stages.keyword else []
    dn_run = runs[-1] if stages.dense else []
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

    async with pool.connection() as conn:
        cur = await conn.execute(DETAIL_SQL, (order,))
        rows = {r[0]: r for r in await cur.fetchall()}

    results = []
    for cid in order:
        r = rows[cid]
        results.append({
            "chunk_id": cid, "document_id": r[1], "source_path": r[2], "title": r[3],
            "doc_type": r[4], "ord": r[5], "metadata": r[6], "text": r[7],
            "keyword_rank": kw_rank.get(cid), "keyword_score": kw_score.get(cid),
            "dense_rank": dn_rank.get(cid), "dense_score": dn_score.get(cid),
            "rrf_score": rrf_score.get(cid),
            "rerank_rank": None, "rerank_score": None,
        })

    if stages.rerank:
        scores = await asyncio.to_thread(reranker.score, query, [r["text"] for r in results])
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
