"""Pure retrieval metrics. A hit is relevant when it matches the gold source_path and section."""

KS = (1, 3, 5, 10)
GATED = ("recall@1", "recall@3", "recall@5", "recall@10", "mrr@10")


def is_relevant(hit: dict, gold: dict) -> bool:
    return (hit["source_path"] == gold["source_path"]
            and (hit.get("metadata") or {}).get("section") == gold["section"])


def gold_rank(hits: list[dict], gold: dict) -> int | None:
    """1-based rank of the first relevant hit, or None."""
    return next((i for i, h in enumerate(hits, start=1) if is_relevant(h, gold)), None)


def recall_at(rank: int | None, k: int) -> float:
    return 1.0 if rank is not None and rank <= k else 0.0


def rr_at(rank: int | None, k: int = 10) -> float:
    return 1.0 / rank if rank is not None and rank <= k else 0.0


def aggregate(ranks: list[int | None]) -> dict:
    n = len(ranks)
    out = {"n": n}
    for k in KS:
        out[f"recall@{k}"] = sum(recall_at(r, k) for r in ranks) / n if n else None
    out["mrr@10"] = sum(rr_at(r) for r in ranks) / n if n else None
    return out


def aggregates(rows: list[dict]) -> dict:
    """rows need gold_rank, type, kind and position ('first' or 'followup')."""
    def group(key):
        keys = sorted({r[key] for r in rows})
        return {k: aggregate([r["gold_rank"] for r in rows if r[key] == k]) for k in keys}

    return {"overall": aggregate([r["gold_rank"] for r in rows]), "by_type": group("type"),
            "by_kind": group("kind"), "by_position": group("position")}
