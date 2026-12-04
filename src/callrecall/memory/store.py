"""Per-patient memory over the async pool. Every function takes patient_id; entry ids are only
ever resolved together with it, so another patient's entry looks like it does not exist."""

from datetime import datetime

from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

# A new value for these keys supersedes the current one; every other key is multi-valued.
SINGLE_VALUED_KEYS = frozenset({"insurance_plan", "callback_preference", "preferred_pharmacy"})

_COLS = (
    "id, patient_id, key, value, source, created_by, created_at, expires_at, "
    "ended_at, end_kind, end_reason, ended_by, superseded_by"
)
# Active at time %(at)s (null = now): created, not ended, not expired.
_ACTIVE = """
    created_at <= coalesce(%(at)s, now())
    and (ended_at is null or ended_at > coalesce(%(at)s, now()))
    and (expires_at is null or expires_at > coalesce(%(at)s, now()))
"""


class EntryNotFound(LookupError):
    """No such entry for this patient (including entries that belong to someone else)."""


class EntryEnded(ValueError):
    """The entry was already superseded or retracted."""


async def _insert(cur, patient_id, key, value, source, actor, expires_at) -> dict:
    await cur.execute(
        f"insert into memory_entries (patient_id, key, value, source, created_by, expires_at) "
        f"values (%s, %s, %s, %s, %s, %s) returning {_COLS}",
        (patient_id, key, value, source, actor, expires_at),
    )
    return await cur.fetchone()


async def _end(cur, entry_id, kind, reason, actor, superseded_by=None) -> None:
    await cur.execute(
        "update memory_entries set ended_at = now(), end_kind = %s, end_reason = %s, "
        "ended_by = %s, superseded_by = %s where id = %s",
        (kind, reason, actor, superseded_by, entry_id),
    )


async def _lock_entry(cur, patient_id: str, entry_id: int) -> dict:
    await cur.execute(
        f"select {_COLS} from memory_entries where id = %s and patient_id = %s for update",
        (entry_id, patient_id),
    )
    row = await cur.fetchone()
    if row is None:
        raise EntryNotFound(f"memory entry {entry_id} not found for patient")
    if row["ended_at"] is not None:
        raise EntryEnded(f"memory entry {entry_id} is already {row['end_kind']}")
    return row


async def remember(
    pool: AsyncConnectionPool, patient_id: str, key: str, value: str, *,
    source: str = "manual", actor: str = "system", expires_at: datetime | None = None,
) -> dict:
    """Add a fact. For a single-valued key the current entry is superseded by the new one."""
    async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        # serialises concurrent writers for the same patient and key
        await cur.execute(
            "select pg_advisory_xact_lock(hashtextextended(%s, 0))", (f"{patient_id}/{key}",)
        )
        old = None
        if key in SINGLE_VALUED_KEYS:
            await cur.execute(
                "select id from memory_entries "
                "where patient_id = %s and key = %s and ended_at is null for update",
                (patient_id, key),
            )
            old = await cur.fetchone()
        new = await _insert(cur, patient_id, key, value, source, actor, expires_at)
        if old:
            await _end(cur, old["id"], "superseded", f"replaced by {source}", actor, new["id"])
        return new


async def correct(
    pool: AsyncConnectionPool, patient_id: str, entry_id: int, value: str, *, reason: str,
    source: str = "manual", actor: str = "system", expires_at: datetime | None = None,
) -> dict:
    """Replace an entry's value with a new entry that supersedes it; return the new entry."""
    async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        old = await _lock_entry(cur, patient_id, entry_id)
        new = await _insert(cur, patient_id, old["key"], value, source, actor, expires_at)
        await _end(cur, entry_id, "superseded", reason, actor, new["id"])
        return new


async def retract(
    pool: AsyncConnectionPool, patient_id: str, entry_id: int, *, reason: str,
    actor: str = "system",
) -> dict:
    """Mark an entry wrong or no longer true. It stays in history."""
    async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await _lock_entry(cur, patient_id, entry_id)
        await _end(cur, entry_id, "retracted", reason, actor)
        await cur.execute(f"select {_COLS} from memory_entries where id = %s", (entry_id,))
        return await cur.fetchone()


async def active(
    pool: AsyncConnectionPool, patient_id: str, *, keys: list[str] | None = None,
    as_of: datetime | None = None,
) -> list[dict]:
    """Entries that are current (not superseded, retracted or expired) at as_of (default now)."""
    async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            f"select {_COLS} from memory_entries where patient_id = %(p)s and {_ACTIVE} "
            "and (%(keys)s::text[] is null or key = any(%(keys)s)) order by key, created_at, id",
            {"p": patient_id, "at": as_of, "keys": keys},
        )
        return await cur.fetchall()


async def history(pool: AsyncConnectionPool, patient_id: str, key: str) -> list[dict]:
    """Every entry ever recorded for this patient and key, oldest first, including ended ones."""
    async with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(
            f"select {_COLS} from memory_entries where patient_id = %s and key = %s "
            "order by created_at, id",
            (patient_id, key),
        )
        return await cur.fetchall()


async def context_block(
    pool: AsyncConnectionPool, patient_id: str, *, keys: list[str] | None = None,
    as_of: datetime | None = None,
) -> str:
    """Compact text of active memory; each line starts with [memory:<id>] for citation."""
    rows = await active(pool, patient_id, keys=keys, as_of=as_of)
    if not rows:
        return "Patient memory: none."
    lines = ["Patient memory (cite as [memory:<id>]):"]
    for r in rows:
        exp = f", expires {r['expires_at']:%Y-%m-%d}" if r["expires_at"] else ""
        lines.append(
            f"[memory:{r['id']}] {r['key']}: {r['value']} "
            f"(source {r['source']}, recorded {r['created_at']:%Y-%m-%d}{exp})"
        )
    return "\n".join(lines)
