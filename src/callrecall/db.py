from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool

from callrecall.config import Settings


async def _configure(conn) -> None:
    await register_vector_async(conn)


async def create_pool(database_url: str | None = None) -> AsyncConnectionPool:
    s = Settings()
    pool = AsyncConnectionPool(
        database_url or s.database_url,
        min_size=s.pool_min_size,
        max_size=s.pool_max_size,
        timeout=s.pool_timeout,
        configure=_configure,
        # no check=: it adds a ping per checkout; the pool discards a connection returned broken
        open=False,
    )
    # wait=False: the app starts even when the DB is down or not yet migrated
    await pool.open(wait=False)
    return pool
