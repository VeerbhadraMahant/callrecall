import asyncio
import sys

from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool

from callrecall.config import Settings

# psycopg async cannot run on the Windows default Proactor loop
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


async def _configure(conn) -> None:
    await register_vector_async(conn)


async def create_pool(database_url: str | None = None) -> AsyncConnectionPool:
    pool = AsyncConnectionPool(
        database_url or Settings().database_url, configure=_configure, open=False
    )
    await pool.open(wait=True)
    return pool
