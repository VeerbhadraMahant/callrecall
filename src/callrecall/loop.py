import asyncio
import sys

from uvicorn.loops.auto import auto_loop_factory


def loop_factory() -> asyncio.AbstractEventLoop:
    """Zero-arg loop factory: uvicorn calls a custom `loop` path directly, with no arguments."""
    # psycopg async cannot run on the Windows Proactor loop; keep uvloop on Linux.
    if sys.platform == "win32":
        return asyncio.SelectorEventLoop()
    return auto_loop_factory()()
