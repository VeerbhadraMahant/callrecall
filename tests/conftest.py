import asyncio
import sys


def pytest_asyncio_loop_factories(config, item):
    # psycopg async cannot run on the Windows Proactor loop
    factory = asyncio.SelectorEventLoop if sys.platform == "win32" else asyncio.new_event_loop
    return {"default": factory}
