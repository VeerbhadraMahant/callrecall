import asyncio
import sys

import pytest


@pytest.fixture(scope="session")
def event_loop_policy():
    # psycopg async cannot run on the Windows Proactor loop
    if sys.platform == "win32":
        return asyncio.WindowsSelectorEventLoopPolicy()
    return asyncio.DefaultEventLoopPolicy()
