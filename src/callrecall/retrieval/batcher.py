import asyncio

import numpy as np

from callrecall.retrieval.embed import Embedder


class QueryBatcher:
    """Gathers concurrent query embeddings into one model call run in a worker thread."""

    def __init__(self, embedder: Embedder, max_size: int = 64, max_wait_ms: float = 3.0):
        self.embedder = embedder
        self.max_size = max_size
        self.max_wait = max_wait_ms / 1000
        self.batches = 0
        self.requests = 0
        self.max_batch_seen = 0
        self._queue: asyncio.Queue | None = None
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        if self._task is None:
            self._queue = asyncio.Queue()
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def close(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def embed(self, text: str) -> np.ndarray:
        self.start()
        fut = asyncio.get_running_loop().create_future()
        self._queue.put_nowait((text, fut))
        return await fut

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch = [await self._queue.get()]
            deadline = loop.time() + self.max_wait
            while len(batch) < self.max_size:
                try:
                    batch.append(await asyncio.wait_for(
                        self._queue.get(), max(deadline - loop.time(), 0)))
                except TimeoutError:
                    break
            batch = [b for b in batch if not b[1].done()]  # skip callers that gave up
            if not batch:
                continue
            self.batches += 1
            self.requests += len(batch)
            self.max_batch_seen = max(self.max_batch_seen, len(batch))
            try:
                vecs = await asyncio.to_thread(self.embedder.embed_queries, [t for t, _ in batch])
            except Exception as exc:  # noqa: BLE001  fan out to all callers, keep worker alive
                for _, fut in batch:
                    if not fut.done():
                        fut.set_exception(exc)
                continue
            for (_, fut), v in zip(batch, vecs, strict=True):
                if not fut.done():
                    fut.set_result(v)
