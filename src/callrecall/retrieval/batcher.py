import asyncio
from concurrent.futures import Executor

import numpy as np

from callrecall.retrieval.embed import Embedder


class BatcherBusy(Exception):
    """The queue is full; the caller should back off and retry."""


class BatcherTimeout(Exception):
    """The caller waited longer than timeout_s for its embedding."""


class BatcherClosed(Exception):
    """The batcher was closed while the request was queued or running."""


class QueryBatcher:
    """Gathers concurrent query embeddings into one model call run in a worker thread."""

    def __init__(self, embedder: Embedder, max_size: int = 64, max_wait_ms: float = 3.0,
                 queue_max: int = 4096, timeout_s: float = 10.0, executor: Executor | None = None):
        self.embedder = embedder
        self.max_size = max_size
        self.max_wait = max_wait_ms / 1000
        self.queue_max = queue_max
        self.timeout_s = timeout_s
        self.executor = executor
        self.batches = 0
        self.requests = 0
        self.max_batch_seen = 0
        self._queue: asyncio.Queue | None = None
        self._task: asyncio.Task | None = None
        self._inflight: list = []
        self._closed = False

    def start(self) -> None:
        if self._queue is None:
            self._queue = asyncio.Queue(self.queue_max)
        if self._task is None or self._task.done():  # restart a dead or finished worker
            self._task = asyncio.get_running_loop().create_task(self._run())

    @staticmethod
    def _fail(batch, exc: Exception) -> None:
        for _, fut in batch:
            if not fut.done():
                fut.set_exception(exc)

    async def close(self) -> None:
        self._closed = True
        pending = list(self._inflight)  # read before cancel: the worker clears it on exit
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        while self._queue is not None and not self._queue.empty():
            pending.append(self._queue.get_nowait())
        self._fail(pending, BatcherClosed("batcher closed"))

    async def embed(self, text: str) -> np.ndarray:
        if self._closed:
            raise BatcherClosed("batcher closed")
        self.start()
        fut = asyncio.get_running_loop().create_future()
        try:
            self._queue.put_nowait((text, fut))
        except asyncio.QueueFull:
            raise BatcherBusy("embedding queue full") from None
        try:
            async with asyncio.timeout(self.timeout_s) as cm:  # scoped to our own wait only
                return await fut
        except TimeoutError:
            if not cm.expired():
                raise  # the embedder's own TimeoutError: a model error, not a queue timeout
            raise BatcherTimeout("embedding timed out") from None

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            batch = self._inflight = [await self._queue.get()]
            try:
                deadline = loop.time() + self.max_wait
                while len(batch) < self.max_size:
                    try:
                        batch.append(await asyncio.wait_for(
                            self._queue.get(), max(deadline - loop.time(), 0)))
                    except TimeoutError:
                        break
                batch[:] = [b for b in batch if not b[1].done()]  # skip callers that gave up
                if not batch:
                    continue
                self.batches += 1
                self.requests += len(batch)
                self.max_batch_seen = max(self.max_batch_seen, len(batch))
                vecs = await loop.run_in_executor(
                    self.executor, self.embedder.embed_queries, [t for t, _ in batch])
                if len(vecs) != len(batch):
                    raise RuntimeError(f"embedder returned {len(vecs)} rows for {len(batch)}")
                for (_, fut), v in zip(batch, vecs, strict=True):
                    if not fut.done():
                        fut.set_result(v)
            except Exception as exc:  # noqa: BLE001  fan out to all callers, keep worker alive
                self._fail(batch, exc)
            finally:
                self._inflight = []
