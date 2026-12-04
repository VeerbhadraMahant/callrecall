from collections import OrderedDict
from copy import deepcopy


def normalize(query: str) -> str:
    return " ".join(query.lower().split())


class LRUCache:
    """In-process LRU; stores and returns deep copies. maxsize 0 disables it. Not invalidated on data change: restart or clear()."""

    def __init__(self, maxsize: int):
        self.maxsize = maxsize
        self.hits = 0
        self.misses = 0
        self._d: OrderedDict = OrderedDict()

    def get(self, key):
        if key in self._d:
            self._d.move_to_end(key)
            self.hits += 1
            return deepcopy(self._d[key])  # callers may mutate what they get back
        self.misses += 1
        return None

    def put(self, key, value) -> None:
        if self.maxsize <= 0:
            return
        self._d[key] = deepcopy(value)
        self._d.move_to_end(key)
        while len(self._d) > self.maxsize:
            self._d.popitem(last=False)

    def clear(self) -> None:
        self._d.clear()

    def stats(self) -> dict:
        return {"hits": self.hits, "misses": self.misses, "size": len(self._d),
                "maxsize": self.maxsize}
