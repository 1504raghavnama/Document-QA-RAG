"""In-memory stand-in for upstash_vector.Index (offline tests).

Implements only what UpstashVectorStore uses, including the subset of Upstash's
filter language it generates: `field = 'v'`, `field IN ('a', 'b')` joined by AND.
"""

import math
import re
from dataclasses import dataclass, field

CLAUSE = re.compile(r"^(\w+) (=|IN) (.+)$")


@dataclass
class _Vector:
    id: str
    vector: list
    metadata: dict = field(default_factory=dict)
    score: float = 0.0


@dataclass
class _Range:
    vectors: list
    next_cursor: str


@dataclass
class _Info:
    vector_count: int
    dimension: int


def _matches(meta: dict, flt: str) -> bool:
    if not flt:
        return True
    for clause in flt.split(" AND "):
        name, op, value = CLAUSE.match(clause.strip()).groups()
        if op == "=":
            if str(meta.get(name)) != value.strip("'"):
                return False
        else:
            options = [v.strip().strip("'") for v in value.strip("()").split(",")]
            if str(meta.get(name)) not in options:
                return False
    return True


def _cos(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class FakeUpstashIndex:
    def __init__(self, dimension: int | None = None):
        self.data: dict[str, _Vector] = {}
        self.dimension = dimension
        self.requests = 0

    def upsert(self, vectors):
        self.requests += 1
        for vid, vec, meta in vectors:
            if self.dimension is None:
                self.dimension = len(vec)
            assert len(vec) == self.dimension, "dimension mismatch"
            self.data[vid] = _Vector(vid, list(vec), dict(meta))
        return "Success"

    def query(self, vector, top_k=10, include_metadata=False, filter="", **_):
        self.requests += 1
        hits = [
            _Vector(v.id, v.vector, v.metadata, score=(1 + _cos(vector, v.vector)) / 2)  # Upstash rescaling
            for v in self.data.values()
            if _matches(v.metadata, filter)
        ]
        return sorted(hits, key=lambda v: v.score, reverse=True)[:top_k]

    def fetch(self, ids, include_vectors=False, include_metadata=False, **_):
        self.requests += 1
        return [self.data.get(i) for i in ids]

    def delete(self, ids=None, **_):
        self.requests += 1
        for i in ids or []:
            self.data.pop(i, None)

    def range(self, cursor="", limit=1, include_metadata=False, prefix=None, **_):
        self.requests += 1
        keys = sorted(k for k in self.data if prefix is None or k.startswith(prefix))
        start = int(cursor or 0)
        page = keys[start : start + limit]
        nxt = str(start + limit) if start + limit < len(keys) else ""
        return _Range([self.data[k] for k in page], nxt)

    def info(self):
        self.requests += 1
        return _Info(vector_count=len(self.data), dimension=self.dimension or 0)
