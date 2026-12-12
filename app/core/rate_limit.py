"""Simple in-memory rate limits for the public demo.

Limits are per server instance (Vercel may run a few), which is enough to stop
casual abuse of the shared Gemini quota. A Gemini budget cap is the real backstop.
"""

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from app.core.config import settings
from app.core.session import session_id

HOUR = 3600
DAY = 86400


class SlidingWindow:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, key: str, limit: int, window: float) -> float | None:
        """Record a hit; return seconds to wait if over the limit (the hit is then not recorded)."""
        if limit <= 0:
            return None  # 0 disables the limit
        with self._lock:
            now = self.clock()
            hits = self._hits[key]
            while hits and now - hits[0] >= window:
                hits.popleft()
            if len(hits) >= limit:
                return window - (now - hits[0])
            hits.append(now)
            return None

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = SlidingWindow()


def _wait_text(seconds: float) -> str:
    minutes = max(1, round(seconds / 60))
    return f"{minutes} minute{'s' if minutes != 1 else ''}"


def _check(key: str, limit: int, window: float, message: str) -> None:
    wait = limiter.hit(key, limit, window)
    if wait is not None:
        raise HTTPException(429, f"{message} Try again in {_wait_text(wait)}.", headers={"Retry-After": str(int(wait) + 1)})


def limit_ask(request: Request) -> None:
    """FastAPI dependency: per-visitor hourly limit + a shared daily cap on questions."""
    if not settings.multi_user:
        return
    _check("ask:all", settings.daily_ask_limit, DAY, "The demo has reached today's question limit.")
    _check(f"ask:{session_id(request)}", settings.ask_limit_per_hour, HOUR, "You've asked a lot of questions.")


def limit_upload(request: Request) -> None:
    """FastAPI dependency: per-visitor hourly upload limit."""
    if not settings.multi_user:
        return
    _check(f"upload:{session_id(request)}", settings.upload_limit_per_hour, HOUR, "Upload limit reached.")
