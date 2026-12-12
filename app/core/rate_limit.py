"""Simple in-memory rate limits for the public demo.

Limits apply per browser session AND per client IP (clearing cookies doesn't reset
them), plus daily caps shared by all visitors. They are kept per server instance
(Vercel may run a few), which stops casual abuse of the shared Gemini quota;
a Gemini budget cap is the real backstop.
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

    def _wait(self, key: str, limit: int, window: float, now: float) -> float | None:
        """Seconds until `key` is under its limit again, or None if a hit is allowed now."""
        hits = self._hits[key]
        while hits and now - hits[0] >= window:
            hits.popleft()
        return window - (now - hits[0]) if len(hits) >= limit else None

    def hit_all(self, rules: list[tuple[str, int, float, str]]) -> tuple[float, str] | None:
        """Check every (key, limit, window, message) rule; record a hit on all only if all pass.

        Returns (seconds_to_wait, message) for the first rule that blocks. Nothing is recorded
        for a blocked request, so one visitor's rejected requests never use up a shared cap.
        """
        with self._lock:
            now = self.clock()
            active = [r for r in rules if r[1] > 0]  # a limit of 0 disables that rule
            for key, limit, window, message in active:
                wait = self._wait(key, limit, window, now)
                if wait is not None:
                    return wait, message
            for key, _, _, _ in active:
                self._hits[key].append(now)
            return None

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = SlidingWindow()


def client_ip(request: Request) -> str:
    """Visitor IP. Vercel puts the real client address in x-real-ip / x-forwarded-for."""
    forwarded = request.headers.get("x-real-ip") or request.headers.get("x-forwarded-for", "").split(",")[0]
    return forwarded.strip() or (request.client.host if request.client else "unknown")


def _wait_text(seconds: float) -> str:
    minutes = max(1, round(seconds / 60))
    return f"{minutes} minute{'s' if minutes != 1 else ''}"


def _enforce(rules: list[tuple[str, int, float, str]]) -> None:
    blocked = limiter.hit_all(rules)
    if blocked:
        wait, message = blocked
        raise HTTPException(429, f"{message} Try again in {_wait_text(wait)}.", headers={"Retry-After": str(int(wait) + 1)})


def limit_ask(request: Request) -> None:
    """FastAPI dependency: per-visitor and per-IP hourly limits + a shared daily cap on questions."""
    if not settings.multi_user:
        return
    personal = "You've asked a lot of questions."
    _enforce([
        # Personal limits first: a blocked visitor must not use up the shared cap
        (f"ask:s:{session_id(request)}", settings.ask_limit_per_hour, HOUR, personal),
        (f"ask:ip:{client_ip(request)}", settings.ask_limit_per_hour, HOUR, personal),
        ("ask:all", settings.daily_ask_limit, DAY, "The demo has reached today's question limit."),
    ])


def limit_upload(request: Request) -> None:
    """FastAPI dependency: per-visitor and per-IP hourly limits + a shared daily cap on uploads."""
    if not settings.multi_user:
        return
    _enforce([
        (f"upload:s:{session_id(request)}", settings.upload_limit_per_hour, HOUR, "Upload limit reached."),
        (f"upload:ip:{client_ip(request)}", settings.upload_limit_per_hour, HOUR, "Upload limit reached."),
        ("upload:all", settings.daily_upload_limit, DAY, "The demo has reached today's upload limit."),
    ])
