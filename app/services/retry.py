"""Retry helper for temporary Gemini failures (overload, rate limits, network blips)."""

import logging
import random
import re
import time
from typing import Callable, TypeVar

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)
T = TypeVar("T")

# 429 = rate limited, 5xx = server busy/unavailable: worth trying again
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


# Gemini says how long to wait, e.g. "retryDelay': '35s'" or "Please retry in 35.59s"
RETRY_HINT = re.compile(r"(?:retryDelay['\"]?\s*:\s*['\"]|retry in )(\d+(?:\.\d+)?)s", re.IGNORECASE)


def server_retry_delay(exc: Exception) -> float | None:
    """Seconds the API asked us to wait, if the error says so."""
    # The message can contain the hint twice (rounded and exact); take the longest
    hints = [float(v) for v in RETRY_HINT.findall(str(exc))]
    return max(hints) if hints else None


def is_retryable(exc: Exception) -> bool:
    """True for errors that usually go away if you wait (not bad keys or bad requests)."""
    if getattr(exc, "code", None) in RETRYABLE_STATUS:
        return True
    return isinstance(exc, (httpx.TimeoutException, httpx.NetworkError))


def call_with_retry(
    func: Callable[[], T],
    max_retries: int | None = None,
    base_delay: float | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run func; on a retryable error wait 2s, 4s, 8s... (plus jitter) and try again.

    Non-retryable errors, and the last failure, are raised unchanged.
    """
    retries = settings.gemini_max_retries if max_retries is None else max_retries
    delay = settings.gemini_retry_base_delay if base_delay is None else base_delay

    for attempt in range(retries + 1):
        try:
            return func()
        except Exception as exc:
            if attempt == retries or not is_retryable(exc):
                raise
            hint = server_retry_delay(exc)
            if hint is not None and hint > settings.gemini_max_retry_wait:
                # e.g. a daily quota that resets in hours: waiting won't help, fail now
                raise
            # Use the server's hint when given, else exponential backoff; jitter avoids lockstep retries
            wait = (hint if hint is not None else delay * (2**attempt)) + random.uniform(0, delay)
            logger.warning("Gemini call failed (%s); retry %d/%d in %.1fs", exc, attempt + 1, retries, wait)
            sleep(wait)
    raise AssertionError("unreachable")
