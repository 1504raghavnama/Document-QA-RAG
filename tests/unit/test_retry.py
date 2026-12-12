import httpx
import pytest

from app.services.retry import call_with_retry, is_retryable


class FakeAPIError(Exception):
    def __init__(self, code):
        super().__init__(f"{code} error")
        self.code = code


def flaky(failures: list[Exception], result="ok"):
    """Callable that raises the given errors in order, then returns result."""
    calls = {"n": 0}

    def func():
        calls["n"] += 1
        if failures:
            raise failures.pop(0)
        return result

    return func, calls


def test_retries_503_then_succeeds():
    waits = []
    func, calls = flaky([FakeAPIError(503), FakeAPIError(503)])

    assert call_with_retry(func, max_retries=4, base_delay=1.0, sleep=waits.append) == "ok"
    assert calls["n"] == 3
    assert 1.0 <= waits[0] < 2.0 and 2.0 <= waits[1] < 3.0  # exponential backoff + jitter


def test_gives_up_after_max_retries():
    func, calls = flaky([FakeAPIError(503)] * 5)
    with pytest.raises(FakeAPIError):
        call_with_retry(func, max_retries=2, base_delay=0, sleep=lambda s: None)
    assert calls["n"] == 3


def test_does_not_retry_client_errors():
    func, calls = flaky([FakeAPIError(400)])
    with pytest.raises(FakeAPIError):
        call_with_retry(func, max_retries=4, base_delay=0, sleep=lambda s: None)
    assert calls["n"] == 1


@pytest.mark.parametrize("exc, expected", [
    (FakeAPIError(429), True),
    (FakeAPIError(503), True),
    (FakeAPIError(401), False),
    (httpx.ConnectTimeout("slow"), True),
    (ValueError("bug"), False),
])
def test_is_retryable(exc, expected):
    assert is_retryable(exc) is expected


def test_llm_service_retries_overload(monkeypatch):
    from unittest.mock import MagicMock

    from app.services import retry
    from app.services.llm_service import LLMService

    monkeypatch.setattr(retry.time, "sleep", lambda s: None)
    client = MagicMock()
    reply = MagicMock(text="fine")
    client.models.generate_content.side_effect = [FakeAPIError(503), reply]

    assert LLMService(client=client).generate("hi") == "fine"
    assert client.models.generate_content.call_count == 2
