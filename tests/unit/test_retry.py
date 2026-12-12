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


GEMINI_429 = ("429 RESOURCE_EXHAUSTED. {'error': {'code': 429, 'message': 'Please retry in 35.597262043s.', "
              "'details': [{'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '35s'}]}}")


class Quota(Exception):
    code = 429


def test_server_retry_delay_is_parsed():
    from app.services.retry import server_retry_delay

    assert server_retry_delay(Quota(GEMINI_429)) == pytest.approx(35.597, abs=0.01)
    assert server_retry_delay(Quota("Please retry in 2.5s.")) == 2.5
    assert server_retry_delay(Quota("no hint")) is None


def test_waits_as_long_as_server_asks():
    waits = []
    func, calls = flaky([Quota(GEMINI_429)])
    assert call_with_retry(func, max_retries=4, base_delay=1.0, sleep=waits.append) == "ok"
    assert 35.5 <= waits[0] < 36.7  # 35.6s hint + up to 1s jitter


def test_long_server_delay_fails_fast():
    func, calls = flaky([Quota("Please retry in 83411s.")])
    with pytest.raises(Quota):
        call_with_retry(func, max_retries=4, base_delay=1.0, sleep=lambda s: pytest.fail("should not wait"))
    assert calls["n"] == 1
