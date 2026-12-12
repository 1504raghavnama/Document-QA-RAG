from app.core.config import Settings


def test_demo_mode_follows_qdrant_url(monkeypatch):
    monkeypatch.delenv("MULTI_USER", raising=False)
    # A shared cloud index is never served as one open library by default
    assert Settings(_env_file=None, QDRANT_URL="https://x.cloud.qdrant.io").multi_user is True
    assert Settings(_env_file=None, QDRANT_URL="").multi_user is False


def test_explicit_multi_user_wins(monkeypatch):
    monkeypatch.delenv("MULTI_USER", raising=False)
    assert Settings(_env_file=None, QDRANT_URL="https://x", MULTI_USER="false").multi_user is False


def test_vercel_without_qdrant_is_refused(monkeypatch):
    import pytest

    from app.api import dependencies as deps
    from app.core.exceptions import ConfigurationError

    monkeypatch.setattr(deps, "ON_VERCEL", True)
    deps.get_vector_store.cache_clear()
    try:
        with pytest.raises(ConfigurationError, match="QDRANT_URL"):
            deps.get_vector_store()
    finally:
        deps.get_vector_store.cache_clear()
