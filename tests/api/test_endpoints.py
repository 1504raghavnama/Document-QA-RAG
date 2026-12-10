from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_llm_service
from app.main import app


@pytest.fixture
def client():
    # Replace the real LLM with a stub for API tests
    fake_llm = MagicMock()
    fake_llm.generate.return_value = "stubbed answer"
    app.dependency_overrides[get_llm_service] = lambda: fake_llm
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_chat(client):
    response = client.post("/chat", json={"prompt": "hello"})
    assert response.status_code == 200
    assert response.json() == {"response": "stubbed answer"}


def test_chat_rejects_empty_prompt(client):
    response = client.post("/chat", json={"prompt": ""})
    assert response.status_code == 422
