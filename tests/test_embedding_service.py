from __future__ import annotations


import pytest

from custom_agents.embedding_service import (
    EmbeddingServiceClient,
    create_embedding_service_settings,
)


def test_embedding_service_client_rejects_non_finite_embedding_values(monkeypatch):
    class _FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"data": [{"embedding": [0.1, float("nan")]}]}

    def _fake_post(url, headers, json, timeout):
        return _FakeResponse()

    monkeypatch.setattr("custom_agents.embedding_service.requests.post", _fake_post)

    client = EmbeddingServiceClient(
        create_embedding_service_settings(
            {
                "provider": "openai_compatible",
                "model_id": "nan-model",
                "api_base": "https://litellm.example/v1",
            }
        )
    )

    with pytest.raises(ValueError, match="non-finite"):
        client.embed_text("Reject non-finite embeddings.")


class _Key:
    """The embedding endpoint's key (custom_agents.model_keys.EndpointKey) as a test double."""

    def __init__(self, value: str) -> None:
        self._value = value
        self.rejections: list[int | None] = []

    def value(self) -> str:
        return self._value

    def rejected(self, status_code):
        self.rejections.append(status_code)
        return RuntimeError("The model provider at embeddings.example.com rejected the team's key.")


def test_embedding_service_client_reports_a_rejected_key(monkeypatch):
    class _FakeResponse:
        status_code = 401

    monkeypatch.setattr("custom_agents.embedding_service.requests.post", lambda url, headers, json, timeout: _FakeResponse())
    key = _Key("bad")
    client = EmbeddingServiceClient(
        create_embedding_service_settings(
            {"provider": "openai_compatible", "model_id": "embed", "api_base": "https://embeddings.example.com/v1"}
        ),
        key=key,
    )

    with pytest.raises(RuntimeError, match="rejected the team's key"):
        client.embed_text("x")
    assert key.rejections == [401]
