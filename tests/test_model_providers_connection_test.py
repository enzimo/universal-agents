"""Focused unit tests for ``model_providers.connection_test``, ``diagnose``, and ``endpoints``."""

from __future__ import annotations

import io
import json
from urllib import error as urllib_error
from urllib import parse as urllib_parse

import pytest

from custom_messages.endpoints import EndpointKind
from model_providers import connection_test, diagnose
from model_providers.connection_test import (
    CONNECTION_TEST_MAX_ERROR_CHARS,
    ConnectionPurpose,
    ConnectionTestRequest,
    check_endpoint_address,
    read_provider_error,
    run_connection_test,
)
from model_providers.endpoints import (
    EMBEDDING_API_KEY_ENV,
    LITELLM_API_KEY_ENV,
    embedding_endpoint,
)


class _FakeHTTPResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self, n: int = -1) -> bytes:
        return self._payload if n < 0 else self._payload[:n]


class _TrackingHTTPError(urllib_error.HTTPError):
    def __init__(self, url: str, code: int, msg: str, body: bytes) -> None:
        super().__init__(url, code, msg, hdrs=None, fp=io.BytesIO(body))
        self.closed_by_caller = False

    def close(self) -> None:
        self.closed_by_caller = True
        super().close()


def test_without_key_redacts_both_raw_and_percent_encoded_gemini_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    secret_key = "AIza+secret/key=with%chars"
    encoded_key = urllib_parse.quote(secret_key, safe="")
    assert encoded_key != secret_key

    def _raise_url_error(req, timeout):  # type: ignore[no-untyped-def]
        raise urllib_error.URLError(f"proxy rejected {req.full_url} and raw {secret_key}")

    monkeypatch.setattr(connection_test.urllib_request, "urlopen", _raise_url_error)

    result = run_connection_test(
        ConnectionTestRequest(
            kind=EndpointKind.GEMINI,
            base_url="https://generativelanguage.googleapis.com/v1beta",
            key=secret_key,
            model="gemini-2.5-flash",
        )
    )

    assert result.ok is False
    assert secret_key not in result.message
    assert encoded_key not in result.message
    assert "[redacted]" in result.message


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"data": [{"embedding": None}]},
        {"data": [{"embedding": 123}]},
        {"data": [{"embedding": "not-a-vector"}]},
        {"data": [{"embedding": []}]},
        {"data": [{}]},
        {"data": []},
    ],
)
def test_embedding_connection_test_rejects_malformed_or_empty_embeddings_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    bad_payload: dict[str, object],
) -> None:
    monkeypatch.setattr(
        connection_test.urllib_request,
        "urlopen",
        lambda _req, timeout: _FakeHTTPResponse(json.dumps(bad_payload).encode("utf-8")),
    )

    result = run_connection_test(
        ConnectionTestRequest(
            kind=EndpointKind.OPENAI_COMPATIBLE,
            base_url="https://embed.example.test/v1",
            key="embed-key",
            model="text-embedding-3-small",
            purpose=ConnectionPurpose.EMBEDDING,
        )
    )

    assert result.ok is False
    assert "without an embedding" in result.message


def test_embedding_connection_test_succeeds_with_non_empty_vector(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        connection_test.urllib_request,
        "urlopen",
        lambda _req, timeout: _FakeHTTPResponse(json.dumps({"data": [{"embedding": [0.1, 0.2, 0.3]}]}).encode("utf-8")),
    )

    result = run_connection_test(
        ConnectionTestRequest(
            kind=EndpointKind.OPENAI_COMPATIBLE,
            base_url="https://embed.example.test/v1",
            key="embed-key",
            model="text-embedding-3-small",
            purpose=ConnectionPurpose.EMBEDDING,
        )
    )

    assert result.ok is True
    assert result.sample == "Embedding with 3 values."


def test_read_provider_error_parses_json_larger_than_max_error_chars_and_closes_error() -> None:
    padding = "x" * (CONNECTION_TEST_MAX_ERROR_CHARS + 200)
    payload = {
        "debug_trace": padding,
        "error": {
            "message": "Invalid model name supplied",
            "param": "model",
            "code": "model_not_found",
        },
    }
    exc = _TrackingHTTPError(
        "https://api.example.test/v1/chat/completions",
        400,
        "Bad Request",
        json.dumps(payload).encode("utf-8"),
    )

    text = read_provider_error(exc)

    assert exc.closed_by_caller is True
    assert text == "Invalid model name supplied (parameter: model, code: model_not_found)"


def test_read_provider_error_caps_oversized_plain_and_json_messages() -> None:
    long_msg = "A" * (CONNECTION_TEST_MAX_ERROR_CHARS + 500)
    exc = _TrackingHTTPError(
        "https://api.example.test/v1/chat/completions",
        500,
        "Internal Server Error",
        json.dumps({"error": {"message": long_msg}}).encode("utf-8"),
    )

    text = read_provider_error(exc)

    assert exc.closed_by_caller is True
    assert len(text) == CONNECTION_TEST_MAX_ERROR_CHARS


def test_diagnose_does_not_append_duplicate_v1_when_base_url_already_has_v1(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    key_file = tmp_path / "key.txt"
    key_file.write_text("sk-super-secret-value\n", encoding="utf-8")
    seen_urls: list[str] = []

    def _fake_urlopen(req, timeout):  # type: ignore[no-untyped-def]
        seen_urls.append(req.full_url)
        if req.full_url.endswith("/responses"):
            body = (
                'event: response.output_text.delta\n'
                'data: {"type":"response.output_text.delta","delta":"ready"}\n\n'
                'event: response.completed\n'
                'data: {"type":"response.completed","response":{"id":"r1"}}\n\n'
            ).encode("utf-8")
            return _FakeHTTPResponse(body)
        return _FakeHTTPResponse(
            json.dumps({"choices": [{"message": {"content": "I'm connected and ready to go!"}}]}).encode("utf-8")
        )

    monkeypatch.setattr(connection_test.urllib_request, "urlopen", _fake_urlopen)

    exit_code = diagnose.main(
        [
            "--base-url",
            "https://bifrost.example.test/v1",
            "--model",
            "openai/gpt-5",
            "--key-file",
            str(key_file),
        ]
    )

    output = capsys.readouterr().out
    assert exit_code == 0
    assert seen_urls[0] == "https://bifrost.example.test/v1/chat/completions"
    assert all("/v1/v1" not in url for url in seen_urls)
    assert "sk-super-secret-value" not in output


def test_check_endpoint_address_falls_back_from_v1_to_root_on_404(monkeypatch: pytest.MonkeyPatch) -> None:
    tried_urls: list[str] = []

    def _fake_urlopen(req, timeout):  # type: ignore[no-untyped-def]
        tried_urls.append(req.full_url)
        if "/v1/" in req.full_url:
            raise _TrackingHTTPError(req.full_url, 404, "Not Found", b"not found")
        return _FakeHTTPResponse(json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8"))

    monkeypatch.setattr(connection_test.urllib_request, "urlopen", _fake_urlopen)

    outcome = check_endpoint_address(
        ConnectionTestRequest(
            kind=EndpointKind.OPENAI_COMPATIBLE,
            base_url="https://proxy.example.test",
            key="test-key",
            model="demo-model",
        )
    )

    assert outcome.ok is True
    assert outcome.base_url == "https://proxy.example.test"
    assert outcome.tried == ("https://proxy.example.test/v1", "https://proxy.example.test")
    assert tried_urls == [
        "https://proxy.example.test/v1/chat/completions",
        "https://proxy.example.test/chat/completions",
    ]


def test_embedding_endpoint_only_falls_back_to_litellm_key_for_matching_address() -> None:
    same = embedding_endpoint("https://proxy.example.test/v1", chat_api_base="https://proxy.example.test")
    different = embedding_endpoint("https://embed.example.test/v1", chat_api_base="https://proxy.example.test/v1")

    assert same.env_vars == (EMBEDDING_API_KEY_ENV, LITELLM_API_KEY_ENV)
    assert different.env_vars == (EMBEDDING_API_KEY_ENV,)
