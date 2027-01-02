from __future__ import annotations

import asyncio


from tests.model_key_support import env_model_keys
from custom_agents.openai_reasoning_responses_model import OpenAIReasoningResponsesModel
from custom_agents.strands_model_factory import (
    StrandsModelFactoryConfig,
    build_strands_model,
)
from strands.models.openai_responses import OpenAIResponsesModel


_PROBE_TOOL = {
    "name": "connection_probe",
    "description": "Return a connection status.",
    "inputSchema": {
        "json": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }
    },
}
_PROBE_MESSAGES = [
    {
        "role": "user",
        "content": [{"text": "Check the connection."}],
    }
]


def test_native_openai_uses_stateless_responses_request_for_reasoning_tools(
    caplog,
) -> None:
    model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="openai",
            model_id="gpt-5.6-luna",
            temperature=0.0,
            reasoning_effort="medium",
            reasoning_summary="auto",
            max_output_tokens=1_024,
            model_keys=env_model_keys("test-key", env_var="OPENAI_API_KEY"),
        )
    )

    assert isinstance(model, OpenAIResponsesModel)
    assert isinstance(model, OpenAIReasoningResponsesModel)
    assert model.stateful is False
    request = model._format_request(  # noqa: SLF001 - verifies the provider wire contract.
        _PROBE_MESSAGES,
        [_PROBE_TOOL],
        "Use tools when useful.",
        model_state={"response_id": "resp_previous"},
    )

    assert request["model"] == "gpt-5.6-luna"
    assert request["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert request["include"] == ["reasoning.encrypted_content"]
    assert "temperature" not in request
    assert request["max_output_tokens"] == 1_024
    assert request["store"] is False
    assert "previous_response_id" not in request
    assert request["tools"] == [
        {
            "type": "function",
            "name": "connection_probe",
            "description": "Return a connection status.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        }
    ]
    assert "messages" not in request
    assert "reasoning_effort" not in request
    assert "max_completion_tokens" not in request
    assert (
        "event=model_parameter_omitted provider=openai model_id=gpt-5.6-luna "
        "parameter=temperature reason=unsupported_openai_reasoning_model"
    ) in caplog.text


def test_native_openai_stateless_tool_continuation_preserves_call_id() -> None:
    model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="openai",
            model_id="gpt-5.6-luna",
            reasoning_effort="medium",
            model_keys=env_model_keys("test-key", env_var="OPENAI_API_KEY"),
        )
    )
    messages = [
        {"role": "user", "content": [{"text": "Check the connection."}]},
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": "call_123",
                        "name": "connection_probe",
                        "input": {},
                    }
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "call_123",
                        "status": "success",
                        "content": [{"text": "ready"}],
                    }
                }
            ],
        },
    ]

    request = model._format_request(  # noqa: SLF001 - verifies the provider wire contract.
        messages,
        [],
        "Use tools when useful.",
        model_state={"response_id": "resp_ignored"},
    )

    assert request["reasoning"] == {"effort": "medium"}
    assert request["store"] is False
    assert "previous_response_id" not in request
    assert request["input"][1] == {
        "type": "function_call",
        "call_id": "call_123",
        "name": "connection_probe",
        "arguments": "{}",
    }
    assert request["input"][2] == {
        "type": "function_call_output",
        "call_id": "call_123",
        "output": "ready",
    }


def test_litellm_responses_route_uses_openai_responses_adapter_and_reasoning_events() -> (
    None
):
    model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="openai/gpt-5.6-luna",
            reasoning_effort="xhigh",
            reasoning_summary="auto",
            max_output_tokens=1_024,
            litellm_api_mode="responses",
            litellm_api_base="https://proxy.example.test/v1",
            model_keys=env_model_keys("test-key"),
            request_timeout_seconds=45,
        )
    )

    assert isinstance(model, OpenAIResponsesModel)
    assert isinstance(model, OpenAIReasoningResponsesModel)
    assert model.stateful is False
    assert model.client_args["base_url"] == "https://proxy.example.test/v1"
    assert model.client_args["timeout"] == 45.0
    # The key is looked up for each request (custom_agents.model_keys), never held by the model.
    assert asyncio.run(model.client_args["api_key"]()) == "test-key"
    request = model._format_request(  # noqa: SLF001 - verifies the provider wire contract.
        _PROBE_MESSAGES,
        [_PROBE_TOOL],
        model_state={},
    )
    assert request["model"] == "openai/gpt-5.6-luna"
    assert request["reasoning"] == {"effort": "xhigh", "summary": "auto"}
    assert request["include"] == ["reasoning.encrypted_content"]
    assert request["max_output_tokens"] == 1_024
    assert request["store"] is False
    assert model._format_chunk(  # noqa: SLF001 - verifies normalized callback events.
        {
            "chunk_type": "content_delta",
            "data_type": "reasoning_content",
            "data": "Checked the relevant constraints.",
        }
    ) == {
        "contentBlockDelta": {
            "delta": {"reasoningContent": {"text": "Checked the relevant constraints."}}
        }
    }


# Well-known providers: one fixed address each, the key looked up per call ---------------------


def test_well_known_providers_send_their_key_only_to_their_fixed_address(monkeypatch) -> None:
    from custom_agents.model_keys import _BINDING_MARKER, ResolvedKey, _CALL_KEYS
    from custom_messages.contracts.model_keys_v1 import KeySource

    monkeypatch.setenv("OPENAI_BASE_URL", "https://elsewhere.example.com/v1")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://elsewhere.example.com")

    def build(provider: str, env_var: str):
        return build_strands_model(
            StrandsModelFactoryConfig(provider=provider, model_id="m", model_keys=env_model_keys(f"{provider}-key", env_var=env_var))
        )

    openai_model = build("openai", "OPENAI_API_KEY")
    xai_model = build("xai", "XAI_API_KEY")
    anthropic_model = build("anthropic", "ANTHROPIC_API_KEY")
    gemini_model = build("gemini", "GEMINI_API_KEY")

    assert openai_model.client_args["base_url"] == "https://api.openai.com/v1"
    assert asyncio.run(openai_model.client_args["api_key"]()) == "openai-key"
    assert xai_model.client_args["base_url"] == "https://api.x.ai/v1"
    assert asyncio.run(xai_model.client_args["api_key"]()) == "xai-key"
    assert str(anthropic_model.client.base_url).rstrip("/") == "https://api.anthropic.com"
    _CALL_KEYS.set({"https://api.anthropic.com": ResolvedKey("https://api.anthropic.com", "sk-ant-call", KeySource.STORED)})
    assert anthropic_model.client.auth_headers["X-Api-Key"] == "sk-ant-call"
    _CALL_KEYS.set({"https://generativelanguage.googleapis.com": ResolvedKey("https://generativelanguage.googleapis.com", "AIza-call", KeySource.STORED)})
    assert dict(gemini_model.client_args)["api_key"] == "AIza-call"
    assert all(getattr(model.stream, _BINDING_MARKER, False) or getattr(model.stream, "__wrapped__", None)
               for model in (openai_model, xai_model, anthropic_model, gemini_model))


# Native Anthropic output-token limits & signed-context key binding (#127) ---------------------


class _SignedContextAnthropicBroker:
    """In-memory ModelKeys broker returning a distinct key per signed canonical_user_id."""

    def __init__(self, keys_by_user: dict[str, str]) -> None:
        self._keys_by_user = dict(keys_by_user)
        self.lookups: list[tuple[str, str | None]] = []

    def lookup(self, address: str, context=None, *, purpose=None):
        del purpose
        from custom_messages.contracts.model_keys_v1 import ModelKeyReplyV1, StoredKeyState

        user = (context or {}).get("canonical_user_id")
        self.lookups.append((address, user))
        secret = self._keys_by_user[user]
        return ModelKeyReplyV1(
            address=address,
            state=StoredKeyState.STORED,
            key=secret,
            owner="person" if user else "team",
            team_keys_allowed=True,
        )


def _signed_key_context(user_id: str) -> dict[str, object]:
    return {
        "canonical_user_id": user_id,
        "task_context": {"subject_id": user_id, "team_id": "team-example"},
    }


def _install_fake_anthropic_stream(model, captured: list[tuple[dict, str]]) -> None:
    """Stub model.client.messages.stream without network I/O and record wire kwargs + X-Api-Key."""
    from types import SimpleNamespace

    class _FakeStreamContext:
        def __init__(self, kwargs: dict) -> None:
            self._kwargs = kwargs

        async def __aenter__(self):
            captured.append((dict(self._kwargs), model.client.auth_headers["X-Api-Key"]))
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        async def get_final_message(self):
            return SimpleNamespace(
                usage=SimpleNamespace(model_dump=lambda: {"input_tokens": 10, "output_tokens": 5}),
                content=[],
            )

        def __aiter__(self):
            events = [
                SimpleNamespace(
                    type="message_start",
                    model_dump=lambda: {"type": "message_start"},
                ),
                SimpleNamespace(
                    type="message_stop",
                    message=SimpleNamespace(stop_reason="end_turn"),
                ),
            ]

            async def _gen():
                for event in events:
                    yield event

            return _gen()

    model.client.messages.stream = lambda **kwargs: _FakeStreamContext(kwargs)


def test_native_anthropic_model_resolves_default_known_unknown_and_explicit_max_tokens(
    monkeypatch,
    caplog,
) -> None:
    import logging
    import warnings
    from custom_agents.model_keys import NO_KEY_PLACEHOLDER, ResolvedKey, _CALL_KEYS
    from custom_messages.contracts.model_keys_v1 import KeySource
    from default_values import LLM_DEFAULTS
    from strands.models.anthropic import AnthropicModel

    # Even if an env credential exists, the factory must never store fixed credentials on the model/client.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-env-should-not-stick")
    default_limit = int(LLM_DEFAULTS.max_output_tokens.value or 55296)
    keys = env_model_keys("sk-ant-unused-at-build", env_var="ANTHROPIC_API_KEY")

    cases = [
        # (model_id, max_output_tokens, disable_reasoning, expected_max_tokens, expected_thinking_disabled)
        ("claude-sonnet-4-6", None, False, 128000, False),
        ("claude-3-haiku-20240307", None, False, 4096, False),
        ("claude-3-5-haiku-20241022", None, False, 8192, False),
        ("claude-unknown-custom-model", None, False, default_limit, False),
        ("claude-sonnet-4-6", 0, False, 128000, False),
        ("claude-unknown-custom-model", -10, False, default_limit, False),
        ("claude-sonnet-4-6", 2048, False, 2048, False),
        ("claude-sonnet-4-6", 2048, True, 2048, True),
        ("claude-3-5-haiku-20241022", 1024, False, 1024, False),
        ("claude-3-5-haiku-20241022", default_limit, False, 8192, False),
        ("claude-3-haiku-20240307", 9999, False, 4096, False),
        ("claude-unknown-custom-model", 3072, False, 3072, False),
        ("claude-unknown-custom-model", 3072, True, 3072, True),
    ]

    with caplog.at_level(logging.INFO, logger="custom_agents.strands_model_factory"):
        for model_id, configured, disable_reasoning, expected_tokens, thinking_disabled in cases:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = build_strands_model(
                    StrandsModelFactoryConfig(
                        provider="anthropic",
                        model_id=model_id,
                        max_output_tokens=configured,
                        disable_reasoning=disable_reasoning,
                        model_keys=keys,
                    )
                )
            user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
            assert user_warnings == [], f"Unexpected UserWarning for {model_id}: {user_warnings}"
            assert isinstance(model, AnthropicModel)
            assert model.config["max_tokens"] == expected_tokens
            assert model.get_config()["max_tokens"] == expected_tokens
            if thinking_disabled:
                assert model.get_config()["params"] == {"thinking": {"type": "disabled"}}
            else:
                assert model.get_config().get("params") is None

            # No fixed credentials on the model or client.
            assert model.client.api_key == NO_KEY_PLACEHOLDER
            assert "api_key" not in model.config
            token = _CALL_KEYS.set({})
            try:
                try:
                    _ = model.client.auth_headers
                except RuntimeError as exc:
                    assert "bind_model_keys" in str(exc)
                else:
                    raise AssertionError("auth_headers must fail when no per-call key is bound")

                # format_request runs inside a bound key context (Strands reads client.default_headers).
                _CALL_KEYS.set(
                    {
                        "https://api.anthropic.com": ResolvedKey(
                            "https://api.anthropic.com", "sk-ant-format-call", KeySource.STORED
                        )
                    }
                )
                request = model.format_request(_PROBE_MESSAGES, [_PROBE_TOOL], "Use tools when useful.")
                assert request["model"] == model_id
                assert request["max_tokens"] == expected_tokens
                if thinking_disabled:
                    assert request["thinking"] == {"type": "disabled"}
                else:
                    assert "thinking" not in request
            finally:
                _CALL_KEYS.reset(token)

    # Untouched default clamping logs at INFO; explicit above-cap override logs at WARNING.
    clamped_records = [
        record
        for record in caplog.records
        if "event=anthropic_max_output_tokens_clamped" in record.getMessage()
    ]
    assert any(
        record.levelno == logging.INFO and "model_id=claude-3-5-haiku-20241022" in record.getMessage()
        for record in clamped_records
    )
    assert any(
        record.levelno == logging.WARNING and "model_id=claude-3-haiku-20240307" in record.getMessage()
        for record in clamped_records
    )


def test_native_anthropic_model_streams_with_signed_context_key_binding_and_no_fixed_credentials() -> None:
    from custom_agents.model_keys import ModelKeys, NO_KEY_PLACEHOLDER, _CALL_KEYS, with_key_context
    from default_values import LLM_DEFAULTS

    default_limit = int(LLM_DEFAULTS.max_output_tokens.value or 55296)
    broker = _SignedContextAnthropicBroker(
        {
            "alice": "sk-ant-alice-signed-key",
            "bob": "sk-ant-bob-signed-key",
        }
    )
    keys = ModelKeys(broker, env_lookup=lambda _name: None)

    scenarios = [
        ("claude-sonnet-4-6", None, False, 128000, False),
        ("claude-unknown-stream-model", None, False, default_limit, False),
        ("claude-sonnet-4-6", 1536, False, 1536, False),
        ("claude-haiku-4-5", 320, True, 320, True),
    ]

    async def _run() -> None:
        for model_id, max_output_tokens, disable_reasoning, expected_tokens, thinking_disabled in scenarios:
            model = build_strands_model(
                StrandsModelFactoryConfig(
                    provider="anthropic",
                    model_id=model_id,
                    max_output_tokens=max_output_tokens,
                    disable_reasoning=disable_reasoning,
                    model_keys=keys,
                )
            )
            assert model.client.api_key == NO_KEY_PLACEHOLDER
            captured: list[tuple[dict, str]] = []
            _install_fake_anthropic_stream(model, captured)

            # Call 1 under Alice's signed context, Call 2 under Bob's signed context on the same model.
            for user, expected_key in (("alice", "sk-ant-alice-signed-key"), ("bob", "sk-ant-bob-signed-key")):
                events = []
                with with_key_context(_signed_key_context(user)):
                    async for event in model.stream(_PROBE_MESSAGES, [_PROBE_TOOL], "Use tools."):
                        events.append(event)
                assert any("messageStart" in event for event in events)
                assert any("messageStop" in event for event in events)
                request, sent_key = captured[-1]
                assert request["model"] == model_id
                assert request["max_tokens"] == expected_tokens
                assert sent_key == expected_key
                if thinking_disabled:
                    assert request["thinking"] == {"type": "disabled"}
                else:
                    assert "thinking" not in request

        # Verify broker resolved each signed user context (cached per user in ModelKeys)
        # and no key remains pinned on the client once call context is cleared.
        assert broker.lookups == [
            ("https://api.anthropic.com", "alice"),
            ("https://api.anthropic.com", "bob"),
        ]
        token = _CALL_KEYS.set({})
        try:
            try:
                _ = model.client.auth_headers
            except RuntimeError as exc:
                assert "bind_model_keys" in str(exc)
            else:
                raise AssertionError("auth_headers must fail after call context is cleared")
        finally:
            _CALL_KEYS.reset(token)

    asyncio.run(_run())


# Default OpenAI image detail='high' across factory routes (A1-A3) -----------------------------


def _factory_image_and_tool_messages() -> list[dict]:
    sample_png = b"\x89PNG\r\n\x1a\nfactory-image"
    return [
        {
            "role": "user",
            "content": [
                {"text": "Inspect this image"},
                {"image": {"format": "png", "source": {"bytes": sample_png}}},
                {"image": {"format": "png", "source": {"bytes": sample_png}, "detail": None}},
                {"image": {"format": "png", "source": {"bytes": sample_png}, "detail": "low"}},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "toolUse": {
                        "toolUseId": "call_factory_img",
                        "name": "take_screenshot",
                        "input": {},
                    }
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "call_factory_img",
                        "status": "success",
                        "content": [
                            {"text": "captured"},
                            {"image": {"format": "png", "source": {"bytes": sample_png}}},
                            {"image": {"format": "png", "source": {"bytes": sample_png}, "detail": "auto"}},
                        ],
                    }
                }
            ],
        },
    ]


def test_openai_chat_completions_route_defaults_image_detail_to_high_without_mutating() -> None:
    import copy
    from strands.models.model import CacheConfig
    from strands.models.openai import OpenAIModel
    from custom_agents.openai_image_detail import OpenAIHighDetailChatModel
    from custom_agents.prompt_caching import clone_model_with_cache_config

    model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="openai_chat",
            model_id="gpt-4o",
            model_keys=env_model_keys("test-key", env_var="OPENAI_API_KEY"),
        )
    )
    assert isinstance(model, OpenAIModel)
    assert isinstance(model, OpenAIHighDetailChatModel)

    messages = _factory_image_and_tool_messages()
    snapshot = copy.deepcopy(messages)

    request = model.format_request(messages)
    assert messages == snapshot
    assert request["messages"][0]["content"][1]["image_url"]["detail"] == "high"
    assert request["messages"][0]["content"][2]["image_url"]["detail"] == "high"
    assert request["messages"][0]["content"][3]["image_url"]["detail"] == "low"
    assert request["messages"][-1]["role"] == "user"
    assert request["messages"][-1]["content"][0]["image_url"]["detail"] == "high"
    assert request["messages"][-1]["content"][1]["image_url"]["detail"] == "auto"

    cloned = clone_model_with_cache_config(model, CacheConfig(cache_key="ua-chat-cache"))
    cloned_request = cloned.format_request(messages)
    assert cloned_request["messages"][0]["content"][1]["image_url"]["detail"] == "high"

    # Base Strands OpenAIModel class remains unpatched.
    raw = {"image": {"format": "png", "source": {"bytes": b"\x89PNG\r\n\x1a\nraw"}}}
    assert OpenAIModel.format_request_message_content(raw)["image_url"]["detail"] == "auto"


def test_openai_and_litellm_responses_routes_default_image_detail_to_high_for_openai_models() -> None:
    import copy
    from strands.models.model import CacheConfig
    from custom_agents.openai_image_detail import OpenAIHighDetailResponsesModel
    from custom_agents.prompt_caching import clone_model_with_cache_config

    cases = [
        (
            StrandsModelFactoryConfig(
                provider="openai",
                model_id="gpt-4o",
                model_keys=env_model_keys("test-key", env_var="OPENAI_API_KEY"),
            ),
            False,
        ),
        (
            StrandsModelFactoryConfig(
                provider="openai",
                model_id="gpt-5.4",
                model_keys=env_model_keys("test-key", env_var="OPENAI_API_KEY"),
            ),
            True,
        ),
        (
            StrandsModelFactoryConfig(
                provider="litellm",
                model_id="openai/gpt-4o",
                litellm_api_mode="responses",
                litellm_api_base="https://proxy.example.test/v1",
                model_keys=env_model_keys("test-key"),
            ),
            False,
        ),
        (
            StrandsModelFactoryConfig(
                provider="litellm",
                model_id="openai/gpt-sol-latest",
                litellm_api_mode="responses",
                litellm_api_base="https://proxy.example.test/v1",
                model_keys=env_model_keys("test-key"),
            ),
            False,
        ),
        (
            StrandsModelFactoryConfig(
                provider="litellm",
                model_id="databricks/databricks-gpt-5-4",
                litellm_api_mode="responses",
                litellm_api_base="https://proxy.example.test/v1",
                model_keys=env_model_keys("test-key"),
            ),
            False,
        ),
        (
            StrandsModelFactoryConfig(
                provider="litellm",
                model_id="openai/gpt-5.4",
                litellm_api_mode="responses",
                litellm_api_base="https://proxy.example.test/v1",
                model_keys=env_model_keys("test-key"),
            ),
            True,
        ),
        (
            StrandsModelFactoryConfig(
                provider="litellm",
                model_id="custom-openai-model",
                litellm_api_mode="responses",
                litellm_api_base="https://api.openai.com/v1",
                model_keys=env_model_keys("test-key"),
            ),
            False,
        ),
    ]

    for config, expects_reasoning_adapter in cases:
        model = build_strands_model(config)
        assert isinstance(model, OpenAIResponsesModel)
        assert isinstance(model, OpenAIHighDetailResponsesModel)
        assert isinstance(model, OpenAIReasoningResponsesModel) is expects_reasoning_adapter

        messages = _factory_image_and_tool_messages()
        snapshot = copy.deepcopy(messages)
        request = model._format_request(messages, [], model_state={})  # noqa: SLF001 - verifies wire contract.
        assert messages == snapshot

        user_parts = request["input"][0]["content"]
        assert user_parts[1]["detail"] == "high"
        assert user_parts[2]["detail"] == "high"
        assert user_parts[3]["detail"] == "low"

        tool_output = request["input"][2]["output"]
        assert tool_output[1]["detail"] == "high"
        assert tool_output[2]["detail"] == "auto"

        cloned = clone_model_with_cache_config(model, CacheConfig(cache_key="ua-resp-cache"))
        cloned_request = cloned._format_request(messages, [], model_state={})  # noqa: SLF001
        assert cloned_request["input"][0]["content"][1]["detail"] == "high"

    # Base Strands OpenAIResponsesModel class remains unpatched.
    raw = {"image": {"format": "png", "source": {"bytes": b"\x89PNG\r\n\x1a\nraw"}}}
    assert "detail" not in OpenAIResponsesModel._format_request_message_content(raw)  # noqa: SLF001


def test_non_openai_providers_and_non_openai_litellm_responses_omit_openai_image_detail() -> None:
    from custom_agents.model_keys import ResolvedKey, _CALL_KEYS
    from custom_agents.openai_image_detail import OpenAIHighDetailResponsesModel
    from custom_messages.contracts.model_keys_v1 import KeySource

    sample_png = b"\x89PNG\r\n\x1a\nnon-openai-image"
    single_image_messages = [
        {"role": "user", "content": [{"image": {"format": "png", "source": {"bytes": sample_png}}}]}
    ]

    # Anthropic
    anthropic_model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="anthropic",
            model_id="claude-sonnet-4-5",
            model_keys=env_model_keys("anth-key", env_var="ANTHROPIC_API_KEY"),
        )
    )
    token = _CALL_KEYS.set(
        {
            "https://api.anthropic.com": ResolvedKey(
                "https://api.anthropic.com", "anth-key", KeySource.STORED
            )
        }
    )
    try:
        anthropic_req = anthropic_model.format_request(single_image_messages)
    finally:
        _CALL_KEYS.reset(token)
    assert "detail" not in anthropic_req["messages"][0]["content"][0]

    # Bedrock
    bedrock_model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="bedrock",
            model_id="us.anthropic.claude-sonnet-4-5-v1:0",
        )
    )
    bedrock_req = bedrock_model.format_request(single_image_messages)
    assert "detail" not in bedrock_req["messages"][0]["content"][0]["image"]

    # Gemini
    gemini_model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="gemini",
            model_id="gemini-2.5-pro",
            model_keys=env_model_keys("gem-key", env_var="GEMINI_API_KEY"),
        )
    )
    gemini_req = gemini_model._format_request(single_image_messages, None, None, {})  # noqa: SLF001
    assert "detail" not in gemini_req["contents"][0]["parts"][0]

    # xAI, xAI OAuth, and non-OpenAI LiteLLM Responses stay on plain OpenAIResponsesModel.
    non_openai_responses_configs = [
        StrandsModelFactoryConfig(
            provider="xai",
            model_id="grok-4.5",
            model_keys=env_model_keys("xai-key", env_var="XAI_API_KEY"),
        ),
        StrandsModelFactoryConfig(
            provider="xai-oauth",
            model_id="grok-4.5",
            xai_oauth={"access_token": "xai-oauth-token"},
        ),
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="anthropic/claude-sonnet-4-5",
            litellm_api_mode="responses",
            litellm_api_base="https://proxy.example.test/v1",
            model_keys=env_model_keys("test-key"),
        ),
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="openai/qwen2.5-vl-72b",
            litellm_api_mode="responses",
            litellm_api_base="http://vllm.local:8000/v1",
            model_keys=env_model_keys("test-key"),
        ),
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="openai/gpt-oss-120b",
            litellm_api_mode="responses",
            litellm_api_base="http://vllm.local:8000/v1",
            model_keys=env_model_keys("test-key"),
        ),
    ]

    for config in non_openai_responses_configs:
        model = build_strands_model(config)
        assert isinstance(model, OpenAIResponsesModel)
        assert not isinstance(model, OpenAIHighDetailResponsesModel)
        req = model._format_request(_factory_image_and_tool_messages(), [], model_state={})  # noqa: SLF001
        user_parts = req["input"][0]["content"]
        assert "detail" not in user_parts[1]
        assert "detail" not in user_parts[2]
        assert user_parts[3]["detail"] == "low"
        tool_output = req["input"][2]["output"]
        assert "detail" not in tool_output[1]
        assert tool_output[2]["detail"] == "auto"
