"""Unit tests for OpenAI image-detail defaults and OpenAI LiteLLM route detection."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from strands.models.openai import OpenAIModel
from strands.models.openai_responses import OpenAIResponsesModel

from custom_agents.litellm_compatibility import (
    is_openai_litellm_route,
    is_openai_model_id,
    normalize_model_id_tail,
    uses_openai_default_image_detail,
)
from custom_agents.openai_image_detail import (
    DEFAULT_OPENAI_IMAGE_DETAIL,
    OpenAIHighDetailChatModel,
    OpenAIHighDetailResponsesModel,
    has_explicit_image_detail,
    with_default_openai_image_detail,
)
from custom_agents.strands_model_factory import is_openai_reasoning_model

REPO_ROOT = Path(__file__).resolve().parents[1]
_SAMPLE_PNG = b"\x89PNG\r\n\x1a\nfake-image-bytes"


def _image_block(*, detail: Any = "__OMIT__") -> dict[str, Any]:
    image: dict[str, Any] = {
        "format": "png",
        "source": {"bytes": _SAMPLE_PNG},
    }
    if detail != "__OMIT__":
        image["detail"] = detail
    return {"image": image}


def test_normalize_model_id_tail_strips_gateway_bedrock_and_version_suffix() -> None:
    assert normalize_model_id_tail("vercel_ai_gateway/openai/gpt-5.4") == "gpt-5.4"
    assert normalize_model_id_tail("bedrock/openai.gpt-5.4") == "gpt-5.4"
    assert normalize_model_id_tail("us.anthropic.claude-haiku-4-5-20251001-v1:0") == "claude-haiku-4-5-20251001-v1"
    assert normalize_model_id_tail("  chatgpt/GPT-5.4  ") == "gpt-5.4"
    # Extra gateway spellings live in is_openai_model_id so unrelated classifiers stay unchanged.
    assert normalize_model_id_tail("databricks/databricks-gpt-5-4") == "databricks-gpt-5-4"
    assert normalize_model_id_tail("us-gov.openai.gpt-5.4") == "us-gov.openai.gpt-5.4"


@pytest.mark.parametrize(
    "model_id",
    [
        "gpt-3.5-turbo",
        "gpt-4",
        "gpt-4-turbo",
        "gpt-4o",
        "gpt-4o-mini",
        "gpt-4.1",
        "gpt-4.1-mini",
        "gpt-4.5-preview",
        "gpt-5",
        "gpt-5-mini",
        "gpt-5-image",
        "gpt-5.4",
        "gpt-6",
        "gpt-sol-latest",
        "gpt-terra-latest",
        "gpt-luna-latest",
        "gpt-astra-latest",
        "gpt-mini-latest",
        "gpt-chat-latest",
        "gpt-daybreak-blue-latest",
        "gpt-daybreak-red-latest",
        "daybreak-red-latest",
        "daybreak-blue-latest",
        "us.openai.gpt-daybreak-blue-5.6-sol",
        "global.openai.gpt-daybreak-blue-5.6-sol",
        "bedrock_mantle/openai.gpt-daybreak-blue-5.6-sol",
        "chat-latest",
        "chatgpt-4o-latest",
        "chatgpt/gpt-5.4",
        "o1",
        "o1-mini",
        "o3",
        "o3-mini",
        "o4-mini",
        "openai/gpt-4o",
        "openai/gpt-sol-latest",
        "litellm_proxy/openai/gpt-4o",
        "litellm_proxy/openai/gpt-sol-latest",
        "openrouter/openai/gpt-4o:free",
        "openrouter/openai/gpt-4o:extended",
        "openrouter/openai/gpt-5.4:free",
        "openrouter/openai/o3:extended",
        "vercel_ai_gateway/openai/gpt-5.4",
        "bedrock/openai.gpt-5.4",
        "bedrock_mantle/openai.gpt-5.4",
        "bedrock_mantle/gpt-sol-latest",
        "us-gov.openai.gpt-5.4",
        "in.openai.gpt-5.6-luna",
        "databricks/gpt-5",
        "databricks/databricks-gpt-5-4",
        "databricks/system.ai.gpt-6-2-astra",
        "snowflake/openai-gpt-5",
        "gradient_ai/openai-gpt-4o",
        "aihubmix/gpt-4o",
        "aihubmix/gpt-chat-latest",
        "replicate/openai/gpt-4o",
        "azure/gpt-4o",
        "azure/codex-mini",
        "azure/eu/codex-mini",
        "azure/gpt-sol-latest",
        "azure_ai/gpt-4.1",
        "azure_ai/codex-mini",
        "github/gpt-4o",
        "github_copilot/gpt-4.1",
        "github_copilot/gpt-sol-latest",
        "ft:gpt-4o-mini-2024-07-18:org::id",
        "openai/ft:gpt-4o-2024-08-06:my-org:custom:id",
        "litellm_proxy/ft:gpt-4.1:org::id",
    ],
)
def test_is_openai_model_id_matches_openai_families_across_gateways(model_id: str) -> None:
    assert is_openai_model_id(model_id) is True


@pytest.mark.parametrize(
    "model_id",
    [
        "",
        "anthropic/claude-sonnet-4-5",
        "openrouter/anthropic/claude-opus-4-6:extended",
        "gemini/gemini-2.5-pro",
        "deepseek/deepseek-reasoner",
        "azure/deepseek-r1",
        "xai/grok-4",
        "x-ai/grok-4.20",
        "bedrock/openai.gpt-oss-120b:0",
        "databricks/databricks-gpt-oss-120b",
        "us-gov.openai.gpt-oss-20b-1:0",
        "ollama/gpt-oss:20b",
        "ollama/llama3.2-vision:11b",
        "vllm/qwen2.5-vl-72b",
        "openai/qwen2.5-vl-72b",
        "openai/gpt-oss-120b",
        "litellm_proxy/openai/qwen2.5-vl-72b",
        "gpt-oss-120b",
        "gpt-oss-latest",
        "gpt-oss:latest",
        "gpt-j-latest",
        "gpt-neo-latest",
        "ft:llama-3-8b:org::id",
        "custom-local-model",
    ],
)
def test_is_openai_model_id_rejects_non_openai_models(model_id: str) -> None:
    assert is_openai_model_id(model_id) is False


@pytest.mark.parametrize(
    "model_id",
    [
        "gpt-5",
        "gpt-5-mini",
        "gpt-5.2",
        "gpt-5.4",
        "gpt-6",
        "o1",
        "o3-mini",
        "o4-mini",
        "chatgpt/gpt-5.4",
        "vercel_ai_gateway/openai/gpt-5.4",
        "bedrock/openai.gpt-5.4",
        "databricks/gpt-5",
        "openrouter/openai/gpt-5.4:free",
        "azure/o3-mini",
        "litellm_proxy/openai/gpt-5.4",
    ],
)
def test_every_openai_reasoning_model_also_matches_is_openai_model_id(model_id: str) -> None:
    assert is_openai_reasoning_model(model_id) is True
    assert is_openai_model_id(model_id) is True


@pytest.mark.parametrize(
    "model_id",
    [
        "anthropic/claude-sonnet-4-5",
        "azure/deepseek-r1",
        "bedrock/openai.gpt-oss-120b:0",
        "databricks/databricks-gpt-oss-120b",
        "us-gov.openai.gpt-oss-20b-1:0",
        "xai/grok-4",
    ],
)
def test_non_openai_models_are_false_for_both_openai_detectors(model_id: str) -> None:
    assert is_openai_reasoning_model(model_id) is False
    assert is_openai_model_id(model_id) is False


def test_is_openai_litellm_route_requires_openai_tail_for_custom_api_base() -> None:
    custom_base = "http://vllm.local:8000/v1"
    # Custom api_base with openai/* prefix must still match an OpenAI family tail.
    assert is_openai_litellm_route(model_id="openai/qwen2.5-vl-72b", api_base=custom_base) is False
    assert is_openai_litellm_route(model_id="litellm_proxy/openai/qwen2.5-vl-72b", api_base=custom_base) is False
    assert is_openai_litellm_route(model_id="openai/gpt-oss-120b", api_base=custom_base) is False
    assert is_openai_litellm_route(model_id="litellm_proxy/openai/gpt-oss-120b", api_base=custom_base) is False
    assert is_openai_litellm_route(model_id="openai/gpt-4o", api_base=custom_base) is True
    assert is_openai_litellm_route(model_id="litellm_proxy/openai/gpt-4o", api_base=custom_base) is True
    assert is_openai_litellm_route(model_id="openai/gpt-sol-latest", api_base="https://gateway.example/v1") is True
    assert is_openai_litellm_route(
        model_id="litellm_proxy/openai/gpt-sol-latest",
        api_base="https://gateway.example/v1",
    ) is True
    assert is_openai_litellm_route(
        model_id="databricks/databricks-gpt-5-4",
        api_base="https://gateway.example/v1",
    ) is True
    assert is_openai_litellm_route(
        model_id="daybreak-red-latest",
        api_base="https://gateway.example/v1",
    ) is True
    assert is_openai_litellm_route(
        model_id="bedrock_mantle/openai.gpt-daybreak-blue-5.6-sol",
        api_base="https://gateway.example/v1",
    ) is True

    # Without a custom api_base, explicit openai/* targets OpenAI directly.
    assert is_openai_litellm_route(model_id="openai/future-vision-model", api_base=None) is True
    assert is_openai_litellm_route(model_id="openai/", api_base=None) is False
    assert is_openai_litellm_route(model_id="openrouter/openai/gpt-oss-120b", api_base=None) is False

    # Direct api.openai.com always targets OpenAI.
    assert is_openai_litellm_route(
        model_id="custom-openai-model",
        api_base="https://api.openai.com/v1",
    ) is True
    assert is_openai_litellm_route(
        model_id="openai/future-vision-model",
        api_base="https://api.openai.com/v1",
    ) is True


def test_uses_openai_default_image_detail_across_providers() -> None:
    assert uses_openai_default_image_detail(provider="openai", model_id="gpt-4o") is True
    assert uses_openai_default_image_detail(provider="openai-codex", model_id="gpt-5.4") is True
    assert uses_openai_default_image_detail(provider="codex", model_id="gpt-5.4") is True
    assert uses_openai_default_image_detail(provider="litellm", model_id="chatgpt/gpt-5.4") is True
    assert uses_openai_default_image_detail(
        provider="litellm",
        model_id="openai/qwen2.5-vl-72b",
        api_base="http://vllm.local:8000/v1",
    ) is False
    for provider, model_id in (
        ("anthropic", "claude-sonnet-4-5"),
        ("bedrock", "us.anthropic.claude-sonnet-4-5-v1:0"),
        ("gemini", "gemini-2.5-pro"),
        ("xai", "grok-4.5"),
        ("xai-oauth", "grok-4.5"),
    ):
        assert uses_openai_default_image_detail(provider=provider, model_id=model_id) is False


def test_has_explicit_image_detail_handles_unset_blank_and_explicit_values() -> None:
    assert has_explicit_image_detail({"format": "png"}) is False
    assert has_explicit_image_detail({"format": "png", "detail": None}) is False
    assert has_explicit_image_detail({"format": "png", "detail": ""}) is False
    assert has_explicit_image_detail({"format": "png", "detail": "   "}) is False
    assert has_explicit_image_detail({"format": "png", "detail": "low"}) is True
    assert has_explicit_image_detail({"format": "png", "detail": "auto"}) is True
    assert has_explicit_image_detail({"format": "png", "detail": "high"}) is True


def test_with_default_openai_image_detail_is_copy_on_write_and_non_mutating() -> None:
    text_only: Any = [{"role": "user", "content": [{"text": "hello"}]}]
    assert with_default_openai_image_detail(text_only) is text_only

    explicit_only: Any = [{"role": "user", "content": [_image_block(detail="low")]}]
    assert with_default_openai_image_detail(explicit_only) is explicit_only

    original: Any = [
        {
            "role": "user",
            "content": [
                {"text": "inspect"},
                _image_block(),
                _image_block(detail=None),
                _image_block(detail="   "),
                _image_block(detail="low"),
                _image_block(detail="auto"),
                {
                    "toolResult": {
                        "toolUseId": "call_1",
                        "status": "success",
                        "content": [
                            {"text": "screenshot"},
                            _image_block(),
                            _image_block(detail="low"),
                        ],
                    }
                },
            ],
        }
    ]
    snapshot = copy.deepcopy(original)

    prepared = with_default_openai_image_detail(original)
    assert original == snapshot

    blocks = prepared[0]["content"]
    assert blocks[1]["image"]["detail"] == DEFAULT_OPENAI_IMAGE_DETAIL
    assert blocks[2]["image"]["detail"] == DEFAULT_OPENAI_IMAGE_DETAIL
    assert blocks[3]["image"]["detail"] == DEFAULT_OPENAI_IMAGE_DETAIL
    assert blocks[4]["image"]["detail"] == "low"
    assert blocks[5]["image"]["detail"] == "auto"
    assert blocks[1]["image"]["source"]["bytes"] is original[0]["content"][1]["image"]["source"]["bytes"]

    tool_blocks = blocks[6]["toolResult"]["content"]
    assert tool_blocks[1]["image"]["detail"] == DEFAULT_OPENAI_IMAGE_DETAIL
    assert tool_blocks[2]["image"]["detail"] == "low"
    assert tool_blocks[1]["image"]["source"]["bytes"] is original[0]["content"][6]["toolResult"]["content"][1]["image"]["source"]["bytes"]


def test_openai_high_detail_chat_model_formats_user_and_tool_images_without_mutating() -> None:
    user_block = _image_block()
    explicit_block = _image_block(detail="low")
    blank_block = _image_block(detail=" ")
    tool_result: Any = {
        "toolUseId": "call_img",
        "status": "success",
        "content": [
            {"text": "captured"},
            _image_block(),
            _image_block(detail="auto"),
        ],
    }
    user_snapshot = copy.deepcopy(user_block)
    tool_snapshot = copy.deepcopy(tool_result)

    formatted_user = OpenAIHighDetailChatModel.format_request_message_content(user_block)
    formatted_explicit = OpenAIHighDetailChatModel.format_request_message_content(explicit_block)
    formatted_blank = OpenAIHighDetailChatModel.format_request_message_content(blank_block)
    formatted_tool = OpenAIHighDetailChatModel.format_request_tool_message(tool_result)

    assert formatted_user["image_url"]["detail"] == "high"
    assert formatted_explicit["image_url"]["detail"] == "low"
    assert formatted_blank["image_url"]["detail"] == "high"
    assert formatted_tool["content"][1]["image_url"]["detail"] == "high"
    assert formatted_tool["content"][2]["image_url"]["detail"] == "auto"
    assert user_block == user_snapshot
    assert tool_result == tool_snapshot

    # Base Strands class remains completely unpatched.
    base_formatted = OpenAIModel.format_request_message_content(_image_block())
    assert base_formatted["image_url"]["detail"] == "auto"


def test_openai_high_detail_responses_model_formats_user_and_tool_images_without_mutating() -> None:
    user_block = _image_block()
    none_block = _image_block(detail=None)
    explicit_block = _image_block(detail="low")
    tool_result: Any = {
        "toolUseId": "call_img",
        "status": "success",
        "content": [
            {"text": "captured"},
            _image_block(),
            _image_block(detail="auto"),
        ],
    }
    user_snapshot = copy.deepcopy(user_block)
    tool_snapshot = copy.deepcopy(tool_result)

    formatted_user = OpenAIHighDetailResponsesModel._format_request_message_content(user_block)
    formatted_none = OpenAIHighDetailResponsesModel._format_request_message_content(none_block)
    formatted_explicit = OpenAIHighDetailResponsesModel._format_request_message_content(explicit_block)
    formatted_tool = OpenAIHighDetailResponsesModel._format_request_tool_message(tool_result)

    assert formatted_user["detail"] == "high"
    assert formatted_none["detail"] == "high"
    assert formatted_explicit["detail"] == "low"
    assert formatted_tool["output"][1]["detail"] == "high"
    assert formatted_tool["output"][2]["detail"] == "auto"
    assert user_block == user_snapshot
    assert tool_result == tool_snapshot

    # Base Strands class remains completely unpatched.
    base_formatted = OpenAIResponsesModel._format_request_message_content(_image_block())
    assert "detail" not in base_formatted


def test_importing_strands_model_factory_leaves_openai_sdk_unloaded() -> None:
    finished = subprocess.run(
        [
            sys.executable,
            "-W",
            "ignore",
            "-c",
            (
                "import json, sys; "
                "import custom_agents.litellm_compatibility; "
                "import custom_agents.strands_model_factory; "
                "print(json.dumps({name: name in sys.modules for name in "
                "('openai', 'strands.models.openai', 'strands.models.openai_responses', 'litellm')}))"
            ),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert finished.returncode == 0, finished.stderr[-4000:]
    report = json.loads(finished.stdout.strip().splitlines()[-1])
    assert report == {
        "openai": False,
        "strands.models.openai": False,
        "strands.models.openai_responses": False,
        "litellm": False,
    }
