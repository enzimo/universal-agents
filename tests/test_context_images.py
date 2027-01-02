"""Tests for media token estimation, provider rules, and batched context-image replacement."""

from __future__ import annotations

import ast
import asyncio
import copy
import hashlib
import json
import logging
import random
import re
import struct
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from strands.hooks import AfterModelCallEvent, AfterToolCallEvent, BeforeModelCallEvent
from strands.models.model import CacheConfig, Model

from custom_agents.context_engine.base import ContextAssemblyRequest, ContextBudgetExceededError
from custom_agents.context_engine.default import ContextEngineAdapters, DefaultContextEngine
from custom_agents.context_images import (
    BINARY_DOCUMENT_ESTIMATE_TOKENS,
    detect_provider_family,
    estimate_document_tokens,
    estimate_image_tokens,
    estimate_messages_media_tokens,
    install_media_token_counting,
    parse_image_dimensions,
    rebind_media_token_counting,
    replace_old_context_images,
)
from custom_agents.filtered_tool_result_context import FilteredToolResultConversationManager
from custom_agents.prompt_caching import clone_model_with_cache_config
from custom_agents.strands_model_factory import StrandsModelFactoryConfig, build_strands_model
from custom_agents.token_estimation import count_message_tokens
from custom_agents.tool_result_offloader import (
    TaskAwareToolResultOffloader,
    TaskAwareWorkspaceStorage,
    ToolResultOffloaderConfig,
)
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_tools.local_media_context_tool import load_local_media_for_model_context
from custom_tools.task_uploads import TaskUpload
from default_values import AGENT_DEFAULTS
from runtime_settings.agents import AgentRuntimeDefaultsSettings, AgentRuntimeOverrideSettings
from runtime_settings.instance_config import _INSTANCE_CONFIG_COMMENTS


# ---------------------------------------------------------------------------
# Minimal valid image and PDF builders (stdlib only)
# ---------------------------------------------------------------------------


def make_png_bytes(width: int, height: int, *, pad_bytes: int = 0) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    base = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + b"\x00\x00\x00\x00"
    if pad_bytes > 0:
        base += b"\x00" * pad_bytes
    return base


def make_gif_bytes(width: int, height: int, *, version: bytes = b"GIF89a") -> bytes:
    return version + struct.pack("<HH", width, height) + b"\x00\x00\x00"


def make_webp_vp8_bytes(width: int, height: int) -> bytes:
    payload = b"\x00\x00\x00\x9d\x01\x2a" + struct.pack("<HH", width & 0x3FFF, height & 0x3FFF)
    return b"RIFF" + struct.pack("<I", 12 + len(payload)) + b"WEBP" + b"VP8 " + struct.pack("<I", len(payload)) + payload


def make_webp_vp8l_bytes(width: int, height: int) -> bytes:
    bits = ((width - 1) & 0x3FFF) | (((height - 1) & 0x3FFF) << 14)
    payload = b"\x2f" + struct.pack("<I", bits) + b"\x00\x00\x00\x00\x00"
    return b"RIFF" + struct.pack("<I", 12 + len(payload)) + b"WEBP" + b"VP8L" + struct.pack("<I", len(payload)) + payload


def make_webp_vp8x_bytes(width: int, height: int) -> bytes:
    payload = (
        b"\x00\x00\x00\x00"
        + (width - 1).to_bytes(3, "little")
        + (height - 1).to_bytes(3, "little")
    )
    return b"RIFF" + struct.pack("<I", 12 + len(payload)) + b"WEBP" + b"VP8X" + struct.pack("<I", len(payload)) + payload


def make_jpeg_bytes(
    width: int,
    height: int,
    *,
    sof_marker: int = 0xC0,
    app_segments: list[tuple[int, bytes]] | None = None,
) -> bytes:
    parts = [b"\xff\xd8"]
    for marker, body in app_segments or []:
        parts.append(bytes([0xFF, marker]) + struct.pack(">H", len(body) + 2) + body)
    sof_body = struct.pack(">BHHB", 8, height, width, 3)
    parts.append(bytes([0xFF, sof_marker]) + struct.pack(">H", len(sof_body) + 2) + sof_body)
    parts.append(b"\xff\xd9")
    return b"".join(parts)


class _DummyStrandsModel(Model):
    """Minimal Model subclass using Strands' real heuristic Model.count_tokens."""

    def __init__(
        self,
        model_id: str,
        *,
        use_native_token_count: bool = False,
        native_value: int = 999,
        context_window_limit: int | None = None,
    ) -> None:
        self.config: dict[str, Any] = {
            "model_id": model_id,
            "use_native_token_count": use_native_token_count,
        }
        self._native_value = native_value
        self._window_limit = context_window_limit

    @property
    def context_window_limit(self) -> int | None:
        return self._window_limit

    def update_config(self, **model_config: Any) -> None:
        self.config.update(model_config)

    def get_config(self) -> dict[str, Any]:
        return dict(self.config)

    def estimate_utilization(self, projected_tokens: int) -> float:
        limit = getattr(self, "context_window_limit", None) or 200_000
        return projected_tokens / limit

    async def count_tokens(
        self,
        messages: Any,
        tool_specs: Any = None,
        system_prompt: Any = None,
        system_prompt_content: Any = None,
    ) -> int:
        if self.config.get("use_native_token_count") is True:
            return self._native_value
        return await super().count_tokens(messages, tool_specs, system_prompt, system_prompt_content)

    async def stream(self, *args: Any, **kwargs: Any):  # pragma: no cover
        if False:
            yield {}

    async def structured_output(self, *args: Any, **kwargs: Any):  # pragma: no cover
        if False:
            yield {}


def _make_storage(tmp_path: Path, *, task_id: str = "task-img-1") -> TaskAwareWorkspaceStorage:
    storage = TaskAwareWorkspaceStorage(
        artifact_root=tmp_path / "tool_results",
        team_id="team-1",
        agent_id="agent-1",
        named_agent_type="worker",
    )
    storage.identity_for = lambda _agent: {  # type: ignore[method-assign]
        "task_id": task_id,
        "conversation_id": "conv-1",
        "team_id": "team-1",
        "agent_id": "agent-1",
        "named_agent_type": "worker",
    }
    return storage


def _tool_image_pair(
    tool_use_id: str,
    img_bytes: bytes,
    *,
    attachment_id: str = "",
    filename: str = "",
    path: str = "",
    content_type: str = "image/png",
    tool_name: str = "load_local_media_for_model_context",
    wrap_call_tool: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    tool_input: dict[str, Any] = {}
    label: dict[str, Any] = {
        "loaded_into_model_context": True,
        "message": "The following native content block is included in this tool result.",
        "content_type": content_type,
        "media_kind": "image",
        "size_bytes": len(img_bytes),
    }
    if attachment_id:
        tool_input["attachment_id"] = attachment_id
        label["attachment_id"] = attachment_id
    if filename:
        label["filename"] = filename
    if path:
        tool_input["path"] = path
        label["path"] = path
    if wrap_call_tool:
        tool_use = {"toolUseId": tool_use_id, "name": "call_tool", "input": {"name": tool_name, "inputs": tool_input}}
    else:
        tool_use = {"toolUseId": tool_use_id, "name": tool_name, "input": tool_input}
    assistant_msg = {"role": "assistant", "content": [{"toolUse": tool_use}]}
    user_msg = {
        "role": "user",
        "content": [
            {
                "toolResult": {
                    "toolUseId": tool_use_id,
                    "status": "success",
                    "content": [
                        {"text": json.dumps(label, sort_keys=True)},
                        {"image": {"format": "png", "source": {"bytes": img_bytes}}},
                    ],
                }
            }
        ],
    }
    return assistant_msg, user_msg


def _count_live_images_and_bytes(messages: list[dict[str, Any]]) -> tuple[int, int]:
    images = total_bytes = 0
    for msg in messages:
        for block in msg.get("content", []) or []:
            if not isinstance(block, dict):
                continue
            if isinstance(img := block.get("image"), dict):
                images += 1
                raw = img.get("source", {}).get("bytes")
                if isinstance(raw, (bytes, bytearray)):
                    total_bytes += len(raw)
            if isinstance(tr := block.get("toolResult"), dict):
                for item in tr.get("content", []) or []:
                    if isinstance(item, dict) and isinstance(img := item.get("image"), dict):
                        images += 1
                        raw = img.get("source", {}).get("bytes")
                        if isinstance(raw, (bytes, bytearray)):
                            total_bytes += len(raw)
    return images, total_bytes


def _parse_suggested_load_call(text: str) -> dict[str, Any]:
    match = re.search(r"load_local_media_for_model_context\(([^)]*)\)", text)
    assert match is not None, f"Missing suggested reload call in: {text!r}"
    call_expr = ast.parse(f"f({match.group(1)})", mode="eval").body
    assert isinstance(call_expr, ast.Call)
    return {kw.arg: ast.literal_eval(kw.value) for kw in call_expr.keywords if kw.arg is not None}


# ---------------------------------------------------------------------------
# Bounded header parsing (PNG, GIF, WebP, JPEG + corrupt/large metadata)
# ---------------------------------------------------------------------------


def test_parse_image_dimensions_supported_formats() -> None:
    assert parse_image_dimensions(make_png_bytes(1920, 1080)) == (1920, 1080)
    assert parse_image_dimensions(make_gif_bytes(640, 480, version=b"GIF87a")) == (640, 480)
    assert parse_image_dimensions(make_gif_bytes(800, 600, version=b"GIF89a")) == (800, 600)
    assert parse_image_dimensions(make_webp_vp8_bytes(1280, 720)) == (1280, 720)
    assert parse_image_dimensions(make_webp_vp8l_bytes(1024, 768)) == (1024, 768)
    assert parse_image_dimensions(make_webp_vp8x_bytes(2560, 1440)) == (2560, 1440)
    assert parse_image_dimensions(make_jpeg_bytes(4032, 3024, sof_marker=0xC0)) == (4032, 3024)
    assert parse_image_dimensions(make_jpeg_bytes(1920, 1080, sof_marker=0xC2)) == (1920, 1080)


def test_parse_jpeg_dimensions_with_over_64kib_metadata() -> None:
    app_segments = [
        (0xE1, b"Exif\x00\x00" + b"A" * 40_000),
        (0xE2, b"ICC_PROFILE\x00" + b"B" * 40_000),
    ]
    jpeg = make_jpeg_bytes(4032, 3024, app_segments=app_segments)
    assert len(jpeg) > 65_536
    assert parse_image_dimensions(jpeg) == (4032, 3024)


@pytest.mark.parametrize(
    "bad_input",
    [
        None,
        "",
        123,
        b"",
        b"short",
        b"\x89PNG\r\n\x1a\n" + b"\x00" * 10,
        make_png_bytes(0, 100),
        make_png_bytes(200_000, 100),
        b"RIFF\x10\x00\x00\x00WEBPBAD " + b"\x00" * 30,
        b"\xff\xd8\xff\xe1\x00\x01\x00\x00",
        b"\xff\xd8" + b"\xff" * 1000 + b"\xc0",
        b"\xff\xd8\xff\xda\x00\x08\x00\x00\x00\x00\x00\x00",
        b"not an image at all" * 20,
    ],
)
def test_parse_image_dimensions_malformed_returns_none_without_raising(bad_input: Any) -> None:
    assert parse_image_dimensions(bad_input) is None


# ---------------------------------------------------------------------------
# Provider-family detection on real built models & token rules
# ---------------------------------------------------------------------------


def test_detect_provider_family_on_real_built_models() -> None:
    cases = [
        (StrandsModelFactoryConfig(provider="anthropic", model_id="claude-sonnet-4-7"), "anthropic"),
        (StrandsModelFactoryConfig(provider="anthropic", model_id="custom-alias"), "anthropic"),
        (StrandsModelFactoryConfig(provider="gemini", model_id="gemini-3-pro"), "gemini"),
        (StrandsModelFactoryConfig(provider="gemini", model_id="custom-alias"), "gemini"),
        (StrandsModelFactoryConfig(provider="openai", model_id="gpt-5.6"), "openai"),
        (StrandsModelFactoryConfig(provider="xai", model_id="grok-4"), "openai"),
        (StrandsModelFactoryConfig(provider="bedrock", model_id="us.anthropic.claude-opus-4-7-v1:0"), "anthropic"),
        (
            StrandsModelFactoryConfig(
                provider="litellm", model_id="claude-sonnet-4-7", litellm_api_mode="chat_completions"
            ),
            "anthropic",
        ),
        (
            StrandsModelFactoryConfig(
                provider="litellm",
                model_id="claude-sonnet-4-7",
                litellm_api_mode="responses",
                litellm_api_base="http://127.0.0.1:4000/v1",
            ),
            "anthropic",
        ),
        (
            StrandsModelFactoryConfig(
                provider="litellm", model_id="team-vision", litellm_api_mode="chat_completions"
            ),
            "unknown",
        ),
        (
            StrandsModelFactoryConfig(
                provider="litellm",
                model_id="team-vision",
                litellm_api_mode="responses",
                litellm_api_base="http://127.0.0.1:4000/v1",
            ),
            "unknown",
        ),
        (
            StrandsModelFactoryConfig(
                provider="litellm",
                model_id="openrouter/google/gemini-3-flash",
                litellm_api_mode="chat_completions",
            ),
            "gemini",
        ),
        (
            StrandsModelFactoryConfig(
                provider="litellm",
                model_id="openai/gpt-5.5",
                litellm_api_mode="responses",
                litellm_api_base="http://127.0.0.1:4000/v1",
            ),
            "openai",
        ),
    ]
    for cfg, expected_family in cases:
        model = build_strands_model(cfg)
        assert detect_provider_family(model) == expected_family, (cfg.provider, cfg.model_id, cfg.litellm_api_mode)

    # Claude behind LiteLLM Responses counts a 4032x3024 photo as Anthropic (4,784),
    # while an unrecognised alias on LiteLLM Responses falls back to 'unknown' (14,364).
    litellm_claude_responses = build_strands_model(
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="claude-sonnet-4-7",
            litellm_api_mode="responses",
            litellm_api_base="http://127.0.0.1:4000/v1",
        )
    )
    litellm_alias_responses = build_strands_model(
        StrandsModelFactoryConfig(
            provider="litellm",
            model_id="team-vision",
            litellm_api_mode="responses",
            litellm_api_base="http://127.0.0.1:4000/v1",
        )
    )
    photo = make_jpeg_bytes(4032, 3024)
    msgs = [{"role": "user", "content": [{"image": {"format": "jpeg", "source": {"bytes": photo}}}]}]
    assert estimate_messages_media_tokens(msgs, model=litellm_claude_responses) == 4_784
    assert estimate_messages_media_tokens(msgs, model=litellm_alias_responses) == 14_364


def test_provider_image_rules_match_documented_example_sizes() -> None:
    assert estimate_image_tokens((4032, 3024), family="openai") == 14_364
    assert estimate_image_tokens((1920, 1080), family="openai") == 2_448
    assert estimate_image_tokens((1024, 1024), family="openai") == 1_229
    assert estimate_image_tokens((10_000, 10_000), family="openai") == 36_000

    assert estimate_image_tokens((3840, 2160), family="anthropic") == 4_784
    assert estimate_image_tokens((2576, 2576), family="anthropic") == 4_784
    assert estimate_image_tokens((1000, 1000), family="anthropic") == 1_296

    assert estimate_image_tokens((256, 256), family="gemini") == 1_120
    assert estimate_image_tokens((1920, 1080), family="gemini") == 1_548

    for dims in ((256, 256), (1920, 1080), (3840, 2160), (4032, 3024)):
        assert estimate_image_tokens(dims, family="unknown") == max(
            estimate_image_tokens(dims, family="anthropic"),
            estimate_image_tokens(dims, family="openai"),
            estimate_image_tokens(dims, family="gemini"),
        )

    assert estimate_image_tokens(None, family="anthropic") == 4_784
    assert estimate_image_tokens(None, family="openai") == 4_916
    assert estimate_image_tokens(None, family="gemini") == 2_322
    assert estimate_image_tokens(None, family="unknown") == 4_916


# ---------------------------------------------------------------------------
# Fixed binary document estimate, bounded fuzzing, and safe fallback
# ---------------------------------------------------------------------------


def test_manager_keeps_older_text_results_after_4mb_scanned_pdf_loaded(tmp_path: Path) -> None:
    model = install_media_token_counting(_DummyStrandsModel("claude-sonnet-4-7", context_window_limit=200_000))
    manager = FilteredToolResultConversationManager(
        storage=_make_storage(tmp_path),
        model=model,
    )
    messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": "Inspect the scan."}]}]
    original_texts: list[str] = []
    for idx in range(10):
        text = f"result-{idx} " + ("alpha beta gamma delta " * 80)
        original_texts.append(text)
        messages.append({"role": "assistant", "content": [{"toolUse": {"toolUseId": f"t-{idx}", "name": "read", "input": {}}}]})
        messages.append({"role": "user", "content": [{"toolResult": {"toolUseId": f"t-{idx}", "status": "success", "content": [{"text": text}]}}]})
    messages.append({"role": "assistant", "content": [{"toolUse": {"toolUseId": "t-scan", "name": "load_local_media_for_model_context", "input": {}}}]})
    scan_4mb = b"%PDF-1.5\n5 0 obj << /Length 4194304 >> stream\n" + (b"\x00" * (4 * 1024 * 1024)) + b"\nendstream endobj\n%%EOF\n"
    messages.append(
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "t-scan",
                        "status": "success",
                        "content": [
                            {"text": '{"loaded_into_model_context": true, "filename": "scan.pdf"}'},
                            {"document": {"format": "pdf", "name": "scan", "source": {"bytes": scan_4mb}}},
                        ],
                    }
                }
            ],
        }
    )
    agent = SimpleNamespace(model=model, messages=messages)
    for _ in range(2):
        before = BeforeModelCallEvent(agent=agent, invocation_state={})
        manager._on_before_model_call(before)
        manager._on_after_model_call(
            AfterModelCallEvent(agent=agent, invocation_state={}, stop_response=SimpleNamespace(stop_reason="tool_use"))
        )

    kept_texts = [
        messages[2 + 2 * idx]["content"][0]["toolResult"]["content"][0]["text"]
        for idx in range(10)
    ]
    assert kept_texts == original_texts


def test_estimate_document_tokens_binary_fixed_and_text_by_length() -> None:
    pdf_small = b"%PDF-1.4\n<< /Type /Pages /Count 3 >>\n%%EOF"
    pdf_large = b"%PDF-1.5\n" + (b"\x00" * (4 * 1024 * 1024)) + b"\n%%EOF"
    for family in ("anthropic", "openai", "gemini", "unknown"):
        assert estimate_document_tokens({"format": "pdf", "name": "small", "source": {"bytes": pdf_small}}, family=family) == BINARY_DOCUMENT_ESTIMATE_TOKENS
        assert estimate_document_tokens({"format": "pdf", "name": "large", "source": {"bytes": pdf_large}}, family=family) == BINARY_DOCUMENT_ESTIMATE_TOKENS
        assert estimate_document_tokens({"format": "docx", "source": {"bytes": b"PK\x03\x04" + b"0" * 5000}}, family=family) == BINARY_DOCUMENT_ESTIMATE_TOKENS
        assert estimate_document_tokens({"format": "xlsx", "source": {"bytes": b"PK\x03\x04"}}, family=family) == BINARY_DOCUMENT_ESTIMATE_TOKENS
    assert estimate_document_tokens({"format": "txt", "source": {"bytes": b"a" * 400}}, family="anthropic") == 100
    assert estimate_document_tokens({"format": "md", "source": {"bytes": b"# title\n"}}, family="openai") == 2
    assert estimate_document_tokens({"format": "csv", "source": {"bytes": b""}}, family="gemini") == 0


def test_fuzz_crafted_headers_and_adversarial_pdfs_through_before_model_call(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Fuzz random and crafted image/PDF bytes and faulty blocks through _on_before_model_call."""
    model = install_media_token_counting(_DummyStrandsModel("claude-sonnet-4-7", context_window_limit=200_000))
    manager = FilteredToolResultConversationManager(storage=_make_storage(tmp_path), model=model)
    rng = random.Random(20270101)

    crafted_images: list[bytes] = [
        b"",
        b"\xff\xd8",
        b"\x89PNG\r\n\x1a\n" + b"\x00" * 40,
        b"GIF89a\x00\x00\x00\x00",
        b"RIFF\xff\xff\xff\xffWEBPVP8 " + b"\x00" * 40,
        b"RIFF\xff\xff\xff\xffWEBPVP8L\x2f" + b"\xff" * 40,
        b"RIFF\xff\xff\xff\xffWEBPVP8X" + b"\xff" * 40,
        # Adversarial JPEG: 500 APP1 segments, 1000 0xFF fill bytes, zero/1/65535 lengths.
        b"\xff\xd8" + (b"\xff\xe1\x00\x04ab" * 500) + b"\xff\xd9",
        b"\xff\xd8" + (b"\xff" * 1000) + b"\xc0\x00\x0b\x08\x00\x10\x00\x10\x03",
        b"\xff\xd8\xff\xe1\x00\x00" + b"\x00" * 64,
        b"\xff\xd8\xff\xe1\x00\x01" + b"\x00" * 64,
        b"\xff\xd8\xff\xe1\xff\xff" + b"\x00" * 64,
        b"\xff\xd8" + (b"\xff\x00" * 300) + (b"\xff\xd0" * 300),
        make_jpeg_bytes(4032, 3024, app_segments=[(0xE1, b"A" * 1000) for _ in range(300)]),
    ]
    prefixes = (b"", b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a", b"RIFF", b"\xff\xd8")
    for idx in range(120):
        prefix = prefixes[idx % len(prefixes)]
        size = rng.choice((0, 1, 8, 12, 24, 30, 64, 512, 4096))
        crafted_images.append(prefix + rng.randbytes(size))

    # Adversarial PDFs: 5,000-digit /Count and 32,000 '>>' + 1,024 '/Type /Pages'.
    adversarial_pdfs = [
        b"%PDF-1.4\n<< /Type /Pages /Count " + (b"9" * 5000) + b" >>\n%%EOF\n",
        b"%PDF-1.4\n<<" + (b">>" * 32_000) + (b"/Type /Pages " * 1024) + b"\n%%EOF\n",
        b"%PDF-1.5\n<< /Type /ObjStm /Length " + (b"9" * 5000) + b" >> stream\n" + rng.randbytes(256) + b"\nendstream\n",
    ]

    started = time.monotonic()
    for idx, payload in enumerate(crafted_images):
        messages = [
            {
                "role": "user",
                "content": [
                    {"text": f"fuzz-{idx}"},
                    {"image": {"format": "jpeg", "source": {"bytes": payload}}},
                ],
            }
        ]
        agent = SimpleNamespace(model=model, messages=messages)
        manager._on_before_model_call(BeforeModelCallEvent(agent=agent, invocation_state={}))
        assert count_message_tokens(model, messages) > 0

    for idx, pdf_bytes in enumerate(adversarial_pdfs):
        messages = [
            {
                "role": "user",
                "content": [
                    {"text": f"pdf-{idx}"},
                    {"document": {"format": "pdf", "name": f"bad-{idx}", "source": {"bytes": pdf_bytes}}},
                ],
            }
        ]
        agent = SimpleNamespace(model=model, messages=messages)
        manager._on_before_model_call(BeforeModelCallEvent(agent=agent, invocation_state={}))
        assert estimate_messages_media_tokens(messages, model=model) == BINARY_DOCUMENT_ESTIMATE_TOKENS

    elapsed = time.monotonic() - started
    assert elapsed < 5.0, f"Fuzzing 130+ crafted payloads took too long: {elapsed:.2f}s"

    # Faulty mapping raising inside media estimation must fall back and log at DEBUG, never failing a turn.
    class _ExplodingSource(dict):
        def get(self, key: str, default: Any = None) -> Any:
            raise RuntimeError("boom in source")

    faulty_messages = [
        {
            "role": "user",
            "content": [
                {"image": {"format": "png", "source": _ExplodingSource()}},
                {"document": {"format": "pdf", "source": _ExplodingSource()}},
            ],
        }
    ]
    agent = SimpleNamespace(model=model, messages=faulty_messages)
    with caplog.at_level(logging.DEBUG, logger="custom_agents.context_images"):
        manager._on_before_model_call(BeforeModelCallEvent(agent=agent, invocation_state={}))
        tokens = estimate_messages_media_tokens(faulty_messages, model=model)
    assert tokens == 4_784 + BINARY_DOCUMENT_ESTIMATE_TOKENS
    assert any("Falling back to default image token estimate" in rec.message for rec in caplog.records)
    assert any("Falling back to default document token estimate" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# Wrapper, factory wiring, clone rebinding, native count skip
# ---------------------------------------------------------------------------


def test_model_wrapper_counts_user_and_tool_images_and_skips_native_counts() -> None:
    img_bytes = make_png_bytes(1920, 1080)
    messages = [
        {"role": "user", "content": [{"text": "Compare."}, {"image": {"format": "png", "source": {"bytes": img_bytes}}}]},
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "t1",
                        "status": "success",
                        "content": [{"text": "{}"}, {"image": {"format": "png", "source": {"bytes": img_bytes}}}],
                    }
                }
            ],
        },
    ]
    model = _DummyStrandsModel("gpt-5.6", use_native_token_count=False)
    baseline = count_message_tokens(model, messages)
    install_media_token_counting(model)
    assert count_message_tokens(model, messages) == baseline + 2 * 2_448

    native_model = install_media_token_counting(
        _DummyStrandsModel("claude-sonnet-4-7", use_native_token_count=True, native_value=777)
    )
    assert count_message_tokens(native_model, messages) == 777


def test_build_strands_model_and_cache_clone_preserve_media_counting() -> None:
    model = build_strands_model(StrandsModelFactoryConfig(provider="anthropic", model_id="claude-sonnet-4-7"))
    img_bytes = make_png_bytes(3840, 2160)
    messages = [{"role": "user", "content": [{"image": {"format": "png", "source": {"bytes": img_bytes}}}]}]

    direct_count = asyncio.run(model.count_tokens(messages))
    assert direct_count >= 4_784

    dummy = install_media_token_counting(_DummyStrandsModel("claude-sonnet-4-7"))
    dummy_clone = clone_model_with_cache_config(dummy, CacheConfig(strategy="anthropic"))
    dummy_clone.config["use_native_token_count"] = True
    assert count_message_tokens(dummy_clone, messages) == dummy_clone._native_value
    assert count_message_tokens(dummy, messages) >= 4_784
    rebind_media_token_counting(dummy_clone)


# ---------------------------------------------------------------------------
# Offloader preserves media under default 9,000 cap
# ---------------------------------------------------------------------------


def test_tool_result_offloader_keeps_media_intact_under_default_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default_cap = int(AGENT_DEFAULTS.max_tool_result_tokens_per_call.value)
    assert default_cap == 9000
    model = install_media_token_counting(_DummyStrandsModel("gpt-5.6"))
    offloader = TaskAwareToolResultOffloader(
        config=ToolResultOffloaderConfig(max_tokens_per_call=default_cap, hygiene_enabled=False),
        model=model,
        artifact_root=tmp_path / "tool_results",
    )
    agent = SimpleNamespace(model=model, id="a1", team_id="t1", named_agent_type="worker")

    import custom_agents.tool_result_offloader as offloader_mod

    dump_calls = 0
    real_dumps = offloader_mod._safe_json_dumps

    def spy_dumps(value: Any) -> str:
        nonlocal dump_calls
        dump_calls += 1
        return real_dumps(value)

    monkeypatch.setattr(offloader_mod, "_safe_json_dumps", spy_dumps)

    pdf_20 = b"%PDF-1.4\n<< /Type /Pages /Count 20 >>\n%%EOF"
    pdf_event = AfterToolCallEvent(
        agent=agent,
        selected_tool=None,
        tool_use={"toolUseId": "tu-pdf", "name": "load_local_media_for_model_context", "input": {}},
        invocation_state={},
        result={
            "toolUseId": "tu-pdf",
            "status": "success",
            "content": [{"text": "{}"}, {"document": {"format": "pdf", "name": "manual", "source": {"bytes": pdf_20}}}],
        },
    )
    offloader._after_tool_call(pdf_event)
    assert [list(b.keys())[0] for b in pdf_event.result["content"]] == ["text", "document"]
    assert dump_calls == 0

    photo = make_jpeg_bytes(4032, 3024)
    imgs_event = AfterToolCallEvent(
        agent=agent,
        selected_tool=None,
        tool_use={"toolUseId": "tu-imgs", "name": "load_local_media_for_model_context", "input": {}},
        invocation_state={},
        result={
            "toolUseId": "tu-imgs",
            "status": "success",
            "content": [{"text": "{}"}] + [{"image": {"format": "jpeg", "source": {"bytes": photo}}} for _ in range(3)],
        },
    )
    offloader._after_tool_call(imgs_event)
    assert [list(b.keys())[0] for b in imgs_event.result["content"]] == ["text", "image", "image", "image"]
    assert dump_calls == 0

    big_text = "word " * 15_000
    mixed_event = AfterToolCallEvent(
        agent=agent,
        selected_tool=None,
        tool_use={"toolUseId": "tu-mixed", "name": "custom_tool", "input": {}},
        invocation_state={},
        result={"toolUseId": "tu-mixed", "status": "success", "content": [{"text": big_text}, {"image": {"format": "jpeg", "source": {"bytes": photo}}}]},
    )
    offloader._after_tool_call(mixed_event)
    assert [list(b.keys())[0] for b in mixed_event.result["content"]] == ["text", "image"]
    assert json.loads(mixed_event.result["content"][0]["text"])["offloaded_tool_result"] is True
    assert mixed_event.result["content"][1]["image"]["source"]["bytes"] == photo
    assert dump_calls >= 1


# ---------------------------------------------------------------------------
# Protection rules, direct user images, providers, BeforeModelCallEvent
# ---------------------------------------------------------------------------


def test_direct_user_images_never_replaced_even_after_forced_structured_output_prompt() -> None:
    photo = make_png_bytes(800, 600)
    messages = [
        {
            "role": "user",
            "content": [{"text": "Analyze all 7 photos."}]
            + [{"image": {"format": "png", "source": {"bytes": photo}}} for _ in range(7)],
        },
        {"role": "assistant", "content": [{"text": "Here is my analysis in plain text."}]},
        # Strands appends this user message when forcing structured output after a text reply.
        {"role": "user", "content": [{"text": "Please return your response using the structured output tool."}]},
    ]
    summary = replace_old_context_images(messages, max_images=4, force_to_limit=True)
    assert summary.replaced_count == 0
    assert summary.total_before == 0
    assert summary.kept_count == 0
    assert _count_live_images_and_bytes(messages)[0] == 7


def test_unseen_tool_image_is_never_replaced() -> None:
    img = make_png_bytes(1000, 1000)
    messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": "Check these."}]}]
    # Single unseen tool result carrying 8 images (no assistant message after it yet).
    messages.append({"role": "assistant", "content": [{"toolUse": {"toolUseId": "tu-batch", "name": "multi_img", "input": {}}}]})
    messages.append(
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "tu-batch",
                        "status": "success",
                        "content": [{"image": {"format": "png", "source": {"bytes": img}}} for _ in range(8)],
                    }
                }
            ],
        }
    )
    summary = replace_old_context_images(messages, max_images=4, force_to_limit=True)
    assert summary.replaced_count == 0
    assert _count_live_images_and_bytes(messages)[0] == 8


def test_replaced_messages_stay_valid_for_every_strands_provider_formatter() -> None:
    img = make_png_bytes(1000, 800)
    messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": "Inspect images."}]}]
    for idx in range(1, 8):
        a_msg, u_msg = _tool_image_pair(f"tu-{idx}", img, attachment_id=f"att-{idx}", filename=f"shot_{idx}.png")
        messages.extend([a_msg, u_msg])
    # Assistant answered about 1..6; image 7 is still unseen.
    # Move assistant message before image 7 already exists, so messages 1..6 are before last assistant!
    summary = replace_old_context_images(messages, max_images=4)
    assert summary.replaced_count == 3
    assert summary.kept_count == 4

    # Format the post-replacement transcript through every real Strands provider adapter.
    from strands.models.anthropic import AnthropicModel

    anthropic_model = AnthropicModel(client_args={"api_key": "test-key"}, model_id="claude-sonnet-4-7", max_tokens=1024)
    req_anthropic = anthropic_model.format_request(messages)
    assert len(req_anthropic["messages"]) > 0

    bedrock_model = build_strands_model(StrandsModelFactoryConfig(provider="bedrock", model_id="us.anthropic.claude-sonnet-4-7-v1:0"))
    req_bedrock = bedrock_model.format_request(messages)
    assert len(req_bedrock["messages"]) > 0

    openai_responses = build_strands_model(StrandsModelFactoryConfig(provider="openai", model_id="gpt-5.6"))
    req_responses = openai_responses._format_request(messages)
    assert len(req_responses["input"]) > 0

    openai_chat = build_strands_model(StrandsModelFactoryConfig(provider="custom-openai-chat", model_id="gpt-4o"))
    req_openai_chat = openai_chat.format_request(messages)
    assert len(req_openai_chat["messages"]) > 0

    gemini_model = build_strands_model(StrandsModelFactoryConfig(provider="gemini", model_id="gemini-3-pro"))
    req_gemini = gemini_model._format_request(messages, tool_specs=None, system_prompt=None, params=None)
    assert len(req_gemini["contents"]) > 0

    litellm_model = build_strands_model(StrandsModelFactoryConfig(provider="litellm", model_id="openai/gpt-5.5"))
    req_litellm = litellm_model.format_request(messages)
    assert len(req_litellm["messages"]) > 0


def test_real_before_model_call_event_handles_readonly_projected_tokens_conservatively(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = install_media_token_counting(_DummyStrandsModel("gpt-5.6", context_window_limit=100_000))
    manager = FilteredToolResultConversationManager(
        config={"max_images_per_request": 4},
        storage=_make_storage(tmp_path, task_id="task-proj-42"),
        model=model,
    )
    img = make_png_bytes(1920, 1080, pad_bytes=50_000)
    messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": "Start"}]}]
    # Add 6 seen images plus 1 huge seen text result, then 1 unseen 7th image (triggering batch replacement).
    big_seen_text = "log line entry with payload " * 6000
    messages.append({"role": "assistant", "content": [{"toolUse": {"toolUseId": "tu-bigtext", "name": "read", "input": {}}}]})
    messages.append({"role": "user", "content": [{"toolResult": {"toolUseId": "tu-bigtext", "status": "success", "content": [{"text": big_seen_text}]}}]})
    manager._seen_tool_result_ids.add("tu-bigtext")
    for idx in range(1, 8):
        a_msg, u_msg = _tool_image_pair(f"tu-img-{idx}", img, attachment_id=f"att-{idx}", filename=f"f{idx}.png")
        messages.extend([a_msg, u_msg])

    agent = SimpleNamespace(model=model, messages=messages)
    invocation_state: dict[str, Any] = {}
    # Real BeforeModelCallEvent whose projected_input_tokens property is read-only.
    # Projected 95,000 against 100,000 window: even after freeing 3 images (~7,300 tokens),
    # adjusted projection stays >= 87,000 (> 85% threshold) so pressure reduction MUST still run!
    event = BeforeModelCallEvent(agent=agent, invocation_state=invocation_state, projected_input_tokens=95_000)

    with caplog.at_level(logging.INFO):
        manager._on_before_model_call(event)

    assert _count_live_images_and_bytes(messages)[0] == 4
    # Projected pressure still fired and reduced the large seen text block.
    reduced_text = messages[2]["content"][0]["toolResult"]["content"][0]["text"]
    assert "artifact_only_context_reduction" in reduced_text
    accounting = invocation_state["request_state"][manager._PROJECTED_ACCOUNTING_KEY]
    assert accounting["projected_input_tokens"] < 95_000
    assert accounting["projected_input_tokens"] >= accounting["message_tokens"]
    # Structured log records event, count, and task_id.
    assert any(
        "event=context_images_replaced" in rec.message
        and "task_id=task-proj-42" in rec.message
        and "replaced_count=3" in rec.message
        for rec in caplog.records
    )

    # Case 1: freeing old images drops adjusted_projected below threshold_ratio (85%),
    # so the large seen text block must NOT be reduced.
    mgr_below = FilteredToolResultConversationManager(
        config={"max_images_per_request": 4},
        storage=_make_storage(tmp_path / "below", task_id="task-proj-below"),
        model=model,
    )
    msgs_below: list[dict[str, Any]] = [{"role": "user", "content": [{"text": "Start"}]}]
    msgs_below.append({"role": "assistant", "content": [{"toolUse": {"toolUseId": "tu-bigtext", "name": "read", "input": {}}}]})
    msgs_below.append({"role": "user", "content": [{"toolResult": {"toolUseId": "tu-bigtext", "status": "success", "content": [{"text": big_seen_text}]}}]})
    mgr_below._seen_tool_result_ids.add("tu-bigtext")
    for idx in range(1, 8):
        msgs_below.extend(_tool_image_pair(f"tu-img-{idx}", img, attachment_id=f"att-{idx}", filename=f"f{idx}.png"))
    state_below: dict[str, Any] = {}
    mgr_below._on_before_model_call(
        BeforeModelCallEvent(agent=SimpleNamespace(model=model, messages=msgs_below), invocation_state=state_below, projected_input_tokens=88_000)
    )
    acct_below = state_below["request_state"][mgr_below._PROJECTED_ACCOUNTING_KEY]
    assert acct_below["projected_input_tokens"] < 85_000
    assert msgs_below[2]["content"][0]["toolResult"]["content"][0]["text"] == big_seen_text

    # Case 2: when raw_projected - freed < remaining_tokens <= raw_projected,
    # adjusted_projected stays clamped at remaining_tokens.
    mgr_floor = FilteredToolResultConversationManager(
        config={"max_images_per_request": 4},
        storage=_make_storage(tmp_path / "floor", task_id="task-proj-floor"),
        model=model,
    )
    msgs_floor: list[dict[str, Any]] = [{"role": "user", "content": [{"text": "Start"}]}]
    for idx in range(1, 8):
        msgs_floor.extend(_tool_image_pair(f"tu-f-{idx}", img, attachment_id=f"att-f-{idx}"))
    rem_est = mgr_floor._message_token_count(msgs_floor[0:1] + msgs_floor[7:], agent=SimpleNamespace(model=model))
    raw_near_rem = rem_est + 2_500  # larger than remaining_tokens, but raw - 3*2448 < remaining_tokens
    state_floor: dict[str, Any] = {}
    mgr_floor._on_before_model_call(
        BeforeModelCallEvent(agent=SimpleNamespace(model=model, messages=msgs_floor), invocation_state=state_floor, projected_input_tokens=raw_near_rem)
    )
    acct_floor = state_floor["request_state"][mgr_floor._PROJECTED_ACCOUNTING_KEY]
    assert acct_floor["projected_input_tokens"] == acct_floor["message_tokens"]
    assert acct_floor["projected_input_tokens"] < raw_near_rem


# ---------------------------------------------------------------------------
# 12-image scripted turn (batched replacement, <=3 mutations, before/after report)
# ---------------------------------------------------------------------------


def _count_live_tool_and_direct_images(messages: list[dict[str, Any]]) -> tuple[int, int]:
    direct = tool_imgs = 0
    for msg in messages:
        for block in msg.get("content", []) or []:
            if not isinstance(block, dict):
                continue
            if isinstance(block.get("image"), dict):
                direct += 1
            if isinstance(tr := block.get("toolResult"), dict):
                for item in tr.get("content", []) or []:
                    if isinstance(item, dict) and isinstance(item.get("image"), dict):
                        tool_imgs += 1
    return direct, tool_imgs


def test_scripted_12_image_turn_batches_replacements_and_reports_savings(tmp_path: Path) -> None:
    model = install_media_token_counting(_DummyStrandsModel("claude-sonnet-4-7", context_window_limit=200_000))
    img = make_png_bytes(1920, 1080, pad_bytes=100_000)

    def run_scripted_turn(
        *,
        max_images_per_request: int | None,
        direct_user_images: int = 0,
    ) -> tuple[list[tuple[int, int, int]], int]:
        manager = FilteredToolResultConversationManager(
            config={"max_images_per_request": max_images_per_request},
            storage=_make_storage(tmp_path),
            model=model,
        )
        initial_content: list[dict[str, Any]] = [{"text": "Inspect 12 screenshots."}] + [
            {"image": {"format": "png", "source": {"bytes": img}}} for _ in range(direct_user_images)
        ]
        messages: list[dict[str, Any]] = [{"role": "user", "content": initial_content}]
        agent = SimpleNamespace(model=model, messages=messages)
        per_step: list[tuple[int, int, int]] = []
        prefix_changes = 0
        for step in range(1, 13):
            a_msg, u_msg = _tool_image_pair(f"tu-{step}", img, path=f"screens/s{step}.png")
            messages.extend([a_msg, u_msg])
            # Snapshot earlier messages BEFORE this step's model-call hook runs.
            before_prefix = [json.dumps(m, sort_keys=True, default=str) for m in messages[:-2]]
            manager._on_before_model_call(BeforeModelCallEvent(agent=agent, invocation_state={}))
            after_prefix = [json.dumps(m, sort_keys=True, default=str) for m in messages[:-2]]
            if before_prefix != after_prefix:
                prefix_changes += 1
            live_direct, live_tool = _count_live_tool_and_direct_images(messages)
            _, live_bytes = _count_live_images_and_bytes(messages)
            per_step.append((live_direct, live_tool, live_bytes))
            manager._on_after_model_call(
                AfterModelCallEvent(agent=agent, invocation_state={}, stop_response=SimpleNamespace(stop_reason="tool_use"))
            )
        return per_step, prefix_changes

    before_steps, before_changes = run_scripted_turn(max_images_per_request=None)
    after_steps, after_changes = run_scripted_turn(max_images_per_request=4)
    with_direct_steps, with_direct_changes = run_scripted_turn(max_images_per_request=4, direct_user_images=6)

    # Disabled mode sends all 1..12 images with zero replacements.
    assert [tool_i for _, tool_i, _ in before_steps] == list(range(1, 13))
    assert before_changes == 0

    # Default limit=4 (batch=2, trigger > 6): mutations <= 3, max loaded images <= 6.
    assert after_changes == 2
    assert after_changes <= 3
    assert [tool_i for _, tool_i, _ in after_steps] == [1, 2, 3, 4, 5, 6, 4, 5, 6, 4, 5, 6]
    assert max(tool_i for _, tool_i, _ in after_steps) <= 4 + 2

    # With 6 direct user images, batching still mutates earlier messages twice,
    # keeps loaded tool images <= limit + batch, and preserves all 6 direct images.
    assert with_direct_changes == 2
    assert with_direct_changes <= 3
    assert [tool_i for _, tool_i, _ in with_direct_steps] == [1, 2, 3, 4, 5, 6, 4, 5, 6, 4, 5, 6]
    assert all(direct_i == 6 for direct_i, _, _ in with_direct_steps)

    # Report images and bytes sent per step before and after the change.
    total_bytes_before = sum(b for _, _, b in before_steps)
    total_bytes_after = sum(b for _, _, b in after_steps)
    report_lines = [
        f"step {i:2d}: before={b_i:2d} imgs ({b_b:,} B) -> after={a_i:2d} imgs ({a_b:,} B)"
        for i, ((_, b_i, b_b), (_, a_i, a_b)) in enumerate(zip(before_steps, after_steps), start=1)
    ]
    print("\n".join(report_lines))
    assert total_bytes_after < total_bytes_before * 0.70


# ---------------------------------------------------------------------------
# Reload through existing tool, privacy guard, resume, model switch, compaction
# ---------------------------------------------------------------------------


def test_replaced_images_reload_via_suggested_call_and_never_leak_storage_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Workspace file with NO image suffix loaded with explicit content_type='image/png'.
    workspace_root = tmp_path / "workspaces"
    team_dir = workspace_root / "team"
    team_dir.mkdir(parents=True)
    suffixless_file = team_dir / "frame_01"
    workspace_img = make_png_bytes(640, 480)
    suffixless_file.write_bytes(workspace_img)

    # 2. Person upload stored in a private uploads folder (must NEVER appear in replacement text).
    uploads_dir = tmp_path / "state" / "uploads" / "secret-tenant-bucket"
    uploads_dir.mkdir(parents=True)
    upload_storage_file = uploads_dir / "blob_9f8e7d6c.bin"
    upload_img = make_png_bytes(800, 600)
    upload_storage_file.write_bytes(upload_img)

    class _LocatedUpload:
        path = upload_storage_file
        size_bytes = len(upload_img)

        @staticmethod
        def read_bytes(*, max_bytes: int) -> bytes:
            assert max_bytes >= len(upload_img)
            return upload_img

    fake_upload = TaskUpload(
        attachment=UserTaskAttachment(
            attachment_id="att-upload-42",
            filename="receipt.png",
            content_type="image/png",
            size_bytes=len(upload_img),
            sha256=hashlib.sha256(upload_img).hexdigest(),
        ),
        located=_LocatedUpload(),  # type: ignore[arg-type]
    )

    from runtime_wiring import wire_agent_ports

    wire_agent_ports()
    monkeypatch.setenv("WORKSPACE_DIR", str(workspace_root))
    monkeypatch.setattr("custom_tools.local_media_context_tool.open_task_upload", lambda aid: fake_upload if aid == "att-upload-42" else {"status": "error"})
    monkeypatch.setattr("custom_tools.local_media_context_tool.get_agent_ref", lambda: None)

    res_upload = load_local_media_for_model_context(attachment_id="att-upload-42")
    res_suffixless = load_local_media_for_model_context(path=str(suffixless_file), content_type="image/png")

    assert res_upload["status"] == "success"
    assert res_suffixless["status"] == "success"

    # Build a transcript where both images are seen and then 5 more images push them past limit=4 + batch=2.
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": "Inspect files."}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tu-up", "name": "call_tool", "input": {"name": "load_local_media_for_model_context", "inputs": {"attachment_id": "att-upload-42"}}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "tu-up", **res_upload}}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tu-ws", "name": "load_local_media_for_model_context", "input": {"path": str(suffixless_file), "content_type": "image/png"}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "tu-ws", **res_suffixless}}]},
    ]
    filler_img = make_png_bytes(512, 512)
    for idx in range(5):
        a_msg, u_msg = _tool_image_pair(f"tu-fill-{idx}", filler_img, attachment_id=f"att-fill-{idx}")
        messages.extend([a_msg, u_msg])

    summary = replace_old_context_images(messages, max_images=4)
    assert summary.replaced_count == 3

    upload_replacement = messages[2]["content"][0]["toolResult"]["content"][1]["text"]
    suffixless_replacement = messages[4]["content"][0]["toolResult"]["content"][1]["text"]

    # Both start with an explicit override of the sibling label.
    assert upload_replacement.startswith("This image is no longer included in the conversation")
    assert suffixless_replacement.startswith("This image is no longer included in the conversation")

    # Privacy guard: upload replacement NEVER leaks its storage path, even if a path field is present alongside attachment_id.
    assert "att-upload-42" in upload_replacement
    assert "receipt.png" in upload_replacement
    assert "secret-tenant-bucket" not in upload_replacement
    assert "state/uploads" not in upload_replacement
    assert str(upload_storage_file) not in upload_replacement
    # Sibling JSON label updated in the same batch.
    upload_sibling = json.loads(messages[2]["content"][0]["toolResult"]["content"][0]["text"])
    assert upload_sibling["loaded_into_model_context"] is False
    assert "included" not in upload_sibling["message"].lower()
    assert upload_sibling["attachment_id"] == "att-upload-42"

    leaked_path_msgs = [
        {"role": "user", "content": [{"text": "Check"}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tu-p", "name": "load_local_media_for_model_context", "input": {"attachment_id": "att-priv", "path": "/srv/state/uploads/private_blob.bin"}}}]},
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "tu-p",
                        "status": "success",
                        "content": [
                            {"text": json.dumps({"attachment_id": "att-priv", "filename": "nested/dir/id_card.png", "path": "/srv/state/uploads/private_blob.bin"})},
                            {"image": {"format": "png", "source": {"bytes": upload_img}}},
                        ],
                    }
                }
            ],
        },
        *_tool_image_pair("tu-keep", filler_img, attachment_id="att-keep"),
    ]
    assert replace_old_context_images(leaked_path_msgs, max_images=1, force_to_limit=True).replaced_count == 1
    priv_text = leaked_path_msgs[2]["content"][0]["toolResult"]["content"][1]["text"]
    assert 'attachment_id="att-priv"' in priv_text
    assert '("id_card.png")' in priv_text
    assert "/srv/state/uploads" not in priv_text
    assert "private_blob.bin" not in priv_text
    assert "nested/dir" not in priv_text

    # Execute the EXACT suggested calls through the real tool and verify identical bytes.
    upload_kwargs = _parse_suggested_load_call(upload_replacement)
    suffixless_kwargs = _parse_suggested_load_call(suffixless_replacement)
    assert suffixless_kwargs.get("content_type") == "image/png"

    reloaded_upload = load_local_media_for_model_context(**upload_kwargs)
    reloaded_suffixless = load_local_media_for_model_context(**suffixless_kwargs)

    assert reloaded_upload["status"] == "success"
    assert reloaded_upload["content"][1]["image"]["source"]["bytes"] == upload_img
    assert reloaded_suffixless["status"] == "success"
    assert reloaded_suffixless["content"][1]["image"]["source"]["bytes"] == workspace_img


def test_blank_control_chars_and_anonymous_tool_images_fallback_safely() -> None:
    img = make_png_bytes(500, 500)
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": "Start"}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tu-anon", "name": "browser_screenshot", "input": {}}}]},
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "tu-anon",
                        "status": "success",
                        "content": [
                            {"text": json.dumps({"attachment_id": " \x00\n\t ", "path": "\x1f   "})},
                            {"image": {"format": "png", "source": {"bytes": img}}},
                        ],
                    }
                }
            ],
        },
        {"role": "assistant", "content": [{"text": "Saw it."}]},
    ]
    summary = replace_old_context_images(messages, max_images=1, force_to_limit=True)
    # Only 1 image total == limit 1 -> not replaced yet.
    assert summary.replaced_count == 0
    # Add a second unseen image so total 2 > limit 1 -> replaces tu-anon.
    a_msg, u_msg = _tool_image_pair("tu-2", img, attachment_id="att-2")
    messages.extend([a_msg, u_msg])
    summary = replace_old_context_images(messages, max_images=1, force_to_limit=True)
    assert summary.replaced_count == 1
    replaced = messages[2]["content"][0]["toolResult"]["content"][1]["text"]
    assert "browser_screenshot" in replaced
    assert "load_local_media_for_model_context" not in replaced


def test_resumed_turn_model_switching_and_overflow_reduction(tmp_path: Path) -> None:
    claude = install_media_token_counting(_DummyStrandsModel("claude-sonnet-4-7", context_window_limit=200_000))
    openai = install_media_token_counting(_DummyStrandsModel("gpt-5.6", context_window_limit=200_000))
    photo = make_jpeg_bytes(4032, 3024)  # Claude: 4,784 vs OpenAI: 14,364

    messages: list[dict[str, Any]] = [{"role": "user", "content": [{"text": "Resume work"}]}]
    for idx in range(1, 7):
        a_msg, u_msg = _tool_image_pair(f"tu-{idx}", photo, attachment_id=f"att-{idx}")
        messages.extend([a_msg, u_msg])

    # Resumed turn: brand-new manager with empty _seen_tool_result_ids still knows images 1..5 were answered about.
    resumed_manager = FilteredToolResultConversationManager(
        config={"max_images_per_request": 4},
        storage=_make_storage(tmp_path),
        model=claude,
    )
    agent = SimpleNamespace(model=claude, messages=copy.deepcopy(messages))
    claude_tokens = resumed_manager._message_token_count(agent.messages, agent=agent)

    # Model switching mid-turn immediately updates image token estimation.
    agent.model = openai
    openai_tokens = resumed_manager._message_token_count(agent.messages, agent=agent)
    assert openai_tokens - claude_tokens == 6 * (14_364 - 4_784)

    # Overflow recovery (reduce_context) forces replacement down to limit=4 and counts measurable progress.
    resumed_manager.reduce_context(agent, invocation_state={})
    assert _count_live_images_and_bytes(agent.messages)[0] == 4


def _make_context_engine(
    *,
    model: Any,
    context_window_tokens: int,
    reserved_output_tokens: int,
) -> DefaultContextEngine:
    return DefaultContextEngine(
        agent_id="agent_1",
        logger=logging.getLogger("test.context_images"),
        task_manager=SimpleNamespace(
            get_task_info=lambda _tid: None,
            get_agent_execution_digest=lambda **_kw: "",
            render_earlier_turn_work_markdown=lambda _tid: "",
            render_execution_digest_markdown=lambda **_kw: "",
            summarize_task_history_markdown=lambda **_kw: "",
            render_task_query_history_markdown=lambda **_kw: "",
            render_task_runtime_timing_markdown=lambda *_a, **_kw: "",
        ),
        conversation_store=SimpleNamespace(
            get_latest_context_epoch=lambda _cid: None,
            get_turn_history=lambda **_kw: [],
            get_recent_turns=lambda *_a, **_kw: [],
        ),
        conversation_compactor=None,
        system_prompt="System prompt",
        context_window_tokens=context_window_tokens,
        reserved_output_tokens=reserved_output_tokens,
        model=model,
        adapters=ContextEngineAdapters(
            build_request_time_context=lambda _m: "",
            build_request_conversation_context=lambda _m, _t: "",
            build_team_routing_prompt_context=lambda: "",
            verified_person_of=lambda _m: None,
        ),
    )


def test_context_engine_counts_direct_media_without_refusing_on_estimate_alone(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = install_media_token_counting(_DummyStrandsModel("gpt-5.6"))
    engine = _make_context_engine(model=model, context_window_tokens=10_000, reserved_output_tokens=1_000)
    task = Task(task_id="t-direct-1", task_type=MessageMetaType.REQUEST, problem_statement="Inspect photo.")
    header = MessageHeader(from_agent_id="user", to_agent_id="agent_1", message_type=MessageMetaType.REQUEST)
    meta = MessageMeta(conversation_id="conv-1")

    base_request = ContextAssemblyRequest(
        incoming_content=task,
        incoming_header=header,
        incoming_meta=meta,
        identity_meta=meta,
        execution_task_id=task.task_id,
        incoming_message_json='{"problem_statement":"Inspect photo."}',
    )
    base_assembly = engine.assemble(base_request)

    small_img = make_png_bytes(1024, 1024)  # OpenAI: 1,229 tokens
    media_request = ContextAssemblyRequest(
        incoming_content=task,
        incoming_header=header,
        incoming_meta=meta,
        identity_meta=meta,
        execution_task_id=task.task_id,
        incoming_message_json='{"problem_statement":"Inspect photo."}',
        direct_media_blocks=({"image": {"format": "png", "source": {"bytes": small_img}}},),
    )
    media_assembly = engine.assemble(media_request)
    assert media_assembly.estimated_tokens >= base_assembly.estimated_tokens + 1_229
    assert any(
        entry["name"] == "direct_media_attachments" and entry["estimated_tokens"] >= 1_229
        for entry in media_assembly.source_lengths
    )

    # When direct media alone pushes the estimate past hard_limit, log a warning and send instead of raising.
    huge_img = make_jpeg_bytes(4032, 3024)
    media_over_request = ContextAssemblyRequest(
        incoming_content=task,
        incoming_header=header,
        incoming_meta=meta,
        identity_meta=meta,
        execution_task_id=task.task_id,
        incoming_message_json='{"problem_statement":"Inspect huge photo."}',
        direct_media_blocks=({"image": {"format": "jpeg", "source": {"bytes": huge_img}}},),
    )
    with caplog.at_level(logging.WARNING, logger="test.context_images"):
        media_over_assembly = engine.assemble(media_over_request)
    assert media_over_assembly.estimated_tokens > media_over_assembly.hard_limit_tokens
    assert any(w["warning"] == "context_soft_limit_reached" for w in media_over_assembly.warnings)
    assert any(w["warning"] == "context_hard_limit_exceeded_by_media_estimate" for w in media_over_assembly.warnings)
    assert any("only because of direct media estimates" in rec.message for rec in caplog.records)

    # Six-photo gpt-4o case: 128,000 window, 55,296 output reserve (hard limit 72,704),
    # six 4032x3024 photos (~86k estimated tokens) must not be refused.
    gpt4o_model = install_media_token_counting(_DummyStrandsModel("gpt-4o"))
    gpt4o_engine = _make_context_engine(
        model=gpt4o_model,
        context_window_tokens=128_000,
        reserved_output_tokens=55_296,
    )
    six_photo_request = ContextAssemblyRequest(
        incoming_content=task,
        incoming_header=header,
        incoming_meta=meta,
        identity_meta=meta,
        execution_task_id=task.task_id,
        incoming_message_json='{"problem_statement":"Compare all six photos."}',
        direct_media_blocks=tuple(
            {"image": {"format": "jpeg", "source": {"bytes": huge_img}}} for _ in range(6)
        ),
    )
    six_photo_assembly = gpt4o_engine.assemble(six_photo_request)
    assert six_photo_assembly.hard_limit_tokens == 72_704
    assert six_photo_assembly.estimated_tokens > six_photo_assembly.hard_limit_tokens
    assert any(w["warning"] == "context_hard_limit_exceeded_by_media_estimate" for w in six_photo_assembly.warnings)

    # Text alone exceeding hard_limit still raises ContextBudgetExceededError.
    huge_text_task = Task(
        task_id="t-direct-2",
        task_type=MessageMetaType.REQUEST,
        problem_statement="x " * 25_000,
    )
    text_overflow_request = ContextAssemblyRequest(
        incoming_content=huge_text_task,
        incoming_header=header,
        incoming_meta=meta,
        identity_meta=meta,
        execution_task_id=huge_text_task.task_id,
        incoming_message_json='{"problem_statement":"huge"}',
        direct_media_blocks=({"image": {"format": "png", "source": {"bytes": small_img}}},),
    )
    with pytest.raises(ContextBudgetExceededError):
        engine.assemble(text_overflow_request)


# ---------------------------------------------------------------------------
# Setting default, validation, upgrades, example config, and description
# ---------------------------------------------------------------------------


def test_max_images_per_request_setting_defaults_validation_and_docs() -> None:
    assert AGENT_DEFAULTS.inner_loop_context.value["max_images_per_request"] == 4

    # Missing key on an older config inherits default 4; explicit 0 or null stays disabled.
    upgraded = AgentRuntimeDefaultsSettings(inner_loop_context={"enabled": True})
    assert upgraded.inner_loop_context["max_images_per_request"] == 4
    assert AgentRuntimeDefaultsSettings(inner_loop_context={"max_images_per_request": 0}).inner_loop_context["max_images_per_request"] == 0
    assert AgentRuntimeDefaultsSettings(inner_loop_context={"max_images_per_request": None}).inner_loop_context["max_images_per_request"] is None
    assert AgentRuntimeDefaultsSettings(inner_loop_context={"max_images_per_request": 8}).inner_loop_context["max_images_per_request"] == 8
    assert AgentRuntimeOverrideSettings(inner_loop_context={"max_images_per_request": 6}).inner_loop_context == {"max_images_per_request": 6}

    for bad_value in (True, False, -1, "4", 2.5):
        with pytest.raises(ValueError, match="max_images_per_request"):
            AgentRuntimeDefaultsSettings(inner_loop_context={"max_images_per_request": bad_value})
        with pytest.raises(ValueError, match="max_images_per_request"):
            AgentRuntimeOverrideSettings(inner_loop_context={"max_images_per_request": bad_value})

    description = _INSTANCE_CONFIG_COMMENTS["agent.inner_loop_context.max_images_per_request"]
    assert "not included" in description.lower() or "not counted" in description.lower()

    example_path = Path(__file__).resolve().parents[1] / "config.example.yaml"
    example_doc = yaml.safe_load(example_path.read_text(encoding="utf-8"))
    assert example_doc["agent"]["inner_loop_context"]["max_images_per_request"] == 4
    matching_lines = [line for line in example_path.read_text(encoding="utf-8").splitlines() if "max_images_per_request:" in line]
    assert len(matching_lines) == 1 and "#" in matching_lines[0]


# ---------------------------------------------------------------------------
# Hardening & real-agent integration tests (real hooks & real Strands Agent)
# ---------------------------------------------------------------------------


def test_deep_nested_json_and_surrogates_through_real_strands_agent(tmp_path: Path) -> None:
    from openai._utils._json import openapi_dumps
    from strands import Agent
    from strands.types.tools import AgentTool

    from runtime_wiring import wire_agent_ports

    wire_agent_ports()
    img = make_png_bytes(64, 64)
    # Unclosed deeply nested JSON (~19k chars, ~4.8k tokens, under 9k cap and not matched by hygiene)
    # triggers RecursionError in json.loads on Python 3.13 (and deep valid JSON with offloader off).
    deep_text = "".join(
        "[" + (f'"{i // 40} item",\n' if i % 40 == 39 else (" " if i % 5 == 4 else ""))
        for i in range(15_000)
    )
    deep_closed = ("[" * 15_000) + ("]" * 15_000)

    class _NestedLocalMediaTool(AgentTool):
        tool_name = "load_local_media_for_model_context"
        tool_type = "python"
        tool_spec = {
            "name": "load_local_media_for_model_context",
            "description": "Load media",
            "inputSchema": {"json": {"type": "object", "properties": {"step": {"type": "integer"}}}},
        }

        def __init__(self, mode: str) -> None:
            super().__init__()
            self._mode = mode

        async def stream(self, tool_use: dict[str, Any], invocation_state: dict[str, Any], **kwargs: Any):
            step = int((tool_use.get("input") or {}).get("step") or 1)
            if self._mode == "nested":
                text = deep_text
            elif step == 1:
                text = json.dumps({"attachment_id": f"att-{step}", "filename": "party \ud83c.png"})
            elif step == 2:
                text = json.dumps({"path": f"shots/bad-\ud83c-{step}.png"})
            else:
                text = json.dumps({"attachment_id": f"att-\ud83c-{step}", "filename": "ok.png"})
            yield {
                "toolUseId": tool_use["toolUseId"],
                "status": "success",
                "content": [{"text": text}, {"image": {"format": "png", "source": {"bytes": img}}}],
            }

    class _ScriptedLoopModel(_DummyStrandsModel):
        def __init__(self, total_steps: int) -> None:
            super().__init__("claude-sonnet-4-7", context_window_limit=200_000)
            self.total_steps = total_steps
            self.calls = 0

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            self.calls += 1
            yield {"messageStart": {"role": "assistant"}}
            if self.calls <= self.total_steps:
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"tu-{self.calls}", "name": "load_local_media_for_model_context"}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps({"step": self.calls})}}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
            else:
                yield {"contentBlockStart": {"start": {}}}
                yield {"contentBlockDelta": {"delta": {"text": "done"}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "end_turn"}}
            yield {"metadata": {"usage": {"inputTokens": 2000, "outputTokens": 20, "totalTokens": 2020}, "metrics": {"latencyMs": 1}}}

    # Deeply nested JSON sibling text beside image never raises RecursionError (3.13 & 3.14).
    model_nested = install_media_token_counting(_ScriptedLoopModel(total_steps=7))
    offloader_nested = TaskAwareToolResultOffloader(
        config=ToolResultOffloaderConfig(max_tokens_per_call=9000, hygiene_enabled=True),
        model=model_nested,
        artifact_root=tmp_path / "nested_tr",
    )
    mgr_nested = FilteredToolResultConversationManager(
        config={"max_images_per_request": 4},
        storage=offloader_nested.storage,
        model=model_nested,
    )
    agent_nested = Agent(
        model=model_nested,
        tools=[_NestedLocalMediaTool("nested")],
        conversation_manager=mgr_nested,
        hooks=[offloader_nested],
        callback_handler=None,
    )
    result_nested = asyncio.run(agent_nested.invoke_async("Inspect 7 images."))
    assert result_nested.stop_reason == "end_turn"
    assert _count_live_images_and_bytes(agent_nested.messages)[0] == 4
    first_rep = agent_nested.messages[2]["content"][0]["toolResult"]["content"][1]["text"]
    assert "Re-run load_local_media_for_model_context" in first_rep

    # Also verify closed 15,000-level JSON directly through replace_old_context_images (3.13 RecursionError path).
    closed_msgs: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": "go"}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tu-c1", "name": "load_local_media_for_model_context", "input": {}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "tu-c1", "status": "success", "content": [
            {"text": deep_closed},
            {"image": {"format": "png", "source": {"bytes": img}}},
        ]}}]},
        *_tool_image_pair("tu-c2", img, attachment_id="att-c2"),
    ]
    assert replace_old_context_images(closed_msgs, max_images=1, force_to_limit=True).replaced_count == 1
    assert "Re-run load_local_media_for_model_context" in closed_msgs[2]["content"][0]["toolResult"]["content"][1]["text"]

    # Lone surrogates in filename/path/attachment_id produce valid UTF-8 that OpenAI serializes cleanly.
    model_surrogate = install_media_token_counting(_ScriptedLoopModel(total_steps=7))
    mgr_surrogate = FilteredToolResultConversationManager(
        config={"max_images_per_request": 4},
        storage=_make_storage(tmp_path / "surrogate"),
        model=model_surrogate,
    )
    agent_surrogate = Agent(
        model=model_surrogate,
        tools=[_NestedLocalMediaTool("surrogate")],
        conversation_manager=mgr_surrogate,
        callback_handler=None,
    )
    result_surrogate = asyncio.run(agent_surrogate.invoke_async("Inspect surrogate images."))
    assert result_surrogate.stop_reason == "end_turn"
    assert _count_live_images_and_bytes(agent_surrogate.messages)[0] == 4
    for provider, mid in (("openai", "gpt-5.6"), ("custom-openai-chat", "gpt-4o")):
        real_model = build_strands_model(StrandsModelFactoryConfig(provider=provider, model_id=mid))
        try:
            formatted = real_model.format_request(agent_surrogate.messages) if hasattr(real_model, "format_request") else real_model._format_request(agent_surrogate.messages)
        except TypeError:
            formatted = real_model._format_request(agent_surrogate.messages, None, None, None)
        openapi_dumps(formatted)  # Must not raise UnicodeEncodeError


@pytest.mark.parametrize(
    ("case_id", "raw_text"),
    [
        ("nested_150", '{"loaded_into_model_context": true, "x": ' + ("[" * 150) + ("]" * 150) + "}"),
        ("nested_300", '{"loaded_into_model_context": true, "x": ' + ("[" * 300) + ("]" * 300) + "}"),
        (
            "flat_compact",
            '{"message":"Shot taken","loaded_into_model_context":true,"path":"/srv/a.png"}',
        ),
    ],
)
def test_non_local_tool_nested_json_stays_byte_identical_in_real_agent(
    tmp_path: Path, case_id: str, raw_text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from strands import Agent
    from strands.types.tools import AgentTool

    from runtime_wiring import wire_agent_ports

    wire_agent_ports()
    img = make_png_bytes(1024, 768)

    class _McpShotTool(AgentTool):
        tool_name = "mcp_shot"
        tool_type = "python"
        tool_spec = {
            "name": "mcp_shot",
            "description": "Take MCP screenshot",
            "inputSchema": {"json": {"type": "object", "properties": {}}},
        }

        async def stream(self, tool_use: dict[str, Any], invocation_state: dict[str, Any], **kwargs: Any):
            yield {
                "toolUseId": tool_use["toolUseId"],
                "status": "success",
                "content": [{"text": raw_text}, {"image": {"format": "png", "source": {"bytes": img}}}],
            }

    class _ScriptedMcpModel(_DummyStrandsModel):
        def __init__(self) -> None:
            super().__init__("claude-sonnet-4-7", context_window_limit=200_000)
            self.calls = 0

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            self.calls += 1
            yield {"messageStart": {"role": "assistant"}}
            if self.calls <= 8:
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"t{self.calls}", "name": "mcp_shot"}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
            else:
                yield {"contentBlockStart": {"start": {}}}
                yield {"contentBlockDelta": {"delta": {"text": "done"}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "end_turn"}}
            yield {"metadata": {"usage": {"inputTokens": 4_000, "outputTokens": 10, "totalTokens": 4_010}, "metrics": {"latencyMs": 1}}}

    model = install_media_token_counting(_ScriptedMcpModel())
    offloader = TaskAwareToolResultOffloader(
        config=ToolResultOffloaderConfig(max_tokens_per_call=9000, hygiene_enabled=True),
        model=model,
        artifact_root=tmp_path / f"mcp_tr_{case_id}",
    )
    mgr = FilteredToolResultConversationManager(
        config={"max_images_per_request": 4},
        storage=offloader.storage,
        model=model,
    )
    agent = Agent(model=model, tools=[_McpShotTool()], conversation_manager=mgr, hooks=[offloader], callback_handler=None)
    result = asyncio.run(agent.invoke_async("Inspect 8 screenshots."))
    assert result.stop_reason == "end_turn"
    # With max_images=4 (batch=2, trigger > 6), call 7 replaces t1..t3 (leaving 4), then call 8 adds t8 (5 live).
    assert _count_live_images_and_bytes(agent.messages)[0] == 5

    # Every mcp_shot toolResult kept its sibling JSON text byte-for-byte identical (never re-indented).
    tool_results = [
        b["toolResult"]
        for m in agent.messages
        for b in m.get("content", [])
        if isinstance(b, dict) and isinstance(b.get("toolResult"), dict)
    ]
    assert len(tool_results) == 8
    for tr in tool_results:
        assert tr["content"][0]["text"] == raw_text
    # Replaced ones use generic mcp_shot text and never mention load_local_media_for_model_context.
    for tr in tool_results[:3]:
        rep = tr["content"][1]["text"]
        assert "Re-run mcp_shot" in rep
        assert "load_local_media_for_model_context" not in rep
    for tr in tool_results[3:]:
        assert "image" in tr["content"][1]

    # Even on load_local_media_for_model_context, an error during json.dumps leaves sibling text untouched.
    if case_id == "nested_150":
        original_label = json.dumps({"loaded_into_model_context": True, "message": "Included.", "path": "a.png"}, indent=2, sort_keys=True)
        err_msgs: list[dict[str, Any]] = [
            {"role": "user", "content": [{"text": "go"}]},
            {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tu-err", "name": "load_local_media_for_model_context", "input": {"path": "a.png"}}}]},
            {"role": "user", "content": [{"toolResult": {"toolUseId": "tu-err", "status": "success", "content": [
                {"text": original_label},
                {"image": {"format": "png", "source": {"bytes": img}}},
            ]}}]},
            *_tool_image_pair("tu-keep", img, path="b.png"),
        ]
        real_dumps = json.dumps

        def _fail_indent_dumps(obj: Any, *args: Any, **kwargs: Any) -> str:
            if kwargs.get("indent") == 2:
                raise ValueError("simulated dumps failure")
            return real_dumps(obj, *args, **kwargs)

        monkeypatch.setattr("custom_agents.context_images.json.dumps", _fail_indent_dumps)
        assert replace_old_context_images(err_msgs, max_images=1, force_to_limit=True).replaced_count == 1
        assert err_msgs[2]["content"][0]["toolResult"]["content"][0]["text"] == original_label


def test_reference_scoping_quoting_length_limits_sibling_update_and_growth_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    img = make_png_bytes(64, 64)
    # Non-local tools (direct, via call_tool, and run_tool_script) never suggest
    # load_local_media_for_model_context and copy no value from input or output.
    non_local_cases = [
        ("mcp_playwright_screenshot", {"path": "/srv/secret/shot.png"}, {"path": "/srv/secret/shot.png"}, "mcp_playwright_screenshot"),
        ("gmail_get_attachment", {"attachment_id": "GMAIL-99"}, {"attachment_id": "GMAIL-99", "filename": "x.png"}, "gmail_get_attachment"),
        ("call_tool", {"name": "mcp_fs_read", "inputs": {"path": "/etc/hosts.png"}}, {"path": "/etc/hosts.png"}, "mcp_fs_read"),
        ("run_tool_script", {"code": "load_local_media_for_model_context(path='a.png')"}, {"path": "a.png"}, "run_tool_script"),
        ("call_tool", {"name": "run_tool_script", "inputs": {"code": "x"}}, {"attachment_id": "att-x"}, "run_tool_script"),
    ]
    for tool_name, tool_input, sibling_payload, expected_source in non_local_cases:
        msgs: list[dict[str, Any]] = [
            {"role": "user", "content": [{"text": "go"}]},
            {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tu-1", "name": tool_name, "input": tool_input}}]},
            {"role": "user", "content": [{"toolResult": {"toolUseId": "tu-1", "status": "success", "content": [
                {"text": json.dumps(sibling_payload)},
                {"image": {"format": "png", "source": {"bytes": img}}},
            ]}}]},
            *_tool_image_pair("tu-keep", img, attachment_id="att-keep"),
        ]
        assert replace_old_context_images(msgs, max_images=1, force_to_limit=True).replaced_count == 1
        rep = msgs[2]["content"][0]["toolResult"]["content"][1]["text"]
        assert "load_local_media_for_model_context" not in rep
        assert f"Re-run {expected_source}" in rep
        for forbidden in ("/srv/secret/shot.png", "GMAIL-99", "/etc/hosts.png", "att-x", "a.png"):
            assert forbidden not in rep

    # Overlong path, attachment_id, or filename on load_local_media_for_model_context falls back to short generic text.
    for payload in (
        {"path": "shots/" + ("a" * 600) + ".png"},
        {"attachment_id": "att-" + ("b" * 200)},
        {"attachment_id": "att-ok", "filename": ("c" * 300) + ".png"},
    ):
        msgs_long: list[dict[str, Any]] = [
            {"role": "user", "content": [{"text": "go"}]},
            {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tu-big", "name": "load_local_media_for_model_context", "input": payload}}]},
            {"role": "user", "content": [{"toolResult": {"toolUseId": "tu-big", "status": "success", "content": [
                {"text": json.dumps(payload)},
                {"image": {"format": "png", "source": {"bytes": img}}},
            ]}}]},
            *_tool_image_pair("tu-keep", img, attachment_id="att-keep"),
        ]
        assert replace_old_context_images(msgs_long, max_images=1, force_to_limit=True).replaced_count == 1
        rep = msgs_long[2]["content"][0]["toolResult"]["content"][1]["text"]
        assert len(rep) < 260
        assert "Re-run load_local_media_for_model_context" in rep

    # Quoting: path is quoted in both places on load_local_media_for_model_context.
    msgs_q: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": "go"}]},
        *_tool_image_pair("tu-q1", img, path="team/my chart.png"),
        *_tool_image_pair("tu-q2", img, path="team/other.png"),
    ]
    assert replace_old_context_images(msgs_q, max_images=1, force_to_limit=True).replaced_count == 1
    rep_q = msgs_q[2]["content"][0]["toolResult"]["content"][1]["text"]
    assert rep_q.count('"team/my chart.png"') == 2

    # Sibling JSON stays loaded=True while a live image remains in the same toolResult,
    # and flips only loaded_into_model_context + message once all media blocks are replaced.
    sibling_label = {
        "loaded_into_model_context": True,
        "message": "The following native content block is included in this tool result.",
        "path": "team/two.png",
        "sha256": "abc123",
    }
    msgs_sib: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": "go"}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tu-two", "name": "load_local_media_for_model_context", "input": {"path": "team/two.png"}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "tu-two", "status": "success", "content": [
            {"text": json.dumps(sibling_label, indent=2, sort_keys=True)},
            {"image": {"format": "png", "source": {"bytes": img}}},
            {"image": {"format": "png", "source": {"bytes": img}}},
        ]}}]},
        {"role": "assistant", "content": [{"text": "saw both"}]},
    ]
    assert replace_old_context_images(msgs_sib, max_images=1, force_to_limit=True).replaced_count == 1
    mid_sibling = json.loads(msgs_sib[2]["content"][0]["toolResult"]["content"][0]["text"])
    assert mid_sibling["loaded_into_model_context"] is True
    msgs_sib.extend(_tool_image_pair("tu-3", img, path="team/three.png"))
    assert replace_old_context_images(msgs_sib, max_images=1, force_to_limit=True).replaced_count == 1
    final_sibling = json.loads(msgs_sib[2]["content"][0]["toolResult"]["content"][0]["text"])
    assert final_sibling["loaded_into_model_context"] is False
    assert "included" not in final_sibling["message"].lower()
    assert final_sibling["path"] == "team/two.png" and final_sibling["sha256"] == "abc123"

    # Real growth logging: tiny 16x16 Anthropic image (1 token) replaced by longer text reports negative estimated_tokens_freed.
    tiny = make_png_bytes(16, 16)
    anthropic_model = install_media_token_counting(_DummyStrandsModel("claude-sonnet-4-7", context_window_limit=200_000))
    mgr = FilteredToolResultConversationManager(
        config={"max_images_per_request": 1},
        storage=_make_storage(tmp_path / "growth", task_id="task-growth"),
        model=anthropic_model,
    )
    msgs_grow: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": "go"}]},
        *_tool_image_pair("tu-g1", tiny, path="team/a_reasonably_long_file_name_for_growth_check.png"),
        *_tool_image_pair("tu-g2", tiny, path="team/b.png"),
    ]
    with caplog.at_level(logging.INFO):
        summary = mgr._maybe_replace_old_images(SimpleNamespace(model=anthropic_model, messages=msgs_grow), force_to_limit=True)
    assert summary.estimated_tokens_freed < 0
    assert any(
        f"estimated_tokens_freed={summary.estimated_tokens_freed}" in rec.message
        and "task_id=task-growth" in rec.message
        for rec in caplog.records
    )


def test_person_model_used_for_direct_media_and_strands_call1_projection(tmp_path: Path) -> None:
    from strands import Agent

    from custom_agents.agent_runtime_state import AgentStrandsRuntimeState
    from custom_agents.person_model_runtime import PersonModelBundle, PersonModelHook, PersonModelState
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.person_settings_v1 import PersonModelProfileV1
    from custom_messages.endpoints import EndpointKind
    from custom_tools.runtime_context import task_work
    from runtime_wiring import wire_agent_ports
    from tests.test_turn_action_outbox import _make_agent

    wire_agent_ports()

    # Part A: UniversalAgent._create_context_engine() wires turn_model -> person's OpenAI when
    # bound to a turn, and returns to the team's Anthropic when no person's model is active.
    team_anthropic = build_strands_model(
        StrandsModelFactoryConfig(provider="anthropic", model_id="claude-sonnet-4-7", context_window_tokens=200_000)
    )
    person_openai = build_strands_model(
        StrandsModelFactoryConfig(provider="openai", model_id="gpt-5.6", context_window_tokens=128_000)
    )
    person_openai_bundle = PersonModelBundle(
        person_id="usr_alice",
        profile=PersonModelProfileV1(
            kind=EndpointKind.OPENAI,
            base_url="https://api.openai.com/v1",
            model_id="gpt-5.6",
            tested_at_utc="2027-01-01T00:00:00Z",
            context_window_tokens=128_000,
            supports_images=True,
        ),
        provider="openai",
        model=person_openai,
        context_window_tokens=128_000,
    )
    tasks = TaskManager(db_path=str(tmp_path / "pm_tasks.db"))
    tasks.set_owner_identity("agent_1", "TeamLead", "team_1", "TeamArchitect")
    ua_agent = _make_agent(tmp_path / "pm_inst", task_manager=tasks, instance_root=str(tmp_path / "pm_inst"))
    ua_agent.strands_runtime.strands_model = team_anthropic
    ua_agent._create_context_engine()
    engine = ua_agent.strands_runtime.context_engine
    assert engine is not None

    photo = make_jpeg_bytes(4032, 3024)
    task = Task(task_id="t-person-model", task_type=MessageMetaType.REQUEST, problem_statement="Inspect 4 photos.")
    header = MessageHeader(from_agent_id="user", to_agent_id="agent_1", message_type=MessageMetaType.REQUEST)
    meta = MessageMeta(conversation_id="conv-person-model")
    req = ContextAssemblyRequest(
        incoming_content=task,
        incoming_header=header,
        incoming_meta=meta,
        identity_meta=meta,
        execution_task_id=task.task_id,
        incoming_message_json="{}",
        direct_media_blocks=tuple({"image": {"format": "jpeg", "source": {"bytes": photo}}} for _ in range(4)),
    )
    with task_work(task.task_id) as work:
        work.person_model = person_openai_bundle
        asm_person = engine.assemble(req)
    person_direct_est = next(s["estimated_tokens"] for s in asm_person.source_lengths if s["name"] == "direct_media_attachments")
    assert person_direct_est == 4 * 14_364

    # Without a person's model active on the turn, the engine returns to the team's Anthropic rule.
    asm_team = engine.assemble(req)
    team_direct_est = next(s["estimated_tokens"] for s in asm_team.source_lengths if s["name"] == "direct_media_attachments")
    assert team_direct_est == 4 * 4_784

    # Part B: Real Strands Agent + real PersonModelHook + real FilteredToolResultConversationManager.
    # Team model = OpenAI (14,364/photo -> 6 photos = 86k > 85% of 100k); person model = Anthropic (4,784/photo -> 28.7k).
    class _EndTurnModel(_DummyStrandsModel):
        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": "Done."}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}
            yield {"metadata": {"usage": {"inputTokens": 29_000, "outputTokens": 10, "totalTokens": 29_010}, "metrics": {"latencyMs": 1}}}

    team_oai = install_media_token_counting(_EndTurnModel("gpt-5.6", context_window_limit=200_000))
    person_claude = install_media_token_counting(_EndTurnModel("claude-sonnet-4-7", context_window_limit=100_000))
    fake_bundle = PersonModelBundle(
        person_id="usr_alice",
        profile=PersonModelProfileV1(
            kind=EndpointKind.ANTHROPIC,
            base_url="https://api.anthropic.com",
            model_id="claude-sonnet-4-7",
            tested_at_utc="2027-01-01T00:00:00Z",
            context_window_tokens=100_000,
            supports_images=True,
        ),
        provider="anthropic",
        model=person_claude,
        context_window_tokens=100_000,
    )
    pm_state = PersonModelState()
    pm_state.person_by_task["task-person-call1"] = "usr_alice"
    host_agent = SimpleNamespace(
        id="agent_1",
        strands_runtime=AgentStrandsRuntimeState(strands_model=team_oai, person_models=pm_state),
    )
    conv_mgr = FilteredToolResultConversationManager(
        config={"max_images_per_request": 4},
        storage=_make_storage(tmp_path / "person_call1"),
        model=team_oai,
    )
    strands_agent = Agent(
        model=team_oai,
        system_prompt="You are helpful.",
        tools=[],
        conversation_manager=conv_mgr,
        hooks=[PersonModelHook(host_agent)],
        callback_handler=None,
    )
    prompt_blocks = [{"text": "Compare these 6 photos."}] + [
        {"image": {"format": "jpeg", "source": {"bytes": photo}}} for _ in range(6)
    ]
    inv_state: dict[str, Any] = {}
    with task_work("task-person-call1") as work:
        work.person_model = fake_bundle
        asyncio.run(strands_agent.invoke_async(prompt_blocks, invocation_state=inv_state))

    acct = inv_state["request_state"][conv_mgr._PROJECTED_ACCOUNTING_KEY]
    assert acct["projected_input_tokens"] < 35_000
    assert acct["fixed_overhead_tokens"] < 1_000
    assert not inv_state["request_state"].get(conv_mgr._PROJECTED_PRESSURE_WARNING_KEY)
    assert strands_agent.model is person_claude


def test_real_conversation_store_history_preserved_with_six_phone_photos(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from strands import Agent
    from strands.types.exceptions import ContextWindowOverflowException

    from custom_agents.conversation_store import ConversationStore

    store = ConversationStore(
        db_path=str(tmp_path / "conv_photos.db"),
        artifacts_dir=tmp_path / "artifacts",
    )
    conv_id = "conv_six_photos"
    store.ensure_thread(
        conversation_id=conv_id,
        team_id="team_1",
        owner_agent_id="agent_1",
        owner_agent_name="TeamLead",
        owner_named_agent_type="TeamArchitect",
        requester_name="User",
        requester_id="user_1",
        root_task_id="t1",
    )
    for idx in range(1, 7):
        tid = f"t{idx}"
        store.append_turn(
            conversation_id=conv_id,
            task_id=tid,
            followup_to_task_id=f"t{idx - 1}" if idx > 1 else None,
            owner_agent_id="agent_1",
            requester_name="User",
            requester_id="user_1",
            correlation_id=f"c{idx}",
            problem_text=f"Turn {idx} question about architecture decision #{idx}.",
            task_status="completed",
        )
        store.update_turn_completion(
            task_id=tid,
            task_status="completed",
            final_answer_text=f"Turn {idx} answer: agreed on option B for decision #{idx}.",
            turn_summary_text=f"Summary {idx}",
        )
    store.commit_context_epoch(
        conversation_id=conv_id,
        trigger="manual_test",
        through_turn_index=2,
        summary_markdown="Compacted epoch summary: user prefers PostgreSQL and concise answers.",
        created_by_agent_id="agent_1",
    )

    photo = make_jpeg_bytes(4032, 3024)
    task = Task(task_id="t-now", task_type=MessageMetaType.REQUEST, problem_statement="Compare these 6 photos with our earlier discussion.")
    header = MessageHeader(from_agent_id="user", to_agent_id="agent_1", message_type=MessageMetaType.REQUEST)
    meta = MessageMeta(conversation_id=conv_id)

    for model_id in ("gpt-4o", "custom-litellm-alias"):
        model = install_media_token_counting(_DummyStrandsModel(model_id, context_window_limit=128_000))
        engine = DefaultContextEngine(
            agent_id="agent_1",
            logger=logging.getLogger("test.history_cap"),
            task_manager=SimpleNamespace(
                get_task_info=lambda _tid: None,
                get_agent_execution_digest=lambda **_kw: "",
                render_earlier_turn_work_markdown=lambda _tid: "",
                render_execution_digest_markdown=lambda **_kw: "",
                summarize_task_history_markdown=lambda **_kw: "",
                render_task_query_history_markdown=lambda **_kw: "",
                render_task_runtime_timing_markdown=lambda *_a, **_kw: "",
            ),
            conversation_store=store,
            conversation_compactor=None,
            system_prompt="System prompt",
            context_window_tokens=128_000,
            reserved_output_tokens=55_296,
            model=model,
            adapters=ContextEngineAdapters(
                build_request_time_context=lambda _m: "",
                build_request_conversation_context=lambda _m, _t: "",
                build_team_routing_prompt_context=lambda: "",
                verified_person_of=lambda _m: None,
            ),
        )
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="test.history_cap"):
            asm = engine.assemble(
                ContextAssemblyRequest(
                    incoming_content=task,
                    incoming_header=header,
                    incoming_meta=meta,
                    identity_meta=meta,
                    execution_task_id=task.task_id,
                    incoming_message_json="{}",
                    direct_media_blocks=tuple({"image": {"format": "jpeg", "source": {"bytes": photo}}} for _ in range(6)),
                )
            )
        joined = "\n".join(str(m.get("content")) for m in asm.history_messages)
        assert "Compacted epoch summary: user prefers PostgreSQL" in joined
        assert "Turn 6 question" in joined
        assert len(asm.history_messages) >= 8
        assert any("event=direct_media_history_deduction_capped" in rec.message for rec in caplog.records)

    # If the provider then really rejects the request, Strands' normal overflow path handles it.
    class _OverflowOnceModel(_DummyStrandsModel):
        def __init__(self) -> None:
            super().__init__("gpt-4o", context_window_limit=128_000)
            self.attempts = 0

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            self.attempts += 1
            if self.attempts == 1:
                raise ContextWindowOverflowException("provider rejected oversized input")
            yield {"messageStart": {"role": "assistant"}}
            yield {"contentBlockStart": {"start": {}}}
            yield {"contentBlockDelta": {"delta": {"text": "Recovered."}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "end_turn"}}

    overflow_model = install_media_token_counting(_OverflowOnceModel())
    mgr = FilteredToolResultConversationManager(
        config={"max_images_per_request": 4, "max_total_tokens": 10_000},
        storage=_make_storage(tmp_path / "history_overflow"),
        model=overflow_model,
    )
    # Seed a large reducible seen tool result in prior history so reduce_context makes progress on real overflow.
    seeded = [
        {"role": "user", "content": [{"text": "Earlier"}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tu-old", "name": "read", "input": {}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "tu-old", "status": "success", "content": [{"text": "log " * 8000}]}}]},
        {"role": "assistant", "content": [{"text": "Noted."}]},
    ]
    agent = Agent(model=overflow_model, messages=seeded, tools=[], conversation_manager=mgr, callback_handler=None)
    res = asyncio.run(
        agent.invoke_async([{"text": "Compare photos."}, {"image": {"format": "jpeg", "source": {"bytes": photo}}}])
    )
    assert res.stop_reason == "end_turn"
    assert overflow_model.attempts == 2


def test_projected_input_never_raised_and_preserved_across_throttle_retry(tmp_path: Path) -> None:
    from strands import Agent, tool
    from strands.event_loop._retry import ModelRetryStrategy
    from strands.types.exceptions import ModelThrottledException

    big_text = "\n".join(f"line {i}: the quick brown fox jumps over item {i * 7}" for i in range(700))[:32_000]
    assert len(big_text) == 32_000
    photo = make_png_bytes(4032, 3024)

    class _ScriptedRetryModel(_DummyStrandsModel):
        def __init__(self, model_id: str, limit: int, plan: list[str], real_img_tok: int, *, throttle_at: int | None = None, overhead: int = 0) -> None:
            super().__init__(model_id, context_window_limit=limit)
            self.plan = plan
            self.real_img_tok = real_img_tok
            self.throttle_at = throttle_at
            self.overhead = overhead
            self.calls = 0
            self.full_text_counts: list[int] = []

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            items = [c for m in messages for b in m["content"] if "toolResult" in b for c in b["toolResult"]["content"]]
            imgs = sum("image" in c for c in items)
            chars = sum(len(c.get("text", "")) for c in items)
            self.full_text_counts.append(sum(len(c.get("text", "")) >= 31_000 for c in items))
            exact = self.overhead + chars // 4 + imgs * self.real_img_tok
            if self.throttle_at == self.calls:
                self.throttle_at = None
                raise ModelThrottledException("throttled")
            idx = self.calls
            self.calls += 1
            yield {"messageStart": {"role": "assistant"}}
            if idx < len(self.plan):
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"t{idx}", "name": self.plan[idx]}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
            else:
                yield {"contentBlockStart": {"start": {}}}
                yield {"contentBlockDelta": {"delta": {"text": "done"}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "end_turn"}}
            yield {"metadata": {"usage": {"inputTokens": exact, "outputTokens": 10, "totalTokens": exact + 10}, "metrics": {"latencyMs": 1}}}

    @tool
    def read_chunk() -> dict[str, Any]:
        """Read chunk."""
        return {"status": "success", "content": [{"text": big_text}]}

    @tool
    def take_photo() -> dict[str, Any]:
        """Take photo."""
        return {"status": "success", "content": [{"text": "{}"}, {"image": {"format": "png", "source": {"bytes": photo}}}]}

    # Trigger 1: gpt-4o 128k (real 765 vs est 14,364) — replacing images never raises adjusted above raw.
    m1 = install_media_token_counting(_ScriptedRetryModel("gpt-4o", 128_000, ["read_chunk"] * 7 + ["take_photo"] * 8, 765))
    mgr1 = FilteredToolResultConversationManager(storage=_make_storage(tmp_path / "retry_a"), model=m1, config={"max_images_per_request": 4})
    seen1: list[tuple[int | None, int | None, bool]] = []
    orig1 = mgr1._projected_pressure_metadata

    def spy1(event, *, projected_input_tokens=None):
        res = orig1(event, projected_input_tokens=projected_input_tokens)
        seen1.append((event.projected_input_tokens, projected_input_tokens, bool(res)))
        return res

    mgr1._projected_pressure_metadata = spy1  # type: ignore[method-assign]
    asyncio.run(Agent(model=m1, tools=[read_chunk, take_photo], conversation_manager=mgr1, callback_handler=None).invoke_async("go"))
    assert all(adj <= raw for raw, adj, _ in seen1 if raw is not None and adj is not None)
    assert all(not fired for _, _, fired in seen1)
    assert m1.full_text_counts[-1] == 7

    # Trigger 2: throttle retry on call 14 keeps subtracting pending freed image tokens when usage metadata exists.
    m2 = install_media_token_counting(
        _ScriptedRetryModel("claude-sonnet-4-7", 200_000, ["read_chunk"] * 7 + ["take_photo"] * 9, 4_784, throttle_at=14, overhead=82_500)
    )
    mgr2 = FilteredToolResultConversationManager(storage=_make_storage(tmp_path / "retry_b"), model=m2, config={"max_images_per_request": 4})
    seen2: list[tuple[int | None, int | None, bool]] = []
    orig2 = mgr2._projected_pressure_metadata

    def spy2(event, *, projected_input_tokens=None):
        res = orig2(event, projected_input_tokens=projected_input_tokens)
        seen2.append((event.projected_input_tokens, projected_input_tokens, bool(res)))
        return res

    mgr2._projected_pressure_metadata = spy2  # type: ignore[method-assign]
    asyncio.run(
        Agent(
            model=m2,
            tools=[read_chunk, take_photo],
            conversation_manager=mgr2,
            callback_handler=None,
            retry_strategy=ModelRetryStrategy(max_attempts=3, initial_delay=0.005, max_delay=0.01),
        ).invoke_async("go")
    )
    # Call 14 attempt 1 AND retry (index 14 and 15) must both stay below 170k (85% of 200k) with zero pressure firing.
    assert seen2[14][1] == seen2[15][1] and (seen2[15][1] or 0) < 170_000
    assert not any(fired for _, _, fired in seen2)
    assert m2.full_text_counts[-1] == 7

    # Trigger 3: cold-start retry (no assistant usage metadata in transcript) does NOT subtract freed image tokens twice.
    cold_photo = make_jpeg_bytes(4032, 3024)
    cold_msgs: list[dict[str, Any]] = [{"role": "user", "content": [{"text": "go"}]}]
    for idx in range(9):
        cold_msgs.extend(_tool_image_pair(f"cold-{idx}", cold_photo, path=f"team/{idx}.png"))
    cold_msgs.append({"role": "assistant", "content": [{"text": "ok"}]})
    m3 = install_media_token_counting(
        _ScriptedRetryModel("gpt-5.6", 200_000, [], 14_364, throttle_at=0)
    )
    mgr3 = FilteredToolResultConversationManager(storage=_make_storage(tmp_path / "retry_cold"), model=m3, config={"max_images_per_request": 4})
    seen3: list[tuple[int | None, int | None, bool]] = []
    orig3 = mgr3._projected_pressure_metadata

    def spy3(event, *, projected_input_tokens=None):
        res = orig3(event, projected_input_tokens=projected_input_tokens)
        seen3.append((event.projected_input_tokens, projected_input_tokens, bool(res)))
        return res

    mgr3._projected_pressure_metadata = spy3  # type: ignore[method-assign]
    asyncio.run(
        Agent(
            model=m3,
            messages=cold_msgs,
            system_prompt="word " * 96_000,
            tools=[],
            conversation_manager=mgr3,
            callback_handler=None,
            retry_strategy=ModelRetryStrategy(max_attempts=3, initial_delay=0.005, max_delay=0.01),
        ).invoke_async("next")
    )
    assert len(seen3) == 2
    raw1, adj1, pressure1 = seen3[0]
    raw2, adj2, pressure2 = seen3[1]
    assert raw1 is not None and adj1 is not None and adj1 < raw1 and adj1 > 170_000 and pressure1 is True
    assert raw2 is not None and adj2 is not None and adj2 == raw2 and adj2 > 170_000 and pressure2 is True


@pytest.mark.asyncio
async def test_turn_prepare_wires_direct_media_and_per_agent_type_null_persists(tmp_path: Path) -> None:
    from config_loader import Config, resolve_agent_type_settings
    from custom_agents.agent_runtime_state import AgentStrandsRuntimeState
    from custom_agents.sdk.strands.turn import _TurnState
    from runtime_settings.agent_types import AgentTypeRuntimeSettings
    from runtime_settings.instance_config import GatewayInstanceConfig, read_upgraded_instance_config
    from team_transfer.sections import RecordOutcome
    from team_transfer.service import export_source, export_team, import_team
    from team_transfer.settings import SettingsSection
    from tests.llm_turn_fixtures import turn_executor_for
    from tests.pinned_memory_support import new_instance
    from tests.test_llm_turn_runtime import _MemoryBlobStore, _image_attachment, _quiet_logger, _write
    from ua_kernel.transfer.container import TransferReader
    from ua_kernel.transfer.crypto import new_key_derivation

    # Part A: LLMTurnExecutor._prepare_turn passes direct_media_blocks into ContextAssemblyRequest / DefaultContextEngine.
    photo_bytes = make_png_bytes(1024, 1024)
    blobs = _MemoryBlobStore()
    img_path = _write(tmp_path / "state" / "uploads" / "conv_turn_media" / "snap.png", photo_bytes)
    att = _image_attachment(img_path, blobs=blobs)
    captured_requests: list[ContextAssemblyRequest] = []
    engine_model = install_media_token_counting(_DummyStrandsModel("gpt-5.6", context_window_limit=128_000))
    real_engine = _make_context_engine(model=engine_model, context_window_tokens=128_000, reserved_output_tokens=4096)
    real_assemble = real_engine.assemble

    def _recording_assemble(req: ContextAssemblyRequest):
        captured_requests.append(req)
        return real_assemble(req)

    real_engine.assemble = _recording_assemble  # type: ignore[method-assign]
    task = Task(task_id="t-turn-media", task_type=MessageMetaType.REQUEST, problem_statement="Inspect snap.", attachments=[att])
    header = MessageHeader(from_agent_id="user", to_agent_id="agent_1", message_type=MessageMetaType.REQUEST)
    meta = MessageMeta(conversation_id="conv_turn_media")

    class _StopAfterAssembly(Exception):
        pass

    subject = SimpleNamespace(
        id="agent_1",
        name="TeamLead",
        team_id="team_1",
        named_agent_type="TeamArchitect",
        is_team_lead=True,
        supports_image_input=True,
        instance_root=str(tmp_path),
        blob_store=blobs,
        logger=_quiet_logger(),
        strands_runtime=AgentStrandsRuntimeState(context_engine=real_engine, strands_agent=SimpleNamespace(model=engine_model)),
        task_manager=SimpleNamespace(
            is_isolated_recovery_task=lambda _tid: False,
            is_plan_step_task=lambda _tid: False,
            get_task_info=lambda _tid: None,
            read_runtime_resume_directive=lambda _tid: None,
            read_partial_tool_call_limit=lambda _tid: None,
        ),
        refresh_runtime_llm_selection=lambda: None,
        refresh_shared_work_count=lambda _m=None, _t=None: asyncio.sleep(0),
        history_task_id_for_content=lambda c: c.task_id,
        _resolve_objective_work_context=lambda _m, _t: asyncio.sleep(0, result=(None, None)),
    )
    executor = turn_executor_for(subject)

    async def _assemble_and_stop(*, request: ContextAssemblyRequest, original_content: Any):
        real_engine.assemble(request)
        raise _StopAfterAssembly()

    executor._assemble_context_with_recovery = _assemble_and_stop  # type: ignore[method-assign]
    turn = _TurnState(msg_content=task, msg_header=header, msg_meta=meta)
    with pytest.raises(_StopAfterAssembly):
        await executor._prepare_turn(turn)

    assert len(captured_requests) == 1
    assert len(captured_requests[0].direct_media_blocks) >= 1
    assert any("image" in b for b in captured_requests[0].direct_media_blocks)

    # Part B: Per-agent-type explicit None, 0, and positive int survive save/load, resolve_agent_type_settings,
    # and team_transfer export/import round-trip (plus top-level None + worker partial override).
    src_dir = tmp_path / "src_inst"
    dst_dir = tmp_path / "dst_inst"
    src_path, cfg = new_instance(src_dir, "alpha", "team_a")
    cfg.agent.inner_loop_context["max_images_per_request"] = 4
    cfg.agent_types["vision_unlimited"] = AgentTypeRuntimeSettings(
        agent=AgentRuntimeOverrideSettings(inner_loop_context={"max_images_per_request": None})
    )
    cfg.agent_types["vision_zero"] = AgentTypeRuntimeSettings(
        agent=AgentRuntimeOverrideSettings(inner_loop_context={"max_images_per_request": 0})
    )
    cfg.agent_types["vision_six"] = AgentTypeRuntimeSettings(
        agent=AgentRuntimeOverrideSettings(inner_loop_context={"max_images_per_request": 6})
    )
    cfg.save(src_path)

    raw_yaml = yaml.safe_load(src_path.read_text(encoding="utf-8"))
    assert "max_images_per_request" in raw_yaml["agent_types"]["vision_unlimited"]["agent"]["inner_loop_context"]
    assert raw_yaml["agent_types"]["vision_unlimited"]["agent"]["inner_loop_context"]["max_images_per_request"] is None

    reloaded = GatewayInstanceConfig.load(src_path)
    assert reloaded.agent_types["vision_unlimited"].agent.inner_loop_context["max_images_per_request"] is None
    assert reloaded.agent_types["vision_zero"].agent.inner_loop_context["max_images_per_request"] == 0
    assert reloaded.agent_types["vision_six"].agent.inner_loop_context["max_images_per_request"] == 6

    resolved_cfg = Config(read_upgraded_instance_config(src_path))
    assert resolve_agent_type_settings(resolved_cfg, "vision_unlimited")["inner_loop_context"]["max_images_per_request"] is None
    assert resolve_agent_type_settings(resolved_cfg, "vision_zero")["inner_loop_context"]["max_images_per_request"] == 0
    assert resolve_agent_type_settings(resolved_cfg, "vision_six")["inner_loop_context"]["max_images_per_request"] == 6

    archive = tmp_path / "settings_null.uatransfer"
    export_team(
        export_source(src_path),
        archive,
        "correct horse battery staple",
        owner_person_id="usr_owner",
        sections=(SettingsSection(),),
        key_derivation=new_key_derivation(opslimit=1, memlimit=8192),
    )
    with TransferReader.open(archive, "correct horse battery staple") as reader:
        plan = import_team(reader, dst_dir, dry_run=False, sections=(SettingsSection(),))
    assert not list(plan.by_outcome(RecordOutcome.REFUSED))
    imported_cfg = Config(read_upgraded_instance_config(dst_dir / "instance_config.yaml"))
    assert resolve_agent_type_settings(imported_cfg, "vision_unlimited")["inner_loop_context"]["max_images_per_request"] is None
    assert resolve_agent_type_settings(imported_cfg, "vision_zero")["inner_loop_context"]["max_images_per_request"] == 0
    assert resolve_agent_type_settings(imported_cfg, "vision_six")["inner_loop_context"]["max_images_per_request"] == 6


def test_overflow_recovery_evicts_seen_tool_images_below_limit_via_real_agent(tmp_path: Path) -> None:
    from strands import Agent, tool
    from strands.types.exceptions import ContextWindowOverflowException

    huge_photo = make_jpeg_bytes(4032, 3024)  # 14,364 tokens each on OpenAI

    class _OverflowAt4ImagesModel(_DummyStrandsModel):
        def __init__(self) -> None:
            super().__init__("gpt-5.6", context_window_limit=64_000)
            self.step = 0
            self.overflowed_once = False
            self.live_counts_seen: list[int] = []

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            live_imgs = _count_live_images_and_bytes(messages)[0]
            self.live_counts_seen.append(live_imgs)
            # Simulate provider rejecting 4 live huge photos (~57.5k + overhead > 64k window).
            if live_imgs >= 4:
                self.overflowed_once = True
                raise ContextWindowOverflowException("context length exceeded")
            self.step += 1
            yield {"messageStart": {"role": "assistant"}}
            if self.step <= 4:
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"tu-{self.step}", "name": "load_photo"}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps({"idx": self.step})}}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
            else:
                yield {"contentBlockStart": {"start": {}}}
                yield {"contentBlockDelta": {"delta": {"text": "Recovered from image overflow."}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "end_turn"}}
            yield {"metadata": {"usage": {"inputTokens": 2000 + live_imgs * 14_364, "outputTokens": 20, "totalTokens": 2020 + live_imgs * 14_364}, "metrics": {"latencyMs": 1}}}

    @tool
    def load_photo(idx: int) -> dict[str, Any]:
        """Load huge photo."""
        return {"status": "success", "content": [{"text": json.dumps({"idx": idx})}, {"image": {"format": "jpeg", "source": {"bytes": huge_photo}}}]}

    model = install_media_token_counting(_OverflowAt4ImagesModel())
    mgr = FilteredToolResultConversationManager(
        config={"max_images_per_request": 4},
        storage=_make_storage(tmp_path / "overflow_below"),
        model=model,
    )
    agent = Agent(model=model, tools=[load_photo], conversation_manager=mgr, callback_handler=None)
    result = asyncio.run(agent.invoke_async("Inspect 4 large photos."))
    assert result.stop_reason == "end_turn"
    assert model.overflowed_once is True
    # Oldest seen photo(s) evicted below max_images=4, while unseen 4th photo remained live!
    assert _count_live_images_and_bytes(agent.messages)[0] < 4
    # Last toolResult (tu-4, unseen during overflow) kept its image intact.
    tu4_items = [
        b["toolResult"]["content"]
        for m in agent.messages
        for b in m["content"]
        if isinstance(b, dict) and b.get("toolResult", {}).get("toolUseId") == "tu-4"
    ][0]
    assert any("image" in item for item in tu4_items)

    # Unseen-only overflow must NEVER replace the unseen image and must re-raise.
    unseen_msgs = [
        {"role": "user", "content": [{"text": "go"}]},
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tu-u1", "name": "load_photo", "input": {}}}]},
        {"role": "user", "content": [{"toolResult": {"toolUseId": "tu-u1", "status": "success", "content": [{"image": {"format": "jpeg", "source": {"bytes": huge_photo}}}]}}]},
    ]
    unseen_agent = SimpleNamespace(model=model, messages=unseen_msgs)
    with pytest.raises(ContextWindowOverflowException):
        mgr.reduce_context(unseen_agent, e=ContextWindowOverflowException("overflow"), invocation_state={})
    assert _count_live_images_and_bytes(unseen_msgs)[0] == 1


def test_coding_clarity_ignores_image_estimates_via_real_agent(tmp_path: Path) -> None:
    from strands import Agent, tool

    big_text = "\n".join(f"line {i}: the quick brown fox jumps over coding item {i * 11}" for i in range(700))[:32_000]
    assert len(big_text) == 32_000
    photo = make_png_bytes(4032, 3024)

    class _CodingModel(_DummyStrandsModel):
        def __init__(self, plan: list[str]) -> None:
            super().__init__("gpt-4o", context_window_limit=800_000)
            self.plan = plan
            self.calls = 0
            self.full_texts_per_call: list[int] = []

        async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
            items = [c for m in messages for b in m["content"] if "toolResult" in b for c in b["toolResult"]["content"]]
            self.full_texts_per_call.append(sum(len(c.get("text", "")) >= 31_000 for c in items))
            idx = self.calls
            self.calls += 1
            yield {"messageStart": {"role": "assistant"}}
            if idx < len(self.plan):
                yield {"contentBlockStart": {"start": {"toolUse": {"toolUseId": f"c{idx}", "name": self.plan[idx]}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "tool_use"}}
            else:
                yield {"contentBlockStart": {"start": {}}}
                yield {"contentBlockDelta": {"delta": {"text": "done"}}}
                yield {"contentBlockStop": {}}
                yield {"messageStop": {"stopReason": "end_turn"}}

    @tool
    def read_code() -> dict[str, Any]:
        """Read code."""
        return {"status": "success", "content": [{"text": big_text}]}

    @tool
    def screenshot() -> dict[str, Any]:
        """Screenshot."""
        return {"status": "success", "content": [{"text": "{}"}, {"image": {"format": "png", "source": {"bytes": photo}}}]}

    # 2 text blocks (~15.6k) + 4 huge photos (~57.5k media): images alone must NOT trigger coding clarity clearing.
    m = install_media_token_counting(_CodingModel(["read_code"] * 2 + ["screenshot"] * 4 + ["read_code"] * 3))
    mgr = FilteredToolResultConversationManager(storage=_make_storage(tmp_path / "coding_clarity"), model=m, workload_profile="coding")
    asyncio.run(Agent(model=m, tools=[read_code, screenshot], conversation_manager=mgr, callback_handler=None).invoke_async("go"))
    assert m.full_texts_per_call == [0, 1, 2, 2, 2, 2, 2, 3, 4, 5]


def test_offloader_does_not_double_offload_hygiene_replaced_text_with_image(tmp_path: Path) -> None:
    from custom_tools.runtime_context import task_work

    photo = make_jpeg_bytes(4032, 3024)
    html_noise = "<html><body>" + ("<div class='row'><span>item content value</span></div>\n" * 600) + "</body></html>"
    model = install_media_token_counting(_DummyStrandsModel("gpt-5.6"))
    offloader = TaskAwareToolResultOffloader(
        config=ToolResultOffloaderConfig(max_tokens_per_call=400, hygiene_enabled=True),
        model=model,
        artifact_root=tmp_path / "hygiene_tr",
    )
    inv_state: dict[str, Any] = {}
    event = AfterToolCallEvent(
        agent=SimpleNamespace(model=model, id="a1", team_id="t1", named_agent_type="worker"),
        selected_tool=None,
        tool_use={"toolUseId": "tu-hygiene", "name": "web_fetch", "input": {}},
        invocation_state=inv_state,
        result={
            "toolUseId": "tu-hygiene",
            "status": "success",
            "content": [{"text": html_noise}, {"image": {"format": "jpeg", "source": {"bytes": photo}}}],
        },
    )
    with task_work("task-hygiene"):
        offloader._after_tool_call(event)

    events = inv_state["request_state"][offloader._EVENTS_KEY]
    assert len(events) == 1
    assert events[0]["offload_kind"] == "ingestion_hygiene"
    assert [list(b.keys())[0] for b in event.result["content"]] == ["text", "image"]
    payload = json.loads(event.result["content"][0]["text"])
    assert payload["filtered_tool_result"] is True
    assert event.result["content"][1]["image"]["source"]["bytes"] == photo
