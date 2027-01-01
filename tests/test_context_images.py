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
    # Structured log records event, count, and task_id.
    assert any(
        "event=context_images_replaced" in rec.message
        and "task_id=task-proj-42" in rec.message
        and "replaced_count=3" in rec.message
        for rec in caplog.records
    )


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
    assert "att-priv" in priv_text
    assert "(id_card.png)" in priv_text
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
