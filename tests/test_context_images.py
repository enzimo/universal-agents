"""Tests for media token estimation, provider rules, and offloader media handling."""

from __future__ import annotations

import asyncio
import json
import struct
from types import SimpleNamespace
from typing import Any

import pytest
from strands.hooks import AfterToolCallEvent
from strands.models.model import CacheConfig, Model

from custom_agents.context_images import (
    PDF_FALLBACK_BYTES_PER_PAGE,
    PDF_FALLBACK_MAX_PAGES,
    detect_provider_family,
    estimate_document_tokens,
    estimate_image_tokens,
    estimate_messages_media_tokens,
    estimate_pdf_page_count,
    install_media_token_counting,
    parse_image_dimensions,
    rebind_media_token_counting,
)
from custom_agents.prompt_caching import clone_model_with_cache_config
from custom_agents.strands_model_factory import StrandsModelFactoryConfig, build_strands_model
from custom_agents.token_estimation import count_message_tokens
from custom_agents.tool_result_offloader import (
    TaskAwareToolResultOffloader,
    ToolResultOffloaderConfig,
)
from default_values import AGENT_DEFAULTS


# ---------------------------------------------------------------------------
# Minimal valid image and PDF header builders (stdlib only)
# ---------------------------------------------------------------------------


def make_png_bytes(width: int, height: int) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + b"\x00\x00\x00\x00"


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
        seg_len = len(body) + 2
        parts.append(bytes([0xFF, marker]) + struct.pack(">H", seg_len) + body)
    sof_body = struct.pack(">BHHB", 8, height, width, 3)
    parts.append(bytes([0xFF, sof_marker]) + struct.pack(">H", len(sof_body) + 2) + sof_body)
    parts.append(b"\xff\xd9")
    return b"".join(parts)


class _DummyStrandsModel(Model):
    """Minimal Model subclass using Strands' real heuristic Model.count_tokens."""

    def __init__(self, model_id: str, *, use_native_token_count: bool = False, native_value: int = 999) -> None:
        self.config: dict[str, Any] = {
            "model_id": model_id,
            "use_native_token_count": use_native_token_count,
        }
        self._native_value = native_value

    def update_config(self, **model_config: Any) -> None:
        self.config.update(model_config)

    def get_config(self) -> dict[str, Any]:
        return dict(self.config)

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

    async def stream(self, *args: Any, **kwargs: Any):  # pragma: no cover - unused in count tests
        if False:
            yield {}

    async def structured_output(self, *args: Any, **kwargs: Any):  # pragma: no cover
        if False:
            yield {}


# ---------------------------------------------------------------------------
# A1: Bounded header parsing (PNG, GIF, WebP, JPEG + corrupt/large metadata)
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
    # Two 40 KiB APP1/APP2 segments (80 KiB total metadata) before SOF0.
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
        b"\x89PNG\r\n\x1a\n" + b"\x00" * 10,  # truncated PNG
        make_png_bytes(0, 100),  # zero width
        make_png_bytes(200_000, 100),  # above 100_000 sanity bound
        b"RIFF\x10\x00\x00\x00WEBPBAD " + b"\x00" * 30,
        b"\xff\xd8\xff\xe1\x00\x01\x00\x00",  # corrupt JPEG length < 2
        b"\xff\xd8" + b"\xff" * 1000 + b"\xc0",  # excessive 0xFF fill bytes
        b"\xff\xd8\xff\xda\x00\x08\x00\x00\x00\x00\x00\x00",  # SOS before SOF
        b"not an image at all" * 20,
    ],
)
def test_parse_image_dimensions_malformed_returns_none_without_raising(bad_input: Any) -> None:
    assert parse_image_dimensions(bad_input) is None


# ---------------------------------------------------------------------------
# A1 + C02: Provider-family detection and documented token rules
# ---------------------------------------------------------------------------


def test_detect_provider_family_covers_all_routes() -> None:
    assert detect_provider_family(provider="anthropic", model_id="claude-sonnet-4-7") == "anthropic"
    assert detect_provider_family(provider="openai", model_id="gpt-5.6") == "openai"
    assert detect_provider_family(provider="openai-codex", model_id="gpt-5.4") == "openai"
    assert detect_provider_family(provider="xai", model_id="grok-4") == "openai"
    assert detect_provider_family(provider="gemini", model_id="gemini-3-pro") == "gemini"
    assert detect_provider_family(provider="bedrock", model_id="us.anthropic.claude-opus-4-7-v1:0") == "anthropic"
    assert detect_provider_family(provider="litellm", model_id="openrouter/google/gemini-3-flash") == "gemini"
    assert detect_provider_family(provider="litellm", model_id="openai/gpt-5.5") == "openai"
    assert detect_provider_family(provider="litellm", model_id="custom/mystery-vision") == "unknown"


def test_provider_image_rules_match_documented_example_sizes() -> None:
    # OpenAI / xAI (GPT-5.2 to GPT-6+ patch rule with 1.2x multiplier & 30k cap, max with tile rule):
    assert estimate_image_tokens((4032, 3024), family="openai") == 14_364
    assert estimate_image_tokens((1920, 1080), family="openai") == 2_448
    assert estimate_image_tokens((1024, 1024), family="openai") == 1_229
    assert estimate_image_tokens((10_000, 10_000), family="openai") == 36_000

    # Anthropic / Claude (high-res tier: fit 2576 long edge, ceil(w/28)*ceil(h/28), cap 4784):
    assert estimate_image_tokens((3840, 2160), family="anthropic") == 4_784
    assert estimate_image_tokens((2576, 2576), family="anthropic") == 4_784
    assert estimate_image_tokens((1000, 1000), family="anthropic") == 1_296

    # Google Gemini (max of Gemini 3/4 1,120 default and Gemini 2.x 768px tiles):
    assert estimate_image_tokens((256, 256), family="gemini") == 1_120
    assert estimate_image_tokens((1920, 1080), family="gemini") == 1_548

    # Unknown provider takes maximum across all provider families:
    for dims in ((256, 256), (1920, 1080), (3840, 2160), (4032, 3024)):
        assert estimate_image_tokens(dims, family="unknown") == max(
            estimate_image_tokens(dims, family="anthropic"),
            estimate_image_tokens(dims, family="openai"),
            estimate_image_tokens(dims, family="gemini"),
        )

    # Unreadable-header fallback is at least each family's usual large image (not 1,600):
    assert estimate_image_tokens(None, family="anthropic") == 4_784
    assert estimate_image_tokens(None, family="openai") == 4_916
    assert estimate_image_tokens(None, family="gemini") == 2_322
    assert estimate_image_tokens(None, family="unknown") == 4_916


# ---------------------------------------------------------------------------
# A1 + C05: Document and PDF counting (including Outlines and ObjStm PDFs)
# ---------------------------------------------------------------------------


def test_pdf_page_count_ignores_outlines_and_handles_compressed_streams() -> None:
    pdf_with_outlines = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Outlines /Count 50 >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R 4 0 R 5 0 R] /Count 3 >> endobj\n"
        b"%%EOF\n"
    )
    assert estimate_pdf_page_count(pdf_with_outlines) == 3

    pdf_pages_without_count = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Outlines /Count 25 >> endobj\n"
        b"2 0 obj << /Type /Page >> endobj\n"
        b"3 0 obj << /Type /Page >> endobj\n"
    )
    assert estimate_pdf_page_count(pdf_pages_without_count) == 2

    # PDF 1.5+ with compressed object streams (/ObjStm): no plain /Type /Pages or /Page.
    compressed_pdf = b"%PDF-1.5\n1 0 obj << /Type /ObjStm /Length 655360 >> stream\n" + (b"x" * (20 * PDF_FALLBACK_BYTES_PER_PAGE))
    assert estimate_pdf_page_count(compressed_pdf) == 21

    huge_compressed_pdf = b"%PDF-1.5\n" + (b"y" * (PDF_FALLBACK_BYTES_PER_PAGE * (PDF_FALLBACK_MAX_PAGES + 50)))
    assert estimate_pdf_page_count(huge_compressed_pdf) == PDF_FALLBACK_MAX_PAGES


def test_estimate_document_tokens_pdf_text_and_unsupported_office() -> None:
    pdf_3_pages = b"%PDF-1.4\n<< /Type /Pages /Count 3 >>\n%%EOF"
    pdf_block = {"format": "pdf", "name": "report", "source": {"bytes": pdf_3_pages}}
    assert estimate_document_tokens(pdf_block, family="anthropic") == 3 * 4_600
    assert estimate_document_tokens(pdf_block, family="openai") == 3 * 2_500
    assert estimate_document_tokens(pdf_block, family="gemini") == 3 * 1_120
    assert estimate_document_tokens(pdf_block, family="unknown") == 3 * 4_600

    txt_block = {"format": "txt", "name": "notes", "source": {"bytes": b"a" * 400}}
    assert estimate_document_tokens(txt_block, family="anthropic") == 100

    docx_block = {"format": "docx", "name": "spec", "source": {"bytes": b"PK\x03\x04" + b"0" * 5000}}
    assert estimate_document_tokens(docx_block, family="anthropic") == 0


# ---------------------------------------------------------------------------
# A1 + C07: Model count_tokens wrapper, factory wiring, clone rebinding, native skip
# ---------------------------------------------------------------------------


def test_model_wrapper_counts_user_and_tool_images_and_skips_native_counts() -> None:
    img_bytes = make_png_bytes(1920, 1080)
    messages = [
        {
            "role": "user",
            "content": [
                {"text": "Compare these two."},
                {"image": {"format": "png", "source": {"bytes": img_bytes}}},
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "t1",
                        "status": "success",
                        "content": [
                            {"text": '{"loaded_into_model_context": true}'},
                            {"image": {"format": "png", "source": {"bytes": img_bytes}}},
                        ],
                    }
                }
            ],
        },
    ]

    model = _DummyStrandsModel("gpt-5.6", use_native_token_count=False)
    baseline_without_media = count_message_tokens(model, messages)
    install_media_token_counting(model)
    with_media = count_message_tokens(model, messages)
    expected_media = estimate_messages_media_tokens(messages, model=model)
    assert expected_media == 2 * 2_448
    assert with_media == baseline_without_media + expected_media

    # Native token count already includes media; wrapper must not add it twice.
    native_model = install_media_token_counting(
        _DummyStrandsModel("claude-sonnet-4-7", use_native_token_count=True, native_value=777)
    )
    assert count_message_tokens(native_model, messages) == 777


def test_build_strands_model_and_cache_clone_preserve_media_counting() -> None:
    model = build_strands_model(
        StrandsModelFactoryConfig(
            provider="anthropic",
            model_id="claude-sonnet-4-7",
        )
    )
    img_bytes = make_png_bytes(3840, 2160)
    messages = [{"role": "user", "content": [{"image": {"format": "png", "source": {"bytes": img_bytes}}}]}]

    direct_count = asyncio.run(model.count_tokens(messages))
    assert direct_count >= 4_784

    cloned = clone_model_with_cache_config(model, CacheConfig(strategy="anthropic", ttl="5m"))
    cloned.config["model_id"] = "gpt-5.6"
    # Cloned count_tokens reads cloned.config; original stays unchanged.
    assert asyncio.run(model.count_tokens(messages)) == direct_count
    assert asyncio.run(cloned.count_tokens(messages)) >= 4_784

    # Rebinding leaves native count opt-in respected on the clone only.
    cloned.config["use_native_token_count"] = True
    # Model won't call network when we stub base count_tokens on a dummy clone.
    dummy = install_media_token_counting(_DummyStrandsModel("claude-sonnet-4-7"))
    dummy_clone = clone_model_with_cache_config(dummy, CacheConfig(strategy="anthropic"))
    dummy_clone.config["use_native_token_count"] = True
    assert count_message_tokens(dummy_clone, messages) == dummy_clone._native_value
    assert count_message_tokens(dummy, messages) >= 4_784
    rebind_media_token_counting(dummy_clone)


# ---------------------------------------------------------------------------
# C01: ToolResultOffloader keeps per-result cap a text cap and preserves media
# ---------------------------------------------------------------------------


def test_tool_result_offloader_keeps_media_intact_under_default_cap(
    tmp_path,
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

    # Guard that _safe_json_dumps is NOT called when non-media tokens fit under cap.
    import custom_agents.tool_result_offloader as offloader_mod

    dump_calls = 0
    real_dumps = offloader_mod._safe_json_dumps

    def spy_dumps(value: Any) -> str:
        nonlocal dump_calls
        dump_calls += 1
        return real_dumps(value)

    monkeypatch.setattr(offloader_mod, "_safe_json_dumps", spy_dumps)

    # 1. A 20-page PDF (20 * 2,500 = 50,000 tokens >> 9,000 cap) stays intact.
    pdf_20_pages = b"%PDF-1.4\n<< /Type /Pages /Count 20 >>\n%%EOF"
    pdf_event = AfterToolCallEvent(
        agent=agent,
        selected_tool=None,
        tool_use={"toolUseId": "tu-pdf", "name": "load_local_media_for_model_context", "input": {}},
        invocation_state={},
        result={
            "toolUseId": "tu-pdf",
            "status": "success",
            "content": [
                {"text": json.dumps({"loaded_into_model_context": True, "filename": "manual.pdf"})},
                {"document": {"format": "pdf", "name": "manual", "source": {"bytes": pdf_20_pages}}},
            ],
        },
    )
    offloader._after_tool_call(pdf_event)
    assert [list(block.keys())[0] for block in pdf_event.result["content"]] == ["text", "document"]
    assert dump_calls == 0

    # 2. Three large phone photos (3 * 14,364 = 43,092 tokens >> 9,000 cap) stay intact.
    photo = make_jpeg_bytes(4032, 3024)
    images_event = AfterToolCallEvent(
        agent=agent,
        selected_tool=None,
        tool_use={"toolUseId": "tu-imgs", "name": "load_local_media_for_model_context", "input": {}},
        invocation_state={},
        result={
            "toolUseId": "tu-imgs",
            "status": "success",
            "content": [
                {"text": json.dumps({"loaded_into_model_context": True})},
                {"image": {"format": "jpeg", "source": {"bytes": photo}}},
                {"image": {"format": "jpeg", "source": {"bytes": photo}}},
                {"image": {"format": "jpeg", "source": {"bytes": photo}}},
            ],
        },
    )
    offloader._after_tool_call(images_event)
    assert [list(block.keys())[0] for block in images_event.result["content"]] == [
        "text",
        "image",
        "image",
        "image",
    ]
    assert dump_calls == 0

    # 3. Oversized plain text beside an image: text is offloaded, image stays intact.
    big_text = "word " * 15_000
    mixed_event = AfterToolCallEvent(
        agent=agent,
        selected_tool=None,
        tool_use={"toolUseId": "tu-mixed", "name": "custom_tool", "input": {}},
        invocation_state={},
        result={
            "toolUseId": "tu-mixed",
            "status": "success",
            "content": [
                {"text": big_text},
                {"image": {"format": "jpeg", "source": {"bytes": photo}}},
            ],
        },
    )
    offloader._after_tool_call(mixed_event)
    assert [list(block.keys())[0] for block in mixed_event.result["content"]] == ["text", "image"]
    replacement_payload = json.loads(mixed_event.result["content"][0]["text"])
    assert replacement_payload["offloaded_tool_result"] is True
    assert mixed_event.result["content"][1]["image"]["source"]["bytes"] == photo
    assert dump_calls >= 1

    # 4. Oversized text-only result is still offloaded as before.
    text_only_event = AfterToolCallEvent(
        agent=agent,
        selected_tool=None,
        tool_use={"toolUseId": "tu-text", "name": "custom_tool", "input": {}},
        invocation_state={},
        result={
            "toolUseId": "tu-text",
            "status": "success",
            "content": [{"text": big_text}],
        },
    )
    offloader._after_tool_call(text_only_event)
    assert [list(block.keys())[0] for block in text_only_event.result["content"]] == ["text"]
    assert json.loads(text_only_event.result["content"][0]["text"])["offloaded_tool_result"] is True
