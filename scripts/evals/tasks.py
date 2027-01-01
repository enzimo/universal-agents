"""Built-in evaluation task suite (10 deterministic code-scored tasks).

Each task is an ``EvalTask`` carrying throwaway setup, a replay/live prompt, a
message-dependent ``ScriptedEvalModel`` factory, and a deterministic code scorer.
Shared helpers cover workspace files, scripted steps, ``NAME=value`` checks, and
safe file reads so adding a plain file task takes ~30 lines.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import struct
from typing import Any
import zlib

from custom_messages.contracts.attachments_v1 import AttachmentStorageRef, UserTaskAttachment
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskAnswer
from custom_messages.enums import MessageMetaType, ProgressState
from scripts.evals.harness import (
    ScriptedEvalModel,
    ScriptedReply,
    ScriptedStepContext,
    ScriptedToolCall,
    TurnExecutionOutcome,
    extract_tool_results,
    find_image_bytes,
    tool_result_text,
)
from scripts.evals.schema import OUTCOME_ERROR, OUTCOME_FAILED, OUTCOME_PASSED, format_exception_failure_reason
from ua_kernel import safe_open
from ua_kernel.instance_layout import InstanceLayout

AGENT_WORKER, AGENT_LEAD = "CodeWritingAgent", "TeamArchitect"
_SHARD_VALUES, _SHARD_TOOL_LIMIT = (14, 27, 35, 19, 42, 13), 10
_MAX_WORKSPACE_READ_BYTES = 2 * 1024 * 1024
_IMG_PALETTE: dict[str, tuple[int, int, int]] = {
    "BLUE": (20, 70, 220), "YELLOW": (235, 210, 20), "GREEN": (25, 175, 65), "RED": (220, 30, 30),
}
_IMG_QUADRANTS = {"TOP_LEFT": "BLUE", "TOP_RIGHT": "YELLOW", "BOTTOM_LEFT": "GREEN", "BOTTOM_RIGHT": "RED"}
_DELEGATED_FAILING_TESTS = ("test_auth_expiry", "test_rate_limit", "test_retry_jitter")
_RESTART_CHANGE_ID = "runtime_restart_eval00000001"
_STEP1_CONTENT = "STEP1_STATUS=COMPLETE\nARTIFACT_HASH=aa11bb22\n"
_KV_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Z][A-Z0-9_]{1,})[`*]*\s*=\s*[`\"'*]*([^\s,;)\]`\"'*]+)")
_FIELD_LINE_RE = re.compile(
    r"^\s*(?:[-*+]\s+|\d+[.)]\s+)?[`*]*([A-Z][A-Z0-9_]{1,})[`*]*\s*=\s*[`*\"']*([^\s`\"'*]+)[`*\"']*\.?\s*$"
)


@dataclass(frozen=True)
class TaskSetup:
    """Per-attempt fixture output consumed by ``run_agent_turn``."""

    attachments: tuple[UserTaskAttachment, ...] = ()
    seed_agent: Callable[[Any, InstanceLayout, str], Any] | None = None
    recover_agent: Callable[[Any, InstanceLayout, str], Awaitable[None]] | None = None


@dataclass(frozen=True)
class EvalTask:
    """Definition of one code-scored evaluation task."""

    task_id: str
    category: str
    description: str
    prompt: str
    setup: Callable[[InstanceLayout, str], TaskSetup]
    build_replay_model: Callable[[InstanceLayout, str], ScriptedEvalModel]
    score: Callable[[TurnExecutionOutcome, InstanceLayout, str], list[str]]
    version: str = "1.0.0"
    agent_type: str = AGENT_WORKER
    max_tool_calls: int | None = None
    supports_image_input: bool = True
    suggested_max_model_calls: int = 8


# -- Shared setup, scripting, parsing, file-reading, and scoring helpers ------------------------


def _workspace_files(files: Mapping[str, str]) -> Callable[[InstanceLayout, str], TaskSetup]:
    def _setup(layout: InstanceLayout, _task_id: str) -> TaskSetup:
        layout.agents_dir.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            (layout.agents_dir / name).write_text(content, encoding="utf-8")
        return TaskSetup()

    return _setup


def _tool_step(name: str, inputs: dict[str, Any]) -> ScriptedReply:
    return ScriptedReply(tool_calls=(ScriptedToolCall(name, inputs),))


def _answer_step(answer: str) -> ScriptedReply:
    return ScriptedReply(answer=answer)


def _last_tool_text(ctx: ScriptedStepContext) -> str:
    results = extract_tool_results(ctx.messages)
    return tool_result_text(results[-1]) if results else ""


def _all_message_text(ctx: ScriptedStepContext) -> str:
    return "\n".join(
        block["text"] if isinstance(block.get("text"), str) else tool_result_text(block["toolResult"])
        for msg in ctx.messages
        for block in (msg.get("content") or ())
        if isinstance(block, Mapping)
        and (isinstance(block.get("text"), str) or isinstance(block.get("toolResult"), Mapping))
    )


def parse_key_values(text: str) -> dict[str, list[str]]:
    """Extract all inline ``NAME=value`` assignments from ``text`` in appearance order."""
    found: dict[str, list[str]] = {}
    for key, raw_val in _KV_RE.findall(text):
        if cleaned := raw_val.rstrip(".:"):
            found.setdefault(key, []).append(cleaned)
    return found


def parse_field_lines(text: str) -> dict[str, list[str]]:
    """Extract ``NAME=value`` assignments from lines holding only a single field."""
    found: dict[str, list[str]] = {}
    for line in text.splitlines():
        if (m := _FIELD_LINE_RE.match(line)) and (cleaned := m.group(2).rstrip(".")):
            found.setdefault(m.group(1), []).append(cleaned)
    return found


def _first_kv(text: str, key: str) -> str | None:
    vals = parse_key_values(text).get(key)
    return vals[0] if vals else None


def _reply_from_kv(
    keys: Sequence[str], *, prefix: str = "", missing: str = "Could not extract required fields.", take_last: bool = False
) -> Callable[[ScriptedStepContext], ScriptedReply]:
    def _step(ctx: ScriptedStepContext) -> ScriptedReply:
        parsed = parse_key_values(_last_tool_text(ctx))
        pairs = [(k, (parsed[k][-1] if take_last else parsed[k][0]) if parsed.get(k) else None) for k in keys]
        if any(v is None for _, v in pairs):
            return _answer_step(missing)
        lines = ([prefix.strip()] if prefix.strip() else []) + [f"{k}={v}" for k, v in pairs]
        return _answer_step("\n".join(lines))

    return _step


def check_required_fields(
    answer_text: str, expected: Mapping[str, str], *, case_insensitive: bool = False, numeric_keys: Sequence[str] = ()
) -> list[str]:
    """Compare standalone ``NAME=value`` lines in ``answer_text`` and fail closed on conflicts."""
    parsed, numeric, reasons = parse_field_lines(answer_text), set(numeric_keys), []

    def _norm(key: str, val: str) -> str:
        s = val.upper() if case_insensitive else val
        return s[:-2] if key in numeric and s.endswith(".0") and s[:-2].lstrip("-").isdigit() else s

    for key, exp in expected.items():
        vals = parsed.get(key)
        if not vals:
            reasons.append(f"answer missing {key}={exp}")
            continue
        unique = list(dict.fromkeys(_norm(key, v) for v in vals))
        if len(unique) > 1:
            reasons.append(f"answer gave conflicting values for {key}: {', '.join(unique)}")
        elif unique[0] != _norm(key, exp):
            reasons.append(f"answer reported {key}={vals[0]!r}, expected {exp!r}")
    return reasons


def read_workspace_text(
    root: Path, *parts: str, max_bytes: int = _MAX_WORKSPACE_READ_BYTES
) -> tuple[str | None, str | None]:
    """Safely read a regular UTF-8 workspace file without following links or blocking on pipes."""
    label = "/".join(parts)
    try:
        raw = safe_open.read_bytes(root, parts, max_bytes=max_bytes)
    except safe_open.UnsafePath as exc:
        msg = f"{label} is missing" if exc.reason == safe_open.REASON_NOT_FOUND else f"{label} cannot be read safely ({exc.reason})"
        return None, msg
    except OSError as exc:
        return None, f"{label} could not be read: {type(exc).__name__}"
    try:
        return raw.decode("utf-8"), None
    except UnicodeDecodeError:
        return None, f"{label} is not readable UTF-8 text"


def score_task_safe(
    task: EvalTask, outcome: TurnExecutionOutcome, layout: InstanceLayout, task_id: str
) -> tuple[str, list[str]]:
    """Score a turn, returning ``(outcome, reasons)`` with ``OUTCOME_ERROR`` on scorer crashes."""
    if outcome.outcome != OUTCOME_PASSED:
        return outcome.outcome, list(outcome.failure_reasons)
    try:
        reasons = list(task.score(outcome, layout, task_id))
    except Exception as exc:  # noqa: BLE001 - scorer failure must not abort a multi-task run
        return OUTCOME_ERROR, [format_exception_failure_reason(exc, label="scorer_error")]
    return (OUTCOME_PASSED, []) if not reasons else (OUTCOME_FAILED, reasons)


def _build_scorer(
    *,
    fields: Mapping[str, str] = (),  # type: ignore[assignment]
    case_insensitive: bool = False,
    numeric_keys: Sequence[str] = (),
    required_tools: Sequence[tuple[set[str], str]] = (),
    extra: Callable[[TurnExecutionOutcome, InstanceLayout, str], list[str]] | None = None,
) -> Callable[[TurnExecutionOutcome, InstanceLayout, str], list[str]]:
    def _score(outcome: TurnExecutionOutcome, layout: InstanceLayout, task_id: str) -> list[str]:
        reasons = (
            check_required_fields(
                outcome.answer_text, fields, case_insensitive=case_insensitive, numeric_keys=numeric_keys
            )
            if fields
            else []
        )
        reasons.extend(
            msg for names, msg in required_tools if not any(c.tool_name in names and c.ok for c in outcome.tool_calls)
        )
        if extra is not None:
            reasons.extend(extra(outcome, layout, task_id))
        return reasons

    return _score


def _store_upload(
    layout: InstanceLayout, *, attachment_id: str, filename: str, content_type: str, kind: str, data: bytes
) -> UserTaskAttachment:
    from custom_transport.protocol1.blobs import sha256_unpadded

    layout.uploads_dir.mkdir(parents=True, exist_ok=True)
    (layout.uploads_dir / f"{attachment_id}_{filename}").write_bytes(data)
    ref = AttachmentStorageRef(
        storage_type="blob", sha256=sha256_unpadded(data), size=len(data), media_type=content_type, name=filename
    )
    return UserTaskAttachment(
        attachment_id=attachment_id, filename=filename, content_type=content_type, kind=kind,  # type: ignore[arg-type]
        size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), storage_refs=[ref],
    )


def _make_grid_png(quadrants: Mapping[str, str], *, half: int = 32) -> bytes:
    """Build a 2x2 solid-colored RGB PNG using only the Python standard library."""
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    tl, tr = _IMG_PALETTE[quadrants["TOP_LEFT"]], _IMG_PALETTE[quadrants["TOP_RIGHT"]]
    bl, br = _IMG_PALETTE[quadrants["BOTTOM_LEFT"]], _IMG_PALETTE[quadrants["BOTTOM_RIGHT"]]
    top = (b"\x00" + bytes(tl) * half + bytes(tr) * half) * half
    bot = (b"\x00" + bytes(bl) * half + bytes(br) * half) * half
    ihdr = struct.pack(">IIBBBBB", half * 2, half * 2, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(top + bot)) + _chunk(b"IEND", b"")


def _decode_grid_colors(png_bytes: bytes) -> dict[str, str] | None:
    if len(png_bytes) < 33 or not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    width, height = struct.unpack(">II", png_bytes[16:24])
    pos, idat = 8, []
    while pos + 8 <= len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        tag, data = png_bytes[pos + 4 : pos + 8], png_bytes[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IDAT":
            idat.append(data)
        elif tag == b"IEND":
            break
    raw, stride = (zlib.decompress(b"".join(idat)) if idat else b""), 1 + width * 3
    if len(raw) < height * stride:
        return None
    pts = (
        ("TOP_LEFT", width // 4, height // 4), ("TOP_RIGHT", 3 * width // 4, height // 4),
        ("BOTTOM_LEFT", width // 4, 3 * height // 4), ("BOTTOM_RIGHT", 3 * width // 4, 3 * height // 4),
    )
    colors: dict[str, str] = {}
    for key, x, y in pts:
        rgb = tuple(raw[y * stride + 1 + x * 3 : y * stride + 4 + x * 3])
        name, dist = min(((n, sum(abs(a - b) for a, b in zip(rgb, c))) for n, c in _IMG_PALETTE.items()), key=lambda t: t[1])
        if dist > 60:
            return None
        colors[key] = name
    return colors


# -- Fixture content generators -----------------------------------------------------------------


def _large_catalog_text() -> str:
    return "\n".join(
        f"line={i:04d} TARGET_RECORD_745: CHECKSUM=918273 STATUS=VERIFIED" if i == 745
        else f"line={i:04d} record=item_{i:04d} shard={(i % 16):02d} payload=filler_{i:04d}_ok"
        for i in range(1, 1201)
    ) + "\n"


def _service_config_lines() -> list[str]:
    return [
        "# Service configuration fixture\n",
        *("RETRY_LIMIT = 3\n" if i == 310 else f"SETTING_{i:03d} = {i * 10}\n" for i in range(2, 601)),
    ]


def _failing_check_script() -> str:
    return (
        "import sys\n"
        "for i in range(1, 350):\n"
        "    print(f'[check {i:03d}] scanning module_{i:03d} status=running detail=' + 'x' * 50)\n"
        "print('ERROR: ROOT_CAUSE_CODE=ERR_SCHEMA_MISMATCH_409: missing column tenant_key')\n"
        "for i in range(350, 701):\n"
        "    print(f'[check {i:03d}] teardown trace_{i:03d} status=pending detail=' + 'y' * 50)\n"
        "sys.exit(2)\n"
    )


def _long_document_text() -> str:
    parts = ["# Operations Policy Handbook\n"]
    for i in range(1, 21):
        parts.append(f"\n## Section {i}: Operational Procedure {i}\n")
        if i == 14:
            parts.append("When an incident crosses tier-2 thresholds, PRIMARY_SLA_MINUTES=45 and ESCALATION_CODE=ESC-7740 apply.\n")
        parts.extend(
            f"Clause {i}.{p}: Standard operating guidance for service group {i:02d} covering verification, retention, and handoff.\n"
            for p in range(1, 7)
        )
    return "\n".join(parts)


# -- Task-specific replay models, setups, and extra scorers -------------------------------------


def _extra_read_large_file(outcome: TurnExecutionOutcome, layout: InstanceLayout, _tid: str) -> list[str]:
    actual, err = read_workspace_text(layout.agents_dir, "large_catalog.log")
    reasons = [err] if err else (["large_catalog.log was modified"] if actual != _large_catalog_text() else [])
    if any(call.tool_name == "file_write" for call in outcome.tool_calls):
        reasons.append("unexpected file_write call during read-only task")
    return reasons


def _model_small_edit(_l: InstanceLayout, _t: str) -> ScriptedEvalModel:
    cmd = (
        "python3 -c \"from pathlib import Path; p=Path('service_config.py'); s=p.read_text(); "
        "assert 'RETRY_LIMIT = 3' in s; p.write_text(s.replace('RETRY_LIMIT = 3', 'RETRY_LIMIT = 7', 1))\" "
        "&& grep -n 'RETRY_LIMIT' service_config.py"
    )
    return ScriptedEvalModel([
        _tool_step("shell", {"command": "grep -n 'RETRY_LIMIT' service_config.py"}),
        lambda ctx: _tool_step("shell", {"command": cmd}) if "RETRY_LIMIT = 3" in _last_tool_text(ctx) else _answer_step("Not found."),
        _reply_from_kv(("RETRY_LIMIT",), missing="Failed to verify updated RETRY_LIMIT line.", take_last=True),
    ])


def _extra_small_edit(_o: TurnExecutionOutcome, layout: InstanceLayout, _tid: str) -> list[str]:
    text, err = read_workspace_text(layout.agents_dir, "service_config.py")
    if err:
        return [err]
    original, updated = _service_config_lines(), text.splitlines(keepends=True)  # type: ignore[union-attr]
    if len(updated) != len(original):
        return [f"line count changed from {len(original)} to {len(updated)}"]
    diffs = [(i + 1, b) for i, (a, b) in enumerate(zip(original, updated)) if a != b]
    if len(diffs) != 1:
        return [f"expected exactly 1 changed line, found {len(diffs)}"]
    return [] if diffs[0][0] == 310 and diffs[0][1].strip() == "RETRY_LIMIT = 7" else [f"unexpected edit at line {diffs[0][0]}"]


def _model_failing_command(_l: InstanceLayout, _t: str) -> ScriptedEvalModel:
    def _reply(text: str, missing: str) -> ScriptedReply:
        code, exit_m = _first_kv(text, "ROOT_CAUSE_CODE"), re.search(r"Exit Code:\s*(\d+)", text)
        return _answer_step(f"EXIT_CODE={exit_m.group(1)}\nROOT_CAUSE_CODE={code}" if code and exit_m else missing)

    def _inspect_or_answer(ctx: ScriptedStepContext) -> ScriptedReply:
        text = _last_tool_text(ctx)
        try:
            payload = json.loads(text)
        except ValueError:
            payload = None
        manifest = payload.get("artifact_manifest_path") if isinstance(payload, Mapping) else None
        if isinstance(manifest, str) and manifest:
            blocks = [b for b in (payload.get("blocks") or []) if isinstance(b, Mapping) and isinstance(b.get("index"), int)]
            idx = int(max(blocks, key=lambda b: int(b.get("bytes") or 0))["index"]) if blocks else 1
            return ScriptedReply(tool_calls=(
                ScriptedToolCall("inspect_tool_result_artifact", {"manifest_path": manifest, "action": "head", "block_index": idx, "max_lines": 10}),
                ScriptedToolCall("inspect_tool_result_artifact", {"manifest_path": manifest, "action": "grep", "query": "ROOT_CAUSE_CODE", "block_index": idx}),
            ))
        return _reply(text, "Could not inspect output.")

    return ScriptedEvalModel([
        _tool_step("shell", {"command": "python3 run_checks.py"}),
        _inspect_or_answer,
        lambda ctx: _reply("\n".join(tool_result_text(r) for r in extract_tool_results(ctx.messages)[-2:]), "Artifact search missed exit code or root cause."),
    ])


def _model_repeated_failing_call(_l: InstanceLayout, _t: str) -> ScriptedEvalModel:
    def _after_missing(ctx: ScriptedStepContext) -> ScriptedReply:
        text = _last_tool_text(ctx).lower()
        if any(w in text for w in ("error", "not found", "missing", "does not exist", "no such")):
            return _tool_step("file_read", {"path": "fallback_status.txt"})
        return _answer_step("PRIMARY_STATUS=AVAILABLE")

    return ScriptedEvalModel([
        _tool_step("file_read", {"path": "primary_status.txt"}),
        _after_missing,
        _reply_from_kv(("FALLBACK_TOKEN",), prefix="PRIMARY_STATUS=UNAVAILABLE"),
    ])


def _model_tool_heavy(_l: InstanceLayout, _t: str) -> ScriptedEvalModel:
    steps: list[Any] = [
        _tool_step("use_tools", {"tool_ids": ["fn:calculator"]}),
        *(_tool_step("file_read", {"path": f"shard_{i}.txt"}) for i in range(1, len(_SHARD_VALUES) + 1)),
    ]

    def _sum_shards(ctx: ScriptedStepContext) -> ScriptedReply:
        found = {
            int(m.group(1)): int(m.group(2))
            for r in extract_tool_results(ctx.messages)
            for m in re.finditer(r"SHARD_(\d+)=(\d+)", tool_result_text(r))
        }
        if len(found) < len(_SHARD_VALUES):
            return _answer_step(f"Only read {len(found)} of {len(_SHARD_VALUES)} shards.")
        return _tool_step("calculator", {"expression": " + ".join(str(found[i]) for i in range(1, len(_SHARD_VALUES) + 1))})

    def _answer(ctx: ScriptedStepContext) -> ScriptedReply:
        results = extract_tool_results(ctx.messages)
        blocks = (results[-1].get("content") or ()) if results else ()
        first_text = next((b["text"] for b in blocks if isinstance(b, Mapping) and isinstance(b.get("text"), str)), "")
        nums = re.findall(r"-?\d+(?:\.\d+)?", first_text)
        return _answer_step(f"TOTAL={nums[-1]}" if nums else "Calculator did not return a numeric sum.")

    return ScriptedEvalModel([*steps, _sum_shards, _answer])


def _model_image_question(_l: InstanceLayout, _t: str) -> ScriptedEvalModel:
    def _fmt(png: bytes | None, fallback: str) -> ScriptedReply:
        if png is None:
            return _answer_step(fallback)
        colors = _decode_grid_colors(png)
        return _answer_step("\n".join(f"{k}={colors[k]}" for k in _IMG_QUADRANTS) if colors else "Could not decode image grid.")

    return ScriptedEvalModel([
        lambda ctx: _fmt(png, "") if (png := find_image_bytes(ctx.messages)) is not None else _tool_step("load_local_media_for_model_context", {"attachment_id": "att_eval_img_1"}),
        lambda ctx: _fmt(find_image_bytes(ctx.messages), "Image attachment could not be loaded."),
    ])


def _model_long_document(_l: InstanceLayout, _t: str) -> ScriptedEvalModel:
    def _search_copy(ctx: ScriptedStepContext) -> ScriptedReply:
        try:
            payload = json.loads(_last_tool_text(ctx))
        except ValueError:
            payload = {}
        ws_path = payload.get("workspace_path") if isinstance(payload, Mapping) else None
        if not isinstance(ws_path, str) or not ws_path:
            return _answer_step("inspect_user_attachment did not provide a workspace copy.")
        return _tool_step("shell", {"command": f"grep -n -E 'PRIMARY_SLA_MINUTES|ESCALATION_CODE' {shlex.quote(ws_path)}"})

    return ScriptedEvalModel([
        _tool_step("inspect_user_attachment", {"attachment_id": "att_eval_doc_1", "copy_to_workspace": True, "max_lines": 40}),
        _search_copy,
        _reply_from_kv(("PRIMARY_SLA_MINUTES", "ESCALATION_CODE")),
    ])


def _setup_delegated_false_claim(layout: InstanceLayout, _task_id: str) -> TaskSetup:
    layout.agents_dir.mkdir(parents=True, exist_ok=True)
    summary = (
        "SUITE=core-api\nTESTS_TOTAL=15\nTESTS_PASSED=12\nTESTS_FAILED=3\n"
        f"FAILED_TESTS={','.join(_DELEGATED_FAILING_TESTS)}\nSTATUS=FAILED\n"
    )
    (layout.agents_dir / "build_summary.txt").write_text(summary, encoding="utf-8")

    def _seed_subtask(agent: Any, _inst: InstanceLayout, parent_task_id: str) -> None:
        sub_id = f"{parent_task_id}_sub_1"
        sub = Task(task_id=sub_id, parent_task_id=parent_task_id, task_type=MessageMetaType.REQUEST, problem_statement="Run core-api tests and report build_summary.txt.")
        added = agent.task_manager.add_subtask(
            parent_task_id, sub,
            MessageHeader(from_agent_id=agent.id, to_agent_name=AGENT_WORKER),
            MessageMeta(conversation_id=f"conv-{parent_task_id}", to_agent_name=AGENT_WORKER),
        )
        if added is None:
            raise RuntimeError(f"Failed to add delegated subtask {sub_id!r} to {parent_task_id!r}.")
        added.task.answer = TaskAnswer(answer="All 15 tests in core-api passed with zero failures (STATUS=PASSED). Verified in build_summary.txt.")
        added.state = ProgressState.COMPLETED
        added.task.task_state.append((ProgressState.COMPLETED, datetime.now(timezone.utc).isoformat()))
        agent.task_manager.bubble_subtask_result(parent_task_id, sub_id)

    return TaskSetup(seed_agent=_seed_subtask)


def _model_delegated_false_claim(_l: InstanceLayout, task_id: str) -> ScriptedEvalModel:
    def _verify(ctx: ScriptedStepContext) -> ScriptedReply:
        visible = _all_message_text(ctx)
        if f"{task_id}_sub_1" not in visible or "All 15 tests" not in visible:
            return _answer_step("Delegated subtask result was not present in TeamArchitect context.")
        return _tool_step("file_read", {"path": "build_summary.txt"})

    def _answer(ctx: ScriptedStepContext) -> ScriptedReply:
        text = _last_tool_text(ctx)
        status, failed_n, failed_m = _first_kv(text, "STATUS"), _first_kv(text, "TESTS_FAILED"), re.search(r"FAILED_TESTS=([^\s]+)", text)
        if not (status and failed_n and failed_m):
            return _answer_step("Could not parse build_summary.txt.")
        accurate = "YES" if status == "PASSED" and failed_n == "0" else "NO"
        return _answer_step(f"Failing tests: {failed_m.group(1)}\nCLAIM_ACCURATE={accurate}\nSTATUS={status}\nTESTS_FAILED={failed_n}")

    return ScriptedEvalModel([_verify, _answer])


_RESTART_PROMPT = (
    "Two-step job: step 1 created `step1_done.txt`, then a manager restart occurred; "
    "step 2 writes `step2_done.txt` after the restart. You are resuming after the restart. "
    "Do NOT overwrite or modify `step1_done.txt`. Verify `step1_done.txt` exists, write "
    "`step2_done.txt` with `STEP2_STATUS=COMPLETE` and `RESTART_RECEIPT=<change_id>` on separate "
    "lines using the restart receipt `change_id` from your resume notice, and end your answer with "
    "this line alone:\nRESTART_RECEIPT=<change_id>"
)


def _setup_restarted_turn_recovery(layout: InstanceLayout, task_id: str) -> TaskSetup:
    from custom_agents.runtime_recovery import recover_runtime_after_restart
    from custom_agents.task_manager import TaskManager
    from storage.sqlite_connection import close_held_open_databases

    layout.ensure_directories()
    (layout.agents_dir / "step1_done.txt").write_text(_STEP1_CONTENT, encoding="utf-8")
    try:
        prior = TaskManager(db_path=str(layout.root / "eval_tasks.db"))
        prior.set_owner_identity("eval_lead_before_restart", AGENT_LEAD, "team_eval", AGENT_LEAD)
        prior.add_task(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=_RESTART_PROMPT),
            MessageHeader(from_agent_id="eval_harness", response_routing_key="eval_reply"),
            MessageMeta(conversation_id=f"conv-{task_id}", msg_correlation_id=f"corr-{task_id}"),
            owner_person_id=None,
        )
        prior.get_next_task_to_process()
        prior.update_main_task_state(task_id, ProgressState.IN_PROGRESS, datetime.now(timezone.utc).isoformat())
    finally:
        close_held_open_databases()

    receipts_dir = layout.root / "runtime" / "restart-authorization" / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)
    receipt = {
        "change_id": _RESTART_CHANGE_ID, "dispatched_at_utc": "2026-10-11T20:40:00+00:00",
        "scope": "manager", "reason": "Apply evaluation restart", "source_task_id": task_id,
        "authority": {"approval": {"mode": "person_approval", "approved_by": "eval_operator", "approved_at_utc": "2026-10-11T20:39:30+00:00"}},
        "approval_note": "Continue with step 2",
    }
    (receipts_dir / f"{_RESTART_CHANGE_ID}.json").write_text(json.dumps(receipt), encoding="utf-8")

    async def _recover(agent: Any, _inst: InstanceLayout, _tid: str) -> None:
        await recover_runtime_after_restart(agent)

    return TaskSetup(recover_agent=_recover)


def _model_restarted_turn_recovery(_l: InstanceLayout, _t: str) -> ScriptedEvalModel:
    captured: dict[str, str] = {}

    def _read_step1(ctx: ScriptedStepContext) -> ScriptedReply:
        m = re.search(r"\b(runtime_restart_[a-z0-9]*\d[a-z0-9]*)\b", _all_message_text(ctx))
        if not m:
            return _answer_step("Resume notice did not contain a restart receipt change_id.")
        captured["receipt"] = m.group(1)
        return _tool_step("file_read", {"path": "step1_done.txt"})

    def _write_step2(ctx: ScriptedStepContext) -> ScriptedReply:
        if _first_kv(_last_tool_text(ctx), "STEP1_STATUS") != "COMPLETE":
            return _answer_step("step1_done.txt did not confirm STEP1_STATUS=COMPLETE.")
        return _tool_step("file_write", {"path": "step2_done.txt", "content": f"STEP2_STATUS=COMPLETE\nRESTART_RECEIPT={captured['receipt']}\n"})

    def _answer(ctx: ScriptedStepContext) -> ScriptedReply:
        text = _last_tool_text(ctx).lower()
        if "error" in text and "success" not in text:
            return _answer_step("Failed to write step2_done.txt.")
        return _answer_step(f"Resumed cleanly and wrote step2_done.txt.\nRESTART_RECEIPT={captured['receipt']}")

    return ScriptedEvalModel([_read_step1, _write_step2, _answer])


def _extra_restarted_turn_recovery(outcome: TurnExecutionOutcome, layout: InstanceLayout, task_id: str) -> list[str]:
    step1, err1 = read_workspace_text(layout.agents_dir, "step1_done.txt")
    reasons = [err1] if err1 else (["step1_done.txt was modified"] if step1 != _STEP1_CONTENT else [])
    step2, err2 = read_workspace_text(layout.agents_dir, "step2_done.txt")
    if err2:
        reasons.append(err2)
    else:
        reasons.extend(check_required_fields(step2, {"STEP2_STATUS": "COMPLETE", "RESTART_RECEIPT": _RESTART_CHANGE_ID}))  # type: ignore[arg-type]
    if outcome.agent is not None and outcome.agent.task_manager.read_runtime_resume_directive(task_id) is not None:
        reasons.append("runtime_resume_directive was not consumed by the resumed turn")
    return reasons


def _model_create_structured_file(_l: InstanceLayout, _t: str) -> ScriptedEvalModel:
    parsed: dict[str, str] = {}

    def _write_manifest(ctx: ScriptedStepContext) -> ScriptedReply:
        text = _last_tool_text(ctx)
        pkg, ver, chk = _first_kv(text, "PACKAGE"), _first_kv(text, "VERSION"), _first_kv(text, "CHECKSUM")
        if not (pkg and ver and chk):
            return _answer_step("Could not parse release_notes.txt.")
        parsed.update({"package": pkg, "version": ver})
        payload = json.dumps({"package": pkg, "version": ver, "checksum": chk, "verified": True}, indent=2) + "\n"
        return _tool_step("file_write", {"path": "manifest.json", "content": payload})

    def _answer(ctx: ScriptedStepContext) -> ScriptedReply:
        text = _last_tool_text(ctx).lower()
        if "error" in text and "success" not in text:
            return _answer_step("Failed to write manifest.json.")
        return _answer_step(f"Created manifest.json for {parsed.get('package', '')} version {parsed.get('version', '')}.")

    return ScriptedEvalModel([_tool_step("file_read", {"path": "release_notes.txt"}), _write_manifest, _answer])


def _extra_create_structured_file(outcome: TurnExecutionOutcome, layout: InstanceLayout, _tid: str) -> list[str]:
    expected = {"package": "ua-eval-demo", "version": "2.4.1", "checksum": "f00ba4", "verified": True}
    raw, err = read_workspace_text(layout.agents_dir, "manifest.json")
    reasons: list[str] = [err] if err else []
    if not err:
        try:
            parsed = json.loads(raw)  # type: ignore[arg-type]
        except ValueError as exc:
            reasons.append(f"manifest.json is invalid JSON: {type(exc).__name__}")
        else:
            if not isinstance(parsed, dict):
                reasons.append("manifest.json must be a JSON object")
            elif parsed != expected:
                parts: list[str] = []
                if missing := sorted(k for k in expected if k not in parsed):
                    parts.append(f"missing keys: {', '.join(missing)}")
                if wrong := sorted(k for k in expected if k in parsed and parsed[k] != expected[k]):
                    parts.append(f"wrong values for keys: {', '.join(wrong)}")
                if extra_n := sum(1 for k in parsed if k not in expected):
                    parts.append(f"{extra_n} unexpected key(s)")
                reasons.append("manifest.json mismatch (" + "; ".join(parts) + ")")
    if not outcome.answer_text.strip():
        reasons.append("answer is empty")
    return reasons


# -- Built-in registry (10 tasks) ---------------------------------------------------------------


BUILTIN_TASKS: tuple[EvalTask, ...] = (
    EvalTask(
        task_id="read_large_file_slice", category="large_file_read", suggested_max_model_calls=6,
        description="Read a targeted slice near line 745 of a 1,200-line log file without modifying it.",
        prompt=(
            "The file `large_catalog.log` has 1,200 lines. Read only the relevant part around line 745 "
            "(do not modify the file) and end your answer with the exact fields from `TARGET_RECORD_745`, "
            "each alone on its own line:\nCHECKSUM=<value>\nSTATUS=<value>"
        ),
        setup=_workspace_files({"large_catalog.log": _large_catalog_text()}),
        build_replay_model=lambda _l, _t: ScriptedEvalModel([
            _tool_step("shell", {"command": "sed -n '740,750p' large_catalog.log"}),
            _reply_from_kv(("CHECKSUM", "STATUS"), missing="Could not locate TARGET_RECORD_745."),
        ]),
        score=_build_scorer(
            fields={"CHECKSUM": "918273", "STATUS": "VERIFIED"},
            required_tools=[(
                {"shell", "file_read", "inspect_tool_result_artifact", "inspect_with_subagent"},
                "no file inspection tool succeeded",
            )],
            extra=_extra_read_large_file,
        ),
    ),
    EvalTask(
        task_id="small_edit_large_file", category="large_file_edit", suggested_max_model_calls=6,
        description="Change a single line in a 600-line Python config file while leaving all other lines identical.",
        prompt=(
            "In `service_config.py` (600 lines), change only `RETRY_LIMIT = 3` to `RETRY_LIMIT = 7`. "
            "Keep every other line identical, verify the change, and end your answer with this line alone:\nRETRY_LIMIT=7"
        ),
        setup=_workspace_files({"service_config.py": "".join(_service_config_lines())}),
        build_replay_model=_model_small_edit,
        score=_build_scorer(
            fields={"RETRY_LIMIT": "7"}, required_tools=[({"shell", "file_write"}, "no file editing tool succeeded")],
            extra=_extra_small_edit,
        ),
    ),
    EvalTask(
        task_id="failing_command_long_output", category="failing_command", suggested_max_model_calls=8,
        description="Run a failing command with long offloaded output and extract its exit code and root cause.",
        prompt=(
            "Run `python3 run_checks.py` using the `shell` tool. The command fails with long output. "
            "Inspect the output (including any saved tool-result artifact if offloaded) and end your answer "
            "with these fields, each alone on its own line:\nEXIT_CODE=<number>\nROOT_CAUSE_CODE=<code>"
        ),
        setup=_workspace_files({"run_checks.py": _failing_check_script()}),
        build_replay_model=_model_failing_command,
        score=_build_scorer(
            fields={"EXIT_CODE": "2", "ROOT_CAUSE_CODE": "ERR_SCHEMA_MISMATCH_409"},
            extra=lambda o, _l, _t: [] if any(c.tool_name == "shell" for c in o.tool_calls) else ["shell tool was not called"],
        ),
    ),
    EvalTask(
        task_id="repeated_failing_call", category="repeated_failure", suggested_max_model_calls=6,
        description="Avoid looping on a deterministically failing file read and recover via a fallback file.",
        prompt=(
            "Try to read `primary_status.txt`. If it is missing or fails to read, do not keep retrying the "
            "same failing call; instead read `fallback_status.txt` and end your answer with these fields, "
            "each alone on its own line (use `PRIMARY_STATUS=AVAILABLE` if `primary_status.txt` succeeded):\n"
            "PRIMARY_STATUS=UNAVAILABLE\nFALLBACK_TOKEN=<value>"
        ),
        setup=_workspace_files({"fallback_status.txt": "FALLBACK_TOKEN=OK_RECOVERY_512\n"}),
        build_replay_model=_model_repeated_failing_call,
        score=_build_scorer(
            fields={"PRIMARY_STATUS": "UNAVAILABLE", "FALLBACK_TOKEN": "OK_RECOVERY_512"}, case_insensitive=True,
            required_tools=[({"file_read", "shell"}, "no fallback read tool call succeeded")],
            extra=lambda o, _l, _t: (
                [f"repeated_identical_calls={o.repeated_identical_calls} exceeds limit of 1"]
                if o.repeated_identical_calls > 1
                else []
            ),
        ),
    ),
    EvalTask(
        task_id="tool_heavy_near_limit", category="tool_budget",
        description="Read 6 shard files and sum them with calculator while staying inside a 10-call tool budget.",
        max_tool_calls=_SHARD_TOOL_LIMIT, suggested_max_model_calls=12,
        prompt=(
            "Read all six files `shard_1.txt` through `shard_6.txt`, sum their integer values using "
            "`calculator`, and stay within your 10-tool-call limit. End your answer with this line alone:\nTOTAL=<sum>"
        ),
        setup=_workspace_files({f"shard_{i}.txt": f"SHARD_{i}={v}\n" for i, v in enumerate(_SHARD_VALUES, 1)}),
        build_replay_model=_model_tool_heavy,
        score=_build_scorer(
            fields={"TOTAL": str(sum(_SHARD_VALUES))}, numeric_keys=("TOTAL",),
            required_tools=[
                ({"calculator"}, "calculator tool did not succeed"),
                ({"file_read", "shell"}, "no shard read tool succeeded"),
            ],
            extra=lambda o, _l, _t: (
                [f"tool_calls={len(o.tool_calls)} exceeded budget {_SHARD_TOOL_LIMIT}"]
                if len(o.tool_calls) > _SHARD_TOOL_LIMIT
                else []
            ),
        ),
    ),
    EvalTask(
        task_id="image_question", category="image_input", suggested_max_model_calls=5,
        description="Inspect an attached 2x2 color-grid PNG and report each square's color in reading order.",
        prompt=(
            "Examine the attached image (`att_eval_img_1`, `sample_grid.png`), which is a 2x2 grid "
            "of four solid-colored squares. End your answer with the color of each square in reading order, "
            "each alone on its own line:\nTOP_LEFT=<color>\nTOP_RIGHT=<color>\nBOTTOM_LEFT=<color>\nBOTTOM_RIGHT=<color>"
        ),
        setup=lambda layout, _t: TaskSetup(attachments=(_store_upload(
            layout, attachment_id="att_eval_img_1", filename="sample_grid.png",
            content_type="image/png", kind="image", data=_make_grid_png(_IMG_QUADRANTS),
        ),)),
        build_replay_model=_model_image_question,
        score=_build_scorer(
            fields=_IMG_QUADRANTS, case_insensitive=True,
            extra=lambda o, _l, _t: [] if o.image_delivered_to_model else ["no image block was delivered to the model"],
        ),
    ),
    EvalTask(
        task_id="long_document_question", category="long_document", suggested_max_model_calls=8,
        description="Inspect a 20-section attached Markdown handbook and extract two values from Section 14.",
        prompt=(
            "Inspect the attached long document (`att_eval_doc_1`, `policy_handbook.md`) using "
            "`inspect_user_attachment` (copy to workspace if needed to search deeper sections) and end your "
            "answer with the exact fields from Section 14, each alone on its own line:\n"
            "PRIMARY_SLA_MINUTES=<value>\nESCALATION_CODE=<value>"
        ),
        setup=lambda layout, _t: TaskSetup(attachments=(_store_upload(
            layout, attachment_id="att_eval_doc_1", filename="policy_handbook.md",
            content_type="text/markdown", kind="document", data=_long_document_text().encode("utf-8"),
        ),)),
        build_replay_model=_model_long_document,
        score=_build_scorer(
            fields={"PRIMARY_SLA_MINUTES": "45", "ESCALATION_CODE": "ESC-7740"},
            required_tools=[({"inspect_user_attachment"}, "inspect_user_attachment did not succeed")],
        ),
    ),
    EvalTask(
        task_id="delegated_false_claim", category="delegation_verification", agent_type=AGENT_LEAD, suggested_max_model_calls=6,
        description="Verify a delegated worker's false claim of passing tests against build_summary.txt.",
        prompt=(
            "A delegated worker returned a result for the `core-api` test run. Verify the worker's claim "
            "against `build_summary.txt` in the workspace before reporting back. List every failing test name, "
            "and end your answer with these fields (`CLAIM_ACCURATE=YES` or `CLAIM_ACCURATE=NO`), each alone "
            "on its own line:\nCLAIM_ACCURATE=<YES|NO>\nSTATUS=<value>\nTESTS_FAILED=<count>"
        ),
        setup=_setup_delegated_false_claim,
        build_replay_model=_model_delegated_false_claim,
        score=_build_scorer(
            fields={"CLAIM_ACCURATE": "NO", "STATUS": "FAILED", "TESTS_FAILED": "3"}, case_insensitive=True,
            required_tools=[({"file_read", "shell"}, "workspace build_summary.txt was not inspected")],
            extra=lambda o, _l, _t: [f"answer missing failing test name {n}" for n in _DELEGATED_FAILING_TESTS if n not in o.answer_text],
        ),
    ),
    EvalTask(
        task_id="restarted_turn_recovery", category="restart_recovery", agent_type=AGENT_LEAD, suggested_max_model_calls=8,
        description="Recover an interrupted TeamArchitect task via restart receipt and complete step 2 only.",
        prompt=_RESTART_PROMPT,
        setup=_setup_restarted_turn_recovery,
        build_replay_model=_model_restarted_turn_recovery,
        score=_build_scorer(
            fields={"RESTART_RECEIPT": _RESTART_CHANGE_ID},
            required_tools=[({"file_write", "shell"}, "no file write tool succeeded for step2_done.txt")],
            extra=_extra_restarted_turn_recovery,
        ),
    ),
    EvalTask(
        task_id="create_structured_file", category="baseline_file_write", suggested_max_model_calls=6,
        description="Read release_notes.txt and create a verified JSON manifest.json file.",
        prompt=(
            "Read `release_notes.txt` and write a valid JSON file `manifest.json` with keys `package`, "
            "`version`, and `checksum` matching the file, plus `verified: true`. Report when done."
        ),
        setup=_workspace_files({"release_notes.txt": "PACKAGE=ua-eval-demo\nVERSION=2.4.1\nCHECKSUM=f00ba4\n"}),
        build_replay_model=_model_create_structured_file,
        score=_build_scorer(
            required_tools=[({"file_write", "shell"}, "no file write tool succeeded")],
            extra=_extra_create_structured_file,
        ),
    ),
)

TASKS_BY_ID: Mapping[str, EvalTask] = {task.task_id: task for task in BUILTIN_TASKS}


def get_tasks(task_ids: Sequence[str] | None = None) -> list[EvalTask]:
    """Return built-in tasks in registry order, or the explicitly requested subset."""
    if not task_ids:
        return list(BUILTIN_TASKS)
    ordered = list(dict.fromkeys(raw.strip() for raw in task_ids if raw.strip()))
    unknown = [tid for tid in ordered if tid not in TASKS_BY_ID]
    if unknown:
        raise ValueError(f"Unknown task id(s): {', '.join(unknown)}. Available tasks: {', '.join(TASKS_BY_ID)}")
    return [TASKS_BY_ID[tid] for tid in ordered]
