"""Tests for compact pinned-memory hydration, version-bound summaries, and size reduction."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from custom_agents.memory_plugins.base import MemoryPluginContext
from runtime_settings.memory_config import DEFAULT_MEMORY_CONFIG
from custom_agents.memory_plugins.hydration import (
    FACT_SUMMARY_MARKER,
    CorememHydrationPlugin,
    UsermemHydrationPlugin,
)
from custom_agents.pinned_memory_metadata import public_pinned_memory_metadata
from custom_agents.pinned_memory_runtime import (
    AGENT_TOOL_COMMAND_ORIGIN,
    PinnedMemoryActor,
    PinnedMemoryRequestContext,
    PinnedMemoryService,
    PinnedMemorySource,
)
from storage.change_ledger import ChangeWriter, ChangeWriterKind
from ua_kernel.memory_sensitivity import SENSITIVE_MEMORY_RULE
from storage.pinned_memory_repository import (
    COREMEM_BANK,
    USERMEM_BANK,
    PinnedMemoryFactRow,
    SqlitePinnedMemoryRepository,
    fact_text_sha256,
)

TEAM = "team_alpha"
PERSON = "usr_alice"
BANKS = (COREMEM_BANK, USERMEM_BANK)

LONG_FACT = (
    "Quarterly release readiness requires every service owner to run the staged "
    "migration verification suite against a fresh backup copy, confirm that alert "
    "routing rules match the current on-call rotation, review open security advisories "
    "for base container images, capture rollback checksums in the release ticket, "
    "and obtain written sign-off from the duty maintainer at least twenty-four hours "
    "before the scheduled deployment window opens on Thursday morning."
)
LONG_FACT_SUMMARY = (
    "Quarterly release readiness requires migration checks on a backup, alert-routing "
    "and advisory review, rollback checksums, and duty-maintainer sign-off 24h before deploy."
)


def _row(
    *,
    bank: str,
    memory_id: int,
    fact_text: str,
    valid_from_utc: str = "2026-11-04T02:00:00+00:00",
    invalid_after_utc: str | None = None,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
    summary_text: str | None = None,
    summary_source_sha256: str | None = None,
    sensitivity: str | None = "ordinary",
) -> PinnedMemoryFactRow:
    return PinnedMemoryFactRow(
        bank=bank,
        team_id=TEAM if bank == COREMEM_BANK else "",
        canonical_user_id="" if bank == COREMEM_BANK else PERSON,
        memory_id=memory_id,
        fact_uuid=f"fact_{bank}_{memory_id}",
        fact_text=fact_text,
        valid_from_utc=valid_from_utc,
        invalid_after_utc=invalid_after_utc,
        tags_json=json.dumps(tags or []),
        metadata_json=json.dumps(metadata or {}),
        source_conversation_id=None,
        source_task_id=None,
        source_turn_index=None,
        source_gateway_session_key=None,
        source_channel_name=None,
        source_chat_id=None,
        source_thread_id=None,
        created_by_kind="user",
        created_by_id=PERSON,
        created_by_display_name="Alice",
        created_at_utc=valid_from_utc,
        updated_at_utc=valid_from_utc,
        summary_text=summary_text,
        summary_source_sha256=summary_source_sha256,
        sensitivity=sensitivity if bank == USERMEM_BANK else None,
    )


class _StaticRepo:
    def __init__(self, rows: list[PinnedMemoryFactRow]) -> None:
        self._rows = rows

    def list_coremem(self, *, team_id: str, now_utc: str | None = None, sort: str = "memory_id"):
        return [row for row in self._rows if row.bank == COREMEM_BANK and row.team_id == team_id]

    def list_usermem(self, *, canonical_user_id: str, now_utc: str | None = None, sort: str = "memory_id"):
        return [row for row in self._rows if row.bank == USERMEM_BANK and row.canonical_user_id == canonical_user_id]


def _hydrate(
    bank: str,
    repo: Any,
    *,
    timezone_name: str | None = "America/New_York",
    current_utc: str = "2026-11-10T12:00:00+00:00",
    config: dict[str, Any] | None = None,
    unwrap: bool = True,
) -> str:
    plugin = CorememHydrationPlugin() if bank == COREMEM_BANK else UsermemHydrationPlugin()
    context = MemoryPluginContext(
        agent_id="agent_1",
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        task=None,
        msg_meta=None,
        canonical_user_id=PERSON,
        request_timezone=timezone_name,
        current_utc=current_utc,
        conversation_id="conv_1",
        gateway_context=None,
        pinned_memory_repository=repo,
        config=config or DEFAULT_MEMORY_CONFIG,
    )
    sections = plugin.hydrate(context)
    assert len(sections) == 1
    text = sections[0].text
    open_tag = f'<recalled_memory bank="{bank}" read_only="true">\n'
    close_tag = "\n</recalled_memory>"
    assert text.startswith(open_tag) and text.endswith(close_tag)
    # Personal facts carry the rule for [sensitive] marks; these tests are about the fact lines.
    rule_line = f"{SENSITIVE_MEMORY_RULE}\n"
    assert text.count(rule_line) == (1 if bank == USERMEM_BANK else 0)
    text = text.replace(rule_line, "")
    if unwrap:
        return text[len(open_tag) : -len(close_tag)]
    return text


def test_personal_facts_show_who_may_not_hear_them() -> None:
    rows = [
        _row(bank=USERMEM_BANK, memory_id=1, fact_text="Has diabetes.", sensitivity="sensitive"),
        _row(bank=USERMEM_BANK, memory_id=2, fact_text="Likes jazz.", sensitivity="ordinary"),
        _row(bank=USERMEM_BANK, memory_id=3, fact_text="Nobody reviewed this.", sensitivity=None),
        _row(bank=COREMEM_BANK, memory_id=1, fact_text="Team fact.", sensitivity=None),
    ]
    personal = _hydrate(USERMEM_BANK, _StaticRepo(rows), timezone_name="UTC").splitlines()
    assert personal[2].startswith("[1] [sensitive] Has diabetes.")
    assert personal[3].startswith("[2] Likes jazz.")
    assert personal[4].startswith("[3] [sensitive] Nobody reviewed this.")
    assert "[sensitive]" not in _hydrate(COREMEM_BANK, _StaticRepo(rows), timezone_name="UTC")


def _legacy_render(bank: str, rows: list[PinnedMemoryFactRow]) -> str:
    """Exact pre-compaction hydration format for deterministic size comparisons."""
    lines = ["## Pinned Memory Context", "", "### Core Memory"] if bank == COREMEM_BANK else ["## User Memory"]
    for row in rows:
        details = [f"valid_from_utc={row.valid_from_utc}"]
        if row.invalid_after_utc:
            details.append(f"invalid_after_utc={row.invalid_after_utc}")
        if row.tags:
            details.append(f"tags={','.join(row.tags)}")
        lines.append(f"[{row.memory_id}] {row.fact_text}")
        lines.append(f"    {'; '.join(details)}")
        metadata = public_pinned_memory_metadata(row.metadata)
        if metadata:
            lines.append(f"    metadata={metadata}")
    return "\n".join(lines)


@pytest.mark.parametrize("bank", BANKS)
def test_compact_hydration_exact_format_and_omits_tags_metadata_and_raw_timestamps(bank: str) -> None:
    rows = [
        _row(
            bank=bank,
            memory_id=1,
            fact_text="Prefer explicit smoke tests before every release.",
            valid_from_utc="2026-11-04T02:00:00+00:00",
            invalid_after_utc=None,
            tags=["release_ops", "testing_policy"],
            metadata={"source": "review", "owner_note": "secret_meta_val"},
        ),
        _row(
            bank=bank,
            memory_id=2,
            fact_text="Freeze deploys during quarterly audit.\nCoordinate exceptions with duty lead.",
            valid_from_utc="2026-11-04T02:00:00+00:00",
            invalid_after_utc="2026-12-16T01:00:00+00:00",
            tags=["audit_window"],
            metadata={"ticket": "OPS-402"},
        ),
    ]

    rendered = _hydrate(bank, _StaticRepo(rows), timezone_name="America/New_York")
    heading = "## Core Memory" if bank == COREMEM_BANK else "## User Memory"
    # Domain-grouped deterministic ordering puts tag "audit_window" ([2]) before "release_ops" ([1]).
    expected = "\n".join(
        [
            heading,
            f'Use read_memory_facts(bank="{bank}", memory_ids=[...]) for full text of {FACT_SUMMARY_MARKER} facts, tags, or metadata.',
            "[2] Freeze deploys during quarterly audit. Coordinate exceptions with duty lead. (since Nov 3, 2026, until Dec 15, 2026)",
            "[1] Prefer explicit smoke tests before every release. (since Nov 3, 2026)",
        ]
    )

    assert rendered == expected
    for forbidden in (
        "valid_from_utc=",
        "invalid_after_utc=",
        "tags=",
        "metadata=",
        "release_ops",
        "testing_policy",
        "secret_meta_val",
        "OPS-402",
        "## Pinned Memory Context",
    ):
        assert forbidden not in rendered


@pytest.mark.parametrize("bank", BANKS)
def test_compact_hydration_sorts_deterministically_by_domain_group_then_memory_id(bank: str) -> None:
    rows = [
        _row(bank=bank, memory_id=5, fact_text="Note five.", tags=[], metadata={}),
        _row(bank=bank, memory_id=2, fact_text="Note two.", tags=["zeta", "ops"], metadata={}),
        _row(bank=bank, memory_id=4, fact_text="Note four.", tags=["zzz"], metadata={"domain": "  Billing "}),
        _row(bank=bank, memory_id=1, fact_text="Note one.", tags=[], metadata={}),
        _row(bank=bank, memory_id=3, fact_text="Note three.", tags=[], metadata={"category": "billing"}),
        _row(bank=bank, memory_id=6, fact_text="Note six.", tags=["ops"], metadata={"category": "Alpha"}),
    ]

    forward = _hydrate(bank, _StaticRepo(rows), timezone_name="UTC")
    reversed_render = _hydrate(bank, _StaticRepo(list(reversed(rows))), timezone_name="UTC")

    assert forward == reversed_render
    fact_lines = forward.splitlines()[2:]
    rendered_ids = [int(line.split("]", 1)[0].lstrip("[")) for line in fact_lines]
    # alpha ([6]), billing ([3], [4] by memory_id), ops ([2]), then untagged ([1], [5] by memory_id).
    assert rendered_ids == [6, 3, 4, 2, 1, 5]
    # Group labels stay hidden from the prompt text (zero extra token cost, no metadata leakage).
    for hidden in ("Alpha", "Billing", "ops", "zeta", "zzz"):
        assert hidden not in forward


@pytest.mark.parametrize("bank", BANKS)
def test_compact_hydration_summary_rules_and_thresholds(bank: str) -> None:
    exact_400 = "A" * 400
    short_fact = "Prefers brief status updates in morning standups."
    assert len(LONG_FACT) > 400
    rows = [
        # Long fact WITH current summary and no end date -> summary + marker.
        _row(
            bank=bank,
            memory_id=1,
            fact_text=LONG_FACT,
            valid_from_utc="2026-11-03T12:00:00+00:00",
            summary_text=LONG_FACT_SUMMARY,
            summary_source_sha256=fact_text_sha256(LONG_FACT),
        ),
        # Long fact WITH current summary AND end date -> summary + marker + until.
        _row(
            bank=bank,
            memory_id=2,
            fact_text=LONG_FACT,
            valid_from_utc="2026-11-03T12:00:00+00:00",
            invalid_after_utc="2026-12-20T12:00:00+00:00",
            summary_text=LONG_FACT_SUMMARY,
            summary_source_sha256=fact_text_sha256(LONG_FACT),
        ),
        # Long fact WITHOUT summary -> full text verbatim (no mechanical truncation).
        _row(
            bank=bank,
            memory_id=3,
            fact_text=LONG_FACT,
            valid_from_utc="2026-11-03T12:00:00+00:00",
        ),
        # Long fact with STALE summary (older text hash) -> full text, no marker.
        _row(
            bank=bank,
            memory_id=4,
            fact_text=LONG_FACT,
            valid_from_utc="2026-11-03T12:00:00+00:00",
            summary_text=LONG_FACT_SUMMARY,
            summary_source_sha256=fact_text_sha256("Older version of this fact."),
        ),
        # Fact at exact min_summary_chars (400) -> NOT longer than 400, so full text.
        _row(
            bank=bank,
            memory_id=5,
            fact_text=exact_400,
            valid_from_utc="2026-11-03T12:00:00+00:00",
            summary_text="Should not show at exact threshold.",
            summary_source_sha256=fact_text_sha256(exact_400),
        ),
        # Short fact with a summary row -> never renders summary.
        _row(
            bank=bank,
            memory_id=6,
            fact_text=short_fact,
            valid_from_utc="2026-11-03T12:00:00+00:00",
            summary_text="Brief standups.",
            summary_source_sha256=fact_text_sha256(short_fact),
        ),
    ]

    lines = _hydrate(bank, _StaticRepo(rows), timezone_name="UTC").splitlines()
    assert lines[2] == f"[1] {LONG_FACT_SUMMARY} {FACT_SUMMARY_MARKER} (since Nov 3, 2026)"
    assert lines[3] == f"[2] {LONG_FACT_SUMMARY} {FACT_SUMMARY_MARKER} (since Nov 3, 2026, until Dec 20, 2026)"
    assert lines[4] == f"[3] {LONG_FACT} (since Nov 3, 2026)"
    assert lines[5] == f"[4] {LONG_FACT} (since Nov 3, 2026)"
    assert lines[6] == f"[5] {exact_400} (since Nov 3, 2026)"
    assert lines[7] == f"[6] {short_fact} (since Nov 3, 2026)"


@pytest.mark.parametrize("bank", BANKS)
def test_compact_hydration_lifecycle_with_store_summarize_replace_and_undo(tmp_path: Path, bank: str) -> None:
    repo = SqlitePinnedMemoryRepository(str(tmp_path / "memory.db"))
    service = PinnedMemoryService(repo, config=DEFAULT_MEMORY_CONFIG, command_origin=AGENT_TOOL_COMMAND_ORIGIN)
    ctx = PinnedMemoryRequestContext(
        team_id=TEAM,
        canonical_user_id=PERSON,
        source=PinnedMemorySource(task_id="task_lifecycle_1"),
        actor=PinnedMemoryActor(kind="agent", id="agent_lead", display_name="TeamLead"),
        writer=ChangeWriter(ChangeWriterKind.SYSTEM),
    )

    created = service.create(
        bank=bank,
        context=ctx,
        fact_text=LONG_FACT,
        valid_from_utc="2026-11-03T12:00:00+00:00",
        tags=["release"],
        sensitivity="ordinary" if bank == USERMEM_BANK else None,
    )
    digest = created["fact"]["record_digest"]

    # Unsummarized long fact renders full text.
    before = _hydrate(bank, repo, timezone_name="UTC")
    assert f"[1] {LONG_FACT} (since Nov 3, 2026)" in before

    # After summarize, renders summary with marker.
    service.summarize(
        bank=bank,
        context=ctx,
        memory_id=1,
        summary_text=LONG_FACT_SUMMARY,
        expected_record_digest=digest,
        allowed_fact_text_hashes=(fact_text_sha256(LONG_FACT),),
    )
    summarized = _hydrate(bank, repo, timezone_name="UTC")
    assert f"[1] {LONG_FACT_SUMMARY} {FACT_SUMMARY_MARKER} (since Nov 3, 2026)" in summarized

    # Tag-only replace keeps the summary active.
    tag_replace = service.replace(
        bank=bank,
        context=ctx,
        memory_id=1,
        tags=["release", "ops"],
        expected_record_digest=digest,
    )
    after_tag_replace = _hydrate(bank, repo, timezone_name="UTC")
    assert f"[1] {LONG_FACT_SUMMARY} {FACT_SUMMARY_MARKER} (since Nov 3, 2026)" in after_tag_replace

    # Text-changing replace clears summary and renders new full text.
    updated_text = LONG_FACT + " Also verify the staging smoke alert."
    text_replace = service.replace(
        bank=bank,
        context=ctx,
        memory_id=1,
        fact_text=updated_text,
        expected_record_digest=tag_replace["fact"]["record_digest"],
    )
    after_text_replace = _hydrate(bank, repo, timezone_name="UTC")
    # New words need a new review, so a personal fact counts as sensitive again until then.
    mark = "[sensitive] " if bank == USERMEM_BANK else ""
    assert f"[1] {mark}{updated_text} (since Nov 3, 2026)" in after_text_replace
    assert FACT_SUMMARY_MARKER not in after_text_replace.splitlines()[2]

    # Undo of text replace restores the earlier text WITHOUT a summary.
    service.undo(bank=bank, context=ctx, event_id=text_replace["event_id"])
    after_undo = _hydrate(bank, repo, timezone_name="UTC")
    assert f"[1] {LONG_FACT} (since Nov 3, 2026)" in after_undo
    assert FACT_SUMMARY_MARKER not in after_undo.splitlines()[2]


def _synthetic_50_fact_rows(bank: str, *, with_summaries: bool) -> list[PinnedMemoryFactRow]:
    """50 synthetic facts shaped like the measured real section (~29.6K chars, ~11K / 37% overhead).

    All 50 facts carry tags, 13 (~a quarter) carry metadata, and 5 exceed 400 chars.
    """
    long_templates = [
        (
            "Quarterly release readiness checklist for service tier one requires every team owner "
            "to validate schema upgrades on an isolated staging copy, run the end-to-end smoke suite "
            "against synthetic fixtures, confirm pager escalation schedules match the current week, "
            "verify container digest pins against the approved registry list, document rollback steps "
            "in the deployment ticket, and obtain maintainer approval twenty-four hours ahead of cutover.",
            "Tier-one quarterly releases require staging schema checks, smoke tests, pager verification, "
            "pinned container digests, rollback notes, and maintainer approval 24h before cutover.",
        ),
        (
            "Incident postmortem workflow for customer-visible outages requires a blameless timeline "
            "within two business days, exact detection and recovery timestamps in UTC, root-cause "
            "classification, concrete remediation owners with target dates, monitoring gap verification, "
            "and a follow-up review in the next weekly reliability meeting so recurring failure modes "
            "are tracked through closure rather than left in ad-hoc chat notes.",
            "Outage postmortems need a blameless timeline in 2 business days, UTC timestamps, owners "
            "with target dates, monitoring checks, and weekly reliability follow-up.",
        ),
        (
            "Data retention and backup verification policy mandates nightly encrypted snapshots of "
            "primary databases with thirty-day hot retention and weekly automated restore drills into "
            "an ephemeral verification environment that checks row counts, checksum integrity, and "
            "query latency benchmarks before posting a signed compliance summary to the operations log "
            "and alerting the infrastructure maintainer on any drift or missed window.",
            "Backups run nightly (encrypted, 30-day hot retention) with weekly automated restore "
            "drills checking integrity and latency and alerting infra on any drift.",
        ),
        (
            "Cross-region scheduling preferences for planning reviews: schedule architecture deep-dives "
            "between 14:00 and 17:00 UTC on Tuesdays and Thursdays so both European and North American "
            "participants can join without late-evening calls; circulate the written design memo at "
            "least twenty-four hours beforehand, record open trade-offs directly in the memo, and avoid "
            "recurring status meetings on Friday afternoons unless an active launch freeze is underway.",
            "Hold architecture reviews Tue/Thu 14:00-17:00 UTC with design memos sent 24h early; "
            "avoid Friday afternoon recurring meetings outside active launch freezes.",
        ),
        (
            "Vendor dependency onboarding checklist requires checking the software license against the "
            "approved permissive list, verifying maintained release cadence over the past twelve months, "
            "confirming no mandatory telemetry beacons or undocumented external network calls exist, "
            "recording a fallback removal plan if upstream maintenance stalls, and tagging the security "
            "reviewer before merging the dependency lockfile update into the release branch.",
            "New dependencies require permissive-license check, active 12-month maintenance, no "
            "telemetry beacons, a fallback removal plan, and security-reviewer sign-off.",
        ),
    ]
    rows: list[PinnedMemoryFactRow] = []
    for index in range(1, 51):
        tags = [
            f"domain_{index % 7}",
            f"topic_{index % 5}",
            "workflow_policy",
            "operations_context",
            f"team_area_{index % 4}",
        ]
        metadata = (
            {
                "source": "conversation_review",
                "category": f"section_{index % 4}",
                "review_cycle": "2026-Q4",
                "confidence": "high",
                "conversation_topic": f"operational-preference-review-{index % 6}",
                "evidence_summary": (
                    "Confirmed during recurring planning and release handoff discussion with stakeholders."
                ),
                "review_note": "Keep aligned with the team operational handbook.",
            }
            if index % 4 == 1  # 13 of 50 (~26%, a quarter)
            else None
        )
        invalid_after = "2027-03-31T23:59:59+00:00" if index % 10 == 0 else None
        if index <= len(long_templates):
            fact_text, summary_text = long_templates[index - 1]
            assert len(fact_text) > 400
            rows.append(
                _row(
                    bank=bank,
                    memory_id=index,
                    fact_text=fact_text,
                    valid_from_utc="2026-10-15T09:30:00+00:00",
                    invalid_after_utc=invalid_after,
                    tags=tags,
                    metadata=metadata,
                    summary_text=summary_text if with_summaries else None,
                    summary_source_sha256=fact_text_sha256(fact_text) if with_summaries else None,
                )
            )
        else:
            fact_text = (
                f"Standing preference #{index}: keep status updates concise with explicit owners "
                f"and target dates for sprint {index % 6 + 1}. When coordinating cross-service "
                "handoffs, include concrete deadlines, reviewer ownership, rollback steps, and "
                "verification evidence directly in the ticket before closing any operational task "
                "or handing work to another shift on the rotation."
            )
            assert len(fact_text) <= 400
            rows.append(
                _row(
                    bank=bank,
                    memory_id=index,
                    fact_text=fact_text,
                    valid_from_utc="2026-10-15T09:30:00+00:00",
                    invalid_after_utc=invalid_after,
                    tags=tags,
                    metadata=metadata,
                )
            )
    return rows


@pytest.mark.parametrize("bank", BANKS)
def test_synthetic_50_fact_fixture_achieves_size_reduction_targets(bank: str) -> None:
    unsummarized_rows = _synthetic_50_fact_rows(bank, with_summaries=False)
    summarized_rows = _synthetic_50_fact_rows(bank, with_summaries=True)

    legacy_text = _legacy_render(bank, unsummarized_rows)
    compact_before_text = _hydrate(bank, _StaticRepo(unsummarized_rows), timezone_name="UTC")
    compact_after_text = _hydrate(bank, _StaticRepo(summarized_rows), timezone_name="UTC")

    legacy_chars = len(legacy_text)
    fact_text_chars = sum(len(row.fact_text) for row in unsummarized_rows)
    overhead_share = (legacy_chars - fact_text_chars) / legacy_chars
    compact_before_chars = len(compact_before_text)
    compact_after_chars = len(compact_after_text)

    reduction_before = (legacy_chars - compact_before_chars) / legacy_chars
    reduction_after = (legacy_chars - compact_after_chars) / legacy_chars

    # Shape mirrors the measured 29.6K real section (~11K / 37% tags, metadata, and validity overhead).
    assert 28_000 <= legacy_chars <= 31_000, f"Expected real-shaped ~29.6K section, got {legacy_chars}"
    assert 0.35 <= overhead_share <= 0.39, f"Expected ~37% removable overhead share, got {overhead_share:.1%}"
    # Keeping human-readable dates and the read-tool header adds ~1.6K chars back out of ~11K removed,
    # so the real-shaped pre-summary reduction lands near 31-32% (~36% once the 5 long facts are summarized).
    assert reduction_before >= 0.30, (
        f"Expected >=30% reduction before summaries on real-shaped {bank}, got {reduction_before:.1%} "
        f"({legacy_chars} -> {compact_before_chars})"
    )
    assert compact_after_chars < compact_before_chars, (
        f"Expected summaries to shrink {bank} further ({compact_before_chars} -> {compact_after_chars})"
    )
    assert reduction_after >= 0.35, (
        f"Expected >=35% reduction after summaries on real-shaped {bank}, got {reduction_after:.1%} "
        f"({legacy_chars} -> {compact_after_chars})"
    )
    assert reduction_after > reduction_before


@pytest.mark.parametrize("bank", BANKS)
def test_compact_hydration_keeps_full_text_when_summary_plus_marker_is_not_shorter(bank: str) -> None:
    # Settings allow fact_summary_max_chars just below fact_summary_min_chars (e.g., 399 vs 400).
    # Adding " [summary]" (10 chars) must never produce a line longer than or equal to the full fact.
    fact_401 = "F" * 401
    summary_399 = "S" * 399
    summary_391 = "T" * 391  # 391 + len(" [summary]") == 401 (not strictly shorter)
    summary_390 = "U" * 390  # 390 + len(" [summary]") == 400 (< 401: strictly shorter)
    rows = [
        _row(
            bank=bank,
            memory_id=1,
            fact_text=fact_401,
            summary_text=summary_399,
            summary_source_sha256=fact_text_sha256(fact_401),
        ),
        _row(
            bank=bank,
            memory_id=2,
            fact_text=fact_401,
            summary_text=summary_391,
            summary_source_sha256=fact_text_sha256(fact_401),
        ),
        _row(
            bank=bank,
            memory_id=3,
            fact_text=fact_401,
            summary_text=summary_390,
            summary_source_sha256=fact_text_sha256(fact_401),
        ),
    ]
    config = {
        **DEFAULT_MEMORY_CONFIG,
        "review": {
            **DEFAULT_MEMORY_CONFIG["review"],
            "fact_summary_min_chars": 400,
            "fact_summary_max_chars": 399,
        },
    }

    lines = _hydrate(bank, _StaticRepo(rows), timezone_name="UTC", config=config).splitlines()
    assert lines[2] == f"[1] {fact_401} (since Nov 4, 2026)"
    assert lines[3] == f"[2] {fact_401} (since Nov 4, 2026)"
    assert lines[4] == f"[3] {summary_390} {FACT_SUMMARY_MARKER} (since Nov 4, 2026)"


@pytest.mark.parametrize("bank", BANKS)
def test_compact_hydration_logs_invalid_timezone_only_once_per_section(bank: str, caplog) -> None:
    rows = [
        _row(
            bank=bank,
            memory_id=index,
            fact_text=f"Standing reminder #{index} for quarterly review.",
            valid_from_utc="2026-11-04T02:00:00+00:00",
            invalid_after_utc="2026-12-16T01:00:00+00:00",
        )
        for index in range(1, 5)
    ]

    with caplog.at_level(logging.WARNING):
        rendered = _hydrate(bank, _StaticRepo(rows), timezone_name="Invalid/Timezone")

    assert "(since Nov 4, 2026, until Dec 16, 2026)" in rendered
    invalid_warnings = [
        record for record in caplog.records if "event=user_timezone_invalid" in record.getMessage()
    ]
    assert len(invalid_warnings) == 1
