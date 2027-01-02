"""Tests for ``read_memory_facts`` (``fn:memory_read``): access, scoping, reachability, and errors.

Real SQLite pinned memory storage, real Ed25519 signed task contexts, real
Cedar authorization, and a real Strands tool registry.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from access_catalog.catalog import load_catalog
from custom_agents import access_runtime
from custom_agents.tool_index import ToolIndexHook, script_inputs
from custom_agents.tool_loading import OnRequestToolHook, loaded_tools
from custom_messages.contracts.access_v2 import SubjectKind, SubjectRefV1, TargetKind, TargetRefV1
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from ua_kernel.provider_contract import tool_name
from custom_tools.providers import tool_loading
from custom_tools.providers.memory_read import MAX_READ_MEMORY_FACT_IDS, read_memory_facts
from custom_tools.registry import ALL_PROVIDER_TOOLS
from custom_tools.tool_results import FAILED, result_text
from runtime_settings.tool_presentation_contract import (
    TOOL_PRESENTATION_FULL_DEFINITIONS,
    TOOL_PRESENTATION_INDEX_AND_SCRIPTS,
)
from storage.pinned_memory_repository import SqlitePinnedMemoryRepository, pinned_memory_record_digest
from tests.broker_access_support import signed_scheduler_token, signed_task_token
from tests.memory_support import SYSTEM_MEMORY_WRITER
from tests.task_work_support import bind_turn, main_parts, set_agent_ref
from tests.test_access_request_tools import MEMBER, OWNER, TEAM, a_request, decide, make_agent, owner_service
from tests.test_access_request_tools import storage as access_storage
from tests.test_tool_loading import model_view, next_model_call
from tests.cedar_test_support import needs_cedar

storage = access_storage
CATALOG = load_catalog(None)

ANN = OWNER.person_id
BOB = MEMBER.person_id
OTHER_TEAM = "team-other"


def _call_raw(**inputs) -> str | dict:
    return read_memory_facts(**inputs)


def _call_json(**inputs) -> dict:
    return json.loads(result_text(_call_raw(**inputs)))


def _seed_repository(db_path: Path) -> tuple[SqlitePinnedMemoryRepository, dict[str, object]]:
    repo = SqlitePinnedMemoryRepository(str(db_path))
    team_fact_1 = repo.create_coremem(
        writer=SYSTEM_MEMORY_WRITER,
        team_id=TEAM,
        fact_text="A" * 450,
        tags=["release", "policy"],
        metadata={"ticket": "OPS-101"},
        valid_from_utc="2026-11-01T12:00:00+00:00",
        # Far away: expired facts are left out by the computer's clock.
        invalid_after_utc="2999-12-31T23:59:59+00:00",
        capacity=20,
    ).fact
    repo.summarize_coremem(
        team_id=TEAM,
        memory_id=team_fact_1.memory_id,
        summary_text="Release policy summary for team.",
        expected_record_digest=pinned_memory_record_digest(team_fact_1),
        max_summary_chars=240,
    )
    team_fact_2 = repo.create_coremem(
        writer=SYSTEM_MEMORY_WRITER,
        team_id=TEAM,
        fact_text="Team fact without a summary.",
        tags=["ops"],
        capacity=20,
    ).fact
    other_team_fact = repo.create_coremem(
        writer=SYSTEM_MEMORY_WRITER,
        team_id=OTHER_TEAM,
        fact_text="Other team secret fact 1.",
        capacity=20,
    ).fact
    for idx in (2, 3):
        repo.create_coremem(
            writer=SYSTEM_MEMORY_WRITER,
            team_id=OTHER_TEAM,
            fact_text=f"Other team secret fact {idx}.",
            capacity=20,
        )
    ann_fact_1 = repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ANN,
        fact_text="Ann full personal preference fact " + ("X" * 420),
        tags=["travel"],
        metadata={"tier": "gold"},
        valid_from_utc="2026-11-02T12:00:00+00:00",
        capacity=20,
    ).fact
    repo.summarize_usermem(
        canonical_user_id=ANN,
        memory_id=ann_fact_1.memory_id,
        summary_text="Ann travel preference summary.",
        expected_record_digest=pinned_memory_record_digest(ann_fact_1),
        max_summary_chars=240,
    )
    ann_fact_2 = repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=ANN,
        fact_text="Ann second personal fact.",
        tags=["notes"],
        capacity=20,
    ).fact
    bob_fact_1 = repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=BOB,
        fact_text="Bob personal preference fact.",
        tags=["schedule"],
        capacity=20,
    ).fact
    return repo, {
        "team_1": team_fact_1,
        "team_2": team_fact_2,
        "other_team": other_team_fact,
        "ann_1": ann_fact_1,
        "ann_2": ann_fact_2,
        "bob_1": bob_fact_1,
    }


def _attach_repo(agent, repo: SqlitePinnedMemoryRepository, *, presentation: str = TOOL_PRESENTATION_FULL_DEFINITIONS):
    agent.stores.pinned_memory_repository = repo
    agent.memory_config = {"coremem": {"max_facts_per_team": 20}, "usermem": {"max_facts_per_user": 20}}
    agent.tools = list(ALL_PROVIDER_TOOLS)
    agent.tool_filter = {"tool_presentation": presentation}
    agent.default_tools = ()
    agent.model_provider, agent.model_id = "litellm", "openai/gpt-6-luna"
    agent.model_capabilities = {}
    return agent


def _make_role_agent(
    storage,
    tmp_path: Path,
    *,
    agent_type: str,
    lead: bool = False,
    request=None,
    task_id: str | None = None,
):
    agent = make_agent(storage, tmp_path, agent_type=agent_type, lead=lead, request=request, task_id=task_id)
    if agent_type == "MemReviewAgent":
        agent.access_role = "system"
    return agent


def _system_agent(
    storage,
    tmp_path: Path,
    repo: SqlitePinnedMemoryRepository,
    *,
    claimed_user_id: str | None = None,
    with_system_token: bool = True,
):
    """A MemReviewAgent running a system task with no verified person."""
    agent = _make_role_agent(storage, tmp_path, agent_type="MemReviewAgent", lead=False)
    _attach_repo(agent, repo)
    task_id = "task-system-no-person"
    token = (
        signed_scheduler_token(None, team_id=TEAM, roles=(), root_task_id=task_id)
        if with_system_token
        else None
    )
    meta = MessageMeta(
        conversation_id="conv-system",
        gateway_context=GatewayContext(
            source="test",
            user_id=claimed_user_id or "",
            canonical_user_id=claimed_user_id or "",
            task_context=token,
        ),
    )
    agent.task_manager.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST),
        MessageHeader(),
        meta,
        owner_person_id=None,
    )
    agent.test_task_id = task_id
    bind_turn(agent, task_id)
    return agent


# -- real Cedar authorization & role coverage ------------------------------------------------


@needs_cedar
@pytest.mark.parametrize(
    ("agent_type", "lead", "person"),
    [
        ("TeamArchitect", True, OWNER),
        ("WebResearchAgent", False, OWNER),
        ("WebResearchAgent", False, MEMBER),
        ("MemReviewAgent", False, OWNER),
        ("MemReviewAgent", False, MEMBER),
    ],
)
def test_every_agent_role_holds_memory_read_at_read_level_in_real_cedar(
    storage, tmp_path: Path, agent_type: str, lead: bool, person
) -> None:
    agent = _make_role_agent(storage, tmp_path, agent_type=agent_type, lead=lead, request=a_request(person))
    try:
        for bank in ("coremem", "usermem"):
            decision = decide(agent, "read_memory_facts", {"bank": bank, "memory_ids": [1]})
            assert decision.allowed, (agent_type, bank, decision.reason)
            assert decision.tool_id == "fn:memory_read"
            assert decision.operation == "read_memory_facts"
        if agent_type == "WebResearchAgent":
            # Contrast: workers do not hold fn:memory, yet they do hold fn:memory_read.
            assert not decide(agent, "memory", {"action": "list", "bank": "coremem"}).allowed
    finally:
        access_runtime._runtime_access.cache_clear()


@needs_cedar
def test_system_task_without_person_holds_memory_read_and_admin_block_stops_it(storage, tmp_path: Path) -> None:
    repo, _ = _seed_repository(tmp_path / "memory.db")
    system_agent = _system_agent(storage, tmp_path, repo)
    service = owner_service(storage)
    try:
        decision = decide(system_agent, "read_memory_facts", {"bank": "coremem", "memory_ids": [1]})
        assert decision.allowed, decision.reason
        assert "std-system-agent_runtime" in decision.agent_grant_ids

        from access_control.requests import AccessRequests

        AccessRequests(service=service, inbox=SimpleNamespace(), lead_agent_type="TeamArchitect").block(
            OWNER,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/MemReviewAgent"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:memory_read"),
            reason="Pause memory reads during audit",
        )
        blocked = decide(system_agent, "read_memory_facts", {"bank": "coremem", "memory_ids": [1]})
        assert not blocked.allowed
    finally:
        service.cedar.close()
        access_runtime._runtime_access.cache_clear()


# -- tool presentation reachability (full_definitions and default index_and_scripts) ---------


@needs_cedar
def test_worker_reaches_read_memory_facts_in_full_definitions_and_default_index_modes(
    storage, tmp_path: Path
) -> None:
    repo, seeded = _seed_repository(tmp_path / "memory.db")
    try:
        # 1. full_definitions: directly present in the worker's tool registry.
        worker_full = _attach_repo(
            make_agent(storage, tmp_path / "full", agent_type="WebResearchAgent", request=a_request(OWNER)),
            repo,
            presentation=TOOL_PRESENTATION_FULL_DEFINITIONS,
        )
        set_agent_ref(worker_full)
        reg_full, hook_full = model_view(worker_full)
        assert "read_memory_facts" in next_model_call(hook_full, reg_full)

        # 2. index_and_scripts (default): stays out of the full tool list (low tokens),
        #    appears in the compact tool index with [script], works via OnRequestToolHook
        #    (direct call by name from the memory header) and via call_tool.
        worker_idx = _attach_repo(
            make_agent(storage, tmp_path / "idx", agent_type="WebResearchAgent", request=a_request(OWNER)),
            repo,
            presentation=TOOL_PRESENTATION_INDEX_AND_SCRIPTS,
        )
        set_agent_ref(worker_idx)
        reg_idx, hook_idx = model_view(worker_idx)
        shown = next_model_call(hook_idx, reg_idx)
        assert "read_memory_facts" not in shown

        strands = SimpleNamespace(tool_registry=reg_idx, system_prompt="BASE")
        ToolIndexHook(worker_idx, main_parts(worker_idx)).before_model_call(SimpleNamespace(agent=strands))
        assert "fn:memory_read (Read memory facts)" in strands.system_prompt
        assert "- read_memory_facts(bank=coremem|usermem, memory_ids[]) [script]:" in strands.system_prompt
        assert script_inputs(CATALOG, "read_memory_facts") is not None

        # Direct call by name (matching the memory section header) runs via OnRequestToolHook.
        call_event = SimpleNamespace(
            tool_use={"toolUseId": "tu-mem-read", "name": "read_memory_facts"},
            selected_tool=None,
        )
        OnRequestToolHook(worker_idx, main_parts(worker_idx)).before_tool_call(call_event)
        assert tool_name(call_event.selected_tool) == "read_memory_facts"
        assert loaded_tools(worker_idx).loaded() == frozenset()

        # And use_tools loads fn:memory_read cleanly when requested.
        [loaded] = json.loads(tool_loading.use_tools(tool_ids=["fn:memory_read"]))["tools"]
        assert loaded["status"] == "loaded" and loaded["functions"] == ["read_memory_facts"]
        assert "read_memory_facts" in next_model_call(hook_idx, reg_idx)

        # Executing the tool returns Ann's full fact text and metadata.
        payload = _call_json(bank="usermem", memory_ids=[seeded["ann_1"].memory_id])
        assert payload["ok"] is True
        assert payload["facts"][0]["fact_text"] == seeded["ann_1"].fact_text
    finally:
        access_runtime._runtime_access.cache_clear()


# -- functional reads, verified-person isolation, system tasks, and unknown IDs --------------


@needs_cedar
@pytest.mark.parametrize(("agent_type", "lead"), [("TeamArchitect", True), ("WebResearchAgent", False), ("MemReviewAgent", False)])
def test_read_memory_facts_returns_full_details_and_unknown_ids_per_id(
    storage, tmp_path: Path, agent_type: str, lead: bool
) -> None:
    repo, seeded = _seed_repository(tmp_path / "memory.db")
    agent = _attach_repo(
        _make_role_agent(storage, tmp_path, agent_type=agent_type, lead=lead, request=a_request(OWNER)),
        repo,
    )
    set_agent_ref(agent)
    try:
        team_res = _call_json(
            bank="coremem",
            memory_ids=[seeded["team_1"].memory_id, 3, 999, seeded["team_1"].memory_id, seeded["team_2"].memory_id],
        )
        assert team_res["ok"] is True
        assert team_res["bank"] == "coremem"
        assert team_res["scope"] == {"team_id": TEAM}
        assert [fact["memory_id"] for fact in team_res["facts"]] == [1, 2]
        assert team_res["facts"][0]["fact_text"] == seeded["team_1"].fact_text
        assert team_res["facts"][0]["summary_text"] == "Release policy summary for team."
        assert team_res["facts"][0]["tags"] == ["release", "policy"]
        assert team_res["facts"][0]["metadata"] == {"ticket": "OPS-101"}
        assert team_res["facts"][0]["valid_from_utc"] == "2026-11-01T12:00:00+00:00"
        assert team_res["facts"][0]["invalid_after_utc"] == "2999-12-31T23:59:59+00:00"
        assert team_res["facts"][0]["record_digest"] == pinned_memory_record_digest(seeded["team_1"])
        assert team_res["facts"][1]["summary_text"] is None
        assert team_res["not_found"] == [
            {"memory_id": 3, "error_code": "not_found", "message": "coremem #3 was not found."},
            {"memory_id": 999, "error_code": "not_found", "message": "coremem #999 was not found."},
        ]

        user_res = _call_json(bank="usermem", memory_ids=[1, 777])
        assert user_res["ok"] is True
        assert user_res["scope"] == {"canonical_user_id": ANN}
        assert [fact["memory_id"] for fact in user_res["facts"]] == [1]
        assert user_res["facts"][0]["fact_text"] == seeded["ann_1"].fact_text
        assert user_res["facts"][0]["summary_text"] == "Ann travel preference summary."
        assert user_res["facts"][0]["tags"] == ["travel"]
        assert user_res["facts"][0]["metadata"] == {"tier": "gold"}
        assert user_res["facts"][0]["record_digest"] == pinned_memory_record_digest(seeded["ann_1"])
        assert user_res["not_found"] == [
            {"memory_id": 777, "error_code": "not_found", "message": "usermem #777 was not found."}
        ]
    finally:
        access_runtime._runtime_access.cache_clear()


@needs_cedar
def test_usermem_is_isolated_to_verified_person_even_with_spoofed_gateway_claim(
    storage, tmp_path: Path
) -> None:
    repo, seeded = _seed_repository(tmp_path / "memory.db")
    try:
        # Task signed for Bob: reads only Bob's facts; Ann's fact #2 is reported as not_found.
        bob_worker = _attach_repo(
            make_agent(storage, tmp_path / "bob", agent_type="WebResearchAgent", request=a_request(MEMBER)),
            repo,
        )
        set_agent_ref(bob_worker)
        bob_res = _call_json(bank="usermem", memory_ids=[1, 2])
        assert bob_res["ok"] is True
        assert bob_res["scope"] == {"canonical_user_id": BOB}
        assert [fact["fact_text"] for fact in bob_res["facts"]] == [seeded["bob_1"].fact_text]
        assert bob_res["not_found"] == [
            {"memory_id": 2, "error_code": "not_found", "message": "usermem #2 was not found."}
        ]

        # Task signed for Ann whose message claims Bob in gateway_context: still reads ONLY Ann.
        spoofed_agent = _attach_repo(
            make_agent(storage, tmp_path / "spoof", agent_type="WebResearchAgent", request=a_request(OWNER)),
            repo,
        )
        spoof_task_id = "task-spoof-claim"
        spoof_meta = MessageMeta(
            conversation_id="conv-spoof",
            gateway_context=GatewayContext(
                source="test",
                user_id=BOB,
                canonical_user_id=BOB,
                task_context=signed_task_token(ANN, team_id=TEAM, roles=OWNER.roles),
            ),
        )
        spoofed_agent.task_manager.add_task(
            Task(task_id=spoof_task_id, task_type=MessageMetaType.REQUEST),
            MessageHeader(),
            spoof_meta,
            owner_person_id=None,
        )
        spoofed_agent.test_task_id = spoof_task_id
        bind_turn(spoofed_agent, spoof_task_id)
        set_agent_ref(spoofed_agent)

        ann_res = _call_json(bank="usermem", memory_ids=[1, 2])
        assert ann_res["ok"] is True
        assert ann_res["scope"] == {"canonical_user_id": ANN}
        assert [fact["fact_text"] for fact in ann_res["facts"]] == [
            seeded["ann_1"].fact_text,
            seeded["ann_2"].fact_text,
        ]
    finally:
        access_runtime._runtime_access.cache_clear()


@needs_cedar
@pytest.mark.parametrize(
    ("claimed_user_id", "with_system_token"),
    [(None, True), (ANN, True), (ANN, False)],
)
def test_system_task_without_verified_person_reads_coremem_and_refuses_usermem(
    storage, tmp_path: Path, caplog, claimed_user_id: str | None, with_system_token: bool
) -> None:
    repo, seeded = _seed_repository(tmp_path / "memory.db")
    agent = _system_agent(
        storage, tmp_path, repo, claimed_user_id=claimed_user_id, with_system_token=with_system_token
    )
    set_agent_ref(agent)
    try:
        team_res = _call_json(bank="coremem", memory_ids=[1])
        assert team_res["ok"] is True
        assert [fact["fact_text"] for fact in team_res["facts"]] == [seeded["team_1"].fact_text]

        with caplog.at_level(logging.WARNING):
            raw = _call_raw(bank="usermem", memory_ids=[1])

        assert isinstance(raw, dict) and raw["status"] == FAILED
        payload = json.loads(result_text(raw))
        assert payload["ok"] is False
        assert payload["error_code"] == "canonical_user_required"
        assert "event=read_memory_facts_refused" in caplog.text
        assert "reason=canonical_user_required" in caplog.text
    finally:
        access_runtime._runtime_access.cache_clear()


# -- input validation & structured refusals --------------------------------------------------


@pytest.mark.parametrize(
    ("bank", "memory_ids", "expected_reason"),
    [
        ("teammem", [1], "invalid_bank"),
        ("coremem", [], "invalid_memory_ids"),
        ("coremem", [0], "invalid_memory_ids"),
        ("coremem", [-3], "invalid_memory_ids"),
        ("coremem", [True], "invalid_memory_ids"),
        ("coremem", ["1"], "invalid_memory_ids"),
        ("coremem", list(range(1, MAX_READ_MEMORY_FACT_IDS + 2)), "invalid_memory_ids"),
    ],
)
def test_read_memory_facts_refuses_invalid_inputs_with_structured_logging(
    storage, tmp_path: Path, caplog, bank: str, memory_ids, expected_reason: str
) -> None:
    repo, _ = _seed_repository(tmp_path / "memory.db")
    agent = _attach_repo(
        make_agent(storage, tmp_path, agent_type="WebResearchAgent", request=a_request(OWNER)),
        repo,
    )
    set_agent_ref(agent)
    try:
        with caplog.at_level(logging.WARNING):
            raw = _call_raw(bank=bank, memory_ids=memory_ids)
        assert isinstance(raw, dict) and raw["status"] == FAILED
        payload = json.loads(result_text(raw))
        assert payload["ok"] is False
        assert payload["error_code"] == "invalid_input"
        assert "event=read_memory_facts_refused" in caplog.text
        assert f"reason={expected_reason}" in caplog.text
    finally:
        access_runtime._runtime_access.cache_clear()


def test_read_memory_facts_refuses_when_agent_ref_is_missing(caplog) -> None:
    set_agent_ref(None)
    with caplog.at_level(logging.WARNING):
        raw = _call_raw(bank="coremem", memory_ids=[1])

    assert isinstance(raw, dict) and raw["status"] == FAILED
    payload = json.loads(result_text(raw))
    assert payload["ok"] is False
    assert payload["error_code"] == "agent_ref_missing"
    assert "event=read_memory_facts_refused" in caplog.text
    assert "reason=agent_ref_missing" in caplog.text


def test_read_memory_facts_logs_store_fault_at_error_level_with_exc_info(storage, tmp_path: Path, caplog) -> None:
    class _BrokenRepo:
        def list_coremem(self, **_kwargs):
            raise RuntimeError("database is locked")

    agent = make_agent(storage, tmp_path, agent_type="WebResearchAgent", request=a_request(OWNER))
    agent.stores.pinned_memory_repository = _BrokenRepo()
    agent.memory_config = {}
    set_agent_ref(agent)
    try:
        with caplog.at_level(logging.WARNING, logger="custom_tools.providers.memory_read"):
            raw = _call_raw(bank="coremem", memory_ids=[1])

        assert isinstance(raw, dict) and raw["status"] == FAILED
        payload = json.loads(result_text(raw))
        assert payload["ok"] is False
        assert payload["error_code"] == "pinned_memory_error"
        assert "database is locked" in payload["message"]

        error_records = [rec for rec in caplog.records if rec.levelno == logging.ERROR]
        assert len(error_records) == 1
        assert "event=read_memory_facts_failed" in error_records[0].message
        assert "error_type=RuntimeError" in error_records[0].message
        assert error_records[0].exc_info is not None and error_records[0].exc_info[0] is RuntimeError
        assert "event=read_memory_facts_refused" not in caplog.text
    finally:
        access_runtime._runtime_access.cache_clear()


def test_builtin_agent_definitions_include_read_memory_facts_without_authorization() -> None:
    from custom_agents.agent_catalog import load_agent_catalog

    catalog = load_agent_catalog()
    for agent_type in ("TeamArchitect", "WebResearchAgent", "MemReviewAgent"):
        names = {tool_name(tool) for tool in catalog.agent_types[agent_type].tools}
        assert "read_memory_facts" in names, agent_type
    spec = read_memory_facts.tool_spec
    assert "``" not in spec["description"]
    for prop in spec["inputSchema"]["json"]["properties"].values():
        assert "``" not in prop.get("description", "")


@pytest.mark.parametrize(
    ("bank", "setting_key", "expected_code"),
    [
        ("usermem", "enabled", "memory_bank_disabled"),
        ("usermem", "hydrate_into_context", "memory_bank_not_hydrated"),
        ("coremem", "enabled", "memory_bank_disabled"),
        ("coremem", "hydrate_into_context", "memory_bank_not_hydrated"),
    ],
)
def test_read_memory_facts_refuses_when_bank_disabled_or_not_hydrated_for_agent(
    storage,
    tmp_path: Path,
    caplog,
    bank: str,
    setting_key: str,
    expected_code: str,
) -> None:
    repo, seeded = _seed_repository(tmp_path / "memory.db")
    agent = _attach_repo(
        make_agent(storage, tmp_path, agent_type="WebResearchAgent", request=a_request(OWNER)),
        repo,
    )
    agent.memory_config = {bank: {setting_key: False}}
    fact_id = seeded["ann_1"].memory_id if bank == "usermem" else seeded["team_1"].memory_id
    set_agent_ref(agent)
    try:
        with caplog.at_level(logging.WARNING, logger="custom_tools.providers.memory_read"):
            raw = _call_raw(bank=bank, memory_ids=[fact_id])

        assert isinstance(raw, dict) and raw["status"] == FAILED
        payload = json.loads(result_text(raw))
        assert payload["ok"] is False
        assert payload["error_code"] == expected_code
        assert f"agent.memory.{bank}.{setting_key}" in payload["message"]
        assert "event=read_memory_facts_refused" in caplog.text
        assert f"reason={expected_code}" in caplog.text
    finally:
        access_runtime._runtime_access.cache_clear()
