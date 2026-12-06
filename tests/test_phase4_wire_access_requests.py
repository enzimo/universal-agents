"""Deterministic tests for Phase 4 Step 4 (A4):
- A4.1: C02 trusted-code ``action_digest`` + ``custody_token`` one-time grant binding verified before ``consume_all``;
- A4.2: Wire ``access.request`` -> ``team_services/access_requests.py`` -> ``access.review`` -> gateway Inbox dedup (C04) -> ``access.resolved`` -> ``access.decision`` + ``ledger.fact``;
- A4.3: Wire-only ``request_access`` with bounded wait (C03) and production lead ``withdraw_access_request`` tool.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from access_catalog.catalog import load_catalog
from access_control.action_binding import (
    ACTION_DIGEST_RE,
    compute_action_digest,
    validate_action_digest,
    verify_one_time_grant_binding,
)
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from access_control.entities import AGENT_ROLE_WORKER, AgentPrincipal, PersonPrincipal
from access_control.inbox import StoredAccessInbox
from access_control.requests import AccessRequests
from custom_agents.access_runtime import decide_call
from custom_messages.contracts.access_v2 import (
    AccessRequestStatus,
    AccessReviewChoice,
    GrantLifetime,
    TargetKind,
    TargetRefV1,
)
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_token,
    use_broker_authority_verifier,
)
from tests.task_work_support import bind_task

REPO_ROOT = Path(__file__).resolve().parents[1]
_CANDIDATE_CEDAR_BINARIES = (
    REPO_ROOT / "target" / "debug" / "ua-cedar-authorizer",
    Path("/home/node/projects/ua-scratch/release-target/debug/ua-cedar-authorizer"),
)
CEDAR_BINARY = next((p for p in _CANDIDATE_CEDAR_BINARIES if p.is_file()), _CANDIDATE_CEDAR_BINARIES[0])
TEAM = "team-a4"
OWNER = PersonPrincipal("user-alice", TEAM, ("admin",))


def _require_cedar() -> Path:
    if not CEDAR_BINARY.is_file():
        pytest.skip("ua-cedar-authorizer binary not found")
    return CEDAR_BINARY


# -- A4.1: C02 action_digest + custody_token one-time binding ------------------


def test_action_digest_determinism_and_validation() -> None:
    d1 = compute_action_digest(
        tool_id="fn:file_write",
        operation="write_file",
        level="write",
        arguments={"b": 2, "a": "hello"},
    )
    d2 = compute_action_digest(
        tool_id="fn:file_write",
        operation="write_file",
        level="write",
        arguments={"a": "hello", "b": 2},
    )
    d_diff = compute_action_digest(
        tool_id="fn:file_write",
        operation="write_file",
        level="write",
        arguments={"a": "mutated", "b": 2},
    )
    assert d1 == d2
    assert d1 != d_diff
    assert ACTION_DIGEST_RE.fullmatch(d1)
    assert validate_action_digest(d1) == d1
    assert validate_action_digest("   ") is None
    with pytest.raises(ValueError, match="Invalid action_digest"):
        validate_action_digest("bad digest with spaces!")


def test_c02_one_time_grant_binding_enforced_before_consume_all_with_real_cedar(tmp_path: Path) -> None:
    cedar_bin = _require_cedar()
    forget_task_context_keys()
    use_broker_authority_verifier()
    try:
        storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "c02.db")}})
        repo = AccessRepository(storage)
        now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
        service = AccessService(
            store=repo,
            catalog=load_catalog(None),
            cedar=CedarAccessClient(binary=str(cedar_bin)),
            team_id=TEAM,
            clock=lambda: now,
        )
        requests = AccessRequests(service, StoredAccessInbox(repo), lead_agent_type="TeamArchitect")

        # Pick a catalog function tool that workers do NOT hold by default.
        target_fn = "publish_single_page_site"
        approved_args = {"site_name": "q4-report", "html": "<h1>Approved</h1>"}
        substituted_args = {"site_name": "q4-report", "html": "<h1>Mutated</h1>"}
        resolved = service.catalog.resolve_function(target_fn, approved_args)
        assert resolved is not None
        bound_digest = compute_action_digest(
            tool_id=resolved.tool_id,
            operation=resolved.operation,
            level=resolved.level.value,
            arguments=approved_args,
        )

        signed_context = signed_task_token(
            OWNER.person_id,
            team_id=TEAM,
            roles=("admin",),
            root_task_id="root-task-1",
        )
        worker_principal = AgentPrincipal(
            agent_id="worker-1",
            agent_type="Researcher",
            role=AGENT_ROLE_WORKER,
            team_id=TEAM,
            work_id=signed_context.bound_to.request_id,
        )
        outcome = requests.submit(
            requester=worker_principal,
            person=OWNER,
            target=TargetRefV1(kind=TargetKind.TOOL, id=resolved.tool_id),
            level=resolved.level,
            reason="Fetch approved report once",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="sub-task-1",
            request_id="req_c02_1",
            action_digest=bound_digest,
            custody_token=3,
        )
        assert outcome.request is not None
        assert outcome.request.request_id == "req_c02_1"
        assert outcome.request.status is AccessRequestStatus.WAITING
        assert outcome.request.action_digest == bound_digest
        assert outcome.request.custody_token == 3

        decided = requests.decide(
            "req_c02_1",
            reviewer=OWNER,
            choice=AccessReviewChoice.APPROVE,
        )
        assert decided.status is AccessRequestStatus.GRANTED
        assert len(decided.grant_ids) >= 1
        grant = repo.get(decided.grant_ids[0])
        assert grant is not None
        assert grant.lifetime is GrantLifetime.ONE_TIME
        assert grant.action_digest == bound_digest
        assert grant.custody_token == 3
        assert grant.uses_remaining == 1

        # Verify pure binding helper behavior directly too.
        assert verify_one_time_grant_binding(grant, expected_action_digest=bound_digest, live_custody_token=3) is None
        assert "action_digest" in (
            verify_one_time_grant_binding(grant, expected_action_digest="other", live_custody_token=3) or ""
        )
        assert "custody token" in (
            verify_one_time_grant_binding(grant, expected_action_digest=bound_digest, live_custody_token=4) or ""
        )

        # Wire a real agent runtime context pointing at custody_token=3.
        live_token = [3]
        meta = SimpleNamespace(gateway_context=SimpleNamespace(task_context=signed_context), conversation_id="c1")
        task_manager = SimpleNamespace(
            storage_settings=storage,
            current_task_id="sub-task-1",
            get_task_info=lambda _tid: SimpleNamespace(meta=meta),
            terminal_callbacks=[],
            release_callbacks=[],
        )
        task_manager.add_task_terminal_callback = task_manager.terminal_callbacks.append
        task_manager.add_task_release_callback = task_manager.release_callbacks.append
        bind_task("sub-task-1")
        agent = SimpleNamespace(
            id="worker-1",
            named_agent_type="Researcher",
            team_id=TEAM,
            is_team_lead=False,
            access_role=AGENT_ROLE_WORKER,
            authorization_config={"enabled": True, "cedar_binary_path": str(cedar_bin)},
            task_manager=task_manager,
            instance_root=None,
            _protocol1_work_bridge=SimpleNamespace(
                _custody_coordinator=SimpleNamespace(custody_token_for=lambda _tid: live_token[0]),
                team_custody_repo=None,
            ),
        )

        # 1. Substituted arguments (action_digest mismatch) -> REFUSED without spending the one-time grant!
        d_sub = decide_call(agent, target_fn, substituted_args, operation_id="op-sub")
        assert d_sub is not None and not d_sub.allowed
        assert "action_digest" in d_sub.reason
        assert repo.get(grant.grant_id).uses_remaining == 1  # type: ignore[union-attr]

        # 2. Stale custody token (task moved from token 3 -> 4) -> REFUSED without spending the one-time grant!
        live_token[0] = 4
        d_stale = decide_call(agent, target_fn, approved_args, operation_id="op-stale")
        assert d_stale is not None and not d_stale.allowed
        assert "custody token" in d_stale.reason
        assert repo.get(grant.grant_id).uses_remaining == 1  # type: ignore[union-attr]

        # 3. Matching action_digest AND matching custody_token=3 -> ALLOWED and spends the one-time grant!
        live_token[0] = 3
        d_ok = decide_call(agent, target_fn, approved_args, operation_id="op-ok")
        assert d_ok is not None and d_ok.allowed
        assert repo.get(grant.grant_id).uses_remaining == 0  # type: ignore[union-attr]

        # 4. Second call with a new operation_id is denied because the one-time use is spent!
        d_second = decide_call(agent, target_fn, approved_args, operation_id="op-second")
        assert d_second is not None and not d_second.allowed
    finally:
        forget_task_context_keys()
