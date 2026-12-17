"""Phase 4 Step 8 — Account Setup Deduplication (11A.12, B11, CG-3 zero-wire) tests.

Covers:
1. Shared dedupe-key rules (`secure_tools/credential_dedupe.py`): personal vs team shared account,
   `SIGN_IN_TOOLS` always personal, deletion flows never deduplicated.
2. Durable `gateway_credential_waiters` storage on SQLite and real PostgreSQL 19, including
   person-departure cleanup.
3. `GatewayCredentialWorkflow`:
   - matching open form attaches waiter instead of calling `create_collection_session` again;
   - completion, decline/cancellation, and primary expiry deliver `credential.form.result` to ALL waiting requests;
   - team shared account deduplicates across two team members while `SIGN_IN_TOOLS` stays strictly personal;
   - waiting request's own deadline fires independently without cancelling primary or double-delivering;
   - concurrent `start_collection` calls for the same key serialize without creating duplicate broker forms;
   - B11 gateway restart recovers both primary form and persisted waiters (and orphan waiters).
4. Lead-side display-only `other_request_form` wait tracking in `WorkLedger` and `work_ledger_effects`.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from ua_kernel.gateway_domain.request_state import (
    CredentialCollectionRecord,
    CredentialCollectionWaiterRecord,
)
from assistant_gateway.gateway import UserGateway
from assistant_gateway.store import GatewayStateStore
from custom_agents.runtime_state_store import RuntimeStateStore
from custom_agents.work_ledger import LedgerVisibilityScope, WorkLedger
from custom_agents.work_ledger_digest import build_work_ledger_digest
from custom_agents.work_ledger_effects import build_ledger_effect_changes
from custom_messages.contracts.credentials_v1 import SecureCredentialCollectionRequest
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from secure_tools.credential_dedupe import (
    credential_form_dedupe_key,
    is_sign_in_tool_credential,
)
from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.config import PostgresStorageSettings, SqliteStorageSettings, StorageSettings
from tests.protocol1_work_support import (
    attach_gateway_protocol1_work,
    decode_captured_credential_form_result,
)
from tests.test_gateway_modular_orchestration import _config


class _MutableClock:
    """Deterministic UTC clock for testing independent waiter deadlines."""

    def __init__(self, start: datetime | None = None) -> None:
        self._now = start or datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)

    def now_utc(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now = self._now + timedelta(seconds=seconds)


class _ControllableBroker:
    """In-memory broker stub whose collection sessions finish on demand."""

    def __init__(self, *, clock: _MutableClock, ttl_seconds: int = 600) -> None:
        self.available = True
        self.collection_ttl_seconds = ttl_seconds
        self._clock = clock
        self.created_sessions: list[dict[str, Any]] = []
        self._statuses: dict[str, dict[str, Any]] = {}
        self.create_delay_seconds: float = 0.0

    async def create_collection_session(
        self, *, request: dict[str, Any], context: dict[str, Any]
    ) -> dict[str, Any]:
        if self.create_delay_seconds > 0:
            await asyncio.sleep(self.create_delay_seconds)
        idx = len(self.created_sessions) + 1
        session_id = f"broker_sess_dedupe_{idx}"
        expires_at = (
            self._clock.now_utc() + timedelta(seconds=self.collection_ttl_seconds)
        ).isoformat()
        self.created_sessions.append(
            {"session_id": session_id, "request": dict(request), "context": dict(context)}
        )
        self._statuses[session_id] = {"session_id": session_id, "status": "pending"}
        return {
            "session_id": session_id,
            "form_url": f"https://broker.local/forms/{session_id}",
            "status_url": f"https://broker.local/status/{session_id}",
            "expires_at": expires_at,
        }

    def user_form_url(self, form_url: str) -> str:
        return form_url

    def finish(
        self,
        session_id: str,
        *,
        status: str = "credential_stored",
        message: str = "Stored.",
        error: str | None = None,
    ) -> None:
        self._statuses[session_id] = {
            "session_id": session_id,
            "status": status,
            "result": {
                "status": "error" if error else "ok",
                "error": error,
                "content": {
                    "status": status,
                    "metadata": {},
                    "message": message,
                },
            },
        }

    async def get_collection_status(
        self, *, status_url: str = "", session_id: str = ""
    ) -> dict[str, Any]:
        del status_url
        return dict(self._statuses.get(session_id, {"session_id": session_id, "status": "pending"}))


def _pg_dsn() -> str:
    return (os.environ.get("LIVE_TEST_POSTGRES_DSN") or "").strip()


def _make_gateway_store(tmp_path: Path, backend: str, name: str = "gateway.db") -> GatewayStateStore:
    if backend == STORAGE_BACKEND_POSTGRES:
        dsn = _pg_dsn()
        if not dsn:
            pytest.skip("LIVE_TEST_POSTGRES_DSN not set")
        store = GatewayStateStore(
            "",
            storage_settings=StorageSettings(
                backend=STORAGE_BACKEND_POSTGRES,
                postgres=PostgresStorageSettings(dsn=dsn),
            ),
        )
        # Clean rows from any previous run.
        for waiter in store.credential_collection_repository.list_credential_waiters():
            if waiter.waiter_credential_request_id.startswith("phase4_dedupe_"):
                store.credential_collection_repository.remove_credential_waiter(
                    waiter.waiter_credential_request_id
                )
        for rec in store.credential_collection_repository.list_credential_collections():
            if rec.credential_request_id.startswith("phase4_dedupe_"):
                store.credential_collection_repository.remove_credential_collection(
                    rec.credential_request_id
                )
        return store
    return GatewayStateStore(
        str(tmp_path / name),
        storage_settings=StorageSettings(
            backend=STORAGE_BACKEND_SQLITE,
            sqlite=SqliteStorageSettings(path=str(tmp_path / name)),
        ),
    )


def test_credential_dedupe_key_scoping_and_sign_in_tools_personal(tmp_path: Path) -> None:
    """C67: Trusted TeamAccountSharing drives team scope; untrusted 'team:' hints & SIGN_IN_TOOLS stay personal."""

    from access_catalog.catalog import load_catalog
    from access_control.account_sharing import TeamAccountSharing
    from assistant_gateway.account_sharing import is_team_shared_credential_for_team
    from custom_messages.contracts.access_v2 import AccountSharing
    from storage.access_repository import AccessRepository

    # Personal credential: scoped per (person_id, credential_key).
    assert (
        credential_form_dedupe_key(
            team_id="team_1",
            person_id="usr_alice",
            credential_key="Stripe_API_Key",
            service_name="Stripe",
        )
        == "person:usr_alice:stripe_api_key"
    )
    # Untrusted "team:" prefix with team_shared=False stays strictly personal!
    assert (
        credential_form_dedupe_key(
            team_id="team_1",
            person_id="usr_alice",
            credential_key="team:stripe_prod_key",
            service_name="Stripe",
            team_shared=False,
        )
        == "person:usr_alice:team:stripe_prod_key"
    )

    # Trusted team_shared=True scopes per (team_id, credential_key) across team members.
    alice_team = credential_form_dedupe_key(
        team_id="team_1",
        person_id="usr_alice",
        credential_key="cli:huggingface",
        service_name="Hugging Face",
        team_shared=True,
    )
    bob_team = credential_form_dedupe_key(
        team_id="team_1",
        person_id="usr_bob",
        credential_key="cli:huggingface",
        service_name="Hugging Face",
        team_shared=True,
    )
    assert alice_team == bob_team == "team:team_1:cli:huggingface"

    # SIGN_IN_TOOLS (GitHub, Google, X) are ALWAYS personal even with team_shared=True.
    for key, svc in (
        ("cli:github", "GitHub"),
        ("github_token", "GitHub"),
        ("cli:google", "Google"),
        ("cli:x", "X"),
    ):
        assert is_sign_in_tool_credential(key, svc) is True
        k_a = credential_form_dedupe_key(
            team_id="team_1",
            person_id="usr_alice",
            credential_key=key,
            service_name=svc,
            team_shared=True,
        )
        k_b = credential_form_dedupe_key(
            team_id="team_1",
            person_id="usr_bob",
            credential_key=key,
            service_name=svc,
            team_shared=True,
        )
        assert k_a is not None and k_a.startswith("person:usr_alice:")
        assert k_b is not None and k_b.startswith("person:usr_bob:")
        assert k_a != k_b

    # Deletion flows are NEVER deduplicated.
    assert (
        credential_form_dedupe_key(
            team_id="team_1",
            person_id="usr_alice",
            credential_key="cli:huggingface",
            flow="credential_deletion",
            team_shared=True,
        )
        is None
    )

    # Trusted gateway TeamAccountSharing resolver (C67):
    catalog = load_catalog(None)
    access_store = AccessRepository(
        StorageSettings(
            backend=STORAGE_BACKEND_SQLITE,
            sqlite=SqliteStorageSettings(path=str(tmp_path / "access.db")),
        )
    )
    assert (
        is_team_shared_credential_for_team(
            catalog=catalog,
            access_store=access_store,
            team_id="team_1",
            credential_key="cli:huggingface",
            service_name="Hugging Face",
        )
        is True
    )
    # Unknown "team:"-prefixed key with no catalog tool stays strictly personal!
    assert (
        is_team_shared_credential_for_team(
            catalog=catalog,
            access_store=access_store,
            team_id="team_1",
            credential_key="team:unlisted_secret",
            service_name="Unlisted",
        )
        is False
    )
    # SIGN_IN_TOOLS always False.
    assert (
        is_team_shared_credential_for_team(
            catalog=catalog,
            access_store=access_store,
            team_id="team_1",
            credential_key="cli:github",
            service_name="GitHub",
        )
        is False
    )
    # Switching cli:huggingface to PRIVATE via TeamAccountSharing flips it back to personal!
    sharing = TeamAccountSharing(access_store, "team_1")
    sharing.choose_tool(catalog.tools["cli:huggingface"], AccountSharing.PRIVATE, by="usr_admin")
    assert (
        is_team_shared_credential_for_team(
            catalog=catalog,
            access_store=access_store,
            team_id="team_1",
            credential_key="cli:huggingface",
            service_name="Hugging Face",
        )
        is False
    )


@pytest.mark.parametrize(
    "backend",
    [
        STORAGE_BACKEND_SQLITE,
        pytest.param(STORAGE_BACKEND_POSTGRES, marks=[pytest.mark.live, pytest.mark.postgres]),
    ],
)
def test_gateway_credential_waiters_repository_crud_and_restart(
    tmp_path: Path, backend: str
) -> None:
    """B11 storage: gateway_credential_waiters persists across store reopen on SQLite & PG 19."""

    store = _make_gateway_store(tmp_path, backend, name="waiters_crud.db")
    repo = store.credential_collection_repository

    primary = CredentialCollectionRecord(
        credential_request_id="phase4_dedupe_primary_1",
        broker_session_id="bsess_1",
        person_id="usr_alice",
        session_key="website:web-chat:s1",
        correlation_id="corr_1",
        conversation_id="conv_1",
        parent_task_id="task_1",
        service_name="Stripe",
        credential_key="stripe_key",
        display_name="Stripe",
        flow="credential_collection",
        source=None,
        source_item_id=None,
        source_item_name=None,
        continue_task=True,
        expires_at_utc="2026-12-08T12:10:00+00:00",
        dedupe_key="person:usr_alice:stripe_key",
    )
    repo.record_credential_collection(primary)

    waiter = CredentialCollectionWaiterRecord(
        waiter_credential_request_id="phase4_dedupe_waiter_2",
        primary_credential_request_id="phase4_dedupe_primary_1",
        dedupe_key="person:usr_alice:stripe_key",
        person_id="usr_alice",
        session_key="website:web-chat:s2",
        correlation_id="corr_2",
        conversation_id="conv_2",
        parent_task_id="task_2",
        service_name="Stripe",
        credential_key="stripe_key",
        display_name="Stripe",
        flow="credential_collection",
        source=None,
        source_item_id=None,
        source_item_name=None,
        continue_task=True,
        deadline_at_utc="2026-12-08T12:05:00+00:00",
        created_at_utc="2026-12-08T12:01:00+00:00",
    )
    repo.record_credential_waiter(waiter)

    # Reopen store to verify durability.
    reopened = GatewayStateStore(
        str(tmp_path / "waiters_crud.db") if backend == STORAGE_BACKEND_SQLITE else "",
        storage_settings=store.storage_settings,
    )
    reopened_repo = reopened.credential_collection_repository
    found_primaries = [
        r
        for r in reopened_repo.list_credential_collections()
        if r.credential_request_id == "phase4_dedupe_primary_1"
    ]
    assert len(found_primaries) == 1
    assert found_primaries[0].dedupe_key == "person:usr_alice:stripe_key"

    found_waiters = reopened_repo.list_credential_waiters("phase4_dedupe_primary_1")
    assert found_waiters == [waiter]
    # C69: O(1) single-row waiter lookup.
    assert reopened_repo.get_credential_waiter("phase4_dedupe_waiter_2") == waiter
    assert reopened_repo.get_credential_waiter("nonexistent_waiter") is None

    reopened_repo.remove_credential_waiter("phase4_dedupe_waiter_2")
    assert reopened_repo.list_credential_waiters("phase4_dedupe_primary_1") == []
    reopened_repo.remove_credential_collection("phase4_dedupe_primary_1")


async def _wait_for_results(p1: Any, expected_count: int, timeout: float = 3.0) -> list[Any]:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        frames = p1.js.credential_form_results()
        if len(frames) >= expected_count:
            return list(frames)
        await asyncio.sleep(0.01)
    return list(p1.js.credential_form_results())


@pytest.mark.asyncio
async def test_deduplicated_personal_and_team_shared_forms_and_sign_in_isolation(
    tmp_path: Path,
) -> None:
    """Personal dedupe, team shared dedupe across two people, SIGN_IN_TOOLS isolation, and decline fan-out."""

    clock = _MutableClock()
    broker = _ControllableBroker(clock=clock)
    config = _config(tmp_path)
    store = GatewayStateStore(str(tmp_path / "dedupe.db"))
    gateway = UserGateway(config, state_store=store, secure_broker=broker)  # type: ignore[arg-type]
    p1 = attach_gateway_protocol1_work(gateway)
    gateway._credential_workflow._clock = clock
    gateway._credential_workflow._settings = replace(
        gateway._credential_workflow._settings,
        poll_interval_seconds=0.01,
    )
    await gateway._manager_client.confirm_lead("manager_1", source="agent_records")

    for sess, conv, owner in (
        ("sess_alice_1", "conv_a1", "usr_alice"),
        ("sess_alice_2", "conv_a2", "usr_alice"),
        ("sess_bob_1", "conv_b1", "usr_bob"),
    ):
        store.create_session(
            session_key=sess,
            conversation_id=conv,
            manager_agent_id="manager_1",
            owner_canonical_user_id=owner,
        )

    try:
        # 1. Personal dedupe: Alice sends two concurrent requests for "stripe_key" -> ONE broker form!
        req_a1 = SecureCredentialCollectionRequest(
            credential_request_id="cred_a1",
            parent_task_id="task_a1",
            service_name="Stripe",
            credential_key="stripe_key",
            purpose="Store Stripe API key",
            continue_task=True,
        )
        req_a2 = SecureCredentialCollectionRequest(
            credential_request_id="cred_a2",
            parent_task_id="task_a2",
            service_name="Stripe",
            credential_key="stripe_key",
            purpose="Also needs Stripe API key",
            continue_task=True,
        )
        broker.create_delay_seconds = 0.03
        resp_a1, resp_a2 = await asyncio.gather(
            gateway._credential_workflow.start_collection(
                request_content=req_a1,
                request_envelope=MessageEnvelope(msg_content=req_a1),
                correlation_id="corr_a1",
                conversation_id="conv_a1",
                session_key="sess_alice_1",
            ),
            gateway._credential_workflow.start_collection(
                request_content=req_a2,
                request_envelope=MessageEnvelope(msg_content=req_a2),
                correlation_id="corr_a2",
                conversation_id="conv_a2",
                session_key="sess_alice_2",
            ),
        )
        broker.create_delay_seconds = 0.0
        # Exactly ONE broker session created; one response has the form card, the other has none!
        assert len(broker.created_sessions) == 1
        transient_count = sum(1 for r in (resp_a1, resp_a2) if r.transient_action is not None)
        assert transient_count == 1
        assert len(store.credential_collection_repository.list_credential_waiters()) == 1

        broker.finish(broker.created_sessions[0]["session_id"], status="credential_stored")
        frames = await _wait_for_results(p1, 2)
        assert len(frames) == 2
        decoded = {
            decode_captured_credential_form_result(f).credential_request_id: decode_captured_credential_form_result(f)
            for f in frames
        }
        assert set(decoded.keys()) == {"cred_a1", "cred_a2"}
        assert decoded["cred_a1"].status == "credential_stored"
        assert decoded["cred_a1"].parent_task_id == "task_a1"
        assert decoded["cred_a2"].status == "credential_stored"
        assert decoded["cred_a2"].parent_task_id == "task_a2"
        assert store.credential_collection_repository.list_credential_collections() == []
        assert store.credential_collection_repository.list_credential_waiters() == []
        # C69: settled waiter wake events and unused dedupe locks are pruned.
        assert gateway._credential_workflow._waiter_wake_events == {}
        assert gateway._credential_workflow._dedupe_locks == {}

        # 2. Team shared account (real catalog tool cli:huggingface via gateway's wired TeamAccountSharing):
        # 2. Same-person decline: primary gets credential_declined, waiter gets credential_unavailable (C07b, C67)!
        req_dec_1 = SecureCredentialCollectionRequest(
            credential_request_id="cred_dec_1",
            parent_task_id="task_dec_1",
            service_name="Hugging Face",
            credential_key="huggingface_token",
            purpose="Store Alice's Hugging Face token",
            continue_task=True,
        )
        req_dec_2 = SecureCredentialCollectionRequest(
            credential_request_id="cred_dec_2",
            parent_task_id="task_dec_2",
            service_name="Hugging Face",
            credential_key="huggingface_token",
            purpose="Alice's second request for Hugging Face token",
            continue_task=True,
        )
        r_d1 = await gateway._credential_workflow.start_collection(
            request_content=req_dec_1,
            request_envelope=MessageEnvelope(msg_content=req_dec_1),
            correlation_id="corr_d1",
            conversation_id="conv_a1",
            session_key="sess_alice_1",
        )
        r_d2 = await gateway._credential_workflow.start_collection(
            request_content=req_dec_2,
            request_envelope=MessageEnvelope(msg_content=req_dec_2),
            correlation_id="corr_d2",
            conversation_id="conv_a2",
            session_key="sess_alice_2",
        )
        assert r_d1.transient_action is not None
        assert r_d2.transient_action is None
        assert len(broker.created_sessions) == 2  # Deduplicated for Alice's two requests!

        # 2b. C70: Even for a team-shared catalog tool (cli:huggingface), credential.form.request
        # opens a user-scoped broker form (no owner_scope_kind="team", stored in Alice's personal
        # catalog). Bob MUST open his own personal form and NEVER attach to Alice's personal form
        # or be falsely told credential_stored!
        req_bob_hf = SecureCredentialCollectionRequest(
            credential_request_id="cred_bob_hf",
            parent_task_id="task_bob_hf",
            service_name="Hugging Face",
            credential_key="huggingface_token",
            purpose="Bob needs his own Hugging Face token",
            continue_task=True,
        )
        r_bhf = await gateway._credential_workflow.start_collection(
            request_content=req_bob_hf,
            request_envelope=MessageEnvelope(msg_content=req_bob_hf),
            correlation_id="corr_bhf",
            conversation_id="conv_b1",
            session_key="sess_bob_1",
        )
        assert r_bhf.transient_action is not None  # Bob gets his own form!
        assert len(broker.created_sessions) == 3  # +1 separate user-scoped form for Bob!
        assert broker.created_sessions[1]["request"].get("owner_scope_kind", "user") == "user"
        assert broker.created_sessions[2]["request"].get("owner_scope_kind", "user") == "user"

        # Alice declines her form -> Alice primary gets credential_declined, Alice waiter gets
        # credential_unavailable (NOT credential_declined); Bob's form stays independent and stores!
        broker.finish(broker.created_sessions[1]["session_id"], status="credential_declined")
        frames = await _wait_for_results(p1, 4)
        assert len(frames) == 4
        dec_decoded = {
            decode_captured_credential_form_result(f).credential_request_id: decode_captured_credential_form_result(f)
            for f in frames[2:4]
        }
        assert set(dec_decoded.keys()) == {"cred_dec_1", "cred_dec_2"}
        assert dec_decoded["cred_dec_1"].status == "credential_declined"
        assert dec_decoded["cred_dec_2"].status == "credential_unavailable"
        assert "closed without storing" in (dec_decoded["cred_dec_2"].message or "")

        broker.finish(broker.created_sessions[2]["session_id"], status="credential_stored")
        frames = await _wait_for_results(p1, 5)
        bob_decoded = decode_captured_credential_form_result(frames[4])
        assert bob_decoded.credential_request_id == "cred_bob_hf"
        assert bob_decoded.status == "credential_stored"

        # 2c. Direct unit verification of _waiter_result_payload for a team-scoped form:
        # different-person waiter gets scrubbed credential_stored (no primary session_id) on store,
        # and credential_unavailable on any non-stored outcome.
        team_waiter = CredentialCollectionWaiterRecord(
            waiter_credential_request_id="w_team_1",
            primary_credential_request_id="p_team_1",
            dedupe_key="team:team_dedupe:huggingface_token",
            person_id="bob",
            session_key="sess_bob_1",
            correlation_id="corr_w_team",
            conversation_id="conv_b1",
            parent_task_id="task_w_team",
            service_name="Hugging Face",
            credential_key="huggingface_token",
            display_name="Hugging Face",
            flow="credential_collection",
            source=None,
            source_item_id=None,
            source_item_name=None,
            continue_task=True,
            deadline_at_utc=(clock.now_utc() + timedelta(minutes=5)).isoformat(),
            created_at_utc=clock.now_utc().isoformat(),
        )
        scrubbed = gateway._credential_workflow._waiter_result_payload(
            {
                "session_id": "primary_secret_sess",
                "status": "credential_stored",
                "result": {
                    "status": "ok",
                    "content": {
                        "status": "credential_stored",
                        "metadata": {"flow": "credential_collection", "source_item_id": "private-item"},
                        "message": "Stored by Alice",
                    },
                },
            },
            waiter=team_waiter,
            primary_person_id="alice",
        )
        assert scrubbed["status"] == "credential_stored"
        assert scrubbed["session_id"] == ""
        assert scrubbed["result"]["content"]["metadata"] == {"flow": "credential_collection"}
        unavail = gateway._credential_workflow._waiter_result_payload(
            {"session_id": "primary_secret_sess", "status": "credential_declined", "result": {"status": "error"}},
            waiter=team_waiter,
            primary_person_id="alice",
        )
        assert unavail["status"] == "credential_unavailable"

        # 3. Untrusted "team"-hinted key with no catalog tool stays strictly personal (C67)!
        req_fake_a = SecureCredentialCollectionRequest(
            credential_request_id="cred_fake_team_a",
            parent_task_id="task_fake_a",
            service_name="CustomService",
            credential_key="team_custom_secret",
            store_target="team",
            purpose="Alice custom secret",
        )
        req_fake_b = SecureCredentialCollectionRequest(
            credential_request_id="cred_fake_team_b",
            parent_task_id="task_fake_b",
            service_name="CustomService",
            credential_key="team_custom_secret",
            store_target="team",
            purpose="Bob custom secret",
        )
        r_fa = await gateway._credential_workflow.start_collection(
            request_content=req_fake_a,
            request_envelope=MessageEnvelope(msg_content=req_fake_a),
            correlation_id="corr_fa",
            conversation_id="conv_a1",
            session_key="sess_alice_1",
        )
        r_fb = await gateway._credential_workflow.start_collection(
            request_content=req_fake_b,
            request_envelope=MessageEnvelope(msg_content=req_fake_b),
            correlation_id="corr_fb",
            conversation_id="conv_b1",
            session_key="sess_bob_1",
        )
        assert r_fa.transient_action is not None
        assert r_fb.transient_action is not None
        assert len(broker.created_sessions) == 5  # +2 distinct personal forms!

        # 4. SIGN_IN_TOOLS (GitHub) is ALWAYS personal: Alice and Bob each get their own form!
        req_gh_a = SecureCredentialCollectionRequest(
            credential_request_id="cred_gh_a",
            parent_task_id="task_gh_a",
            service_name="GitHub",
            credential_key="github_token",
            purpose="GitHub sign-in for Alice",
        )
        req_gh_b = SecureCredentialCollectionRequest(
            credential_request_id="cred_gh_b",
            parent_task_id="task_gh_b",
            service_name="GitHub",
            credential_key="github_token",
            purpose="GitHub sign-in for Bob",
        )
        r_gha = await gateway._credential_workflow.start_collection(
            request_content=req_gh_a,
            request_envelope=MessageEnvelope(msg_content=req_gh_a),
            correlation_id="corr_gha",
            conversation_id="conv_a1",
            session_key="sess_alice_1",
        )
        r_ghb = await gateway._credential_workflow.start_collection(
            request_content=req_gh_b,
            request_envelope=MessageEnvelope(msg_content=req_gh_b),
            correlation_id="corr_ghb",
            conversation_id="conv_b1",
            session_key="sess_bob_1",
        )
        assert r_gha.transient_action is not None
        assert r_ghb.transient_action is not None
        assert len(broker.created_sessions) == 7  # +2 distinct personal forms!
    finally:
        await gateway.close()


@pytest.mark.asyncio
async def test_dedupe_lock_pruning_preserves_lock_while_waiter_is_queued(tmp_path: Path) -> None:
    """C71: Refcount-safe _dedupe_lock_scope never drops a lock while another caller is queued on it."""

    clock = _MutableClock()
    gate = asyncio.Event()
    first_entered = asyncio.Event()
    calls = 0

    class _SlowFailThenSucceedBroker(_ControllableBroker):
        async def create_collection_session(
            self,
            *,
            request: dict[str, Any],
            context: Any,
        ) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            if calls == 1:
                first_entered.set()
                await gate.wait()
                raise RuntimeError("transient broker error")
            return await super().create_collection_session(request=request, context=context)

    broker = _SlowFailThenSucceedBroker(clock=clock)
    config = _config(tmp_path)
    store = GatewayStateStore(str(tmp_path / "lock_prune.db"))
    gateway = UserGateway(config, state_store=store, secure_broker=broker)  # type: ignore[arg-type]
    attach_gateway_protocol1_work(gateway)
    gateway._credential_workflow._clock = clock
    gateway._credential_workflow._settings = replace(
        gateway._credential_workflow._settings,
        poll_interval_seconds=0.01,
    )
    await gateway._manager_client.confirm_lead("manager_1", source="agent_records")
    for sess, conv in (("sess_a1", "conv_a1"), ("sess_a2", "conv_a2")):
        store.create_session(
            session_key=sess,
            conversation_id=conv,
            manager_agent_id="manager_1",
            owner_canonical_user_id="alice",
        )

    req1 = SecureCredentialCollectionRequest(
        credential_request_id="cred_lock_1",
        parent_task_id="task_lock_1",
        service_name="OpenAI",
        credential_key="openai_api_key",
        purpose="First attempt",
    )
    req2 = SecureCredentialCollectionRequest(
        credential_request_id="cred_lock_2",
        parent_task_id="task_lock_2",
        service_name="OpenAI",
        credential_key="openai_api_key",
        purpose="Second concurrent attempt",
    )
    try:
        t1 = asyncio.create_task(
            gateway._credential_workflow.start_collection(
                request_content=req1,
                request_envelope=MessageEnvelope(msg_content=req1),
                correlation_id="corr_l1",
                conversation_id="conv_a1",
                session_key="sess_a1",
            )
        )
        await first_entered.wait()
        lock_before = gateway._credential_workflow._dedupe_locks["person:alice:openai_api_key"]
        t2 = asyncio.create_task(
            gateway._credential_workflow.start_collection(
                request_content=req2,
                request_envelope=MessageEnvelope(msg_content=req2),
                correlation_id="corr_l2",
                conversation_id="conv_a2",
                session_key="sess_a2",
            )
        )
        await asyncio.sleep(0.02)
        assert gateway._credential_workflow._dedupe_lock_refs["person:alice:openai_api_key"] == 2
        gate.set()
        res1, res2 = await asyncio.gather(t1, t2)
        assert res1.transient_action is None
        assert res2.transient_action is not None
        # Lock instance stayed intact while t2 was queued, and refs returned to 0!
        assert gateway._credential_workflow._dedupe_locks["person:alice:openai_api_key"] is lock_before
        assert "person:alice:openai_api_key" not in gateway._credential_workflow._dedupe_lock_refs
        # After the opened form finishes, the idle lock is pruned cleanly.
        broker.finish(broker.created_sessions[0]["session_id"], status="credential_stored")
        for _ in range(200):
            if "person:alice:openai_api_key" not in gateway._credential_workflow._dedupe_locks:
                break
            await asyncio.sleep(0.01)
        assert "person:alice:openai_api_key" not in gateway._credential_workflow._dedupe_locks
    finally:
        await gateway.close()


@pytest.mark.asyncio
async def test_waiter_own_deadline_expires_independently_without_double_delivery(
    tmp_path: Path,
) -> None:
    """A waiting request's own deadline fires independently while the primary stays open; no double result."""

    clock = _MutableClock()
    broker = _ControllableBroker(clock=clock, ttl_seconds=600)
    config = _config(tmp_path)
    store = GatewayStateStore(str(tmp_path / "waiter_deadline.db"))
    gateway = UserGateway(config, state_store=store, secure_broker=broker)  # type: ignore[arg-type]
    p1 = attach_gateway_protocol1_work(gateway)
    gateway._credential_workflow._clock = clock
    gateway._credential_workflow._settings = replace(
        gateway._credential_workflow._settings,
        poll_interval_seconds=0.01,
    )
    await gateway._manager_client.confirm_lead("manager_1", source="agent_records")

    for sess, conv in (("sess_1", "conv_1"), ("sess_2", "conv_2")):
        store.create_session(
            session_key=sess,
            conversation_id=conv,
            manager_agent_id="manager_1",
            owner_canonical_user_id="usr_alice",
        )

    try:
        req1 = SecureCredentialCollectionRequest(
            credential_request_id="cred_primary_long",
            parent_task_id="task_1",
            service_name="Linear",
            credential_key="linear_api_key",
            purpose="Primary form",
            continue_task=True,
        )
        req2 = SecureCredentialCollectionRequest(
            credential_request_id="cred_waiter_short",
            parent_task_id="task_2",
            service_name="Linear",
            credential_key="linear_api_key",
            purpose="Short-deadline waiter",
            continue_task=True,
        )
        await gateway._credential_workflow.start_collection(
            request_content=req1,
            request_envelope=MessageEnvelope(msg_content=req1),
            correlation_id="corr_1",
            conversation_id="conv_1",
            session_key="sess_1",
        )
        # Waiter has a shorter 30-second deadline of its own.
        short_deadline = (clock.now_utc() + timedelta(seconds=30)).isoformat()
        await gateway._credential_workflow.start_collection(
            request_content=req2,
            request_envelope=MessageEnvelope(msg_content=req2),
            correlation_id="corr_2",
            conversation_id="conv_2",
            session_key="sess_2",
            waiter_deadline_utc=short_deadline,
        )
        assert len(broker.created_sessions) == 1

        # Advance clock past waiter's 30s deadline (primary's 600s form is still open!).
        clock.advance(45)
        frames = await _wait_for_results(p1, 1)
        assert len(frames) == 1
        d_waiter = decode_captured_credential_form_result(frames[0])
        assert d_waiter.credential_request_id == "cred_waiter_short"
        assert d_waiter.status == "credential_unavailable"
        assert store.credential_collection_repository.list_credential_waiters() == []
        # Primary is STILL open!
        assert len(store.credential_collection_repository.list_credential_collections()) == 1

        # Now primary completes -> ONLY primary receives credential_stored (waiter gets NO second message!).
        broker.finish(broker.created_sessions[0]["session_id"], status="credential_stored")
        frames = await _wait_for_results(p1, 2)
        await asyncio.sleep(0.05)
        assert len(p1.js.credential_form_results()) == 2
        d_primary = decode_captured_credential_form_result(frames[1])
        assert d_primary.credential_request_id == "cred_primary_long"
        assert d_primary.status == "credential_stored"
    finally:
        await gateway.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend",
    [
        STORAGE_BACKEND_SQLITE,
        pytest.param(STORAGE_BACKEND_POSTGRES, marks=[pytest.mark.live, pytest.mark.postgres]),
    ],
)
async def test_b11_deduplicated_waiters_survive_gateway_restart_and_resume_together(
    tmp_path: Path, backend: str
) -> None:
    """B11: Gateway restarts while primary form + waiter are pending -> both receive credential.form.result."""

    clock = _MutableClock()
    broker = _ControllableBroker(clock=clock, ttl_seconds=600)
    config = _config(tmp_path)
    store1 = _make_gateway_store(tmp_path, backend, name="b11_restart.db")
    gw1 = UserGateway(config, state_store=store1, secure_broker=broker)  # type: ignore[arg-type]
    attach_gateway_protocol1_work(gw1)
    gw1._credential_workflow._clock = clock
    gw1._credential_workflow._settings = replace(
        gw1._credential_workflow._settings,
        poll_interval_seconds=0.01,
    )
    await gw1._manager_client.confirm_lead("manager_1", source="agent_records")

    for sess, conv in (("sess_b11_1", "conv_b11_1"), ("sess_b11_2", "conv_b11_2")):
        if store1.get_session(sess) is None:
            store1.create_session(
                session_key=sess,
                conversation_id=conv,
                manager_agent_id="manager_1",
                owner_canonical_user_id="usr_alice",
            )

    req1 = SecureCredentialCollectionRequest(
        credential_request_id="phase4_dedupe_b11_primary",
        parent_task_id="task_b11_1",
        service_name="Notion",
        credential_key="notion_token",
        purpose="Primary Notion form",
        continue_task=True,
    )
    req2 = SecureCredentialCollectionRequest(
        credential_request_id="phase4_dedupe_b11_waiter",
        parent_task_id="task_b11_2",
        service_name="Notion",
        credential_key="notion_token",
        purpose="Second request waiting on Notion form",
        continue_task=True,
    )

    try:
        await gw1._credential_workflow.start_collection(
            request_content=req1,
            request_envelope=MessageEnvelope(msg_content=req1),
            correlation_id="corr_b11_1",
            conversation_id="conv_b11_1",
            session_key="sess_b11_1",
        )
        await gw1._credential_workflow.start_collection(
            request_content=req2,
            request_envelope=MessageEnvelope(msg_content=req2),
            correlation_id="corr_b11_2",
            conversation_id="conv_b11_2",
            session_key="sess_b11_2",
            waiter_deadline_utc=(clock.now_utc() + timedelta(seconds=300)).isoformat(),
        )
        assert len(broker.created_sessions) == 1
        session_id = broker.created_sessions[0]["session_id"]
    finally:
        # Simulate gateway shutdown mid-wait (form is STILL pending at the broker!).
        await gw1.close()

    # Restart a fresh gateway instance against the exact same database.
    store2 = GatewayStateStore(
        str(tmp_path / "b11_restart.db") if backend == STORAGE_BACKEND_SQLITE else "",
        storage_settings=store1.storage_settings,
    )
    gw2 = UserGateway(config, state_store=store2, secure_broker=broker)  # type: ignore[arg-type]
    p1_restarted = attach_gateway_protocol1_work(gw2)
    gw2._credential_workflow._clock = clock
    gw2._credential_workflow._settings = replace(
        gw2._credential_workflow._settings,
        poll_interval_seconds=0.01,
    )
    gw2._maintenance_schedules.ensure_all = AsyncMock()  # type: ignore[method-assign]
    await gw2._manager_client.confirm_lead("manager_1", source="agent_records")

    try:
        recovered = await gw2._credential_workflow.recover_collections()
        assert recovered >= 1
        assert len(store2.credential_collection_repository.list_credential_waiters("phase4_dedupe_b11_primary")) == 1

        # Now the user submits the form after the gateway restart -> BOTH requests resume!
        broker.finish(session_id, status="credential_stored", message="Notion credential saved.")
        frames = await _wait_for_results(p1_restarted, 2)
        assert len(frames) == 2
        decoded = {
            decode_captured_credential_form_result(f).credential_request_id: decode_captured_credential_form_result(f)
            for f in frames
        }
        assert set(decoded.keys()) == {"phase4_dedupe_b11_primary", "phase4_dedupe_b11_waiter"}
        assert decoded["phase4_dedupe_b11_primary"].status == "credential_stored"
        assert decoded["phase4_dedupe_b11_waiter"].status == "credential_stored"
        assert store2.credential_collection_repository.list_credential_waiters("phase4_dedupe_b11_primary") == []
    finally:
        await gw2.close()


@pytest.mark.asyncio
async def test_primary_expiry_fans_out_and_orphan_waiter_recovers_on_restart(
    tmp_path: Path,
) -> None:
    """Primary expiry delivers credential_unavailable to primary + waiter; orphan waiters recover cleanly."""

    clock = _MutableClock()
    broker = _ControllableBroker(clock=clock, ttl_seconds=60)
    config = _config(tmp_path)
    store = GatewayStateStore(str(tmp_path / "expiry_orphan.db"))
    gateway = UserGateway(config, state_store=store, secure_broker=broker)  # type: ignore[arg-type]
    p1 = attach_gateway_protocol1_work(gateway)
    gateway._credential_workflow._clock = clock
    gateway._credential_workflow._settings = replace(
        gateway._credential_workflow._settings,
        poll_interval_seconds=0.01,
    )
    await gateway._manager_client.confirm_lead("manager_1", source="agent_records")

    for sess, conv in (("sess_e1", "conv_e1"), ("sess_e2", "conv_e2")):
        store.create_session(
            session_key=sess,
            conversation_id=conv,
            manager_agent_id="manager_1",
            owner_canonical_user_id="usr_alice",
        )

    try:
        # 1. Primary form expires while waiter has a longer deadline -> BOTH receive credential_unavailable!
        req1 = SecureCredentialCollectionRequest(
            credential_request_id="cred_exp_primary",
            parent_task_id="task_exp_1",
            service_name="Figma",
            credential_key="figma_token",
            purpose="Primary Figma form",
            continue_task=True,
        )
        req2 = SecureCredentialCollectionRequest(
            credential_request_id="cred_exp_waiter",
            parent_task_id="task_exp_2",
            service_name="Figma",
            credential_key="figma_token",
            purpose="Waiter with longer deadline",
            continue_task=True,
        )
        await gateway._credential_workflow.start_collection(
            request_content=req1,
            request_envelope=MessageEnvelope(msg_content=req1),
            correlation_id="corr_e1",
            conversation_id="conv_e1",
            session_key="sess_e1",
        )
        await gateway._credential_workflow.start_collection(
            request_content=req2,
            request_envelope=MessageEnvelope(msg_content=req2),
            correlation_id="corr_e2",
            conversation_id="conv_e2",
            session_key="sess_e2",
            waiter_deadline_utc=(clock.now_utc() + timedelta(seconds=600)).isoformat(),
        )
        # Let poll_session enter watch_broker_session before advancing the fake clock.
        await asyncio.sleep(0.02)
        # Advance past primary expiry (60s TTL + 60s WATCH_GRACE).
        clock.advance(125)
        frames = await _wait_for_results(p1, 2)
        assert len(frames) == 2
        decoded = {
            decode_captured_credential_form_result(f).credential_request_id: decode_captured_credential_form_result(f)
            for f in frames
        }
        assert set(decoded.keys()) == {"cred_exp_primary", "cred_exp_waiter"}
        assert decoded["cred_exp_primary"].status == "credential_unavailable"
        assert decoded["cred_exp_waiter"].status == "credential_unavailable"

        # 2. Orphan waiter persisted without a matching primary -> recover_collections settles and removes it!
        store.credential_collection_repository.record_credential_waiter(
            CredentialCollectionWaiterRecord(
                waiter_credential_request_id="cred_orphan_waiter",
                primary_credential_request_id="cred_gone_primary",
                dedupe_key="person:usr_alice:figma_token",
                person_id="usr_alice",
                session_key="sess_e2",
                correlation_id="corr_orphan",
                conversation_id="conv_e2",
                parent_task_id="task_orphan",
                service_name="Figma",
                credential_key="figma_token",
                display_name="Figma",
                flow="credential_collection",
                source=None,
                source_item_id=None,
                source_item_name=None,
                continue_task=True,
                deadline_at_utc=(clock.now_utc() + timedelta(seconds=300)).isoformat(),
                created_at_utc=clock.now_utc().isoformat(),
            )
        )
        await gateway._credential_workflow.recover_collections()
        frames = await _wait_for_results(p1, 3)
        assert len(frames) == 3
        orphan_res = decode_captured_credential_form_result(frames[2])
        assert orphan_res.credential_request_id == "cred_orphan_waiter"
        assert orphan_res.status == "credential_unavailable"
        assert store.credential_collection_repository.list_credential_waiters() == []
    finally:
        await gateway.close()


def test_lead_work_ledger_tracks_display_only_other_request_form_wait(
    tmp_path: Path,
) -> None:
    """CG-3: Lead tracks display-only `other_request_form` wait in WorkLedger and closes it on result."""

    store = RuntimeStateStore(db_path=str(tmp_path / "lead_runtime.db"))
    ledger = WorkLedger(repository=store, team_id="team_1", owner_agent_id="lead_1")
    now = "2026-12-08T12:00:00+00:00"
    deadline_1 = "2026-12-08T12:10:00+00:00"
    deadline_2 = "2026-12-08T12:05:00+00:00"

    ledger.register_task(
        task_id="req_1",
        root_task_id="req_1",
        person_ref="usr_alice",
        intent_text="Connect Stripe",
        state="waiting",
    )
    ledger.register_task(
        task_id="req_2",
        root_task_id="req_2",
        person_ref="usr_alice",
        intent_text="Export Stripe invoices",
        state="waiting",
    )
    ledger.register_task(
        task_id="req_3",
        root_task_id="req_3",
        person_ref="usr_bob",
        intent_text="Bob GitHub PR",
        state="waiting",
    )

    # First request opens a primary `credential_form` wait.
    w1 = ledger.record_credential_form_wait(
        task_id="req_1",
        form_id="form_1",
        credential_key="stripe_key",
        service_name="Stripe",
        person_id="usr_alice",
        deadline_at=deadline_1,
        now=now,
    )
    assert w1 is not None
    assert w1.wait_kind == "credential_form"

    # Second request for the same person + key records a display-only `other_request_form` wait!
    w2 = ledger.record_credential_form_wait(
        task_id="req_2",
        form_id="form_2",
        credential_key="stripe_key",
        service_name="Stripe",
        person_id="usr_alice",
        deadline_at=deadline_2,
        now=now,
    )
    assert w2 is not None
    assert w2.wait_kind == "other_request_form"
    assert w2.deadline_at == deadline_2
    assert w2.metadata.get("display_only") is True
    assert w2.metadata.get("primary_form_id") == "form_1"
    assert w2.metadata.get("primary_task_id") == "req_1"

    # Digest renders the `other_request_form` wait under "Waiting on:" for req_2.
    digest = build_work_ledger_digest(
        ledger,
        scope=LedgerVisibilityScope(
            verified_person_ref="usr_alice",
            is_team_lead=True,
            current_root_task_id="req_2",
            current_task_id="req_2",
        ),
        now=datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc),
    )
    assert "Waiting on:" in digest.text
    assert "other_request_form" in digest.text or "another request's open credential form" in digest.text

    # SIGN_IN_TOOLS (`cli:github`) for Alice and Bob NEVER deduplicate into `other_request_form`.
    w_gh_a = ledger.record_credential_form_wait(
        task_id="req_1",
        form_id="form_gh_a",
        credential_key="cli:github",
        service_name="GitHub",
        person_id="usr_alice",
        team_shared=True,
        now=now,
    )
    w_gh_b = ledger.record_credential_form_wait(
        task_id="req_3",
        form_id="form_gh_b",
        credential_key="cli:github",
        service_name="GitHub",
        person_id="usr_bob",
        team_shared=True,
        now=now,
    )
    assert w_gh_a is not None and w_gh_a.wait_kind == "credential_form"
    assert w_gh_a.deadline_at is not None  # C68: always carries a bounded deadline!
    assert w_gh_b is not None and w_gh_b.wait_kind == "credential_form"
    assert w_gh_b.deadline_at is not None

    # Closing via close_credential_form_wait and via build_ledger_effect_changes closes both waits cleanly.
    ledger.close_credential_form_wait(form_id="form_1", status="credential_stored", now=now)
    close_changes = build_ledger_effect_changes(
        "credential.form.result",
        {"form_id": "form_2", "task_id": "req_2", "status": "credential_stored"},
        event_id="ev_form_2_done",
        task_id="req_2",
        now=now,
    )
    assert len(close_changes.wait_closes) == 1
    assert close_changes.wait_closes[0].wait_id == "credential_form:form_2"
    ledger.apply_changes(close_changes)
    remaining_ids = {w.wait_id for w in ledger.list_waits(open_only=True)}
    assert "credential_form:form_1" not in remaining_ids
    assert "credential_form:form_2" not in remaining_ids


@pytest.mark.asyncio
async def test_c68_outbox_expiry_closes_lead_form_wait_so_next_request_is_not_other_request_form(
    tmp_path: Path,
) -> None:
    """C68: When credential.form.request expires in the outbox, its WorkLedger wait closes so the next request records credential_form."""

    import logging
    from types import SimpleNamespace
    from custom_agents.protocol1_work import _fail_expired_credential_form_request

    store = RuntimeStateStore(db_path=str(tmp_path / "lead_outbox_exp.db"))
    ledger = WorkLedger(repository=store, team_id="team_1", owner_agent_id="lead_1")
    now = "2026-12-08T12:00:00+00:00"
    ledger.register_task(task_id="req_exp_1", root_task_id="req_exp_1", person_ref="usr_alice", state="waiting")
    ledger.register_task(task_id="req_exp_2", root_task_id="req_exp_2", person_ref="usr_alice", state="waiting")

    first = ledger.record_credential_form_wait(
        task_id="req_exp_1",
        form_id="form_outbox_1",
        credential_key="stripe_key",
        service_name="Stripe",
        person_id="usr_alice",
        now=now,
    )
    assert first is not None and first.wait_kind == "credential_form"
    assert first.deadline_at is not None

    received_envelopes: list[Any] = []

    async def _admit(env: Any) -> None:
        received_envelopes.append(env)

    fake_agent = SimpleNamespace(
        id="lead_1",
        team_id="team_1",
        task_manager=SimpleNamespace(runtime_state_store=store),
        deferred_inbox=SimpleNamespace(admit=_admit),
    )
    fake_entry = SimpleNamespace(message_id="msg_outbox_exp_1")
    await _fail_expired_credential_form_request(
        fake_agent,
        entry=fake_entry,  # type: ignore[arg-type]
        body={
            "form_id": "form_outbox_1",
            "task_id": "req_exp_1",
            "flow": {"type": "collect", "credential_key": "stripe_key", "service_name": "Stripe"},
        },
        task_id="req_exp_1",
        form_id="form_outbox_1",
        source_agent_id="lead_1",
        logger=logging.getLogger("test_c68"),
    )
    assert len(received_envelopes) == 1
    assert all(w.wait_id != "credential_form:form_outbox_1" for w in ledger.list_waits(open_only=True))

    # Next request for the same key records `credential_form`, NOT `other_request_form`!
    second = ledger.record_credential_form_wait(
        task_id="req_exp_2",
        form_id="form_outbox_2",
        credential_key="stripe_key",
        service_name="Stripe",
        person_id="usr_alice",
        now=now,
    )
    assert second is not None
    assert second.wait_kind == "credential_form"


@pytest.mark.asyncio
async def test_f16_recover_collections_settles_waiter_when_primary_session_missing(tmp_path: Path) -> None:
    """F16: Unrecoverable primary whose session disappeared is NOT added to active_primary_ids,
    so attached waiters settle immediately as orphaned instead of waiting until deadline_at_utc."""

    clock = _MutableClock()
    broker = _ControllableBroker(clock=clock, ttl_seconds=600)
    config = _config(tmp_path)
    store = GatewayStateStore(str(tmp_path / "f16_orphan.db"))
    gateway = UserGateway(config, state_store=store, secure_broker=broker)  # type: ignore[arg-type]
    p1 = attach_gateway_protocol1_work(gateway)
    gateway._credential_workflow._clock = clock
    gateway._credential_workflow._settings = replace(
        gateway._credential_workflow._settings,
        poll_interval_seconds=0.01,
    )
    await gateway._manager_client.confirm_lead("manager_1", source="agent_records")

    # Seed ONLY the waiter's session (primary's session "sess_missing" does not exist).
    store.create_session(
        session_key="sess_waiter_f16",
        conversation_id="conv_w_f16",
        manager_agent_id="manager_1",
        owner_canonical_user_id="alice",
    )
    now_iso = clock.now_utc().isoformat()
    exp_iso = (clock.now_utc() + timedelta(minutes=10)).isoformat()
    store.credential_collection_repository.record_credential_collection(
        CredentialCollectionRecord(
            credential_request_id="prim_missing_sess",
            broker_session_id="bsess_missing",
            session_key="sess_missing",
            person_id="alice",
            correlation_id="corr_missing",
            conversation_id="conv_missing",
            parent_task_id="task_missing",
            service_name="OpenAI",
            credential_key="openai_api_key",
            display_name="OpenAI",
            flow="credential_collection",
            source=None,
            source_item_id=None,
            source_item_name=None,
            continue_task=True,
            expires_at_utc=exp_iso,
            dedupe_key="person:alice:openai_api_key",
        )
    )
    store.credential_collection_repository.record_credential_waiter(
        CredentialCollectionWaiterRecord(
            waiter_credential_request_id="waiter_f16",
            primary_credential_request_id="prim_missing_sess",
            dedupe_key="person:alice:openai_api_key",
            person_id="alice",
            session_key="sess_waiter_f16",
            correlation_id="corr_w_f16",
            conversation_id="conv_w_f16",
            parent_task_id="task_w_f16",
            service_name="OpenAI",
            credential_key="openai_api_key",
            display_name="OpenAI",
            flow="credential_collection",
            source=None,
            source_item_id=None,
            source_item_name=None,
            continue_task=True,
            deadline_at_utc=exp_iso,
            created_at_utc=now_iso,
        )
    )
    try:
        recovered = await gateway._credential_workflow.recover_collections()
        assert recovered == 0  # Primary was unrecoverable!
        # Waiter settles IMMEDIATELY without advancing the clock to deadline_at_utc!
        frames = await _wait_for_results(p1, 1)
        decoded = decode_captured_credential_form_result(frames[0])
        assert decoded.credential_request_id == "waiter_f16"
        assert decoded.status == "credential_unavailable"
        assert store.credential_collection_repository.list_credential_waiters() == []
        # C74: Unrecoverable primary was removed from the store so a new request for Alice on
        # openai_api_key opens a fresh broker form instead of attaching to an unwatched stale row!
        assert store.credential_collection_repository.list_credential_collections() == []
        fresh_req = SecureCredentialCollectionRequest(
            credential_request_id="fresh_after_c74",
            parent_task_id="task_fresh_c74",
            service_name="OpenAI",
            credential_key="openai_api_key",
            purpose="Open fresh form after restart",
            continue_task=True,
        )
        fresh_resp = await gateway._credential_workflow.start_collection(
            request_content=fresh_req,
            request_envelope=MessageEnvelope(msg_content=fresh_req),
            correlation_id="corr_fresh_c74",
            conversation_id="conv_w_f16",
            session_key="sess_waiter_f16",
        )
        assert fresh_resp.transient_action is not None
        assert len(broker.created_sessions) == 1
        assert store.credential_collection_repository.list_credential_waiters() == []
    finally:
        await gateway.close()

