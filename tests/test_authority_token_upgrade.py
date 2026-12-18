"""Tests for Unit 8: first-start authority-token conversion (A5, C03, C05, C26) and signing-key removal (A6)."""

from __future__ import annotations

import base64
import json
import logging
import os
import sqlite3
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from access_control.authority_verifier import AuthorityTokenVerifier, set_process_verifier
from access_control.ownership import request_context_id, sent_files_access
from ua_kernel.person_roles import PERSON_ROLE_ADMIN
from access_control.task_identity import reported_schedule_run, resolve_task_identity
from runtime_settings.instance_config import GatewayInstanceConfig
from custom_messages.contracts.access_v2 import (
    AccessNoticeKind,
    PersonStanding,
    TeamPersonV1,
    new_person_ref,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3, TaskSnapshotRecord
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.worker_handback_v1 import decode_worker_handback_record
from custom_messages.enums import ProgressState
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import verify_authority_token
from custom_messages.wire.kinds import AUTHORITY_TOKEN_MAX_SECONDS
from custom_messages.wire.models import AuthorityToken
from docker import launch_headless
from docker.launch_headless import build_process_env
from instance_upgrades.registry import default_upgrade_registry
from ua_kernel.ports.upgrades import UpgradeStepContext
from instance_upgrades.authority_tokens import (
    MissingLegacyVerifyKeysError,
    SigningIdentities,
    authority_tokens_upgrade_done,
    has_legacy_authority_records,
    upgrade_authority_tokens,
)
from internal_credentials import InternalCredentialRequest, generate_internal_credentials, internal_credential_names
from runtime_settings.security import (
    reject_removed_signing_key_env_vars,
    removed_signing_key_env_problems,
)
from ua_kernel.removed_env_vars import REMOVED_SIGNING_KEY_ENV_VARS
from storage.access_repository import AccessRepository
from storage.change_ledger_schema import RequestState
from storage.runtime_snapshot_layout import canonical_json, payload_digest
from storage.runtime_state_repository import create_runtime_state_repository
from tests.broker_access_support import (
    broker_gateway_identity,
    broker_scheduler_identity,
    broker_trust_store,
    forget_task_context_keys,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SQLITE_09_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "upgrade" / "0.9-sqlite.sql"
TEAM = "team_upgrade"


# ---------------------------------------------------------------------------
# Pure 0.9 legacy Ed25519 signer (exact 0.9.x format, no issuer_roles field)
# ---------------------------------------------------------------------------


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


class _Legacy09Signer:
    def __init__(self, issuer: str, key_id: str) -> None:
        self.issuer = issuer
        self.key_id = key_id
        self._priv = Ed25519PrivateKey.generate()

    @property
    def env_private_value(self) -> str:
        return f"{self.key_id}:{_b64(self._priv.private_bytes_raw())}"

    @property
    def verify_entry(self) -> dict[str, str]:
        pub = self._priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        return {"key_id": self.key_id, "issuer": self.issuer, "public_key": _b64(pub)}

    def sign_context(
        self,
        *,
        context_id: str,
        team_id: str,
        person_id: str | None,
        issued_at: datetime,
        expires_at: datetime,
        person_roles: tuple[str, ...] = (),
        root_task_id: str | None = None,
        conversation_id: str | None = None,
        schedule_id: str | None = None,
    ) -> dict[str, Any]:
        # Exact 0.9 TaskContextV1 JSON shape (no issuer_roles field).
        ctx: dict[str, Any] = {
            "schema_version": 1,
            "context_id": context_id,
            "issuer": self.issuer,
            "team_id": team_id,
            "person_id": person_id,
            "person_roles": list(person_roles),
            "root_task_id": root_task_id,
            "conversation_id": conversation_id,
            "schedule_id": schedule_id,
            "issued_at_utc": issued_at.isoformat().replace("+00:00", "Z"),
            "expires_at_utc": expires_at.isoformat().replace("+00:00", "Z"),
        }
        payload = b"ua-task-context-v1\x00" + json.dumps(ctx, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return {"context": ctx, "key_id": self.key_id, "signature": _b64(self._priv.sign(payload))}

    def sign_permit(
        self,
        *,
        permit_id: str,
        team_id: str,
        schedule_id: str,
        person_id: str | None,
        issued_at: datetime,
        expires_at: datetime,
    ) -> dict[str, Any]:
        permit: dict[str, Any] = {
            "schema_version": 1,
            "record_kind": "schedule_permit",
            "permit_id": permit_id,
            "issuer": "scheduler",
            "team_id": team_id,
            "schedule_id": schedule_id,
            "person_id": person_id,
            "issued_at_utc": issued_at.isoformat().replace("+00:00", "Z"),
            "expires_at_utc": expires_at.isoformat().replace("+00:00", "Z"),
        }
        payload = b"ua-schedule-permit-v1\x00" + json.dumps(permit, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return {"permit": permit, "key_id": self.key_id, "signature": _b64(self._priv.sign(payload))}


def _make_config(tmp_path: Path, *, team_id: str = TEAM) -> GatewayInstanceConfig:
    root = tmp_path / "instance"
    config = GatewayInstanceConfig.create(
        instance_name="upgrade_test",
        instance_root=str(root),
        team_id=team_id,
        timezone="UTC",
    )
    config.layout.control_dir.mkdir(parents=True, exist_ok=True)
    config.save(root / "instance_config.yaml")
    return config


def _run_authority_tokens_step(
    config: GatewayInstanceConfig,
    config_path: Path,
    inherited_env: dict[str, str],
    *,
    env_path: Path | None = None,
    allow_unverifiable: bool = False,
) -> Callable[[], None] | None:
    return (
        default_upgrade_registry()
        .step_by_id("authority_tokens")
        .run(
            UpgradeStepContext(
                config=config,
                config_path=config_path,
                env_path=env_path,
                inherited_env=inherited_env,
                cli_entrypoint=launch_headless.resolve_python_entrypoint(
                    launch_headless.REPO_ROOT / "assistant_cli.py"
                ),
                allow_unverifiable=allow_unverifiable,
                run_child=launch_headless._run_upgrade_child,
                logger=launch_headless.LOGGER,
            )
        )
        .hook
    )


def _init_09_sqlite(db_path: Path) -> None:
    from scripts.upgrade_schema_fixture import is_vector_table

    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(db_path)) as conn:
        for raw_line in SQLITE_09_FIXTURE.read_text(encoding="utf-8").splitlines():
            stmt = raw_line.strip()
            if not stmt or stmt.startswith("--") or is_vector_table(stmt):
                continue
            conn.execute(stmt)
        conn.commit()


def _legacy_person_row(team_id: str, person_id: str, roles: list[str], standing: str, now_iso: str) -> str:
    # 0.9 access_people payload_json had NO person_ref field.
    return json.dumps(
        {
            "schema_version": 1,
            "team_id": team_id,
            "person_id": person_id,
            "standing": standing,
            "roles": roles,
            "changed_at_utc": now_iso,
        }
    )


def _task_record_dict(
    *,
    task_id: str,
    owner_person_id: str | None,
    state: str = "waiting",
    task_context: dict[str, Any] | None = None,
    schedule_run: dict[str, Any] | None = None,
    conversation_id: str = "conv_1",
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "state": state,
        "owner_person_id": owner_person_id,
        "task": {
            "task_id": task_id,
            "task_type": "request",
            "problem_statement": f"Handle {task_id}",
        },
        "header": {"from_agent_id": "gateway", "response_routing_key": "user_queue", "agent_signature": ""},
        "meta": {
            "conversation_id": conversation_id,
            "gateway_context": {
                "canonical_user_id": owner_person_id,
                "task_context": task_context,
                "schedule_run": schedule_run,
            },
        },
    }


def _schedule_dict(
    *,
    schedule_id: str,
    name: str,
    owner_id: str | None,
    task_context: dict[str, Any] | None,
    management_class: str = "user",
    system_schedule_kind: str | None = None,
) -> dict[str, Any]:
    return {
        "schedule_id": schedule_id,
        "schedule_name": name,
        "management_class": management_class,
        "system_schedule_kind": system_schedule_kind,
        "payload": {"task_type": "request", "problem_statement": f"Run {name}"},
        "payload_meta": {
            "gateway_context": {
                "canonical_user_id": owner_id,
                "task_context": task_context,
            }
        },
        "interval_ms": 3_600_000,
    }


def _signing_identities(team_id: str) -> SigningIdentities:
    return SigningIdentities(
        gateway=broker_gateway_identity(team_id),
        scheduler=broker_scheduler_identity(team_id),
    )


def _verify_real_token(raw: Any, trust: Any, now: datetime):
    fields = json.loads(raw) if isinstance(raw, str) else raw.model_dump(mode="json", exclude_none=True)
    return verify_authority_token(AuthorityToken.model_validate(fields), fields, trust, valid_at=now, now=now)


# ---------------------------------------------------------------------------
# A5 + C03 + C05 + C26: Full 0.9 SQLite conversion test
# ---------------------------------------------------------------------------


def test_09_sqlite_first_start_conversion_end_to_end(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Starting from tests/fixtures/upgrade/0.9-sqlite.sql + added rows converts every stored
    0.9 context and permit to real protocol 1 authority tokens, preserves request ids and file
    bindings, backfills change_requests.token_digest (C26), reports unverifiable and expired
    records separately to administrators, and is a no-op on second start."""

    forget_task_context_keys()
    try:
        config = _make_config(tmp_path)
        manager_db = Path(config.manager_storage_settings.sqlite_path or "")
        gateway_db = Path(config.state_storage_settings.sqlite_path or "")
        _init_09_sqlite(manager_db)
        _init_09_sqlite(gateway_db)

        gw_signer = _Legacy09Signer("gateway", "gateway-old01")
        sched_signer = _Legacy09Signer("scheduler", "scheduler-old01")
        verify_keys_json = json.dumps([gw_signer.verify_entry, sched_signer.verify_entry])
        old_env = {
            "ACCESS_CONTEXT_VERIFY_KEYS": verify_keys_json,
            "ACCESS_GATEWAY_SIGNING_KEY": gw_signer.env_private_value,
        }

        now = datetime.now(timezone.utc).replace(microsecond=0)
        past_issue = now - timedelta(hours=2)
        end_3d = now + timedelta(days=3)
        end_30d = now + timedelta(days=30)
        expired_end = now - timedelta(minutes=10)

        # Build all 0.9 legacy signed records.
        wait_ctx = gw_signer.sign_context(
            context_id="task_context_wait_ada",
            team_id=TEAM,
            person_id="ada",
            person_roles=("owner",),
            root_task_id="task_wait_ada",
            conversation_id="conv_ada",
            issued_at=past_issue,
            expires_at=end_3d,
        )
        expired_ctx = gw_signer.sign_context(
            context_id="task_context_expired_ada",
            team_id=TEAM,
            person_id="ada",
            root_task_id="task_expired_ada",
            issued_at=now - timedelta(days=8),
            expires_at=expired_end,
        )
        forged_ctx = dict(wait_ctx, signature=_b64(b"x" * 64))

        sched_run_permit = sched_signer.sign_permit(
            permit_id="schedule_permit_run1",
            team_id=TEAM,
            schedule_id="sched_ada_active",
            person_id="ada",
            issued_at=past_issue,
            expires_at=end_3d,
        )
        legacy_sched_run = {
            "permit": sched_run_permit,
            "context_id": "schedule_run_abc123",
            "conversation_id": "conv_sched",
            "started_at_utc": past_issue.isoformat(),
        }

        # Deferred message carrying attachments with SHA-256 message_context_<hex> id (C05).
        from custom_messages.contracts.task_v1 import Task, UserTaskAttachment
        from custom_messages.enums import MessageMetaType

        deferred_task = Task(
            task_id="task_deferred_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Read attached report.",
            attachments=[UserTaskAttachment(attachment_id="att_1", sha256="a" * 64, filename="report.pdf", size_bytes=128)],
        )
        file_ctx_id = request_context_id(deferred_task)
        deferred_ctx = gw_signer.sign_context(
            context_id=file_ctx_id,
            team_id=TEAM,
            person_id="ada",
            root_task_id="task_deferred_1",
            conversation_id="conv_files",
            issued_at=past_issue,
            expires_at=end_3d,
        )
        deferred_envelope = {
            "msg_header": {"message_id": "msg_deferred_1", "from_agent_id": "gateway", "agent_signature": ""},
            "msg_meta": {
                "conversation_id": "conv_files",
                "gateway_context": {"canonical_user_id": "ada", "task_context": deferred_ctx},
            },
            "msg_content": deferred_task.model_dump(mode="json"),
        }

        # Handback record.
        handback_ctx = gw_signer.sign_context(
            context_id="task_context_handback_1",
            team_id=TEAM,
            person_id="bo",
            root_task_id="task_hb_1",
            issued_at=past_issue,
            expires_at=end_3d,
        )
        handback_payload = {
            "schema_version": 1,
            "message_class": "WorkerTaskHandbackV1",
            "handback_id": "hb_1",
            "team_id": TEAM,
            "worker_agent_id": "worker_1",
            "worker_named_agent_type": "CodeWritingAgent",
            "evidence": {
                "lease_lost_at_utc": past_issue.isoformat(),
                "reason": "lease lost",
            },
            "handed_back": {
                "task_id": "task_hb_1",
                "disposition": "not_started",
                "prior_state": "ACCEPTED",
                "task": {"task_id": "task_hb_1", "task_type": "request", "problem_statement": "Continue work."},
                "header": {"from_agent_id": "lead_1", "agent_signature": ""},
                "meta": {"gateway_context": {"canonical_user_id": "bo", "task_context": handback_ctx}},
            },
        }

        # Turn action outbox record.
        outbox_ctx = gw_signer.sign_context(
            context_id="task_context_outbox_1",
            team_id=TEAM,
            person_id="ada",
            root_task_id="task_wait_ada",
            issued_at=past_issue,
            expires_at=end_3d,
        )
        outbox_record = {
            "action_id": "act_1",
            "batch_id": "batch_1",
            "source_task_id": "task_wait_ada",
            "action_index": 0,
            "action_type": "delegate_task",
            "payload_json": {"gateway_context": {"canonical_user_id": "ada", "task_context": outbox_ctx}},
        }

        # Schedules:
        # 1) Active vouched schedule with 0.9 gateway context naming its own schedule_id (DI1)
        #    plus a 30-day permit (capped to 7 days).
        sched_ada_ctx = gw_signer.sign_context(
            context_id="task_context_sched_ada",
            team_id=TEAM,
            person_id="ada",
            schedule_id="sched_ada_active",
            issued_at=past_issue,
            expires_at=end_3d,
        )
        sched_ada_permit_30d = sched_signer.sign_permit(
            permit_id="schedule_permit_30d",
            team_id=TEAM,
            schedule_id="sched_ada_active",
            person_id="ada",
            issued_at=past_issue,
            expires_at=end_30d,
        )
        # 2) Schedule with EXPIRED saved gateway context (also naming its own schedule_id) and no permit -> still vouched, gets fresh permit.
        sched_bo_expired_ctx = gw_signer.sign_context(
            context_id="task_context_sched_bo_old",
            team_id=TEAM,
            person_id="bo",
            schedule_id="sched_bo_expired_ctx",
            issued_at=now - timedelta(days=10),
            expires_at=expired_end,
        )
        # 3) Schedule with NO saved context, only a valid unexpired permit -> vouched by permit, keeps 3d end.
        sched_ada_permit_only = sched_signer.sign_permit(
            permit_id="schedule_permit_only",
            team_id=TEAM,
            schedule_id="sched_ada_permit_only",
            person_id="ada",
            issued_at=past_issue,
            expires_at=end_3d,
        )
        # 4) System-work maintenance schedule with vouched admin owner (naming its own schedule_id) + system-work permit.
        sched_maint_ctx = gw_signer.sign_context(
            context_id="task_context_sched_maint",
            team_id=TEAM,
            person_id="ada",
            schedule_id="sched_internal_imp",
            issued_at=past_issue,
            expires_at=end_3d,
        )
        sched_maint_permit = sched_signer.sign_permit(
            permit_id="schedule_permit_maint",
            team_id=TEAM,
            schedule_id="sched_internal_imp",
            person_id=None,
            issued_at=past_issue,
            expires_at=end_3d,
        )
        # 5) Schedule with forged saved gateway context -> preserved, unvouched, reported.
        sched_forged_ctx = dict(sched_ada_ctx, signature=_b64(b"z" * 64))

        # Populate manager SQLite DB (0.9 schema).
        with sqlite3.connect(str(manager_db)) as conn:
            now_iso = past_issue.isoformat()
            conn.execute(
                "INSERT INTO access_people (team_id, person_id, payload_json, changed_at) VALUES (?, ?, ?, ?)",
                (TEAM, "ada", _legacy_person_row(TEAM, "ada", ["owner"], "active", now_iso), now_iso),
            )
            conn.execute(
                "INSERT INTO access_people (team_id, person_id, payload_json, changed_at) VALUES (?, ?, ?, ?)",
                (TEAM, "bo", _legacy_person_row(TEAM, "bo", ["member"], "active", now_iso), now_iso),
            )
            # Runtime snapshot header + records.
            header = canonical_json(
                {
                    "layout_version": 1,
                    "task_order": ["task_wait_ada", "task_sched_run", "task_expired_ada", "task_forged"],
                    "header": {"schema_version": 3, "task_queue": [], "waiting_top_level_task_ids": ["task_wait_ada"]},
                }
            )
            conn.execute(
                "INSERT INTO active_task_runtime (owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, runtime_state_json, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("lead_1", "Lead", TEAM, "TeamArchitect", header, now_iso),
            )
            for rec_id, rec_doc in (
                ("task_wait_ada", _task_record_dict(task_id="task_wait_ada", owner_person_id="ada", task_context=wait_ctx, conversation_id="conv_ada")),
                ("task_sched_run", _task_record_dict(task_id="task_sched_run", owner_person_id="ada", schedule_run=legacy_sched_run, state="in_progress")),
                ("task_expired_ada", _task_record_dict(task_id="task_expired_ada", owner_person_id="ada", task_context=expired_ctx)),
                ("task_forged", _task_record_dict(task_id="task_forged", owner_person_id="ada", task_context=forged_ctx)),
            ):
                pjson = canonical_json(rec_doc)
                conn.execute(
                    "INSERT INTO active_task_runtime_records (owner_agent_id, section, record_id, payload_json, payload_digest) VALUES (?, ?, ?, ?, ?)",
                    ("lead_1", "tasks", rec_id, pjson, payload_digest(pjson)),
                )
                conn.execute(
                    "INSERT INTO runtime_task_custody (team_id, task_id, holder_agent_id, holder_named_agent_type, claimed_at) VALUES (?, ?, ?, ?, ?)",
                    (TEAM, rec_id, "lead_1", "TeamArchitect", now_iso),
                )
            outbox_json = canonical_json(outbox_record)
            conn.execute(
                "INSERT INTO active_task_runtime_records (owner_agent_id, section, record_id, payload_json, payload_digest) VALUES (?, ?, ?, ?, ?)",
                ("lead_1", "turn_action_outbox", "act_1", outbox_json, payload_digest(outbox_json)),
            )
            # C26: 0.9 change_requests rows (no token_digest column yet).
            conn.execute(
                "INSERT INTO change_requests (team_id, request_id, person_id, start_position, state, opened_at_utc, closed_at_utc) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (TEAM, "task_context_wait_ada", "ada", 1, RequestState.OPEN.value, now_iso, ""),
            )
            conn.execute(
                "INSERT INTO change_requests (team_id, request_id, person_id, start_position, state, opened_at_utc, closed_at_utc) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (TEAM, "task_context_other_person", "bo", 2, RequestState.OPEN.value, now_iso, ""),
            )
            # Deferred inbox.
            conn.execute(
                "INSERT INTO agent_deferred_messages (owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, messages_json, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("lead_1", "Lead", TEAM, "TeamArchitect", json.dumps([deferred_envelope]), now_iso),
            )
            # Handback.
            conn.execute(
                "INSERT INTO worker_task_handbacks (handback_id, team_id, task_id, worker_agent_id, disposition, status, received_at, updated_at, payload_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("hb_1", TEAM, "task_hb_1", "worker_1", "not_started", "received", now_iso, now_iso, json.dumps(handback_payload)),
            )
            # Conversation task link.
            conn.execute(
                "INSERT INTO conversation_task_links (conversation_id, task_id, turn_index, owner_canonical_user_id, gateway_context_json, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("conv_ada", "task_wait_ada", 1, "ada", json.dumps({"canonical_user_id": "ada", "task_context": wait_ctx}), now_iso, now_iso),
            )
            # Schedules.
            for sid, sname, owner, sdoc, rpermit in (
                ("sched_ada_active", "Daily digest", "ada", _schedule_dict(schedule_id="sched_ada_active", name="Daily digest", owner_id="ada", task_context=sched_ada_ctx), json.dumps(sched_ada_permit_30d)),
                ("sched_bo_expired_ctx", "Weekly check", "bo", _schedule_dict(schedule_id="sched_bo_expired_ctx", name="Weekly check", owner_id="bo", task_context=sched_bo_expired_ctx), None),
                ("sched_ada_permit_only", "Permit only", "ada", _schedule_dict(schedule_id="sched_ada_permit_only", name="Permit only", owner_id="ada", task_context=None), json.dumps(sched_ada_permit_only)),
                ("sched_internal_imp", "internal_improvement:team", "ada", _schedule_dict(schedule_id="sched_internal_imp", name="internal_improvement:team", owner_id="ada", task_context=sched_maint_ctx, management_class="system", system_schedule_kind="internal_improvement"), json.dumps(sched_maint_permit)),
                ("sched_forged", "Forged reminder", "ada", _schedule_dict(schedule_id="sched_forged", name="Forged reminder", owner_id="ada", task_context=sched_forged_ctx), None),
            ):
                conn.execute(
                    "INSERT INTO scheduled_messages (schedule_id, payload_json, schedule_json, schedule_name, next_fire_at, created_at, enabled, claim_team_id, owner_canonical_user_id, run_permit_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (sid, json.dumps({"task_type": "request", "problem_statement": f"Run {sname}"}), json.dumps(sdoc), sname, end_3d.isoformat(), now_iso, 1, TEAM, owner, rpermit),
                )
            conn.commit()

        # Populate gateway_deliveries in gateway_state.db.
        delivery_ctx = gw_signer.sign_context(
            context_id="task_context_delivery_1",
            team_id=TEAM,
            person_id="ada",
            root_task_id="task_wait_ada",
            issued_at=past_issue,
            expires_at=end_3d,
        )
        delivery_envelope = {
            "msg_header": {"message_id": "msg_deliv_1", "from_agent_id": "lead_1", "agent_signature": ""},
            "msg_meta": {"gateway_context": {"canonical_user_id": "ada", "task_context": delivery_ctx}},
            "msg_content": {"message_class": "Task", "task_id": "task_wait_ada", "task_type": "response", "problem_statement": "Done."},
        }
        with sqlite3.connect(str(gateway_db)) as conn:
            conn.execute(
                "INSERT INTO gateway_deliveries (delivery_id, correlation_id, session_key, origin_kind, payload_json, rendered_text, available_after, owner_canonical_user_id, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("deliv_1", "corr_1", "website:ada:chat", "response", json.dumps(delivery_envelope), "Done.", now.isoformat(), "ada", "pending", past_issue.isoformat()),
            )
            conn.commit()

        assert has_legacy_authority_records(config, env=old_env) is True

        identities = _signing_identities(TEAM)
        with caplog.at_level(logging.INFO, logger="instance_upgrades.authority_tokens"):
            result = upgrade_authority_tokens(config, env=old_env, identities=identities, now=now)

        assert result.already_done is False
        assert result.had_legacy_records is True
        # 8 contexts: wait_ctx, outbox_ctx, deferred_ctx, handback_ctx, conv_link wait_ctx,
        # sched_ada_ctx, sched_maint_ctx, delivery_ctx.
        assert result.counts.converted_contexts == 8
        assert result.counts.converted_schedule_runs == 1
        assert result.counts.converted_permits == 3
        assert result.counts.vouched_schedules == 4
        assert result.counts.fresh_permits_issued == 1  # sched_bo_expired_ctx
        assert result.counts.ledger_digests_backfilled == 1
        assert result.counts.expired == 1  # task_expired_ada
        assert result.counts.unverifiable == 2  # task_forged + sched_forged
        assert result.counts.expiry_capped == 1  # 30d permit capped to 7d
        assert result.counts.schedule_names_dropped == 3  # sched_ada_ctx, sched_bo_expired_ctx, sched_maint_ctx
        assert result.notice_stored is True
        assert set(result.removed_keys_still_set) == {"ACCESS_CONTEXT_VERIFY_KEYS", "ACCESS_GATEWAY_SIGNING_KEY"}
        assert authority_tokens_upgrade_done(config) is True
        assert has_legacy_authority_records(config, env=old_env) is False
        assert "event=authority_token_conversion_unverifiable" in caplog.text
        assert "event=authority_token_conversion_expired" in caplog.text
        assert "event=authority_token_conversion_remove_old_keys" in caplog.text
        assert "event=authority_token_conversion_schedule_name_dropped" in caplog.text
        assert "event=authority_tokens_upgraded" in caplog.text

        # Real trust store & verifier for verifying every converted token!
        trust = broker_trust_store()
        installation = identities.gateway.installation
        access_repo = AccessRepository(config.manager_storage_settings)
        verifier = AuthorityTokenVerifier(trust, people=access_repo, installation=installation)
        ada = access_repo.team_person(TEAM, "ada")
        bo = access_repo.team_person(TEAM, "bo")
        assert ada is not None and bo is not None

        # 1. C26: Restore and re-save converted waiting task with NO process verifier bound!
        set_process_verifier(None)
        runtime_repo = create_runtime_state_repository(storage_settings=config.manager_storage_settings)
        rows = runtime_repo.load_task_runtime_by_owner("lead_1")
        assert len(rows) == 1
        snapshot = RuntimeSnapshotV3.model_validate_json(rows[0].runtime_state_json)
        tasks_by_id = {t.task_id: t for t in snapshot.tasks}
        waiting = tasks_by_id["task_wait_ada"]
        assert waiting.meta.gateway_context is not None
        wait_token = waiting.meta.gateway_context.task_context
        assert wait_token is not None
        verified_wait = _verify_real_token(wait_token, trust, now + timedelta(seconds=5))
        assert verified_wait.token.person == ada.person_ref
        assert verified_wait.token.bound_to.request_id == "task_context_wait_ada"
        assert verified_wait.token.bound_to.id == "task_wait_ada"
        assert verified_wait.token.expires_at == format_timestamp(end_3d)

        # Resolve task identity -> waiting task resumes with exact request id and ada's current roles!
        identity = resolve_task_identity(
            verifier=verifier,
            team_id=TEAM,
            task_context=waiting.meta.gateway_context.task_context,
            schedule_run=waiting.meta.gateway_context.schedule_run,
            schedule_runs=None,
            now=now + timedelta(seconds=5),
        )
        assert identity.person_id == "ada"
        assert identity.context_id == "task_context_wait_ada"
        assert set(identity.person_roles) >= {"owner"}

        # Re-saving the snapshot (e.g. completing/resuming on first start before trust store loads)
        # MUST succeed using the C26 backfilled change_requests.token_digest with verifier=None!
        resumed = waiting.model_copy(update={"state": ProgressState.IN_PROGRESS})
        updated_snapshot = snapshot.model_copy(
            update={"tasks": [resumed if t.task_id == "task_wait_ada" else t for t in snapshot.tasks]}
        )
        runtime_repo.save_task_runtime(
            owner_agent_id="lead_1",
            owner_agent_name="Lead",
            team_id=TEAM,
            owner_named_agent_type="TeamArchitect",
            runtime_state_json=updated_snapshot.model_dump_json(),
            expect_existing=True,
        )
        with sqlite3.connect(str(manager_db)) as conn:
            bo_digest = conn.execute(
                "SELECT token_digest FROM change_requests WHERE team_id = ? AND request_id = ?",
                (TEAM, "task_context_other_person"),
            ).fetchone()[0]
        assert bo_digest == "", "unrelated person's change_requests row must not be touched"

        # Expired and forged tasks were preserved with task_context cleared to None.
        assert tasks_by_id["task_expired_ada"].meta.gateway_context.task_context is None
        assert tasks_by_id["task_forged"].meta.gateway_context.task_context is None

        # Scheduled run task kept its schedule_run_abc123 id with a valid protocol 1 permit.
        sched_run = tasks_by_id["task_sched_run"].meta.gateway_context.schedule_run
        assert sched_run is not None
        assert sched_run.context_id == "schedule_run_abc123"
        _verify_real_token(sched_run.permit, trust, now + timedelta(seconds=5))

        # 2. C05: Converted deferred message with attachments passes sent_files_access!
        with sqlite3.connect(str(manager_db)) as conn:
            deferred_raw = json.loads(
                conn.execute("SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = 'lead_1'").fetchone()[0]
            )
        deferred_env = MessageEnvelope.model_validate(deferred_raw[0])
        assert deferred_env.msg_meta.gateway_context is not None
        deferred_identity = resolve_task_identity(
            verifier=verifier,
            team_id=TEAM,
            task_context=deferred_env.msg_meta.gateway_context.task_context,
            schedule_run=deferred_env.msg_meta.gateway_context.schedule_run,
            schedule_runs=None,
            now=now + timedelta(seconds=5),
        )
        assert deferred_identity.context_id == file_ctx_id
        file_decision = sent_files_access(
            person_id="ada",
            task_id="task_deferred_1",
            conversation_id="conv_files",
            sender=deferred_identity,
            message_context_id=file_ctx_id,
            message_conversation_id="conv_files",
        )
        assert file_decision.allowed is True, file_decision

        # 3. Handback carries a verified token (stage-4 gateway_work upgrade strips legacy message_class).
        with sqlite3.connect(str(manager_db)) as conn:
            hb_raw = conn.execute("SELECT payload_json FROM worker_task_handbacks WHERE handback_id = 'hb_1'").fetchone()[0]
        hb_doc = json.loads(hb_raw)
        hb_doc.pop("message_class", None)
        hb = decode_worker_handback_record(json.dumps(hb_doc))
        assert hb.handed_back.meta.gateway_context is not None
        hb_identity = resolve_task_identity(
            verifier=verifier,
            team_id=TEAM,
            task_context=hb.handed_back.meta.gateway_context.task_context,
            schedule_run=hb.handed_back.meta.gateway_context.schedule_run,
            schedule_runs=None,
            now=now + timedelta(seconds=5),
        )
        assert hb_identity.person_id == "bo" and hb_identity.context_id == "task_context_handback_1"

        # 4. Gateway delivery validates against MessageEnvelope and carries a verified token.
        with sqlite3.connect(str(gateway_db)) as conn:
            deliv_raw = conn.execute("SELECT payload_json FROM gateway_deliveries WHERE delivery_id = 'deliv_1'").fetchone()[0]
        deliv_env = MessageEnvelope.model_validate_json(deliv_raw)
        assert deliv_env.msg_meta.gateway_context is not None
        deliv_identity = resolve_task_identity(
            verifier=verifier,
            team_id=TEAM,
            task_context=deliv_env.msg_meta.gateway_context.task_context,
            schedule_run=deliv_env.msg_meta.gateway_context.schedule_run,
            schedule_runs=None,
            now=now + timedelta(seconds=5),
        )
        assert deliv_identity.person_id == "ada" and deliv_identity.context_id == "task_context_delivery_1"

        # 4b. Outbox record and conversation_task_links row both converted to valid gateway tokens (EA-7).
        with sqlite3.connect(str(manager_db)) as conn:
            outbox_after = json.loads(
                conn.execute(
                    "SELECT payload_json FROM active_task_runtime_records WHERE owner_agent_id = 'lead_1' AND section = 'turn_action_outbox' AND record_id = 'act_1'"
                ).fetchone()[0]
            )
            link_after = json.loads(
                conn.execute(
                    "SELECT gateway_context_json FROM conversation_task_links WHERE conversation_id = 'conv_ada' AND task_id = 'task_wait_ada'"
                ).fetchone()[0]
            )
        outbox_identity = resolve_task_identity(
            verifier=verifier,
            team_id=TEAM,
            task_context=outbox_after["payload_json"]["gateway_context"]["task_context"],
            schedule_run=None,
            schedule_runs=None,
            now=now + timedelta(seconds=5),
        )
        assert outbox_identity.person_id == "ada" and outbox_identity.context_id == "task_context_outbox_1"
        link_identity = resolve_task_identity(
            verifier=verifier,
            team_id=TEAM,
            task_context=link_after["task_context"],
            schedule_run=None,
            schedule_runs=None,
            now=now + timedelta(seconds=5),
        )
        assert link_identity.person_id == "ada" and link_identity.context_id == "task_context_wait_ada"

        # 5. Schedules: vouched marks, permits, expiry capping, system-work owner permit, forged schedule preserved.
        with sqlite3.connect(str(manager_db)) as conn:
            sched_rows = {
                r[0]: r[1:]
                for r in conn.execute(
                    "SELECT schedule_id, owner_vouched, run_permit_json, owner_permit_json, schedule_json FROM scheduled_messages"
                ).fetchall()
            }
        # sched_ada_active: vouched, 30d permit capped to 7d.
        vouched, rp_json, _op_json, s_json = sched_rows["sched_ada_active"]
        assert vouched == 1 and rp_json is not None
        ScheduledMessage.model_validate_json(s_json)
        ada_permit = _verify_real_token(rp_json, trust, now + timedelta(seconds=5))
        assert ada_permit.token.person == ada.person_ref
        assert ada_permit.token.expires_at == format_timestamp(now + timedelta(seconds=AUTHORITY_TOKEN_MAX_SECONDS))

        # sched_bo_expired_ctx: expired saved gateway context still vouches + gets fresh permit.
        vouched, rp_json, _op_json, s_json = sched_rows["sched_bo_expired_ctx"]
        assert vouched == 1 and rp_json is not None
        parsed_bo_sched = ScheduledMessage.model_validate_json(s_json)
        assert parsed_bo_sched.payload_meta.gateway_context.task_context is None
        bo_permit = _verify_real_token(rp_json, trust, now + timedelta(seconds=5))
        assert bo_permit.token.person == bo.person_ref

        # sched_ada_permit_only: vouched by permit, keeps exact 3d expiry.
        vouched, rp_json, _op_json, _s_json = sched_rows["sched_ada_permit_only"]
        assert vouched == 1 and rp_json is not None
        po_permit = _verify_real_token(rp_json, trust, now + timedelta(seconds=5))
        assert po_permit.token.expires_at == format_timestamp(end_3d)

        # sched_internal_imp: vouched, system-work run_permit (no person) + admin owner_permit.
        vouched, rp_json, op_json, _s_json = sched_rows["sched_internal_imp"]
        assert vouched == 1 and rp_json is not None and op_json is not None
        maint_rp = _verify_real_token(rp_json, trust, now + timedelta(seconds=5))
        maint_op = _verify_real_token(op_json, trust, now + timedelta(seconds=5))
        assert maint_rp.token.schedule_id == "sched_internal_imp"
        assert maint_op.token.person == ada.person_ref
        assert maint_op.token.bound_to.id == "schedule_owner_permit:sched_internal_imp"

        # sched_forged: row preserved intact, unvouched, cleared.
        vouched, rp_json, op_json, s_json = sched_rows["sched_forged"]
        assert vouched == 0 and rp_json is None and op_json is None
        parsed_forged = ScheduledMessage.model_validate_json(s_json)
        assert parsed_forged.schedule_name == "Forged reminder"
        assert parsed_forged.payload_meta.gateway_context.task_context is None

        # 6. Admin Inbox notice reports BOTH unverifiable and expired categories clearly (visible to admin, not member).
        admin_notices = [
            n for n, _read in access_repo.notices_for(TEAM, person_id="ada", roles=("owner", PERSON_ROLE_ADMIN))
            if n.kind is AccessNoticeKind.AUTHORITY_TOKEN_UPGRADE
        ]
        member_notices = [
            n for n, _read in access_repo.notices_for(TEAM, person_id="bo", roles=("member",))
            if n.kind is AccessNoticeKind.AUTHORITY_TOKEN_UPGRADE
        ]
        assert len(admin_notices) == 1
        assert member_notices == []
        notice = admin_notices[0]
        assert notice.recipient_roles == (PERSON_ROLE_ADMIN,)
        assert "Unverifiable records (2)" in notice.summary
        assert "sched_forged" in notice.summary and "Forged reminder" in notice.summary
        assert "task_forged" in notice.summary
        assert "Expired, not converted (1)" in notice.summary
        assert "task_expired_ada" in notice.summary

        # 7. Second start is a complete no-op and changes nothing.
        with sqlite3.connect(str(manager_db)) as conn:
            before_scheds = conn.execute("SELECT schedule_id, owner_vouched, run_permit_json, schedule_json FROM scheduled_messages ORDER BY schedule_id").fetchall()
        second = upgrade_authority_tokens(config, env={}, identities=identities, now=now + timedelta(minutes=5))
        assert second.already_done is True
        with sqlite3.connect(str(manager_db)) as conn:
            after_scheds = conn.execute("SELECT schedule_id, owner_vouched, run_permit_json, schedule_json FROM scheduled_messages ORDER BY schedule_id").fetchall()
        assert after_scheds == before_scheds
    finally:
        set_process_verifier(None)
        forget_task_context_keys()


def test_09_gateway_contexts_with_schedule_id_and_scheduler_saved_contexts(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """F1 (DI1, FA-6, C-1): 0.9 gateway saved contexts naming their own schedule vouch and keep
    their permit; gateway contexts naming a schedule elsewhere convert to gateway root-task tokens
    with schedule_id dropped (never scheduler-signed); a saved context naming another schedule
    does not vouch and is reported; a verified scheduler-issued saved context becomes unvouched
    with no issue and no permit clearing."""

    forget_task_context_keys()
    try:
        config = _make_config(tmp_path)
        manager_db = Path(config.manager_storage_settings.sqlite_path or "")
        gateway_db = Path(config.state_storage_settings.sqlite_path or "")
        _init_09_sqlite(manager_db)
        _init_09_sqlite(gateway_db)

        gw_signer = _Legacy09Signer("gateway", "gateway-f1")
        sched_signer = _Legacy09Signer("scheduler", "scheduler-f1")
        old_env = {"ACCESS_CONTEXT_VERIFY_KEYS": json.dumps([gw_signer.verify_entry, sched_signer.verify_entry])}

        now = datetime.now(timezone.utc).replace(microsecond=0)
        past = now - timedelta(hours=2)
        end_3d = now + timedelta(days=3)

        # 1. 0.9 gateway-created schedule: saved context names its own schedule_id.
        own_ctx = gw_signer.sign_context(
            context_id="task_context_own",
            team_id=TEAM,
            person_id="ada",
            schedule_id="sched_own",
            issued_at=past,
            expires_at=end_3d,
        )
        own_permit = sched_signer.sign_permit(
            permit_id="permit_own",
            team_id=TEAM,
            schedule_id="sched_own",
            person_id="ada",
            issued_at=past,
            expires_at=end_3d,
        )
        # 2. Saved gateway context naming a DIFFERENT schedule -> must NOT vouch, reported unverifiable.
        other_sched_ctx = gw_signer.sign_context(
            context_id="task_context_other",
            team_id=TEAM,
            person_id="ada",
            schedule_id="sched_someone_else",
            issued_at=past,
            expires_at=end_3d,
        )
        other_permit = sched_signer.sign_permit(
            permit_id="permit_other",
            team_id=TEAM,
            schedule_id="sched_wrong_name",
            person_id="ada",
            issued_at=past,
            expires_at=end_3d,
        )
        # 3. Verified scheduler-issued saved schedule context (FA-6) -> owner_vouched=0, NO issue, no permit cleared.
        sched_issued_ctx = sched_signer.sign_context(
            context_id="task_context_from_run",
            team_id=TEAM,
            person_id="ada",
            schedule_id="sched_parent",
            issued_at=past,
            expires_at=end_3d,
        )
        # 4. Gateway context naming a schedule inside payload_json and gateway_deliveries (C-1 guard):
        #    must convert as gateway-issued with schedule_id dropped, never scheduler-signed.
        payload_gw_ctx = gw_signer.sign_context(
            context_id="task_context_payload_gw",
            team_id=TEAM,
            person_id="ada",
            root_task_id="task_payload_1",
            schedule_id="sched_own",
            issued_at=past,
            expires_at=end_3d,
        )
        deliv_gw_ctx = gw_signer.sign_context(
            context_id="task_context_deliv_gw",
            team_id=TEAM,
            person_id="ada",
            root_task_id="task_deliv_1",
            schedule_id="sched_own",
            issued_at=past,
            expires_at=end_3d,
        )

        with sqlite3.connect(str(manager_db)) as conn:
            iso = past.isoformat()
            conn.execute(
                "INSERT INTO access_people (team_id, person_id, payload_json, changed_at) VALUES (?, ?, ?, ?)",
                (TEAM, "ada", _legacy_person_row(TEAM, "ada", ["owner"], "active", iso), iso),
            )
            conn.execute(
                "INSERT INTO scheduled_messages (schedule_id, payload_json, schedule_json, schedule_name, next_fire_at, created_at, enabled, claim_team_id, owner_canonical_user_id, run_permit_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "sched_own",
                    json.dumps({"gateway_context": {"canonical_user_id": "ada", "task_context": payload_gw_ctx}}),
                    json.dumps(_schedule_dict(schedule_id="sched_own", name="Own", owner_id="ada", task_context=own_ctx)),
                    "Own",
                    end_3d.isoformat(),
                    iso,
                    1,
                    TEAM,
                    "ada",
                    json.dumps(own_permit),
                ),
            )
            conn.execute(
                "INSERT INTO scheduled_messages (schedule_id, payload_json, schedule_json, schedule_name, next_fire_at, created_at, enabled, claim_team_id, owner_canonical_user_id, run_permit_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "sched_wrong_name",
                    "{}",
                    json.dumps(_schedule_dict(schedule_id="sched_wrong_name", name="Wrong", owner_id="ada", task_context=other_sched_ctx)),
                    "Wrong",
                    end_3d.isoformat(),
                    iso,
                    1,
                    TEAM,
                    "ada",
                    json.dumps(other_permit),
                ),
            )
            conn.execute(
                "INSERT INTO scheduled_messages (schedule_id, payload_json, schedule_json, schedule_name, next_fire_at, created_at, enabled, claim_team_id, owner_canonical_user_id, run_permit_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "sched_child",
                    "{}",
                    json.dumps(_schedule_dict(schedule_id="sched_child", name="Child", owner_id="ada", task_context=sched_issued_ctx)),
                    "Child",
                    end_3d.isoformat(),
                    iso,
                    1,
                    TEAM,
                    "ada",
                    None,
                ),
            )
            conn.commit()

        deliv_env = {
            "msg_header": {"message_id": "msg_f1", "from_agent_id": "lead_1", "agent_signature": ""},
            "msg_meta": {"gateway_context": {"canonical_user_id": "ada", "task_context": deliv_gw_ctx}},
            "msg_content": {"message_class": "Task", "task_id": "task_deliv_1", "task_type": "response", "problem_statement": "Ok."},
        }
        with sqlite3.connect(str(gateway_db)) as conn:
            conn.execute(
                "INSERT INTO gateway_deliveries (delivery_id, correlation_id, session_key, origin_kind, payload_json, rendered_text, available_after, owner_canonical_user_id, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("deliv_f1", "corr_f1", "website:ada:chat", "response", json.dumps(deliv_env), "Ok.", now.isoformat(), "ada", "pending", past.isoformat()),
            )
            conn.commit()

        identities = _signing_identities(TEAM)
        with caplog.at_level(logging.INFO, logger="instance_upgrades.authority_tokens"):
            result = upgrade_authority_tokens(config, env=old_env, identities=identities, now=now)

        # Only sched_wrong_name is an issue; sched_own and sched_child produce zero issues.
        assert [(i.category, i.record_id) for i in result.issues] == [("unverifiable", "sched_wrong_name")]
        assert "names another schedule" in result.issues[0].reason
        assert result.counts.schedule_names_dropped == 3  # own_ctx, payload_gw_ctx, deliv_gw_ctx
        assert "event=authority_token_conversion_schedule_name_dropped" in caplog.text

        trust = broker_trust_store()
        access_repo = AccessRepository(config.manager_storage_settings)
        verifier = AuthorityTokenVerifier(trust, people=access_repo, installation=identities.gateway.installation)

        with sqlite3.connect(str(manager_db)) as conn:
            rows = {
                r[0]: r[1:]
                for r in conn.execute(
                    "SELECT schedule_id, owner_vouched, run_permit_json, schedule_json, payload_json FROM scheduled_messages"
                ).fetchall()
            }

        # sched_own: vouched, permit preserved, saved token is gateway-signed with no schedule_id.
        own_vouched, own_rp, own_sjson, own_pjson = rows["sched_own"]
        assert own_vouched == 1 and own_rp is not None
        own_sched = ScheduledMessage.model_validate_json(own_sjson)
        assert own_sched.payload_meta.gateway_context.task_context is not None
        own_tok = verifier.verify_root_task(
            own_sched.payload_meta.gateway_context.task_context,
            team_id=TEAM,
            require_issuer="gateway",
            now=now + timedelta(seconds=5),
        )
        assert own_tok.person_id == "ada" and own_tok.schedule_id is None
        # payload_json gateway context: converted as gateway-issued with schedule_id=None (no C-1 widening).
        payload_tok = verifier.verify_root_task(
            json.loads(own_pjson)["gateway_context"]["task_context"],
            team_id=TEAM,
            require_issuer="gateway",
            now=now + timedelta(seconds=5),
        )
        assert payload_tok.person_id == "ada" and payload_tok.schedule_id is None
        assert payload_tok.request_id == "task_context_payload_gw"

        # gateway_deliveries gateway context: converted as gateway-issued with schedule_id=None.
        with sqlite3.connect(str(gateway_db)) as conn:
            deliv_after = MessageEnvelope.model_validate_json(
                conn.execute("SELECT payload_json FROM gateway_deliveries WHERE delivery_id = 'deliv_f1'").fetchone()[0]
            )
        deliv_tok = verifier.verify_root_task(
            deliv_after.msg_meta.gateway_context.task_context,
            team_id=TEAM,
            require_issuer="gateway",
            now=now + timedelta(seconds=5),
        )
        assert deliv_tok.person_id == "ada" and deliv_tok.schedule_id is None
        assert deliv_tok.request_id == "task_context_deliv_gw"

        # sched_wrong_name: unvouched, cleared.
        wrong_vouched, wrong_rp, wrong_sjson, _ = rows["sched_wrong_name"]
        assert wrong_vouched == 0 and wrong_rp is None
        assert ScheduledMessage.model_validate_json(wrong_sjson).payload_meta.gateway_context.task_context is None

        # sched_child (FA-6): unvouched, context cleared, no issue.
        child_vouched, child_rp, child_sjson, _ = rows["sched_child"]
        assert child_vouched == 0 and child_rp is None
        assert ScheduledMessage.model_validate_json(child_sjson).payload_meta.gateway_context.task_context is None
    finally:
        forget_task_context_keys()


def test_09_scheduled_run_problems_converted_keeping_original_start_time(tmp_path: Path) -> None:
    """F6 (DI2): 0.9 scheduled_run_problems rows (failed_json and recovered_json, even when already
    expired) are detected, converted, kept readable by ScheduledRunProblems.problems(), and preserve
    their original run start time in reported_schedule_run()."""

    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from storage.scheduled_run_problems import ScheduledRunProblems, ScheduledRunRecordV1

    forget_task_context_keys()
    try:
        config = _make_config(tmp_path)
        manager_db = Path(config.manager_storage_settings.sqlite_path or "")
        _init_09_sqlite(manager_db)

        sched_signer = _Legacy09Signer("scheduler", "scheduler-f6")
        old_env = {"ACCESS_CONTEXT_VERIFY_KEYS": json.dumps([sched_signer.verify_entry])}

        now = datetime.now(timezone.utc).replace(microsecond=0)
        failed_started = now - timedelta(days=4)
        failed_ended = failed_started + timedelta(minutes=2)
        recovered_started = now - timedelta(days=2)
        recovered_ended = recovered_started + timedelta(minutes=1)

        # Already-expired 0.9 scheduler-issued task_context in failed_json.
        failed_ctx = sched_signer.sign_context(
            context_id="task_context_failed_run",
            team_id=TEAM,
            person_id="ada",
            schedule_id="sched_daily",
            issued_at=failed_started,
            expires_at=failed_started + timedelta(days=1),
        )
        # Already-expired 0.9 schedule_run in recovered_json.
        recovered_permit = sched_signer.sign_permit(
            permit_id="permit_recovered",
            team_id=TEAM,
            schedule_id="sched_daily",
            person_id="ada",
            issued_at=recovered_started - timedelta(days=1),
            expires_at=recovered_started + timedelta(hours=12),
        )
        recovered_run = {
            "permit": recovered_permit,
            "context_id": "schedule_run_rec123",
            "conversation_id": None,
            "started_at_utc": recovered_started.isoformat(),
        }

        def _raw_problem_doc(task_id: str, ended: datetime, *, tc: Any = None, sr: Any = None) -> str:
            rec = ScheduledRunRecordV1(
                task_id=task_id,
                agent_id="lead_1",
                header=MessageHeader(message_id=f"m_{task_id}", timestamp=ended.isoformat()),
                meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id="ada", scheduled_job_id="sched_daily")),
                ended_at_utc=ended,
                schedule_name="Daily digest",
            )
            doc = json.loads(rec.model_dump_json())
            doc["meta"]["gateway_context"]["task_context"] = tc
            doc["meta"]["gateway_context"]["schedule_run"] = sr
            return json.dumps(doc)

        forged_ctx = dict(failed_ctx, signature=_b64(b"f" * 64))

        with sqlite3.connect(str(manager_db)) as conn:
            iso = now.isoformat()
            conn.execute(
                "INSERT INTO access_people (team_id, person_id, payload_json, changed_at) VALUES (?, ?, ?, ?)",
                (TEAM, "ada", _legacy_person_row(TEAM, "ada", ["owner"], "active", iso), iso),
            )
            conn.execute(
                "INSERT INTO scheduled_run_problems (team_id, schedule_id, failed_task_id, failed_json, recovered_json) VALUES (?, ?, ?, ?, ?)",
                (
                    TEAM,
                    "sched_daily",
                    "task_fail_1",
                    _raw_problem_doc("task_fail_1", failed_ended, tc=failed_ctx),
                    _raw_problem_doc("task_rec_1", recovered_ended, sr=recovered_run),
                ),
            )
            conn.execute(
                "INSERT INTO scheduled_run_problems (team_id, schedule_id, failed_task_id, failed_json, recovered_json) VALUES (?, ?, ?, ?, ?)",
                (
                    TEAM,
                    "sched_bad",
                    "task_bad_1",
                    _raw_problem_doc("task_bad_1", failed_ended, tc=forged_ctx),
                    None,
                ),
            )
            conn.commit()

        assert has_legacy_authority_records(config, env=old_env) is True
        identities = _signing_identities(TEAM)
        result = upgrade_authority_tokens(config, env=old_env, identities=identities, now=now)
        assert result.had_legacy_records is True
        assert has_legacy_authority_records(config, env=old_env) is False
        assert [(i.category, i.table, i.record_id) for i in result.issues] == [
            ("unverifiable", "scheduled_run_problems", "sched_bad:failed_json")
        ]

        # problems() must read both rows without deleting them on ValidationError.
        problems_store = ScheduledRunProblems(config.manager_storage_settings)
        loaded = {p.schedule_id: p for p in problems_store.problems(TEAM)}
        assert set(loaded) == {"sched_daily", "sched_bad"}

        trust = broker_trust_store()
        access_repo = AccessRepository(config.manager_storage_settings)
        verifier = AuthorityTokenVerifier(trust, people=access_repo, installation=identities.gateway.installation)

        daily = loaded["sched_daily"]
        assert daily.recovered is not None
        # Both failed and recovered verify even after their 1-second historical permit expires,
        # and report the EXACT original start times (not conversion time!).
        rep_failed = reported_schedule_run(
            verifier=verifier,
            team_id=TEAM,
            task_context=daily.failed.meta.gateway_context.task_context,
            schedule_run=daily.failed.meta.gateway_context.schedule_run,
        )
        assert rep_failed is not None
        assert rep_failed.schedule_id == "sched_daily"
        assert rep_failed.person_id == "ada"
        assert rep_failed.started_at_utc == failed_started

        rep_recovered = reported_schedule_run(
            verifier=verifier,
            team_id=TEAM,
            task_context=daily.recovered.meta.gateway_context.task_context,
            schedule_run=daily.recovered.meta.gateway_context.schedule_run,
        )
        assert rep_recovered is not None
        assert rep_recovered.schedule_id == "sched_daily"
        assert rep_recovered.person_id == "ada"
        assert rep_recovered.started_at_utc == recovered_started

        # Forged row was preserved with its identity cleared.
        assert loaded["sched_bad"].failed.meta.gateway_context.task_context is None
        assert loaded["sched_bad"].failed.meta.gateway_context.schedule_run is None
    finally:
        forget_task_context_keys()


def test_09_nested_json_strings_in_held_rows_and_retired_runtime(tmp_path: Path) -> None:
    """F7 (DI3, EA-1): legacy contexts stored inside JSON strings in person_held_rows
    (via PersonDepartureRepository.hold_person_records) and retired_task_runtime.records_json
    are detected by has_legacy_authority_records and converted cleanly."""

    from storage.person_departure_repository import PersonDepartureRepository

    forget_task_context_keys()
    try:
        config = _make_config(tmp_path)
        manager_db = Path(config.manager_storage_settings.sqlite_path or "")
        _init_09_sqlite(manager_db)

        gw_signer = _Legacy09Signer("gateway", "gateway-f7")
        old_env = {"ACCESS_CONTEXT_VERIFY_KEYS": json.dumps([gw_signer.verify_entry])}
        now = datetime.now(timezone.utc).replace(microsecond=0)
        past = now - timedelta(hours=1)
        end_3d = now + timedelta(days=3)

        held_ctx = gw_signer.sign_context(
            context_id="task_context_held",
            team_id=TEAM,
            person_id="cy",
            root_task_id="task_held",
            issued_at=past,
            expires_at=end_3d,
        )
        retired_ctx = gw_signer.sign_context(
            context_id="task_context_retired",
            team_id=TEAM,
            person_id="cy",
            root_task_id="task_ret",
            issued_at=past,
            expires_at=end_3d,
        )
        pjson = canonical_json(_task_record_dict(task_id="task_ret", owner_person_id="cy", task_context=retired_ctx))
        retired_records = [
            {
                "owner_agent_id": "lead_1",
                "section": "tasks",
                "record_id": "task_ret",
                "payload_json": pjson,
                "payload_digest": payload_digest(pjson),
            }
        ]
        retired_header = canonical_json(
            {"layout_version": 1, "task_order": ["task_ret"], "header": {"schema_version": 3, "task_queue": []}}
        )

        with sqlite3.connect(str(manager_db)) as conn:
            iso = past.isoformat()
            conn.execute(
                "INSERT INTO access_people (team_id, person_id, payload_json, changed_at) VALUES (?, ?, ?, ?)",
                (TEAM, "cy", _legacy_person_row(TEAM, "cy", ["member"], "active", iso), iso),
            )
            conn.execute(
                "INSERT INTO conversation_task_links (conversation_id, task_id, turn_index, owner_canonical_user_id, gateway_context_json, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                ("conv_cy", "task_held", 1, "cy", json.dumps({"canonical_user_id": "cy", "task_context": held_ctx}), iso, iso),
            )
            conn.execute(
                "INSERT INTO retired_task_runtime (archive_id, owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, runtime_state_json, updated_at, records_json, retired_at, reason) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("runtime_retirement_f7", "lead_1", "Lead", TEAM, "TeamArchitect", retired_header, iso, json.dumps(retired_records), iso, "test"),
            )
            conn.commit()

        # Move conversation_task_links into person_held_rows using the real departure repository.
        dep_repo = PersonDepartureRepository(config.manager_storage_settings)
        assert dep_repo.hold_person_records(TEAM, "cy", at=now) == 1

        assert has_legacy_authority_records(config, env=old_env) is True
        identities = _signing_identities(TEAM)
        result = upgrade_authority_tokens(config, env=old_env, identities=identities, now=now)
        assert result.had_legacy_records is True
        assert result.counts.converted_contexts == 2
        assert result.issues == ()
        assert has_legacy_authority_records(config, env=old_env) is False

        trust = broker_trust_store()
        access_repo = AccessRepository(config.manager_storage_settings)
        verifier = AuthorityTokenVerifier(trust, people=access_repo, installation=identities.gateway.installation)

        # Restoring the held person's records yields a valid protocol 1 gateway token.
        assert dep_repo.restore_person_records(TEAM, "cy") == 1
        with sqlite3.connect(str(manager_db)) as conn:
            restored_gw = json.loads(
                conn.execute(
                    "SELECT gateway_context_json FROM conversation_task_links WHERE conversation_id = 'conv_cy' AND task_id = 'task_held'"
                ).fetchone()[0]
            )
            retired_after = json.loads(
                conn.execute("SELECT records_json FROM retired_task_runtime WHERE archive_id = 'runtime_retirement_f7'").fetchone()[0]
            )

        held_identity = resolve_task_identity(
            verifier=verifier,
            team_id=TEAM,
            task_context=restored_gw["task_context"],
            schedule_run=None,
            schedule_runs=None,
            now=now + timedelta(seconds=5),
        )
        assert held_identity.person_id == "cy" and held_identity.context_id == "task_context_held"

        retired_entry = retired_after[0]
        assert retired_entry["payload_digest"] == payload_digest(retired_entry["payload_json"])
        retired_rec = TaskSnapshotRecord.model_validate_json(retired_entry["payload_json"])
        retired_identity = resolve_task_identity(
            verifier=verifier,
            team_id=TEAM,
            task_context=retired_rec.meta.gateway_context.task_context,
            schedule_run=None,
            schedule_runs=None,
            now=now + timedelta(seconds=5),
        )
        assert retired_identity.person_id == "cy" and retired_identity.context_id == "task_context_retired"
    finally:
        forget_task_context_keys()


def test_09_system_work_classification_uses_effective_kind(tmp_path: Path) -> None:
    """F8 (G3): system-work classification uses is_system_work_kind(effective_system_schedule_kind):
    after_action_report_review is person-scoped (gets a person run permit and regular run identity,
    no owner permit), while knowledge_curation_team is system work (gets a no-person run permit
    and admin owner permit)."""

    forget_task_context_keys()
    try:
        config = _make_config(tmp_path)
        manager_db = Path(config.manager_storage_settings.sqlite_path or "")
        _init_09_sqlite(manager_db)

        gw_signer = _Legacy09Signer("gateway", "gateway-f8")
        sched_signer = _Legacy09Signer("scheduler", "scheduler-f8")
        old_env = {"ACCESS_CONTEXT_VERIFY_KEYS": json.dumps([gw_signer.verify_entry, sched_signer.verify_entry])}

        now = datetime.now(timezone.utc).replace(microsecond=0)
        past = now - timedelta(hours=2)
        end_3d = now + timedelta(days=3)
        expired_end = now - timedelta(hours=1)

        aar_ctx = gw_signer.sign_context(
            context_id="task_context_aar",
            team_id=TEAM,
            person_id="ada",
            schedule_id="sched_aar",
            issued_at=past,
            expires_at=end_3d,
        )
        aar_waiting_permit = sched_signer.sign_permit(
            permit_id="permit_aar_wait",
            team_id=TEAM,
            schedule_id="sched_aar",
            person_id="ada",
            issued_at=past,
            expires_at=end_3d,
        )
        aar_waiting_run = {
            "permit": aar_waiting_permit,
            "context_id": "schedule_run_aar1",
            "conversation_id": None,
            "started_at_utc": past.isoformat(),
        }

        cur_ctx = gw_signer.sign_context(
            context_id="task_context_cur",
            team_id=TEAM,
            person_id="ada",
            schedule_id="sched_cur_team",
            issued_at=past,
            expires_at=end_3d,
        )
        cur_expired_permit = sched_signer.sign_permit(
            permit_id="permit_cur_exp",
            team_id=TEAM,
            schedule_id="sched_cur_team",
            person_id=None,
            issued_at=now - timedelta(days=10),
            expires_at=expired_end,
        )
        cur_no_ctx_expired_permit = sched_signer.sign_permit(
            permit_id="permit_cur_noctx",
            team_id=TEAM,
            schedule_id="sched_cur_team_noctx",
            person_id=None,
            issued_at=now - timedelta(days=10),
            expires_at=expired_end,
        )

        with sqlite3.connect(str(manager_db)) as conn:
            iso = past.isoformat()
            conn.execute(
                "INSERT INTO access_people (team_id, person_id, payload_json, changed_at) VALUES (?, ?, ?, ?)",
                (TEAM, "ada", _legacy_person_row(TEAM, "ada", ["owner"], "active", iso), iso),
            )
            header = canonical_json(
                {"layout_version": 1, "task_order": ["task_aar_wait"], "header": {"schema_version": 3, "task_queue": []}}
            )
            conn.execute(
                "INSERT INTO active_task_runtime (owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, runtime_state_json, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ("lead_1", "Lead", TEAM, "TeamArchitect", header, iso),
            )
            aar_pjson = canonical_json(
                _task_record_dict(task_id="task_aar_wait", owner_person_id="ada", schedule_run=aar_waiting_run)
            )
            conn.execute(
                "INSERT INTO active_task_runtime_records (owner_agent_id, section, record_id, payload_json, payload_digest) VALUES (?, ?, ?, ?, ?)",
                ("lead_1", "tasks", "task_aar_wait", aar_pjson, payload_digest(aar_pjson)),
            )
            for sid, name, kind, ctx_val, permit_val in (
                ("sched_aar", "after_action_report_batch_review:ada", "after_action_report_review", aar_ctx, None),
                ("sched_cur_team", "knowledge_curation:team:inst", "knowledge_curation_team", cur_ctx, json.dumps(cur_expired_permit)),
                ("sched_cur_team_noctx", "knowledge_curation:team:inst2", "knowledge_curation_team", None, json.dumps(cur_no_ctx_expired_permit)),
            ):
                conn.execute(
                    "INSERT INTO scheduled_messages (schedule_id, payload_json, schedule_json, schedule_name, next_fire_at, created_at, enabled, claim_team_id, owner_canonical_user_id, run_permit_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        sid,
                        "{}",
                        json.dumps(
                            _schedule_dict(
                                schedule_id=sid,
                                name=name,
                                owner_id="ada",
                                task_context=ctx_val,
                                management_class="system",
                                system_schedule_kind=kind,
                            )
                        ),
                        name,
                        end_3d.isoformat(),
                        iso,
                        1,
                        TEAM,
                        "ada",
                        permit_val,
                    ),
                )
            conn.commit()

        identities = _signing_identities(TEAM)
        result = upgrade_authority_tokens(config, env=old_env, identities=identities, now=now)
        assert result.issues == ()

        trust = broker_trust_store()
        access_repo = AccessRepository(config.manager_storage_settings)
        ada = access_repo.team_person(TEAM, "ada")
        assert ada is not None

        with sqlite3.connect(str(manager_db)) as conn:
            rows = {
                r[0]: r[1:]
                for r in conn.execute(
                    "SELECT schedule_id, owner_vouched, run_permit_owner, run_permit_json, owner_permit_json FROM scheduled_messages"
                ).fetchall()
            }
            aar_task_raw = conn.execute(
                "SELECT payload_json FROM active_task_runtime_records WHERE record_id = 'task_aar_wait'"
            ).fetchone()[0]

        # after_action_report_review: person-scoped -> person run permit, NO owner_permit_json!
        aar_vouched, aar_rpo, aar_rp, aar_op = rows["sched_aar"]
        assert aar_vouched == 1
        assert aar_rpo == "ada"
        assert aar_op is None
        assert aar_rp is not None
        aar_tok = _verify_real_token(aar_rp, trust, now + timedelta(seconds=5))
        assert aar_tok.token.person == ada.person_ref
        assert aar_tok.token.bound_to.id == "schedule_permit:sched_aar"

        # Waiting AAR run must keep regular schedule_permit binding (NOT schedule_owner_permit).
        aar_rec = TaskSnapshotRecord.model_validate_json(aar_task_raw)
        assert aar_rec.meta.gateway_context.schedule_run is not None
        assert aar_rec.meta.gateway_context.schedule_run.permit.bound_to.id == "schedule_permit:sched_aar"

        # knowledge_curation_team: system work -> no-person run permit + admin owner_permit_json!
        cur_vouched, cur_rpo, cur_rp, cur_op = rows["sched_cur_team"]
        assert cur_vouched == 1
        assert cur_rpo is None
        assert cur_rp is not None and cur_op is not None
        cur_rp_tok = _verify_real_token(cur_rp, trust, now + timedelta(seconds=5))
        cur_op_tok = _verify_real_token(cur_op, trust, now + timedelta(seconds=5))
        assert cur_rp_tok.token.bound_to.id == "schedule_permit:sched_cur_team"
        assert cur_op_tok.token.bound_to.id == "schedule_owner_permit:sched_cur_team"
        assert cur_op_tok.token.person == ada.person_ref

        # knowledge_curation_team with expired permit and no saved context -> still gets fresh system-work permit.
        cur2_vouched, cur2_rpo, cur2_rp, cur2_op = rows["sched_cur_team_noctx"]
        assert cur2_vouched == 0 and cur2_rpo is None and cur2_op is None and cur2_rp is not None
        cur2_tok = _verify_real_token(cur2_rp, trust, now + timedelta(seconds=5))
        assert cur2_tok.token.bound_to.id == "schedule_permit:sched_cur_team_noctx"
    finally:
        forget_task_context_keys()


def test_missing_legacy_keys_stops_conversion_without_writing_marker(tmp_path: Path) -> None:
    """When legacy 0.9 rows exist without old verify keys, conversion refuses without changing rows or writing the marker."""

    config = _make_config(tmp_path)
    config.security_layer.sealbox.manage_service = False
    manager_db = Path(config.manager_storage_settings.sqlite_path or "")
    _init_09_sqlite(manager_db)
    gw_signer = _Legacy09Signer("gateway", "gateway-missing")
    now = datetime.now(timezone.utc)
    ctx = gw_signer.sign_context(
        context_id="task_context_1",
        team_id=TEAM,
        person_id="ada",
        issued_at=now - timedelta(hours=1),
        expires_at=now + timedelta(days=2),
    )
    with sqlite3.connect(str(manager_db)) as conn:
        conn.execute(
            "INSERT INTO scheduled_messages (schedule_id, payload_json, schedule_json, schedule_name, next_fire_at, created_at, enabled, claim_team_id, owner_canonical_user_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("sched_1", "{}", json.dumps(_schedule_dict(schedule_id="sched_1", name="Test", owner_id="ada", task_context=ctx)), "Test", now.isoformat(), now.isoformat(), 1, TEAM, "ada"),
        )
        conn.commit()

    with pytest.raises(MissingLegacyVerifyKeysError) as exc_info:
        upgrade_authority_tokens(config, env={}, identities=_signing_identities(TEAM), now=now)
    assert "ACCESS_CONTEXT_VERIFY_KEYS" in str(exc_info.value)
    assert "--allow-unverifiable-authority-tokens" in str(exc_info.value)
    assert "--allow-unverifiable" in str(exc_info.value)
    assert not config.layout.authority_tokens_upgrade_path.exists()
    assert has_legacy_authority_records(config) is True

    # Explicit --allow-unverifiable with empty keyring needs NO live signing identities / NATS:
    # it clears the unverifiable context, reports it, and writes the marker.
    def _must_not_connect(_cfg: Any) -> SigningIdentities:
        raise AssertionError("acquire_identities must not be called when keyring is empty")

    res = upgrade_authority_tokens(
        config,
        env={},
        allow_unverifiable=True,
        acquire_identities=_must_not_connect,
        now=now,
    )
    assert res.counts.unverifiable == 1
    assert res.notice_stored is True
    assert authority_tokens_upgrade_done(config) is True


def test_crash_after_commit_or_notice_failure_preserves_pending_report_for_next_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C37: cleared-record issues are persisted atomically before DB commit, and the upgrade
    marker is written only after the Access Inbox notice is stored. If storing the notice fails
    (or the process crashes between DB commits), the next start still delivers the full notice."""

    from instance_upgrades.authority_tokens import has_pending_authority_token_report

    config = _make_config(tmp_path)
    config.security_layer.sealbox.manage_service = False
    manager_db = Path(config.manager_storage_settings.sqlite_path or "")
    gateway_db = Path(config.state_storage_settings.sqlite_path or "")
    _init_09_sqlite(manager_db)
    _init_09_sqlite(gateway_db)

    gw_signer = _Legacy09Signer("gateway", "gateway-c37")
    now = datetime.now(timezone.utc).replace(microsecond=0)
    forged_sched_ctx = dict(
        gw_signer.sign_context(
            context_id="task_context_c37_sched",
            team_id=TEAM,
            person_id="ada",
            issued_at=now - timedelta(hours=1),
            expires_at=now + timedelta(days=2),
        ),
        signature=_b64(b"q" * 64),
    )
    forged_deliv_ctx = dict(
        gw_signer.sign_context(
            context_id="task_context_c37_deliv",
            team_id=TEAM,
            person_id="ada",
            root_task_id="task_c37",
            issued_at=now - timedelta(hours=1),
            expires_at=now + timedelta(days=2),
        ),
        signature=_b64(b"r" * 64),
    )
    with sqlite3.connect(str(manager_db)) as conn:
        conn.execute(
            "INSERT INTO scheduled_messages (schedule_id, payload_json, schedule_json, schedule_name, next_fire_at, created_at, enabled, claim_team_id, owner_canonical_user_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "sched_c37",
                "{}",
                json.dumps(_schedule_dict(schedule_id="sched_c37", name="C37 Sched", owner_id="ada", task_context=forged_sched_ctx)),
                "C37 Sched",
                now.isoformat(),
                now.isoformat(),
                1,
                TEAM,
                "ada",
            ),
        )
        conn.commit()
    deliv_env = {
        "msg_header": {"message_id": "msg_c37", "from_agent_id": "lead_1", "agent_signature": ""},
        "msg_meta": {"gateway_context": {"canonical_user_id": "ada", "task_context": forged_deliv_ctx}},
        "msg_content": {"message_class": "Task", "task_id": "task_c37", "task_type": "response", "problem_statement": "Hi."},
    }
    with sqlite3.connect(str(gateway_db)) as conn:
        conn.execute(
            "INSERT INTO gateway_deliveries (delivery_id, correlation_id, session_key, origin_kind, payload_json, rendered_text, available_after, owner_canonical_user_id, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("deliv_c37", "corr_c37", "website:ada:chat", "response", json.dumps(deliv_env), "Hi.", now.isoformat(), "ada", "pending", now.isoformat()),
        )
        conn.commit()

    old_env = {"ACCESS_CONTEXT_VERIFY_KEYS": json.dumps([gw_signer.verify_entry])}

    # 1. Fail create_notice_if_absent after both DBs committed (simulating notice failure or crash after commit).
    def _failing_notice(self: Any, notice: Any) -> bool:
        raise OSError("simulated disk full writing access_notices")

    monkeypatch.setattr(AccessRepository, "create_notice_if_absent", _failing_notice)
    with pytest.raises(RuntimeError, match="pending report was kept"):
        upgrade_authority_tokens(config, env=old_env, identities=_signing_identities(TEAM), now=now)

    # DB rows were already cleared (no longer look legacy), marker was NOT written, pending report IS on disk.
    assert has_legacy_authority_records(config, env=old_env) is False
    assert authority_tokens_upgrade_done(config) is False
    assert has_pending_authority_token_report(config) is True
    assert config.layout.authority_tokens_pending_report_path.is_file()

    # 2. Next start through the authority_tokens registry step (even with old keys still in env)
    #    delivers the pending report, clears the pending file, writes the marker, and strips old keys.
    monkeypatch.undo()
    retry_env = {"SECURE_TOOL_BROKER_TOKEN": "stb_1", **old_env}
    hook = _run_authority_tokens_step(config, config.config_path, retry_env)
    assert hook is None
    assert "ACCESS_CONTEXT_VERIFY_KEYS" not in retry_env
    assert authority_tokens_upgrade_done(config) is True
    assert has_pending_authority_token_report(config) is False
    assert not config.layout.authority_tokens_pending_report_path.exists()

    notices = [
        n
        for n, _read in AccessRepository(config.manager_storage_settings).notices_for(
            TEAM, person_id="ada", roles=("owner", PERSON_ROLE_ADMIN)
        )
        if n.kind is AccessNoticeKind.AUTHORITY_TOKEN_UPGRADE
    ]
    assert len(notices) == 1
    assert "sched_c37" in notices[0].summary
    assert "deliv_c37" in notices[0].summary


def test_launcher_converter_hook_command_env_error_and_offline_allow_unverifiable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C38 + C39: verifies the converter hook's subprocess command and isolated env, that a
    non-zero exit raises RuntimeError, and that running the real CLI hook with
    --allow-unverifiable succeeds on a stopped instance without NATS."""

    import subprocess

    config = _make_config(tmp_path)
    config.security_layer.sealbox.manage_service = False
    manager_db = Path(config.manager_storage_settings.sqlite_path or "")
    _init_09_sqlite(manager_db)
    gw_signer = _Legacy09Signer("gateway", "gateway-hook")
    now = datetime.now(timezone.utc)
    ctx = gw_signer.sign_context(
        context_id="task_context_hook",
        team_id=TEAM,
        person_id="ada",
        issued_at=now - timedelta(hours=1),
        expires_at=now + timedelta(days=2),
    )
    with sqlite3.connect(str(manager_db)) as conn:
        conn.execute(
            "INSERT INTO scheduled_messages (schedule_id, payload_json, schedule_json, schedule_name, next_fire_at, created_at, enabled, claim_team_id, owner_canonical_user_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("sched_hook", "{}", json.dumps(_schedule_dict(schedule_id="sched_hook", name="Hook", owner_id="ada", task_context=ctx)), "Hook", now.isoformat(), now.isoformat(), 1, TEAM, "ada"),
        )
        conn.commit()

    # 1. Inspect the hook's command & isolated environment, and check non-zero exit raises RuntimeError.
    recorded: dict[str, Any] = {}

    def fake_run(command: list[str], *, cwd: Path, env: dict[str, str], check: bool) -> subprocess.CompletedProcess[bytes]:
        recorded["command"] = list(command)
        recorded["env"] = dict(env)
        return subprocess.CompletedProcess(command, 1)

    inherited = {
        "SECURE_TOOL_BROKER_TOKEN": "stb_1",
        "ACCESS_GATEWAY_SIGNING_KEY": gw_signer.env_private_value,
    }
    hook = _run_authority_tokens_step(config, config.config_path, inherited, allow_unverifiable=True)
    assert hook is not None
    assert "ACCESS_GATEWAY_SIGNING_KEY" not in inherited
    with monkeypatch.context() as mp:
        mp.setattr("docker.launch_headless.subprocess.run", fake_run)
        with pytest.raises(RuntimeError, match="exited with status 1"):
            hook()
    assert recorded["command"][-5:] == [
        "upgrade",
        "authority-tokens",
        "--config",
        str(config.config_path),
        "--allow-unverifiable",
    ]
    assert recorded["env"]["ACCESS_GATEWAY_SIGNING_KEY"] == gw_signer.env_private_value

    # 2. Run the REAL subprocess hook with NO keys and allow_unverifiable=True (no NATS running).
    env_no_keys = {k: v for k, v in os.environ.items() if k not in REMOVED_SIGNING_KEY_ENV_VARS}
    env_no_keys["SECURE_TOOL_BROKER_TOKEN"] = "stb_1"
    real_hook = _run_authority_tokens_step(
        config, config.config_path, env_no_keys, allow_unverifiable=True
    )
    assert real_hook is not None
    real_hook()
    assert authority_tokens_upgrade_done(config) is True
    assert has_legacy_authority_records(config) is False
    notices = [
        n
        for n, _read in AccessRepository(config.manager_storage_settings).notices_for(
            TEAM, person_id="ada", roles=("owner", PERSON_ROLE_ADMIN)
        )
        if n.kind is AccessNoticeKind.AUTHORITY_TOKEN_UPGRADE
    ]
    assert len(notices) == 1 and "sched_hook" in notices[0].summary


# ---------------------------------------------------------------------------
# A6: Signing-key removal and startup refusal tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", REMOVED_SIGNING_KEY_ENV_VARS)
def test_removed_signing_key_env_vars_and_file_forms_are_refused(name: str) -> None:
    for key in (name, f"{name}_FILE"):
        problems = removed_signing_key_env_problems({"PATH": "/usr/bin", key: "secret-canary-value"})
        assert len(problems) == 1
        assert key in problems[0]
        assert "secret-canary-value" not in problems[0]
        with pytest.raises(ValueError, match=key):
            reject_removed_signing_key_env_vars({key: "secret-canary-value"})


@pytest.mark.parametrize(
    "key",
    [
        "ACCESS_GATEWAY_SIGNING_KEY",
        "ACCESS_GATEWAY_SIGNING_KEY_FILE",
        "ACCESS_SCHEDULER_SIGNING_KEY",
        "ACCESS_CONTEXT_VERIFY_KEYS",
    ],
)
def test_runtime_process_and_broker_refuse_removed_signing_keys_directly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    """C43: processes started outside the launcher refuse removed signing keys directly."""

    import argparse
    import asyncio

    from assistant_cli import _upgrade_authority_tokens
    from config_loader import build_runtime_config_from_instance_config
    from runtime_settings.environment import _apply_env_overrides
    from secure_tool_broker.service import run_secure_tool_broker
    from tests.broker_access_support import BROKER_ROOT, open_gate

    config = _make_config(tmp_path / f"direct_{key.lower()}")
    monkeypatch.setenv(key, "secret-signing-canary")

    # Standalone runtime settings load (strands_main / config_loader / runtime_config) refuses it.
    with pytest.raises(ValueError, match=f"{key} is set") as env_refused:
        _apply_env_overrides({})
    assert "secret-signing-canary" not in str(env_refused.value)

    with pytest.raises(ValueError, match=f"{key} is set") as runtime_refused:
        build_runtime_config_from_instance_config(config)
    assert "secret-signing-canary" not in str(runtime_refused.value)

    # Standalone secure tool broker startup refuses it.
    with pytest.raises(ValueError, match=f"{key} is set") as broker_refused:
        asyncio.run(run_secure_tool_broker(host="127.0.0.1", port=1, token=BROKER_ROOT, access_gate=open_gate()))
    assert "secret-signing-canary" not in str(broker_refused.value)

    # The one-shot converter (assistant_cli upgrade authority-tokens) does not load settings
    # through runtime_settings/environment.py, so it still accepts the 0.9 keys to convert.
    _upgrade_authority_tokens(argparse.Namespace(config=str(config.config_path), allow_unverifiable=False))
    assert authority_tokens_upgrade_done(config) is True


def test_signing_keys_removed_from_templates_secrets_yaml_and_internal_credentials() -> None:
    request = InternalCredentialRequest(instance_name="fresh", storage_backend="postgres")
    generated = generate_internal_credentials(request)
    names = set(internal_credential_names(request))
    for removed in REMOVED_SIGNING_KEY_ENV_VARS:
        assert removed not in generated
        assert removed not in names
    assert set(generated) == names

    example_env = (REPO_ROOT / "team.example.env").read_text(encoding="utf-8")
    secrets_yaml = (REPO_ROOT / "docker" / "secret_env_vars.yaml").read_text(encoding="utf-8")
    for removed in REMOVED_SIGNING_KEY_ENV_VARS:
        assert removed not in example_env
        assert removed not in secrets_yaml


def test_launcher_first_start_accepts_removed_keys_once_and_refuses_after_marker(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A6 + C42: one unified upgrade flow at the first start without a marker.

    - First start without the marker and no legacy rows: removed signing-key variables are
      accepted once, stripped from ``inherited_env``, the marker is written, and a warning
      names the variables to remove; from the next start on they are refused.
    - Clean first start without the marker and no old keys: writes the marker silently.
    - First start that already has the marker: refused immediately.
    - Upgraded 0.9 install with legacy rows: strips keys from ``inherited_env`` and hands
      them only to the converter hook.
    """

    # 1. First start without marker, no legacy rows, removed key still set (e.g. 0.9 instance
    #    with nothing to convert): accepted once, stripped, marker written, warning logged.
    empty_09_config = _make_config(tmp_path / "empty_09")
    empty_env = {
        "SECURE_TOOL_BROKER_TOKEN": "stb_1",
        "ACCESS_GATEWAY_SIGNING_KEY": "old-key",
    }
    with caplog.at_level(logging.WARNING, logger="instance_upgrades.authority_tokens"):
        hook = _run_authority_tokens_step(empty_09_config, empty_09_config.config_path, empty_env)
    assert hook is None
    assert "ACCESS_GATEWAY_SIGNING_KEY" not in empty_env
    assert authority_tokens_upgrade_done(empty_09_config) is True
    assert "ACCESS_GATEWAY_SIGNING_KEY" in caplog.text
    assert "event=authority_token_conversion_remove_old_keys" in caplog.text

    # From the next start on (marker present), removed keys are refused immediately.
    with pytest.raises(ValueError, match="ACCESS_GATEWAY_SIGNING_KEY"):
        _run_authority_tokens_step(
            empty_09_config,
            empty_09_config.config_path,
            {"ACCESS_GATEWAY_SIGNING_KEY": "old-key"},
        )

    # 2. Clean fresh 0.10 install (no marker, no legacy rows, no removed keys): writes marker silently.
    fresh_config = _make_config(tmp_path / "fresh")
    fresh_cfg_path = fresh_config.config_path
    clean_env: dict[str, str] = {"SECURE_TOOL_BROKER_TOKEN": "stb_1"}
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="instance_upgrades.authority_tokens"):
        hook = _run_authority_tokens_step(fresh_config, fresh_cfg_path, clean_env)
    assert hook is None
    assert authority_tokens_upgrade_done(fresh_config) is True
    assert caplog.text == ""

    # Subsequent start with marker present refuses any removed key or _FILE form via build_process_env.
    with pytest.raises(ValueError, match="ACCESS_SCHEDULER_SIGNING_KEY_FILE"):
        build_process_env(
            fresh_config,
            env_path=None,
            base_env={"ACCESS_SCHEDULER_SIGNING_KEY_FILE": "/run/secrets/sched"},
            allow_legacy_signing_keys=False,
        )

    # 3. Upgraded 0.9 install (marker missing, legacy row present): old keys are stripped from
    #    inherited_env and isolated exclusively to the conversion hook.
    up_config = _make_config(tmp_path / "upgraded")
    manager_db = Path(up_config.manager_storage_settings.sqlite_path or "")
    _init_09_sqlite(manager_db)
    gw_signer = _Legacy09Signer("gateway", "gateway-up")
    now = datetime.now(timezone.utc)
    ctx = gw_signer.sign_context(
        context_id="task_context_up",
        team_id=TEAM,
        person_id="ada",
        issued_at=now - timedelta(hours=1),
        expires_at=now + timedelta(days=2),
    )
    with sqlite3.connect(str(manager_db)) as conn:
        conn.execute(
            "INSERT INTO scheduled_messages (schedule_id, payload_json, schedule_json, schedule_name, next_fire_at, created_at, enabled, claim_team_id, owner_canonical_user_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("sched_up", "{}", json.dumps(_schedule_dict(schedule_id="sched_up", name="Up", owner_id="ada", task_context=ctx)), "Up", now.isoformat(), now.isoformat(), 1, TEAM, "ada"),
        )
        conn.commit()

    inherited_env = {
        "SECURE_TOOL_BROKER_TOKEN": "stb_1",
        "ACCESS_GATEWAY_SIGNING_KEY": gw_signer.env_private_value,
        "ACCESS_CONTEXT_VERIFY_KEYS": json.dumps([gw_signer.verify_entry]),
    }
    hook = _run_authority_tokens_step(up_config, up_config.config_path, inherited_env)
    assert hook is not None
    assert "ACCESS_GATEWAY_SIGNING_KEY" not in inherited_env
    assert "ACCESS_CONTEXT_VERIFY_KEYS" not in inherited_env


def test_launch_headless_main_wires_converter_hook_and_isolates_legacy_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C40: drives launch_headless.main() on a seeded 0.9 store with legacy keys in team.env
    and verifies MessageServices receives after_authority_ready, runtime envs never receive
    the legacy keys, and invoking the hook passes the legacy keys only to the converter."""

    import subprocess
    import sys as _sys

    import docker.launch_headless as launch_headless_module

    config = _make_config(tmp_path)
    config.security_layer.sealbox.manage_service = False
    manager_db = Path(config.manager_storage_settings.sqlite_path or "")
    _init_09_sqlite(manager_db)

    gw_signer = _Legacy09Signer("gateway", "gateway-main")
    sched_signer = _Legacy09Signer("scheduler", "scheduler-main")
    now = datetime.now(timezone.utc)
    ctx = gw_signer.sign_context(
        context_id="task_context_main",
        team_id=TEAM,
        person_id="ada",
        issued_at=now - timedelta(hours=1),
        expires_at=now + timedelta(days=2),
    )
    with sqlite3.connect(str(manager_db)) as conn:
        conn.execute(
            "INSERT INTO scheduled_messages (schedule_id, payload_json, schedule_json, schedule_name, next_fire_at, created_at, enabled, claim_team_id, owner_canonical_user_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("sched_main", "{}", json.dumps(_schedule_dict(schedule_id="sched_main", name="Main", owner_id="ada", task_context=ctx)), "Main", now.isoformat(), now.isoformat(), 1, TEAM, "ada"),
        )
        conn.commit()

    env_file = config.layout.team_env_path
    env_file.write_text(
        f"ACCESS_GATEWAY_SIGNING_KEY={gw_signer.env_private_value}\n"
        f"ACCESS_SCHEDULER_SIGNING_KEY={sched_signer.env_private_value}\n"
        f"ACCESS_CONTEXT_VERIFY_KEYS={json.dumps([gw_signer.verify_entry, sched_signer.verify_entry])}\n"
        "SECURE_TOOL_BROKER_TOKEN=stb_main_test\n"
        "WEB_CHAT_AUTH_TOKEN=wcat_main_test\n"
        "TEAM_LOCAL_NATS_ENABLED=false\n",
        encoding="utf-8",
    )

    captured_services: dict[str, Any] = {}
    captured_supervised: dict[str, Any] = {}
    captured_hook_runs: list[dict[str, Any]] = []

    class _FakeMessageServices:
        def __init__(
            self,
            layout: Any,
            expected_hosts: Any,
            transport: Any,
            authority_command: Any,
            authority_env: Mapping[str, str],
            team_services_command: Any,
            team_services_env: Mapping[str, str],
            *,
            cwd: Path,
            after_authority_ready: Any = None,
        ) -> None:
            captured_services["authority_env"] = dict(authority_env)
            captured_services["team_services_env"] = dict(team_services_env)
            captured_services["after_authority_ready"] = after_authority_ready

        def start(self, *, stop_requested: Any = None) -> bool:
            captured_services["started"] = True
            return True

        def stop(self, _terminate: Any) -> None:
            pass

    def _fake_run_supervised(**kwargs: Any) -> int:
        captured_supervised.update(kwargs)
        return 0

    def _fake_subprocess_run(
        command: list[str], *, cwd: Path, env: dict[str, str], check: bool
    ) -> subprocess.CompletedProcess[bytes]:
        captured_hook_runs.append({"command": list(command), "env": dict(env)})
        return subprocess.CompletedProcess(command, 0)

    for removed in REMOVED_SIGNING_KEY_ENV_VARS:
        monkeypatch.delenv(removed, raising=False)
        monkeypatch.delenv(f"{removed}_FILE", raising=False)
    monkeypatch.setattr(_sys, "argv", ["launch_headless.py", "--config", str(config.config_path), "--env", str(env_file)])
    monkeypatch.setattr(launch_headless_module, "MessageServices", _FakeMessageServices)
    monkeypatch.setattr(launch_headless_module, "validate_memory_graph_embedding_preflight", lambda *a, **kw: None)
    monkeypatch.setattr(launch_headless_module, "ensure_managed_sealbox_service", lambda *a, **kw: None)
    monkeypatch.setattr(launch_headless_module, "ensure_openshell_gateway", lambda *a, **kw: None)
    monkeypatch.setattr(launch_headless_module, "ensure_openshell_sandbox", lambda *a, **kw: None)
    monkeypatch.setattr(launch_headless_module, "run_supervised", _fake_run_supervised)

    assert launch_headless_module.main() == 0
    assert captured_services.get("started") is True
    hook = captured_services.get("after_authority_ready")
    assert callable(hook)

    # Neither authority/team-services nor any supervised runtime service sees the removed keys.
    service_envs: list[tuple[str, Mapping[str, str]]] = [
        ("installation_authority", captured_services["authority_env"]),
        ("team_services", captured_services["team_services_env"]),
        ("manager", captured_supervised["manager_env"]),
        ("gateway", captured_supervised["gateway_env"]),
        ("secure_tool_broker", captured_supervised["secure_tool_broker_env"]),
        ("activity_collector", captured_supervised["activity_collector_env"]),
    ]
    for label, agent_env in captured_supervised["startup_agent_envs"].items():
        service_envs.append((f"agent:{label}", agent_env))
    for svc_name, svc_env in service_envs:
        for removed in REMOVED_SIGNING_KEY_ENV_VARS:
            assert removed not in svc_env, f"{svc_name} received {removed}"
            assert f"{removed}_FILE" not in svc_env, f"{svc_name} received {removed}_FILE"

    # Invoking the hook passes all three legacy keys exclusively to the authority-tokens converter,
    # then runs the step 6a gateway-work upgrade without any legacy signing keys.
    monkeypatch.setattr(launch_headless_module.subprocess, "run", _fake_subprocess_run)
    hook()
    assert len(captured_hook_runs) == 2
    assert captured_hook_runs[0]["command"][-4:] == ["upgrade", "authority-tokens", "--config", str(config.config_path)]
    assert captured_hook_runs[0]["env"]["ACCESS_GATEWAY_SIGNING_KEY"] == gw_signer.env_private_value
    assert captured_hook_runs[0]["env"]["ACCESS_SCHEDULER_SIGNING_KEY"] == sched_signer.env_private_value
    assert "ACCESS_CONTEXT_VERIFY_KEYS" in captured_hook_runs[0]["env"]
    assert captured_hook_runs[1]["command"][-4:] == ["upgrade", "gateway-work", "--config", str(config.config_path)]
    for removed in REMOVED_SIGNING_KEY_ENV_VARS:
        assert removed not in captured_hook_runs[1]["env"]
        assert f"{removed}_FILE" not in captured_hook_runs[1]["env"]


def test_08f_roleless_09_scheduler_context_converts_with_unvouched_no_roles_marker_f2() -> None:
    """F2 (G1/SEC-1): a 0.9 scheduler context signed with person_roles=() converts with the
    unvouched_run_ marker so 0.10 keeps person_roles=() instead of granting live roles."""

    from access_control.authority_verifier import AuthorityTokenVerifier
    from access_control.task_identity import resolve_task_identity
    from custom_messages.wire.authority_bindings import UNVOUCHED_RUN_CONTEXT_PREFIX
    from instance_upgrades.authority_tokens import _ConversionContext, _LegacyKeyring
    from tests.broker_access_support import (
        broker_gateway_identity,
        broker_people_store,
        broker_scheduler_identity,
        broker_trust_store,
        forget_task_context_keys,
    )

    forget_task_context_keys()
    try:
        people_store = broker_people_store()
        ada = people_store.register(TEAM, "ada", roles=("owner", "admin", "member"))
        sched = _Legacy09Signer("scheduler", "sched-roleless")
        now = datetime.now(timezone.utc).replace(microsecond=0)
        keyring = _LegacyKeyring.from_env({"ACCESS_SCHEDULER_SIGNING_KEY": sched.env_private_value})
        identities = SigningIdentities(
            gateway=broker_gateway_identity(TEAM),
            scheduler=broker_scheduler_identity(TEAM),
        )
        ctx = _ConversionContext(
            team_id=TEAM,
            now=now,
            keyring=keyring,
            identities=identities,
            people={"ada": ada},
            system_work_schedule_ids=frozenset(),
        )
        verifier = AuthorityTokenVerifier(broker_trust_store(), people=people_store)

        # 1. Roleless 0.9 scheduler context (unvouched owner) -> unvouched_run_ marker, person_roles=().
        legacy_roleless = sched.sign_context(
            context_id="task_context_unvouched_09",
            team_id=TEAM,
            person_id="ada",
            person_roles=(),
            root_task_id="task_unvouched",
            schedule_id="sched_unvouched",
            issued_at=now - timedelta(hours=1),
            expires_at=now + timedelta(days=3),
        )
        token_roleless, verified_legacy = ctx.convert_signed_context(legacy_roleless, table="probe", record_id="r1")
        assert verified_legacy is not None and verified_legacy.person_roles == ()
        assert token_roleless is not None
        assert token_roleless["bound_to"]["request_id"].startswith(UNVOUCHED_RUN_CONTEXT_PREFIX)
        assert ctx.issues == []
        resolved_roleless = resolve_task_identity(
            verifier=verifier,
            team_id=TEAM,
            task_context=token_roleless,
            schedule_run=None,
            schedule_runs=None,
        )
        assert (resolved_roleless.person_id, resolved_roleless.person_roles, resolved_roleless.schedule_id) == (
            "ada",
            (),
            "sched_unvouched",
        )

        # 2. Vouched 0.9 scheduler context with roles -> keeps original request_id and live roles.
        legacy_vouched = sched.sign_context(
            context_id="task_context_vouched_09",
            team_id=TEAM,
            person_id="ada",
            person_roles=("owner",),
            root_task_id="task_vouched",
            schedule_id="sched_vouched",
            issued_at=now - timedelta(hours=1),
            expires_at=now + timedelta(days=3),
        )
        token_vouched, _ = ctx.convert_signed_context(legacy_vouched, table="probe", record_id="r2")
        assert token_vouched is not None
        assert token_vouched["bound_to"]["request_id"] == "task_context_vouched_09"
        resolved_vouched = resolve_task_identity(
            verifier=verifier,
            team_id=TEAM,
            task_context=token_vouched,
            schedule_run=None,
            schedule_runs=None,
        )
        assert resolved_vouched.person_roles == ("admin", "member", "owner")
    finally:
        forget_task_context_keys()


def test_08g_legacy_scan_finds_deeply_nested_dict_contexts_c47() -> None:
    """C47: dict and list nesting are uncapped in the legacy scan; only nested JSON-string decodes are capped."""

    from instance_upgrades.authority_tokens import _raw_json_has_legacy_payload

    gw = _Legacy09Signer("gateway", "gw-deep")
    now = datetime.now(timezone.utc).replace(microsecond=0)
    legacy = gw.sign_context(
        context_id="task_context_deep",
        team_id=TEAM,
        person_id="ada",
        issued_at=now - timedelta(hours=1),
        expires_at=now + timedelta(days=1),
    )

    # 12 nested dicts (past the old _depth > 8 cap) must be detected.
    wrapped: Any = legacy
    for level in range(12):
        wrapped = {f"level_{level}": wrapped}
    assert _raw_json_has_legacy_payload(json.dumps(wrapped)) is True

    # Also detected inside a JSON string nested 10 dicts deep (decode depth 1, dict depth 10).
    nested_str = json.dumps({"outer": json.dumps(wrapped)})
    assert _raw_json_has_legacy_payload(nested_str) is True


# ---------------------------------------------------------------------------
# A5: PostgreSQL conversion test (runs when TEST_POSTGRES_DSN is configured)
# ---------------------------------------------------------------------------


@pytest.mark.live
@pytest.mark.postgres
def test_09_postgres_first_start_conversion_end_to_end(tmp_path: Path) -> None:
    """A5 + F10 (EA-3) + C46 on PostgreSQL: converts legacy 0.9 waiting task, schedule run,
    deferred message, handback, schedules (own-schedule vouched, another-schedule unvouched+issue),
    scheduled_run_problems (preserving original start time), person_held_rows (nested JSON string),
    gateway_deliveries (gateway context naming a schedule -> gateway-issued, schedule_id dropped),
    and backfills change_requests.token_digest; a real second start changes nothing."""

    dsn = (os.environ.get("TEST_POSTGRES_DSN") or os.environ.get("LIVE_TEST_POSTGRES_DSN") or "").strip()
    if not dsn:
        pytest.skip("Set TEST_POSTGRES_DSN or LIVE_TEST_POSTGRES_DSN to run the live PostgreSQL upgrade test.")

    import secrets
    from urllib.parse import urlsplit, urlunsplit

    import psycopg

    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from storage.postgres_connection import connect_postgres
    from storage.scheduled_run_problems import ScheduledRunProblems, ScheduledRunRecordV1

    # Isolate the 0.9 schema test in its own fresh database so it starts clean and never
    # leaves 0.9-shaped tables in a shared test database used by other PostgreSQL tests.
    parsed_dsn = urlsplit(dsn)
    temp_db = f"ua_a5_upgrade_{secrets.token_hex(6)}"
    isolated_dsn = urlunsplit(parsed_dsn._replace(path=f"/{temp_db}"))
    with psycopg.connect(dsn, autocommit=True) as admin_conn:
        admin_conn.execute(f'CREATE DATABASE "{temp_db}"')

    forget_task_context_keys()
    pg_team = "team_pg_upgrade"
    try:
        config = _make_config(tmp_path, team_id=pg_team)
        config.state.storage.backend = "postgres"
        config.gateway.storage.backend = "postgres"
        config.save(config.config_path)

        gw_signer = _Legacy09Signer("gateway", "gateway-pg01")
        sched_signer = _Legacy09Signer("scheduler", "scheduler-pg01")
        old_env = {
            "POSTGRES_DSN": isolated_dsn,
            "ACCESS_CONTEXT_VERIFY_KEYS": json.dumps([gw_signer.verify_entry, sched_signer.verify_entry]),
        }

        now = datetime.now(timezone.utc).replace(microsecond=0)
        past = now - timedelta(hours=1)
        end_3d = now + timedelta(days=3)
        failed_started = now - timedelta(days=5)
        failed_ended = failed_started + timedelta(minutes=2)

        wait_ctx = gw_signer.sign_context(
            context_id="task_context_pg_wait",
            team_id=pg_team,
            person_id="ada",
            root_task_id="task_pg_wait",
            conversation_id="conv_pg",
            issued_at=past,
            expires_at=end_3d,
        )
        deferred_ctx = gw_signer.sign_context(
            context_id="task_context_pg_deferred",
            team_id=pg_team,
            person_id="ada",
            root_task_id="task_pg_deferred",
            conversation_id="conv_pg_def",
            issued_at=past,
            expires_at=end_3d,
        )
        handback_ctx = gw_signer.sign_context(
            context_id="task_context_pg_handback",
            team_id=pg_team,
            person_id="ada",
            root_task_id="task_pg_hb",
            issued_at=past,
            expires_at=end_3d,
        )
        held_ctx = gw_signer.sign_context(
            context_id="task_context_pg_held",
            team_id=pg_team,
            person_id="ada",
            root_task_id="task_pg_held",
            issued_at=past,
            expires_at=end_3d,
        )
        # F1: own-schedule saved context as 0.9 gateway produced it.
        sched_ctx = gw_signer.sign_context(
            context_id="task_context_pg_sched",
            team_id=pg_team,
            person_id="ada",
            schedule_id="sched_pg_1",
            issued_at=past,
            expires_at=end_3d,
        )
        sched_permit = sched_signer.sign_permit(
            permit_id="schedule_permit_pg1",
            team_id=pg_team,
            schedule_id="sched_pg_1",
            person_id="ada",
            issued_at=past,
            expires_at=end_3d,
        )
        # C46: saved context naming ANOTHER schedule -> must not vouch, must clear permit, must report issue.
        other_sched_ctx = gw_signer.sign_context(
            context_id="task_context_pg_other_sched",
            team_id=pg_team,
            person_id="ada",
            schedule_id="sched_pg_unrelated",
            issued_at=past,
            expires_at=end_3d,
        )
        other_sched_permit = sched_signer.sign_permit(
            permit_id="schedule_permit_pg_other",
            team_id=pg_team,
            schedule_id="sched_pg_wrong_ctx",
            person_id="ada",
            issued_at=past,
            expires_at=end_3d,
        )
        # C46: gateway context naming a schedule inside a gateway delivery -> converted gateway-issued, schedule_id=None.
        deliv_sched_ctx = gw_signer.sign_context(
            context_id="task_context_pg_deliv_sched",
            team_id=pg_team,
            person_id="ada",
            root_task_id="task_pg_wait",
            schedule_id="sched_pg_1",
            issued_at=past,
            expires_at=end_3d,
        )
        # EA-3: legacy schedule_run inside an active task record.
        legacy_sched_run = {
            "permit": sched_permit,
            "context_id": "schedule_run_pg_run1",
            "conversation_id": "conv_pg_sched",
            "started_at_utc": past.isoformat(),
        }
        # C46: legacy scheduled_run_problems failed_json with historical start time.
        failed_run_ctx = sched_signer.sign_context(
            context_id="task_context_pg_prob_fail",
            team_id=pg_team,
            person_id="ada",
            root_task_id="task_pg_prob_1",
            schedule_id="sched_pg_1",
            issued_at=failed_started,
            expires_at=failed_started + timedelta(hours=1),
        )
        prob_rec = ScheduledRunRecordV1(
            task_id="task_pg_prob_1",
            agent_id="lead_pg",
            header=MessageHeader(message_id="m_pg_prob_1", timestamp=failed_ended.isoformat()),
            meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id="ada", scheduled_job_id="sched_pg_1")),
            ended_at_utc=failed_ended,
            schedule_name="PG Schedule",
        )
        prob_doc = json.loads(prob_rec.model_dump_json())
        prob_doc["meta"]["gateway_context"]["task_context"] = failed_run_ctx

        forged_ctx = dict(wait_ctx, signature=_b64(b"f" * 64))

        # Initialize 0.9-shaped tables in Postgres.
        pg_settings = config.resolve_manager_storage_settings(env=old_env)
        access_repo = AccessRepository(pg_settings)
        access_repo.replace_people(
            pg_team,
            [
                TeamPersonV1(
                    person_ref=new_person_ref(),
                    team_id=pg_team,
                    person_id="ada",
                    standing=PersonStanding.ACTIVE,
                    roles=("owner",),
                    changed_at_utc=past,
                )
            ],
            at=past,
        )
        with connect_postgres(isolated_dsn) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS active_task_runtime (
                    owner_agent_id TEXT PRIMARY KEY, owner_agent_name TEXT, team_id TEXT,
                    owner_named_agent_type TEXT, runtime_state_json TEXT NOT NULL, updated_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS active_task_runtime_records (
                    owner_agent_id TEXT NOT NULL, section TEXT NOT NULL, record_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL, payload_digest TEXT NOT NULL,
                    PRIMARY KEY (owner_agent_id, section, record_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_deferred_messages (
                    owner_agent_id TEXT PRIMARY KEY, owner_agent_name TEXT, team_id TEXT,
                    owner_named_agent_type TEXT, messages_json TEXT NOT NULL, updated_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS worker_task_handbacks (
                    handback_id TEXT PRIMARY KEY, team_id TEXT NOT NULL, task_id TEXT NOT NULL,
                    worker_agent_id TEXT NOT NULL, disposition TEXT NOT NULL, status TEXT NOT NULL,
                    received_at TEXT NOT NULL, updated_at TEXT NOT NULL, payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS person_held_rows (
                    held_row_id TEXT PRIMARY KEY, team_id TEXT NOT NULL, person_id TEXT NOT NULL,
                    position INTEGER NOT NULL, source_table TEXT NOT NULL, row_json TEXT NOT NULL,
                    held_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scheduled_run_problems (
                    team_id TEXT NOT NULL, schedule_id TEXT NOT NULL, failed_task_id TEXT NOT NULL,
                    failed_json TEXT NOT NULL, recovered_json TEXT,
                    PRIMARY KEY (team_id, schedule_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS change_requests (
                    team_id TEXT NOT NULL, request_id TEXT NOT NULL, person_id TEXT NOT NULL DEFAULT '',
                    start_position INTEGER NOT NULL, state TEXT NOT NULL,
                    opened_at_utc TEXT NOT NULL, closed_at_utc TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (team_id, request_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scheduled_messages (
                    schedule_id TEXT PRIMARY KEY, payload_json TEXT NOT NULL, schedule_json TEXT,
                    schedule_name TEXT, next_fire_at TEXT NOT NULL, created_at TEXT NOT NULL,
                    enabled INTEGER NOT NULL DEFAULT 1, claim_team_id TEXT, owner_canonical_user_id TEXT,
                    run_permit_json TEXT, run_permit_owner TEXT, run_permit_recheck_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_deliveries (
                    delivery_id TEXT PRIMARY KEY, correlation_id TEXT, session_key TEXT NOT NULL,
                    origin_kind TEXT NOT NULL, payload_json TEXT NOT NULL, rendered_text TEXT NOT NULL,
                    available_after TEXT NOT NULL, owner_canonical_user_id TEXT, status TEXT NOT NULL,
                    created_at TEXT NOT NULL, delivered_at TEXT
                )
                """
            )
            # Clean any prior test rows for this team.
            conn.execute("DELETE FROM active_task_runtime_records WHERE owner_agent_id = 'lead_pg'")
            conn.execute("DELETE FROM active_task_runtime WHERE owner_agent_id = 'lead_pg'")
            conn.execute("DELETE FROM agent_deferred_messages WHERE owner_agent_id = 'lead_pg'")
            conn.execute("DELETE FROM worker_task_handbacks WHERE team_id = %s", (pg_team,))
            conn.execute("DELETE FROM person_held_rows WHERE team_id = %s", (pg_team,))
            conn.execute("DELETE FROM scheduled_run_problems WHERE team_id = %s", (pg_team,))
            conn.execute("DELETE FROM change_requests WHERE team_id = %s", (pg_team,))
            conn.execute("DELETE FROM scheduled_messages WHERE claim_team_id = %s", (pg_team,))
            conn.execute("DELETE FROM gateway_deliveries WHERE delivery_id = 'deliv_pg_1'")

            header = canonical_json(
                {
                    "layout_version": 1,
                    "task_order": ["task_pg_wait", "task_pg_sched_run", "task_pg_forged"],
                    "header": {"schema_version": 3, "task_queue": [], "waiting_top_level_task_ids": ["task_pg_wait"]},
                }
            )
            conn.execute(
                "INSERT INTO active_task_runtime (owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, runtime_state_json, updated_at) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                ("lead_pg", "LeadPG", pg_team, "TeamArchitect", header, past.isoformat()),
            )
            for rid, rdoc in (
                ("task_pg_wait", _task_record_dict(task_id="task_pg_wait", owner_person_id="ada", task_context=wait_ctx)),
                ("task_pg_sched_run", _task_record_dict(task_id="task_pg_sched_run", owner_person_id="ada", schedule_run=legacy_sched_run, state="in_progress")),
                ("task_pg_forged", _task_record_dict(task_id="task_pg_forged", owner_person_id="ada", task_context=forged_ctx)),
            ):
                pjson = canonical_json(rdoc)
                conn.execute(
                    "INSERT INTO active_task_runtime_records (owner_agent_id, section, record_id, payload_json, payload_digest) VALUES (%s, %s, %s, %s, %s)",
                    ("lead_pg", "tasks", rid, pjson, payload_digest(pjson)),
                )
            deferred_env = {
                "msg_header": {"message_id": "msg_pg_def", "from_agent_id": "gateway", "agent_signature": ""},
                "msg_meta": {"conversation_id": "conv_pg_def", "gateway_context": {"canonical_user_id": "ada", "task_context": deferred_ctx}},
                "msg_content": {"message_class": "Task", "task_id": "task_pg_deferred", "task_type": "request", "problem_statement": "Deferred PG task"},
            }
            conn.execute(
                "INSERT INTO agent_deferred_messages (owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, messages_json, updated_at) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                ("lead_pg", "LeadPG", pg_team, "TeamArchitect", json.dumps([deferred_env]), past.isoformat()),
            )
            handback_doc = {
                "schema_version": 1,
                "message_class": "WorkerTaskHandbackV1",
                "handback_id": "hb_pg_1",
                "team_id": pg_team,
                "worker_agent_id": "worker_pg_1",
                "worker_named_agent_type": "WebResearchAgent",
                "evidence": {
                    "lease_lost_at_utc": past.isoformat(),
                    "reason": "lease lost",
                },
                "handed_back": {
                    "task_id": "task_pg_hb",
                    "disposition": "not_started",
                    "prior_state": "ACCEPTED",
                    "task": {"task_id": "task_pg_hb", "task_type": "request", "problem_statement": "PG handback"},
                    "header": {"from_agent_id": "lead_pg", "agent_signature": ""},
                    "meta": {"gateway_context": {"canonical_user_id": "ada", "task_context": handback_ctx}},
                },
            }
            conn.execute(
                "INSERT INTO worker_task_handbacks (handback_id, team_id, task_id, worker_agent_id, disposition, status, received_at, updated_at, payload_json) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
                ("hb_pg_1", pg_team, "task_pg_hb", "worker_pg_1", "not_started", "received", past.isoformat(), past.isoformat(), json.dumps(handback_doc)),
            )
            held_row_payload = json.dumps(
                {
                    "conversation_id": "conv_pg_held",
                    "task_id": "task_pg_held",
                    "turn_index": 1,
                    "owner_canonical_user_id": "ada",
                    "gateway_context_json": json.dumps({"canonical_user_id": "ada", "task_context": held_ctx}),
                    "created_at": past.isoformat(),
                    "updated_at": past.isoformat(),
                }
            )
            conn.execute(
                "INSERT INTO person_held_rows (held_row_id, team_id, person_id, position, source_table, row_json, held_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                ("held_pg_1", pg_team, "ada", 1, "conversation_task_links", held_row_payload, past.isoformat()),
            )
            conn.execute(
                "INSERT INTO scheduled_run_problems (team_id, schedule_id, failed_task_id, failed_json, recovered_json) "
                "VALUES (%s, %s, %s, %s, %s)",
                (pg_team, "sched_pg_1", "task_pg_prob_1", json.dumps(prob_doc), None),
            )
            conn.execute(
                "INSERT INTO change_requests (team_id, request_id, person_id, start_position, state, opened_at_utc, closed_at_utc) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (pg_team, "task_context_pg_wait", "ada", 1, RequestState.OPEN.value, past.isoformat(), ""),
            )
            for sid, sname, sdoc, rpermit in (
                (
                    "sched_pg_1",
                    "PG Schedule",
                    _schedule_dict(schedule_id="sched_pg_1", name="PG Schedule", owner_id="ada", task_context=sched_ctx),
                    json.dumps(sched_permit),
                ),
                (
                    "sched_pg_wrong_ctx",
                    "PG Wrong Schedule Context",
                    _schedule_dict(schedule_id="sched_pg_wrong_ctx", name="PG Wrong Schedule Context", owner_id="ada", task_context=other_sched_ctx),
                    json.dumps(other_sched_permit),
                ),
            ):
                conn.execute(
                    "INSERT INTO scheduled_messages (schedule_id, payload_json, schedule_json, schedule_name, next_fire_at, created_at, enabled, claim_team_id, owner_canonical_user_id, run_permit_json) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        sid,
                        json.dumps({"task_type": "request", "problem_statement": sname}),
                        json.dumps(sdoc),
                        sname,
                        end_3d.isoformat(),
                        past.isoformat(),
                        1,
                        pg_team,
                        "ada",
                        rpermit,
                    ),
                )
            deliv_env = {
                "msg_header": {"message_id": "msg_pg_deliv", "from_agent_id": "lead_pg", "agent_signature": ""},
                "msg_meta": {"gateway_context": {"canonical_user_id": "ada", "task_context": deliv_sched_ctx}},
                "msg_content": {"message_class": "Task", "task_id": "task_pg_wait", "task_type": "response", "problem_statement": "PG reply"},
            }
            conn.execute(
                "INSERT INTO gateway_deliveries (delivery_id, correlation_id, session_key, origin_kind, payload_json, rendered_text, available_after, owner_canonical_user_id, status, created_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                ("deliv_pg_1", "corr_pg", "website:ada:chat", "response", json.dumps(deliv_env), "PG reply", now.isoformat(), "ada", "pending", past.isoformat()),
            )
            conn.commit()

        identities = _signing_identities(pg_team)
        assert has_legacy_authority_records(config, env=old_env) is True
        result = upgrade_authority_tokens(config, env=old_env, identities=identities, now=now)
        assert result.already_done is False
        assert result.had_legacy_records is True
        # Converted contexts: wait_ctx, deferred_ctx, handback_ctx, held_ctx, sched_ctx (sched_pg_1),
        # deliv_sched_ctx, and failed_run_ctx (scheduled_run_problems.failed_json).
        assert result.counts.converted_contexts == 7
        assert result.counts.converted_schedule_runs == 1  # task_pg_sched_run
        assert result.counts.converted_permits == 2  # both rows had valid legacy permits; wrong-ctx row is then cleared
        assert result.counts.vouched_schedules == 1
        assert result.counts.ledger_digests_backfilled == 1
        assert result.counts.unverifiable == 2  # task_pg_forged + sched_pg_wrong_ctx
        assert result.counts.schedule_names_dropped == 2  # sched_pg_1 saved context + deliv_pg_1 delivery context
        assert any(
            i.table == "scheduled_messages"
            and i.record_id == "sched_pg_wrong_ctx"
            and "names another schedule" in i.reason
            for i in result.issues
        )
        assert result.notice_stored is True
        assert has_legacy_authority_records(config, env=old_env) is False

        trust = broker_trust_store()
        verifier = AuthorityTokenVerifier(trust, people=access_repo, installation=identities.gateway.installation)

        def _snapshot_pg_rows() -> dict[str, Any]:
            def _one(conn: Any, sql: str, params: tuple[Any, ...] = ()) -> Any:
                row = conn.execute(sql, params).fetchone()
                assert row is not None
                return row

            with connect_postgres(isolated_dsn) as conn:
                return {
                    "wait": _one(
                        conn,
                        "SELECT payload_json FROM active_task_runtime_records WHERE owner_agent_id = 'lead_pg' AND section = 'tasks' AND record_id = 'task_pg_wait'",
                    )[0],
                    "sched_run": _one(
                        conn,
                        "SELECT payload_json FROM active_task_runtime_records WHERE owner_agent_id = 'lead_pg' AND section = 'tasks' AND record_id = 'task_pg_sched_run'",
                    )[0],
                    "deferred": _one(
                        conn,
                        "SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = 'lead_pg'",
                    )[0],
                    "handback": _one(
                        conn,
                        "SELECT payload_json FROM worker_task_handbacks WHERE handback_id = 'hb_pg_1'",
                    )[0],
                    "held": _one(
                        conn,
                        "SELECT row_json FROM person_held_rows WHERE held_row_id = 'held_pg_1'",
                    )[0],
                    "sched_1": _one(
                        conn,
                        "SELECT owner_vouched, run_permit_json, schedule_json FROM scheduled_messages WHERE schedule_id = 'sched_pg_1'",
                    ),
                    "sched_wrong": _one(
                        conn,
                        "SELECT owner_vouched, run_permit_json, schedule_json FROM scheduled_messages WHERE schedule_id = 'sched_pg_wrong_ctx'",
                    ),
                    "delivery": _one(
                        conn,
                        "SELECT payload_json FROM gateway_deliveries WHERE delivery_id = 'deliv_pg_1'",
                    )[0],
                    "problem": _one(
                        conn,
                        "SELECT failed_json FROM scheduled_run_problems WHERE team_id = %s AND schedule_id = 'sched_pg_1'",
                        (pg_team,),
                    )[0],
                    "digest": _one(
                        conn,
                        "SELECT token_digest FROM change_requests WHERE team_id = %s AND request_id = 'task_context_pg_wait'",
                        (pg_team,),
                    )[0],
                }

        after_first = _snapshot_pg_rows()

        # 1. Waiting task + backfilled change_requests digest.
        rec = TaskSnapshotRecord.model_validate_json(after_first["wait"])
        assert rec.meta.gateway_context is not None
        ident = resolve_task_identity(
            verifier=verifier,
            team_id=pg_team,
            task_context=rec.meta.gateway_context.task_context,
            schedule_run=rec.meta.gateway_context.schedule_run,
            schedule_runs=None,
            now=now + timedelta(seconds=5),
        )
        assert ident.person_id == "ada" and ident.context_id == "task_context_pg_wait"
        assert after_first["digest"] != ""

        # 2. Schedule run in active task record.
        sr_rec = TaskSnapshotRecord.model_validate_json(after_first["sched_run"])
        assert sr_rec.meta.gateway_context is not None and sr_rec.meta.gateway_context.schedule_run is not None
        assert sr_rec.meta.gateway_context.schedule_run.context_id == "schedule_run_pg_run1"
        _verify_real_token(sr_rec.meta.gateway_context.schedule_run.permit, trust, now + timedelta(seconds=5))

        # 3. Deferred message.
        def_env = MessageEnvelope.model_validate(json.loads(after_first["deferred"])[0])
        assert def_env.msg_meta is not None and def_env.msg_meta.gateway_context is not None
        def_ident = resolve_task_identity(
            verifier=verifier,
            team_id=pg_team,
            task_context=def_env.msg_meta.gateway_context.task_context,
            schedule_run=None,
            schedule_runs=None,
            now=now + timedelta(seconds=5),
        )
        assert def_ident.person_id == "ada" and def_ident.context_id == "task_context_pg_deferred"

        # 4. Handback (stage-4 gateway_work upgrade strips legacy message_class).
        hb_doc_pg = json.loads(after_first["handback"])
        hb_doc_pg.pop("message_class", None)
        hb_after = decode_worker_handback_record(json.dumps(hb_doc_pg))
        assert hb_after.handed_back.meta.gateway_context is not None
        hb_ident = resolve_task_identity(
            verifier=verifier,
            team_id=pg_team,
            task_context=hb_after.handed_back.meta.gateway_context.task_context,
            schedule_run=None,
            schedule_runs=None,
            now=now + timedelta(seconds=5),
        )
        assert hb_ident.person_id == "ada" and hb_ident.context_id == "task_context_pg_handback"

        # 5. Held row (nested JSON string inside person_held_rows.row_json).
        held_after = json.loads(after_first["held"])
        held_gw = json.loads(held_after["gateway_context_json"])
        held_ident = resolve_task_identity(
            verifier=verifier,
            team_id=pg_team,
            task_context=held_gw["task_context"],
            schedule_run=None,
            schedule_runs=None,
            now=now + timedelta(seconds=5),
        )
        assert held_ident.person_id == "ada" and held_ident.context_id == "task_context_pg_held"

        # 6. Schedules: F1 own-schedule stays vouched with permit; C46 wrong-schedule is unvouched with permit cleared.
        assert after_first["sched_1"][0] == 1 and after_first["sched_1"][1] is not None
        _verify_real_token(after_first["sched_1"][1], trust, now + timedelta(seconds=5))
        assert after_first["sched_wrong"][0] == 0 and after_first["sched_wrong"][1] is None

        # 7. Gateway delivery (EA-3 + C46): converted gateway-issued with schedule_id dropped.
        deliv_after = MessageEnvelope.model_validate_json(after_first["delivery"])
        assert deliv_after.msg_meta is not None and deliv_after.msg_meta.gateway_context is not None
        deliv_ident = resolve_task_identity(
            verifier=verifier,
            team_id=pg_team,
            task_context=deliv_after.msg_meta.gateway_context.task_context,
            schedule_run=None,
            schedule_runs=None,
            now=now + timedelta(seconds=5),
        )
        assert deliv_ident.issuer == "gateway"
        assert deliv_ident.person_id == "ada"
        assert deliv_ident.context_id == "task_context_pg_deliv_sched"
        assert deliv_ident.schedule_id is None

        # 8. Scheduled run problem (C46): survives problems() and preserves original started_at_utc.
        pg_problems = {p.schedule_id: p for p in ScheduledRunProblems(pg_settings).problems(pg_team)}
        assert "sched_pg_1" in pg_problems
        failed_gw = pg_problems["sched_pg_1"].failed.meta.gateway_context
        assert failed_gw is not None
        rep = reported_schedule_run(
            verifier=verifier,
            team_id=pg_team,
            task_context=failed_gw.task_context,
            schedule_run=failed_gw.schedule_run,
        )
        assert rep is not None
        assert rep.schedule_id == "sched_pg_1"
        assert rep.person_id == "ada"
        assert rep.started_at_utc == failed_started

        # 9. Second start is a true no-op: with marker (already_done) AND even if re-scanned without marker.
        second = upgrade_authority_tokens(config, env={"POSTGRES_DSN": isolated_dsn}, identities=identities, now=now + timedelta(minutes=1))
        assert second.already_done is True
        config.layout.authority_tokens_upgrade_path.unlink()
        rescan = upgrade_authority_tokens(config, env={"POSTGRES_DSN": isolated_dsn}, identities=identities, now=now + timedelta(minutes=2))
        assert rescan.already_done is False
        assert rescan.had_legacy_records is False
        assert rescan.counts.converted_contexts == 0
        assert rescan.counts.converted_permits == 0
        assert rescan.counts.converted_schedule_runs == 0
        assert _snapshot_pg_rows() == after_first

        # 10. C40 + C43: Converted PostgreSQL scheduled run row has exact state='open', root_task_id,
        #     and token_digest; re-saving the snapshot with verifier=None MUST succeed!
        from storage.change_ledger import schedule_run_token_digest

        with connect_postgres(isolated_dsn) as conn:
            sr_req = conn.execute(
                "SELECT state, root_task_id, token_digest FROM change_requests WHERE team_id = %s AND request_id = 'schedule_run_pg_run1'",
                (pg_team,),
            ).fetchone()
        assert sr_req is not None
        assert sr_req[0] == "open"
        assert sr_req[1] == "task_pg_sched_run"
        assert sr_req[2] == schedule_run_token_digest("schedule_run_pg_run1", sr_rec.meta.gateway_context.schedule_run.permit)

        set_process_verifier(None)
        pg_runtime_repo = create_runtime_state_repository(
            storage_settings=config.resolve_manager_storage_settings(env={"POSTGRES_DSN": isolated_dsn})
        )
        pg_rows = pg_runtime_repo.load_task_runtime_by_owner("lead_pg")
        assert len(pg_rows) == 1
        pg_snapshot = RuntimeSnapshotV3.model_validate_json(pg_rows[0].runtime_state_json)
        pg_wait = next(t for t in pg_snapshot.tasks if t.task_id == "task_pg_wait")
        pg_updated = pg_snapshot.model_copy(
            update={
                "tasks": [
                    pg_wait.model_copy(update={"state": ProgressState.IN_PROGRESS})
                    if t.task_id == "task_pg_wait"
                    else t
                    for t in pg_snapshot.tasks
                ]
            }
        )
        pg_runtime_repo.save_task_runtime(
            owner_agent_id="lead_pg",
            owner_agent_name="LeadPG",
            team_id=pg_team,
            owner_named_agent_type="TeamArchitect",
            runtime_state_json=pg_updated.model_dump_json(),
            expect_existing=True,
        )
    finally:
        forget_task_context_keys()
        with psycopg.connect(dsn, autocommit=True) as admin_conn:
            admin_conn.execute(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s AND pid <> pg_backend_pid()",
                (temp_db,),
            )
            admin_conn.execute(f'DROP DATABASE IF EXISTS "{temp_db}"')


# ---------------------------------------------------------------------------
# C36 + C39: Live bundle first-start converter hook against real host certificates
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.live
@pytest.mark.nats
def test_live_bundle_first_start_converter_hook_and_real_host_certificates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C36 + C39 + C40: runs the real launch_headless.main() entry point on a seeded 0.9 store
    with legacy keys in team.env against a real nats-server, real installation-authority, real
    converter subprocess, and real team-services, proving:
    1. launch_headless.main() strips legacy keys from runtime services and passes the converter
       hook as after_authority_ready into MessageServices.
    2. The converter subprocess joins installation-authority as gateway and team-services and
       re-signs a waiting task and a schedule permit with real host certificates.
    3. Real team-services (started right after the hook) and a real gateway host reuse those
       certificates, and their AuthorityTokenVerifier resolves both converted tokens.
    4. After conversion completes, launch_headless automatically cleans the retired signing-key
       lines from team.env while keeping direct build_process_env strictly fail-closed."""

    import asyncio
    import sys as _sys

    import docker.launch_headless as launch_headless_module
    import docker.run_bundle as run_bundle_module
    from assistant_gateway.message_host import GATEWAY_RUNTIME, gateway_profile
    from custom_transport.nats_adapter import NatsTransportAdapter, NatsTransportConfig
    from custom_transport.protocol1.host_runtime import MessageHost
    from docker.launch_headless import terminate_process
    from team_services.profile import team_services_profile
    from custom_transport.protocol1.host_runtime import TEAM_SERVICES_RUNTIME
    from team_services.serving import serving_process

    config = _make_config(tmp_path)
    config.security_layer.sealbox.manage_service = False
    manager_db = Path(config.manager_storage_settings.sqlite_path or "")
    _init_09_sqlite(manager_db)

    gw_signer = _Legacy09Signer("gateway", "gateway-live01")
    sched_signer = _Legacy09Signer("scheduler", "scheduler-live01")
    now = datetime.now(timezone.utc).replace(microsecond=0)
    past = now - timedelta(minutes=30)
    end_3d = now + timedelta(days=3)

    wait_ctx = gw_signer.sign_context(
        context_id="task_context_live_wait",
        team_id=TEAM,
        person_id="ada",
        person_roles=("owner",),
        root_task_id="task_live_wait",
        conversation_id="conv_live",
        issued_at=past,
        expires_at=end_3d,
    )
    sched_ctx = gw_signer.sign_context(
        context_id="task_context_live_sched",
        team_id=TEAM,
        person_id="ada",
        issued_at=past,
        expires_at=end_3d,
    )
    sched_permit = sched_signer.sign_permit(
        permit_id="schedule_permit_live1",
        team_id=TEAM,
        schedule_id="sched_live_ada",
        person_id="ada",
        issued_at=past,
        expires_at=end_3d,
    )

    with sqlite3.connect(str(manager_db)) as conn:
        conn.execute(
            "INSERT INTO access_people (team_id, person_id, payload_json, changed_at) VALUES (?, ?, ?, ?)",
            (TEAM, "ada", _legacy_person_row(TEAM, "ada", ["owner"], "active", past.isoformat()), past.isoformat()),
        )
        header = canonical_json(
            {
                "layout_version": 1,
                "task_order": ["task_live_wait"],
                "header": {"schema_version": 3, "task_queue": [], "waiting_top_level_task_ids": ["task_live_wait"]},
            }
        )
        conn.execute(
            "INSERT INTO active_task_runtime (owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, runtime_state_json, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("lead_1", "Lead", TEAM, "TeamArchitect", header, past.isoformat()),
        )
        pjson = canonical_json(
            _task_record_dict(task_id="task_live_wait", owner_person_id="ada", task_context=wait_ctx, conversation_id="conv_live")
        )
        conn.execute(
            "INSERT INTO active_task_runtime_records (owner_agent_id, section, record_id, payload_json, payload_digest) VALUES (?, ?, ?, ?, ?)",
            ("lead_1", "tasks", "task_live_wait", pjson, payload_digest(pjson)),
        )
        conn.execute(
            "INSERT INTO scheduled_messages (schedule_id, payload_json, schedule_json, schedule_name, next_fire_at, created_at, enabled, claim_team_id, owner_canonical_user_id, run_permit_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "sched_live_ada",
                json.dumps({"task_type": "request", "problem_statement": "Live schedule"}),
                json.dumps(_schedule_dict(schedule_id="sched_live_ada", name="Live schedule", owner_id="ada", task_context=sched_ctx)),
                "Live schedule",
                end_3d.isoformat(),
                past.isoformat(),
                1,
                TEAM,
                "ada",
                json.dumps(sched_permit),
            ),
        )
        conn.commit()

    # 0.9 team.env still holds the old signing keys.
    env_file = config.layout.team_env_path
    env_file.write_text(
        f"ACCESS_GATEWAY_SIGNING_KEY={gw_signer.env_private_value}\n"
        f"ACCESS_SCHEDULER_SIGNING_KEY={sched_signer.env_private_value}\n"
        "SECURE_TOOL_BROKER_TOKEN=stb_live_upgrade\n"
        "WEB_CHAT_AUTH_TOKEN=wcat_live_upgrade\n"
        "TEAM_LOCAL_NATS_ENABLED=false\n",
        encoding="utf-8",
    )

    from custom_transport.protocol1.nats_operator import ensure_bundled_nats_operator_keys
    from tests.test_nats_operator_auth_and_rotation import _start_operator_nats, _stop_proc

    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(config.layout)
    nats_proc, broker_url, _nats_port = _start_operator_nats(
        tmp_path / "nats-service",
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=config.transport.queues.partitions,
    )
    try:
        config.transport.nats_url = broker_url
        config.transport.nats_servers = [broker_url]
        config.save(config.config_path)

        for key in list(os.environ):
            if key.startswith("NATS_") or key in REMOVED_SIGNING_KEY_ENV_VARS or any(
                key == f"{name}_FILE" for name in REMOVED_SIGNING_KEY_ENV_VARS
            ):
                monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("NATS_URL", broker_url)
        monkeypatch.setenv("NATS_SERVERS", broker_url)

        verified_certs: dict[str, str] = {}

        def _verify_and_stop_in_supervised(**kwargs: Any) -> int:
            services = kwargs["message_services"]
            try:
                assert authority_tokens_upgrade_done(config) is True
                assert has_legacy_authority_records(config, env=kwargs["manager_env"]) is False
                for svc_key in ("manager_env", "gateway_env", "secure_tool_broker_env", "activity_collector_env"):
                    for removed in REMOVED_SIGNING_KEY_ENV_VARS:
                        assert removed not in kwargs[svc_key]
                assert services.team_services is not None
                assert serving_process(config.layout) == services.team_services.pid

                async def _verify_with_live_hosts() -> tuple[str, str]:
                    async def _join(runtime_name: str, profile: Any):
                        cfg = NatsTransportConfig(
                            servers=[broker_url],
                            name=f"live-check-{runtime_name}",
                            subject_prefix=config.transport.subject_prefix,
                            jetstream_enabled=False,
                            reply_inbox_runtime=runtime_name,
                        )
                        adapter = NatsTransportAdapter(config=cfg, team_id=TEAM)
                        host = MessageHost(config.layout, profile, None, adapter=adapter)
                        live = await host.start(report=False)
                        return adapter, host, live

                    gw_adapter, gw_host, gw_live = await _join(GATEWAY_RUNTIME, gateway_profile(TEAM))
                    ts_adapter, ts_host, ts_live = await _join(TEAM_SERVICES_RUNTIME, team_services_profile(TEAM))
                    try:
                        access_repo = AccessRepository(config.manager_storage_settings)
                        gw_verifier = AuthorityTokenVerifier(
                            gw_host, people=access_repo, installation=gw_live.identity.installation
                        )
                        ts_verifier = AuthorityTokenVerifier(
                            ts_host, people=access_repo, installation=ts_live.identity.installation
                        )

                        with sqlite3.connect(str(manager_db)) as conn:
                            wait_raw = conn.execute(
                                "SELECT payload_json FROM active_task_runtime_records WHERE owner_agent_id = 'lead_1' AND record_id = 'task_live_wait'"
                            ).fetchone()[0]
                            sched_row = conn.execute(
                                "SELECT owner_vouched, run_permit_json FROM scheduled_messages WHERE schedule_id = 'sched_live_ada'"
                            ).fetchone()

                        rec = TaskSnapshotRecord.model_validate_json(wait_raw)
                        assert rec.meta.gateway_context is not None
                        wait_tok = rec.meta.gateway_context.task_context
                        assert wait_tok is not None
                        assert wait_tok.issuer.key_id == gw_live.identity.certificate.key_id
                        assert wait_tok.issuer.membership_epoch == gw_live.identity.certificate.membership_epoch
                        assert gw_live.identity.certificate.replaces is None
                        check_now = datetime.now(timezone.utc)
                        assert await ts_verifier.ensure_issuer_known(wait_tok, now=check_now) is True
                        resolved_wait = resolve_task_identity(
                            verifier=ts_verifier,
                            team_id=TEAM,
                            task_context=wait_tok,
                            schedule_run=None,
                            schedule_runs=None,
                            now=check_now,
                        )
                        assert resolved_wait.person_id == "ada"
                        assert resolved_wait.context_id == "task_context_live_wait"

                        assert sched_row[0] == 1 and sched_row[1] is not None
                        permit_tok = AuthorityToken.model_validate_json(sched_row[1])
                        assert permit_tok.issuer.key_id == ts_live.identity.certificate.key_id
                        assert permit_tok.issuer.membership_epoch == ts_live.identity.certificate.membership_epoch
                        assert ts_live.identity.certificate.replaces is None
                        assert await gw_verifier.ensure_issuer_known(permit_tok, now=check_now) is True
                        verified_permit = gw_verifier.verify_schedule_permit(permit_tok, team_id=TEAM, now=check_now)
                        assert verified_permit.person_id == "ada"
                        assert verified_permit.schedule_id == "sched_live_ada"
                        assert "scheduler" in verified_permit.issuer_roles
                        return gw_live.identity.certificate.certificate_id, ts_live.identity.certificate.certificate_id
                    finally:
                        await gw_adapter.close()
                        await ts_adapter.close()

                gw_cert_id, ts_cert_id = asyncio.run(_verify_with_live_hosts())
                verified_certs["gateway"] = gw_cert_id
                verified_certs["team_services"] = ts_cert_id
            finally:
                services.stop(terminate_process)
            return 0

        monkeypatch.setattr(_sys, "argv", ["launch_headless.py", "--config", str(config.config_path), "--env", str(env_file)])
        monkeypatch.setattr(launch_headless_module, "run_supervised", _verify_and_stop_in_supervised)

        # Real launch_headless.main() runs: POST_AUTHORITY registry phase (authority_tokens) ->
        # MessageServices(after_authority_ready=hook).start() -> real authority -> real converter ->
        # auto-cleans team.env -> real team-services.
        assert launch_headless_module.main() == 0
        assert verified_certs.get("gateway") and verified_certs.get("team_services")
        cleaned_env = env_file.read_text(encoding="utf-8")
        assert "ACCESS_GATEWAY_SIGNING_KEY" not in cleaned_env
        assert "ACCESS_SCHEDULER_SIGNING_KEY" not in cleaned_env
        assert "SECURE_TOOL_BROKER_TOKEN=stb_live_upgrade" in cleaned_env

        # Direct build_process_env without launcher stripping stays strictly fail-closed.
        with pytest.raises(ValueError, match="ACCESS_GATEWAY_SIGNING_KEY"):
            run_bundle_module.build_process_env(
                config,
                env_path=env_file,
                base_env={"ACCESS_GATEWAY_SIGNING_KEY": gw_signer.env_private_value},
                allow_legacy_signing_keys=False,
            )
    finally:
        _stop_proc(nats_proc)


def test_c43_c44_upgrade_schedule_run_partial_stays_open_terminal_closes_and_owner_mismatch_skipped(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C43 + C44: During 0.9->0.10 upgrade, PARTIAL scheduled runs stay open, COMPLETED/CANCELLED close as ended/stopped,
    and a scheduled run whose permit person differs from task.owner_person_id logs a warning and opens no row."""

    from storage.change_ledger import schedule_run_token_digest

    forget_task_context_keys()
    try:
        config = _make_config(tmp_path)
        gw_signer = _Legacy09Signer("gateway", "gateway-c43")
        sched_signer = _Legacy09Signer("scheduler", "scheduler-c43")
        old_env = {
            "ACCESS_CONTEXT_VERIFY_KEYS": json.dumps([gw_signer.verify_entry, sched_signer.verify_entry]),
        }

        now = datetime.now(timezone.utc).replace(microsecond=0)
        past = now - timedelta(hours=1)
        end_3d = now + timedelta(days=3)

        ada_permit = sched_signer.sign_permit(
            permit_id="permit_c43_ada", team_id=TEAM, schedule_id="sched_c43",
            person_id="ada", issued_at=past, expires_at=end_3d,
        )
        bo_permit = sched_signer.sign_permit(
            permit_id="permit_c43_bo", team_id=TEAM, schedule_id="sched_c43_bo",
            person_id="bo", issued_at=past, expires_at=end_3d,
        )

        def _sr(cid: str, permit: dict[str, Any]) -> dict[str, Any]:
            return {
                "permit": permit,
                "context_id": cid,
                "conversation_id": "conv_c43",
                "started_at_utc": past.isoformat(),
            }

        manager_db = config.layout.task_database_path
        manager_db.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(manager_db)) as conn:
            conn.executescript(
                """
                CREATE TABLE active_task_runtime (
                    owner_agent_id TEXT PRIMARY KEY,
                    owner_agent_name TEXT,
                    team_id TEXT,
                    owner_named_agent_type TEXT,
                    runtime_state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE active_task_runtime_records (
                    owner_agent_id TEXT NOT NULL,
                    section TEXT NOT NULL,
                    record_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    payload_digest TEXT NOT NULL,
                    PRIMARY KEY (owner_agent_id, section, record_id)
                );
                """
            )
            header = canonical_json(
                {
                    "layout_version": 1,
                    "task_order": ["task_sr_partial", "task_sr_completed", "task_sr_cancelled", "task_sr_mismatch"],
                    "header": {"schema_version": 3, "task_queue": []},
                }
            )
            conn.execute(
                "INSERT INTO active_task_runtime VALUES (?, ?, ?, ?, ?, ?)",
                ("lead_1", "Lead", TEAM, "TeamArchitect", header, past.isoformat()),
            )
            records = (
                ("task_sr_partial", _task_record_dict(
                    task_id="task_sr_partial", owner_person_id="ada",
                    schedule_run=_sr("schedule_run_c43_partial", ada_permit), state="partial",
                )),
                ("task_sr_completed", _task_record_dict(
                    task_id="task_sr_completed", owner_person_id="ada",
                    schedule_run=_sr("schedule_run_c43_completed", ada_permit), state="completed",
                )),
                ("task_sr_cancelled", _task_record_dict(
                    task_id="task_sr_cancelled", owner_person_id="ada",
                    schedule_run=_sr("schedule_run_c43_cancelled", ada_permit), state="cancelled",
                )),
                ("task_sr_mismatch", _task_record_dict(
                    task_id="task_sr_mismatch", owner_person_id="ada",
                    schedule_run=_sr("schedule_run_c44_mismatch", bo_permit), state="in_progress",
                )),
            )
            for rid, rdoc in records:
                pjson = canonical_json(rdoc)
                conn.execute(
                    "INSERT INTO active_task_runtime_records VALUES (?, ?, ?, ?, ?)",
                    ("lead_1", "tasks", rid, pjson, payload_digest(pjson)),
                )
            conn.commit()

        AccessRepository(config.manager_storage_settings).replace_people(
            TEAM,
            [
                TeamPersonV1(
                    person_ref=new_person_ref(),
                    team_id=TEAM,
                    person_id="ada",
                    standing=PersonStanding.ACTIVE,
                    roles=("owner",),
                    changed_at_utc=past,
                ),
                TeamPersonV1(
                    person_ref=new_person_ref(),
                    team_id=TEAM,
                    person_id="bo",
                    standing=PersonStanding.ACTIVE,
                    roles=("member",),
                    changed_at_utc=past,
                ),
            ],
            at=past,
        )
        identities = SigningIdentities(
            gateway=broker_gateway_identity(TEAM),
            scheduler=broker_scheduler_identity(TEAM),
        )
        with caplog.at_level(logging.WARNING):
            upgrade_authority_tokens(config, env=old_env, identities=identities, now=now)

        assert "event=authority_upgrade_schedule_run_owner_mismatch" in caplog.text

        runtime_repo = create_runtime_state_repository(storage_settings=config.manager_storage_settings)
        snap_rows = runtime_repo.load_task_runtime_by_owner("lead_1")
        snap = RuntimeSnapshotV3.model_validate_json(snap_rows[0].runtime_state_json)
        by_tid = {t.task_id: t for t in snap.tasks}

        with sqlite3.connect(str(manager_db)) as conn:
            req_rows = {
                str(r[0]): (str(r[1]), str(r[2]), str(r[3]), str(r[4]))
                for r in conn.execute(
                    "SELECT request_id, person_id, state, root_task_id, token_digest FROM change_requests WHERE team_id = ?",
                    (TEAM,),
                ).fetchall()
            }

        # C43: PARTIAL stays OPEN with exact root_task_id & token_digest; COMPLETED is ENDED; CANCELLED is STOPPED.
        for cid, tid, expected_state in (
            ("schedule_run_c43_partial", "task_sr_partial", "open"),
            ("schedule_run_c43_completed", "task_sr_completed", "ended"),
            ("schedule_run_c43_cancelled", "task_sr_cancelled", "stopped"),
        ):
            assert cid in req_rows
            person_id, state, root_tid, digest = req_rows[cid]
            assert person_id == "ada"
            assert state == expected_state
            assert root_tid == tid
            converted_sr = by_tid[tid].meta.gateway_context.schedule_run
            assert converted_sr is not None
            assert digest == schedule_run_token_digest(cid, converted_sr.permit)

        # C44: Mismatched permit owner (bo permit on ada task) opens NO change_requests row!
        assert "schedule_run_c44_mismatch" not in req_rows

        # Re-saving the PARTIAL task (without the mismatched task) with verifier=None succeeds and keeps row open!
        set_process_verifier(None)
        clean_snap = snap.model_copy(
            update={"tasks": [t for t in snap.tasks if t.task_id != "task_sr_mismatch"]}
        )
        runtime_repo.save_task_runtime(
            owner_agent_id="lead_1",
            owner_agent_name="Lead",
            team_id=TEAM,
            owner_named_agent_type="TeamArchitect",
            runtime_state_json=clean_snap.model_dump_json(),
            expect_existing=True,
        )
        with sqlite3.connect(str(manager_db)) as conn:
            partial_state = conn.execute(
                "SELECT state FROM change_requests WHERE team_id = ? AND request_id = 'schedule_run_c43_partial'",
                (TEAM,),
            ).fetchone()[0]
        assert partial_state == "open"
    finally:
        forget_task_context_keys()


def test_cleanup_removed_signing_key_env_file_and_strip_ambient_helpers(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A1 + ambient safeguard: cleanup_removed_signing_key_env_file strips all 6 retired
    signing-key variables from team.env in place (preserving comments, other keys, mode, and
    symlinks without deleting referenced key files or logging secrets), and
    strip_ambient_removed_signing_key_env strips all 6 vars in memory with a names-only warning."""

    import stat

    from instance_upgrades.authority_tokens import (
        cleanup_removed_signing_key_env_file,
        strip_ambient_removed_signing_key_env,
    )

    test_logger = logging.getLogger("test.authority_signing_key_cleanup")

    # Referenced key files on disk must NEVER be deleted.
    gw_key_file = tmp_path / "gateway.key"
    sched_key_file = tmp_path / "scheduler.key"
    verify_key_file = tmp_path / "verify.json"
    gw_key_file.write_text("gw-file-secret", encoding="utf-8")
    sched_key_file.write_text("sched-file-secret", encoding="utf-8")
    verify_key_file.write_text("[]", encoding="utf-8")

    real_env = tmp_path / "real_team.env"
    real_env.write_text(
        "# Keep header comment\n"
        "# ACCESS_GATEWAY_SIGNING_KEY=commented-example\n"
        "OPENAI_API_KEY=sk-keep\n"
        "ACCESS_GATEWAY_SIGNING_KEY=gw:super-secret-gw\n"
        f"ACCESS_GATEWAY_SIGNING_KEY_FILE={gw_key_file}\n"
        "export ACCESS_SCHEDULER_SIGNING_KEY=sched:super-secret-sched\n"
        f"ACCESS_SCHEDULER_SIGNING_KEY_FILE={sched_key_file}\n"
        "ACCESS_CONTEXT_VERIFY_KEYS=\n"
        f"ACCESS_CONTEXT_VERIFY_KEYS_FILE={verify_key_file}\n"
        "SECURE_TOOL_BROKER_TOKEN=stb-keep\n",
        encoding="utf-8",
    )
    os.chmod(real_env, 0o600)
    symlink_env = tmp_path / "team.env"
    symlink_env.symlink_to(real_env)

    with caplog.at_level(logging.INFO, logger=test_logger.name):
        removed = cleanup_removed_signing_key_env_file(symlink_env, logger=test_logger)

    assert removed == [
        "ACCESS_GATEWAY_SIGNING_KEY",
        "ACCESS_GATEWAY_SIGNING_KEY_FILE",
        "ACCESS_SCHEDULER_SIGNING_KEY",
        "ACCESS_SCHEDULER_SIGNING_KEY_FILE",
        "ACCESS_CONTEXT_VERIFY_KEYS",
        "ACCESS_CONTEXT_VERIFY_KEYS_FILE",
    ]
    assert symlink_env.is_symlink()
    assert symlink_env.resolve() == real_env.resolve()
    assert stat.S_IMODE(real_env.stat().st_mode) == 0o600
    assert real_env.read_text(encoding="utf-8") == (
        "# Keep header comment\n"
        "# ACCESS_GATEWAY_SIGNING_KEY=commented-example\n"
        "OPENAI_API_KEY=sk-keep\n"
        "SECURE_TOOL_BROKER_TOKEN=stb-keep\n"
    )
    assert gw_key_file.read_text(encoding="utf-8") == "gw-file-secret"
    assert sched_key_file.read_text(encoding="utf-8") == "sched-file-secret"
    assert verify_key_file.read_text(encoding="utf-8") == "[]"
    assert "event=upgrade_removed_signing_key_env_vars" in caplog.text
    for secret in ("super-secret-gw", "super-secret-sched", str(gw_key_file), str(sched_key_file)):
        assert secret not in caplog.text

    # Second run is a clean no-op without rewriting or changing mtime.
    mtime_before = real_env.stat().st_mtime_ns
    assert cleanup_removed_signing_key_env_file(symlink_env, logger=test_logger) == []
    assert real_env.stat().st_mtime_ns == mtime_before

    # None, missing path, and directory are safe no-ops.
    assert cleanup_removed_signing_key_env_file(None, logger=test_logger) == []
    assert cleanup_removed_signing_key_env_file(tmp_path / "does-not-exist.env", logger=test_logger) == []
    assert cleanup_removed_signing_key_env_file(tmp_path, logger=test_logger) == []

    # Unwritable env_path surfaces clear names-only ValueError without leaking secrets.
    ro_env = tmp_path / "ro.env"
    ro_env.write_text(
        "ACCESS_GATEWAY_SIGNING_KEY=gw:secret-ro-value\n"
        "ACCESS_SCHEDULER_SIGNING_KEY_FILE=/run/secrets/ro_sched\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "internal_credentials.merge_env_file",
        lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("read-only file system")),
    )
    with pytest.raises(
        ValueError, match="ACCESS_GATEWAY_SIGNING_KEY, ACCESS_SCHEDULER_SIGNING_KEY_FILE"
    ) as write_exc:
        cleanup_removed_signing_key_env_file(ro_env, logger=test_logger)
    assert "secret-ro-value" not in str(write_exc.value)
    assert "/run/secrets/ro_sched" not in str(write_exc.value)

    # Unreadable env_path surfaces ValueError cleanly.
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, *a, **kw: (_ for _ in ()).throw(PermissionError("permission denied"))
        if self == ro_env
        else open(self, encoding=kw.get("encoding", "utf-8")).read(),
    )
    with pytest.raises(ValueError, match="Could not read"):
        cleanup_removed_signing_key_env_file(ro_env, logger=test_logger)

    # Ambient strip pops all 6 vars (including whitespace-only ones) and warns only on non-empty vars.
    caplog.clear()
    ambient = {
        "PATH": "/usr/bin",
        "ACCESS_GATEWAY_SIGNING_KEY_FILE": "/run/secrets/gw_secret",
        "ACCESS_SCHEDULER_SIGNING_KEY": "sched:secret-ambient-val",
        "ACCESS_CONTEXT_VERIFY_KEYS": "   ",
    }
    with caplog.at_level(logging.WARNING, logger=test_logger.name):
        stripped = strip_ambient_removed_signing_key_env(ambient, logger=test_logger)
    assert stripped == ["ACCESS_GATEWAY_SIGNING_KEY_FILE", "ACCESS_SCHEDULER_SIGNING_KEY"]
    assert ambient == {"PATH": "/usr/bin"}
    assert "event=upgrade_ignored_removed_signing_key_env_vars" in caplog.text
    assert "Compose file, deployment environment, or Docker secrets" in caplog.text
    assert "/run/secrets/gw_secret" not in caplog.text
    assert "secret-ambient-val" not in caplog.text

    # Ambient strip with no retired vars is silent.
    caplog.clear()
    clean_ambient = {"PATH": "/usr/bin"}
    with caplog.at_level(logging.WARNING, logger=test_logger.name):
        assert strip_ambient_removed_signing_key_env(clean_ambient, logger=test_logger) == []
    assert caplog.text == ""


def test_prepare_authority_tokens_cleans_team_env_only_after_upgrade_completes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A2: the authority_tokens registry step cleans team.env immediately on the no-legacy-rows
    path and after the converter hook writes the completion marker on the deferred legacy-rows path,
    but never modifies team.env if conversion fails, exits without writing the marker, or leaves a
    pending report."""

    import subprocess

    # 1. Immediate no-legacy-rows path cleans team.env and leaves referenced key file intact.
    imm_config = _make_config(tmp_path / "immediate")
    imm_key_file = tmp_path / "imm_gw.key"
    imm_key_file.write_text("gw:immediate-secret", encoding="utf-8")
    imm_env_file = imm_config.layout.team_env_path
    imm_env_file.write_text(
        "# immediate comment\n"
        f"ACCESS_GATEWAY_SIGNING_KEY_FILE={imm_key_file}\n"
        "SECURE_TOOL_BROKER_TOKEN=stb_imm\n",
        encoding="utf-8",
    )
    imm_inherited = {
        "SECURE_TOOL_BROKER_TOKEN": "stb_imm",
        "ACCESS_GATEWAY_SIGNING_KEY_FILE": str(imm_key_file),
    }
    with caplog.at_level(logging.INFO, logger="docker.launch_headless"):
        hook = _run_authority_tokens_step(
            imm_config, imm_config.config_path, imm_inherited, env_path=imm_env_file
        )
    assert hook is None
    assert authority_tokens_upgrade_done(imm_config) is True
    assert imm_env_file.read_text(encoding="utf-8") == "# immediate comment\nSECURE_TOOL_BROKER_TOKEN=stb_imm\n"
    assert imm_key_file.is_file()
    assert "event=upgrade_removed_signing_key_env_vars" in caplog.text

    # 2. Deferred legacy-rows path: never cleans before conversion succeeds and writes marker.
    def_config = _make_config(tmp_path / "deferred")
    def_config.security_layer.sealbox.manage_service = False
    manager_db = Path(def_config.manager_storage_settings.sqlite_path or "")
    _init_09_sqlite(manager_db)
    gw_signer = _Legacy09Signer("gateway", "gateway-def-clean")
    now = datetime.now(timezone.utc)
    ctx = gw_signer.sign_context(
        context_id="task_context_def_clean",
        team_id=TEAM,
        person_id="ada",
        issued_at=now - timedelta(hours=1),
        expires_at=now + timedelta(days=2),
    )
    with sqlite3.connect(str(manager_db)) as conn:
        conn.execute(
            "INSERT INTO scheduled_messages (schedule_id, payload_json, schedule_json, schedule_name, next_fire_at, created_at, enabled, claim_team_id, owner_canonical_user_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("sched_def_clean", "{}", json.dumps(_schedule_dict(schedule_id="sched_def_clean", name="Def", owner_id="ada", task_context=ctx)), "Def", now.isoformat(), now.isoformat(), 1, TEAM, "ada"),
        )
        conn.commit()

    def_key_file = tmp_path / "def_sched.key"
    def_key_file.write_text("sched:deferred-secret", encoding="utf-8")
    def_env_file = def_config.layout.team_env_path
    original_def_env = (
        f"ACCESS_GATEWAY_SIGNING_KEY={gw_signer.env_private_value}\n"
        f"ACCESS_SCHEDULER_SIGNING_KEY_FILE={def_key_file}\n"
        "SECURE_TOOL_BROKER_TOKEN=stb_def\n"
    )
    def_env_file.write_text(original_def_env, encoding="utf-8")
    def_inherited = {
        "SECURE_TOOL_BROKER_TOKEN": "stb_def",
        "ACCESS_GATEWAY_SIGNING_KEY": gw_signer.env_private_value,
        "ACCESS_SCHEDULER_SIGNING_KEY_FILE": str(def_key_file),
    }
    def_hook = _run_authority_tokens_step(
        def_config, def_config.config_path, def_inherited, env_path=def_env_file
    )
    assert def_hook is not None
    # Before hook executes, team.env still holds the legacy keys.
    assert def_env_file.read_text(encoding="utf-8") == original_def_env

    # (a) Failed subprocess leaves team.env untouched.
    with monkeypatch.context() as mp:
        mp.setattr(
            "docker.launch_headless.subprocess.run",
            lambda command, **_kw: subprocess.CompletedProcess(command, 1),
        )
        with pytest.raises(RuntimeError, match="exited with status 1"):
            def_hook()
    assert def_env_file.read_text(encoding="utf-8") == original_def_env

    # (b) Exit 0 with no marker written (or with a pending report) leaves team.env untouched.
    with monkeypatch.context() as mp:
        mp.setattr(
            "docker.launch_headless.subprocess.run",
            lambda command, **_kw: subprocess.CompletedProcess(command, 0),
        )
        def_hook()
    assert def_env_file.read_text(encoding="utf-8") == original_def_env

    # Marker + pending report -> still must NOT clean team.env.
    marker = def_config.layout.authority_tokens_upgrade_path
    pending = def_config.layout.authority_tokens_pending_report_path
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"team_id": TEAM}), encoding="utf-8")
    pending.write_text(
        json.dumps(
            {
                "team_id": TEAM,
                "issues": [{"category": "unverifiable", "table": "scheduled_messages", "record_id": "s1", "reason": "bad"}],
            }
        ),
        encoding="utf-8",
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            "docker.launch_headless.subprocess.run",
            lambda command, **_kw: subprocess.CompletedProcess(command, 0),
        )
        def_hook()
    assert def_env_file.read_text(encoding="utf-8") == original_def_env

    # (c) Successful subprocess that writes marker and leaves no pending report cleans team.env!
    marker.unlink()
    pending.unlink()

    def _succeed_and_write_marker(command: list[str], **_kw: Any) -> subprocess.CompletedProcess[bytes]:
        marker.write_text(json.dumps({"team_id": TEAM}), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    caplog.clear()
    with monkeypatch.context() as mp:
        mp.setattr("docker.launch_headless.subprocess.run", _succeed_and_write_marker)
        with caplog.at_level(logging.INFO, logger="docker.launch_headless"):
            def_hook()
    assert def_env_file.read_text(encoding="utf-8") == "SECURE_TOOL_BROKER_TOKEN=stb_def\n"
    assert def_key_file.is_file()
    assert "event=upgrade_removed_signing_key_env_vars" in caplog.text


def test_launchers_self_heal_team_env_strip_ambient_and_respect_env_source_variants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A2 + C01/C03/C05: on a second start after the upgrade marker exists, both run_bundle.main()
    and launch_headless.main() self-heal team.env (or an explicit --env file), strip ambient
    container/Docker-secret signing-key variables with a warning without leaking them to child
    processes, leave ignored team.env untouched under launch.secrets_source=environment, and never
    clean/strip when a pending report remains."""

    import sys as _sys

    import docker.launch_headless as launch_headless_module
    import docker.run_bundle as run_bundle_module
    from runtime_settings.security import removed_signing_key_env_names

    all_six = removed_signing_key_env_names()

    def _clear_ambient() -> None:
        for var in all_six:
            monkeypatch.delenv(var, raising=False)

    # --- 1. run_bundle.main() post-marker self-heal + ambient strip + clean handoff to launch_headless ---
    bundle_cfg = _make_config(tmp_path / "bundle_heal")
    bundle_cfg.security_layer.sealbox.manage_service = False
    gw_secret_file = tmp_path / "bundle_gw.key"
    sched_secret_file = tmp_path / "bundle_sched.key"
    gw_secret_file.write_text("gw-bundle-secret", encoding="utf-8")
    sched_secret_file.write_text("sched-bundle-secret", encoding="utf-8")

    bundle_env_file = bundle_cfg.layout.team_env_path
    bundle_env_file.write_text(
        "# bundle comment\n"
        f"ACCESS_GATEWAY_SIGNING_KEY_FILE={gw_secret_file}\n"
        f"ACCESS_SCHEDULER_SIGNING_KEY_FILE={sched_secret_file}\n"
        "SECURE_TOOL_BROKER_TOKEN=stb_bundle_heal\n"
        "TEAM_LOCAL_NATS_ENABLED=false\n",
        encoding="utf-8",
    )
    bundle_cfg.launch.env_file_path = str(bundle_env_file)
    bundle_cfg.save()
    bundle_marker = bundle_cfg.layout.authority_tokens_upgrade_path
    bundle_marker.parent.mkdir(parents=True, exist_ok=True)
    bundle_marker.write_text(json.dumps({"team_id": TEAM}), encoding="utf-8")
    # Write gateway-work and protocol1-ids markers so launch_headless runs cleanly in handoff.
    bundle_cfg.layout.gateway_work_upgrade_path.write_text(json.dumps({"team_id": TEAM}), encoding="utf-8")
    bundle_cfg.layout.protocol1_ids_check_path.write_text(json.dumps({"team_id": TEAM}), encoding="utf-8")

    _clear_ambient()
    monkeypatch.setenv("ACCESS_GATEWAY_SIGNING_KEY_FILE", "/run/secrets/access_gateway_signing_key")
    monkeypatch.setenv("ACCESS_SCHEDULER_SIGNING_KEY_FILE", "/run/secrets/access_scheduler_signing_key")
    monkeypatch.setenv("TEAM_BUNDLE_SERVICE_ROOT", str(tmp_path / "bundle_services"))

    captured_bundle: dict[str, Any] = {}
    monkeypatch.setattr(
        run_bundle_module,
        "run_supervised_bundle",
        lambda **kw: (captured_bundle.update(kw), 0)[1],
    )
    monkeypatch.setattr(_sys, "argv", ["run_bundle.py", "--config", str(bundle_cfg.config_path)])
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert run_bundle_module.main() == 0

    assert bundle_env_file.read_text(encoding="utf-8") == (
        "# bundle comment\n"
        "SECURE_TOOL_BROKER_TOKEN=stb_bundle_heal\n"
        "TEAM_LOCAL_NATS_ENABLED=false\n"
    )
    assert gw_secret_file.is_file() and sched_secret_file.is_file()
    assert "event=upgrade_removed_signing_key_env_vars" in caplog.text
    assert "event=upgrade_ignored_removed_signing_key_env_vars" in caplog.text
    assert "/run/secrets/access_gateway_signing_key" not in caplog.text
    for var in all_six:
        assert var not in captured_bundle["runtime_env"]

    # Handoff to launch_headless.main() with captured runtime_env emits NO duplicate cleanup or warning.
    caplog.clear()
    _clear_ambient()
    for k, v in captured_bundle["runtime_env"].items():
        monkeypatch.setenv(k, v)

    class _NoopMsgServices:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def start(self, *, stop_requested: Any = None) -> bool:
            return True

        def stop(self, _terminate: Any) -> None:
            pass

    captured_lh_supervised: dict[str, Any] = {}
    monkeypatch.setattr(launch_headless_module, "MessageServices", _NoopMsgServices)
    monkeypatch.setattr(launch_headless_module, "validate_memory_graph_embedding_preflight", lambda *a, **kw: None)
    monkeypatch.setattr(launch_headless_module, "ensure_managed_sealbox_service", lambda *a, **kw: None)
    monkeypatch.setattr(launch_headless_module, "ensure_openshell_gateway", lambda *a, **kw: None)
    monkeypatch.setattr(launch_headless_module, "ensure_openshell_sandbox", lambda *a, **kw: None)
    monkeypatch.setattr(
        launch_headless_module,
        "run_supervised",
        lambda **kw: (captured_lh_supervised.update(kw), 0)[1],
    )
    monkeypatch.setattr(
        _sys,
        "argv",
        ["launch_headless.py", "--config", str(bundle_cfg.config_path), "--env", str(bundle_env_file)],
    )
    with caplog.at_level(logging.INFO):
        assert launch_headless_module.main() == 0
    assert "event=upgrade_removed_signing_key_env_vars" not in caplog.text
    assert "event=upgrade_ignored_removed_signing_key_env_vars" not in caplog.text
    for svc_key in ("manager_env", "gateway_env", "secure_tool_broker_env", "activity_collector_env"):
        for var in all_six:
            assert var not in captured_lh_supervised[svc_key]

    # --- 2. Direct launch_headless.main() self-heals explicit --env outside instance root + strips ambient ---
    lh_cfg = _make_config(tmp_path / "lh_direct")
    lh_cfg.security_layer.sealbox.manage_service = False
    ignored_default_env = lh_cfg.layout.team_env_path
    ignored_default_env.write_text("ACCESS_GATEWAY_SIGNING_KEY=keep-untouched\n", encoding="utf-8")
    explicit_env = tmp_path / "external_override.env"
    explicit_env.write_text(
        "ACCESS_GATEWAY_SIGNING_KEY_FILE=/run/secrets/gw\n"
        "SECURE_TOOL_BROKER_TOKEN=stb_lh_direct\n"
        "TEAM_LOCAL_NATS_ENABLED=false\n",
        encoding="utf-8",
    )
    lh_cfg.layout.authority_tokens_upgrade_path.parent.mkdir(parents=True, exist_ok=True)
    lh_cfg.layout.authority_tokens_upgrade_path.write_text(json.dumps({"team_id": TEAM}), encoding="utf-8")
    lh_cfg.layout.gateway_work_upgrade_path.write_text(json.dumps({"team_id": TEAM}), encoding="utf-8")
    lh_cfg.layout.protocol1_ids_check_path.write_text(json.dumps({"team_id": TEAM}), encoding="utf-8")

    _clear_ambient()
    monkeypatch.setenv("ACCESS_SCHEDULER_SIGNING_KEY_FILE", "/run/secrets/lh_sched")
    monkeypatch.setattr(
        _sys,
        "argv",
        ["launch_headless.py", "--config", str(lh_cfg.config_path), "--env", str(explicit_env)],
    )
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert launch_headless_module.main() == 0
    assert explicit_env.read_text(encoding="utf-8") == (
        "SECURE_TOOL_BROKER_TOKEN=stb_lh_direct\nTEAM_LOCAL_NATS_ENABLED=false\n"
    )
    # Default team.env inside instance root was NOT touched when --env pointed elsewhere.
    assert ignored_default_env.read_text(encoding="utf-8") == "ACCESS_GATEWAY_SIGNING_KEY=keep-untouched\n"
    assert "event=upgrade_removed_signing_key_env_vars" in caplog.text
    assert "event=upgrade_ignored_removed_signing_key_env_vars" in caplog.text
    assert "ACCESS_SCHEDULER_SIGNING_KEY_FILE" not in os.environ

    # --- 3. launch.secrets_source=environment: strips ambient with warning, touches no team.env ---
    env_src_cfg = _make_config(tmp_path / "env_source")
    env_src_cfg.launch.secrets_source = "environment"
    env_src_cfg.launch.env_file_path = None
    env_src_cfg.save()
    leftover_team_env = env_src_cfg.layout.team_env_path
    leftover_team_env.write_text("ACCESS_GATEWAY_SIGNING_KEY=untouched-file\n", encoding="utf-8")
    leftover_mtime = leftover_team_env.stat().st_mtime_ns
    env_src_cfg.layout.authority_tokens_upgrade_path.parent.mkdir(parents=True, exist_ok=True)
    env_src_cfg.layout.authority_tokens_upgrade_path.write_text(json.dumps({"team_id": TEAM}), encoding="utf-8")

    _clear_ambient()
    monkeypatch.setenv("ACCESS_GATEWAY_SIGNING_KEY_FILE", "/run/secrets/env_src_gw")
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "stb_env_src")
    captured_bundle.clear()
    monkeypatch.setattr(_sys, "argv", ["run_bundle.py", "--config", str(env_src_cfg.config_path)])
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert run_bundle_module.main() == 0
    assert leftover_team_env.read_text(encoding="utf-8") == "ACCESS_GATEWAY_SIGNING_KEY=untouched-file\n"
    assert leftover_team_env.stat().st_mtime_ns == leftover_mtime
    assert "event=upgrade_removed_signing_key_env_vars" not in caplog.text
    assert "event=upgrade_ignored_removed_signing_key_env_vars" in caplog.text
    assert "ACCESS_GATEWAY_SIGNING_KEY_FILE" not in captured_bundle["runtime_env"]

    # --- 4. Pending report present: neither team.env nor ambient env is cleaned/stripped yet ---
    pend_cfg = _make_config(tmp_path / "pending_report")
    pend_env_file = pend_cfg.layout.team_env_path
    pend_original = "ACCESS_GATEWAY_SIGNING_KEY=gw-pend:111\nSECURE_TOOL_BROKER_TOKEN=stb_pend\n"
    pend_env_file.write_text(pend_original, encoding="utf-8")
    pend_cfg.launch.env_file_path = str(pend_env_file)
    pend_cfg.save()
    pend_cfg.layout.authority_tokens_upgrade_path.parent.mkdir(parents=True, exist_ok=True)
    pend_cfg.layout.authority_tokens_upgrade_path.write_text(json.dumps({"team_id": TEAM}), encoding="utf-8")
    pend_cfg.layout.authority_tokens_pending_report_path.write_text(
        json.dumps(
            {
                "team_id": TEAM,
                "issues": [{"category": "expired", "table": "scheduled_messages", "record_id": "s1", "reason": "exp"}],
            }
        ),
        encoding="utf-8",
    )
    _clear_ambient()
    monkeypatch.setenv("ACCESS_SCHEDULER_SIGNING_KEY_FILE", "/run/secrets/pend_sched")
    captured_bundle.clear()
    monkeypatch.setattr(_sys, "argv", ["run_bundle.py", "--config", str(pend_cfg.config_path)])
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert run_bundle_module.main() == 0
    assert pend_env_file.read_text(encoding="utf-8") == pend_original
    assert captured_bundle["runtime_env"]["ACCESS_SCHEDULER_SIGNING_KEY_FILE"] == "/run/secrets/pend_sched"
    assert "event=upgrade_removed_signing_key_env_vars" not in caplog.text
    assert "event=upgrade_ignored_removed_signing_key_env_vars" not in caplog.text
