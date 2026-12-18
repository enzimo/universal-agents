"""Live operator-mode NATS 2.15.3 verification suite for Phase 3 Step 12.

Directly verifies four focused Step 12 scenarios against real isolated ``nats-server`` v2.15.3
processes running strictly in operator mode with per-process scoped user JWTs (complementing the
earlier Phase 2 and Phase 3 live and unit test suites mapped across the 24-item Appendix A parity
checklist in ``README_ARCHITECTURE.md``):

1. **Wire-tap privacy & legacy-absence audit** across realistic end-to-end protocol 1 flows:
   - outbound gateway sanitization via ``GatewayRequestContextService.build_gateway_context`` for
     both Telegram (handle, chat ID, thread ID, ``session_key``) and WhatsApp (phone number,
     ``session_key``), plus ``delivery_ref=None`` ``session_key`` mapping on both credential-form
     and tool-setup results;
   - chat request with ``UA1_BLOBS`` attachment -> ``task.question`` -> ``task.answer`` ->
     ``person.notify`` -> ``task.result`` -> ``delivery.receipt``;
   - credential form (``credential.form.request`` with ``UA1_BLOBS`` ``template_variant`` ->
     ``credential.form.result``) and tool setup (``tool.setup.request`` -> ``tool.setup.result``);
   - worker-pool delegation (Decision 43 no-authority pool primary + ``work.team`` copy) ->
     ``task.claimed`` -> ``custody.confirmed`` -> voluntary ``task.handback`` + lead
     ``body.reassignment`` redispatch;
   - separate delegated task exercising gateway ``tasks.steer`` (``task.steer``), gone-holder
     ``custody.decide`` takeover (``custody.moved`` + ``custody.confirmed(reassigned)``), and
     gateway ``tasks.cancel`` (``task.stop``);
   - gateway ``access.resolved`` (``access_request`` authority token) -> ``team_services`` ->
     ``access.decision`` on the waiting holder's control queue.
   Installs a real read-only NATS JWT v2 observer (``pub: {"deny": [">"]}``, ``sub: {"allow": [">"]}``),
   verifies NATS rejects a probe publish from it, drains its subscription cleanly, scans raw bytes,
   subjects, NATS headers, ``$O.UA1_BLOBS.C.*`` chunks, and decoded agent-side prompt/delivery
   objects for zero leaks of planted identifiers (including encoded and digits-only variants), and
   asserts zero legacy ``MessageEnvelope`` / ``<P>_WORK`` / ``<P>_DEAD_LETTER`` / ``.operational``
   traffic.

2. **0.9 upgrade fixture end-to-end & idempotent second start** under live operator-mode
   NATS 2.15.3: starts from ``tests/fixtures/upgrade/0.9-sqlite.sql`` seeded with a waiting task
   snapshot, deferred messages with attachment context, handback, vouched schedule with saved
   context and permit, change request, conversation link, and gateway delivery plus pre-0.10
   bundled ``jetstream/$G`` streams (``AGENTS_WORK`` with a queued 0.9 message and
   ``AGENTS_DEAD_LETTER``) and retired ``auth/credentials.json``; verifies
   ``check_ids_before_upgrade``, operator-mode switch (including ``0o600``/``0o700`` permissions),
   ``upgrade_authority_tokens``, ``upgrade_gateway_work`` (draining ``$G`` into ``UA1_DLQ_<team>``
   with ``dlq.notice`` and administrator Access Inbox notices without quoting raw text, migrating
   ``runtime_task_custody`` into ``team_services_task_custody``, and deleting ``$G``), verifies
   converted rows across all upgraded tables, confirms post-upgrade legacy env-var refusal, and
   restarts NATS plus a fresh ``InstallationAuthority`` to prove a second start leaves SQLite
   state, DLQ messages, and notices unchanged.

3. **500,000-character Knowledge page round-trip through ``UA1_BLOBS``** under live
   operator-mode NATS 2.15.3 with real per-process scoped user JWTs for ``InstallationAuthority``,
   ``team_services``, and ``UserGateway``.

4. **Measured real production operator-mode user JWT byte size** at 96 partitions + 10 pools,
   128 partitions (``MAX_PARTITION_COUNT``) + 10 pools, and ``gateway`` at max teams (3 edges/team
   and 1 edge/team = 27 teams), verified against both ``max_credential_bytes`` (65,536 bytes) and
   the wrapped NATS ``CONNECT`` line against ``contract_server_settings().max_control_line``
   (69,632 bytes) on live operator-mode NATS 2.15.3 with post-connect live JetStream checks on all
   four roles including ``gateway``.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import sqlite3
import stat
import time
from collections import Counter
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Mapping, Optional, cast
from urllib.parse import quote as url_quote

import nats
import pytest

from access_catalog.catalog import load_catalog
from access_control.authority_verifier import (
    AuthorityTokenVerifier,
    use_process_verifier,
)
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from access_control.entities import AgentPrincipal, PersonPrincipal, agent_role_resolver
from ua_kernel.agent_constants import AGENT_ROLE_TEAM_LEAD, AGENT_ROLE_WORKER
from access_control.folders import clear_spelling_cache
from access_control.inbox import StoredAccessInbox
from access_control.ownership import request_context_id
from access_control.people_directory import PeopleDirectory
from access_control.requests import AccessRequests
from access_control.task_identity import resolve_task_identity
from assistant_gateway.access_inbox import (
    GatewayAccessInbox,
    GatewayAccessInboxSettings,
)
from assistant_gateway.access_setup import MembershipRoles
from assistant_gateway.application.delivery_presentation import (
    GatewayDeliveryPresentation,
)
from assistant_gateway.application.delivery_projection import (
    GatewayDeliveryProjection,
    GatewayDeliveryProjectionSettings,
)
from assistant_gateway.application.delivery_service import GatewayDeliveryService
from assistant_gateway.application.manager_client import (
    GatewayManagerClient,
    GatewayManagerClientSettings,
)
from assistant_gateway.application.request_context import (
    GatewayRequestContextService,
    GatewayRequestContextSettings,
    GatewayRequestRoute,
)
from assistant_gateway.application.request_service import GatewayRequestService
from assistant_gateway.application.route_context import GatewayRouteContextV1
from assistant_gateway.attachments import stage_verified_blob_attachment
from assistant_gateway.gateway import UserGateway
from assistant_gateway.message_host import GATEWAY_RUNTIME, gateway_profile
from assistant_gateway.nats_manager_runtime import NatsGatewayManagerRuntime
from assistant_gateway.protocol1_work import GatewayProtocol1WorkBridge
from assistant_gateway.store import GatewayStateStore
from custom_agents.conversation_store import ConversationStore
from custom_agents.prompt_context_sanitization import render_current_request_context
from custom_agents.protocol1_control_work import (
    DecodedAccessDecision,
    DecodedTaskSteer,
    DecodedTaskStop,
)
from custom_agents.protocol1_custody_runtime import Protocol1CustodyCoordinator
from custom_agents.protocol1_work import (
    DecodedProtocol1TaskAnswer,
    DecodedProtocol1TaskRequest,
    create_agent_protocol1_work_bridge,
)
from custom_agents.request_prompt_context import (
    build_request_conversation_context,
    build_request_time_context,
)
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessReviewChoice,
    PersonStanding,
    TargetKind,
    TargetRefV1,
    TeamPersonV1,
)
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.control_v1 import (
    KnowledgeCommandAction,
    KnowledgeCommandPayload,
)
from custom_messages.contracts.credentials_v1 import (
    CredentialTemplateVariant,
    SecureCredentialCollectionRequest,
    SecureCredentialCollectionResult,
    SecureCredentialFieldSpec,
    ToolSetupRequestV1,
    ToolSetupResultV1,
)
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.redispatch_v1 import TaskRedispatchNoticeV1
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3
from custom_messages.contracts.task_v1 import Task, TaskQuery
from custom_messages.enums import MessageMetaType, RequesterType, TaskQueryReason
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, verify_authority_token
from custom_messages.wire.kinds import MAX_PARTITION_COUNT, PROTOCOL
from custom_messages.wire.models import AuthorityToken, AuthorityTokenBoundToRootTask
from custom_messages.wire.partitions import (
    account_mappings,
    agent_partition,
    every_partition,
)
from custom_messages.wire.permissions import HostPlacement, host_permissions
from custom_messages.wire.queues import QueueLimits
from custom_transport.nats_adapter import (
    NatsJwtCredentialSource,
    NatsTransportAdapter,
    NatsTransportConfig,
)
from custom_transport.protocol1.authority_tokens import (
    command_binding_id,
    command_token,
    root_task_token,
)
from custom_transport.protocol1.blobs import BlobOwner
from custom_transport.protocol1.delivery_refs import (
    DeliveryRefs,
    ensure_delivery_ref_key,
)
from custom_transport.protocol1.host_keys import ensure_authority_keys, load_host_keys
from custom_transport.protocol1.host_runtime import TEAM_SERVICES_RUNTIME, MessageHost
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.ids import new_message_id
from custom_transport.protocol1.joining import AUTHORITY_RUNTIME
from custom_transport.protocol1.knowledge_blobs import ClientBlobStore
from custom_transport.protocol1.live import LiveHost, utc_now
from custom_transport.protocol1.nats_jwt import NatsSigningKey, encode_user_jwt
from custom_transport.protocol1.nats_operator import (
    AUTHORITY_SYS_RUNTIME,
    BundledNatsOperatorKeys,
    NatsAccountSigningKeys,
    ensure_bundled_nats_operator_keys,
    sign_authority_user_jwt,
    sign_system_user_jwt,
)
from custom_transport.protocol1.state_records import StateRecords
from docker import message_hosts
from docker.nats_service import (
    contract_server_settings,
    write_local_nats_server_config,
)
from ua_kernel.nats_service_config import BUNDLED_NATS_STORE_DIR_ENV
from installation_authority.revocation import AccountBaseClaims, OperatorModeRevoker
from installation_authority.service import InstallationAuthority
from instance_upgrades.authority_tokens import (
    authority_tokens_upgrade_done,
    upgrade_authority_tokens,
)
from instance_upgrades.gateway_work import (
    legacy_dead_letter_stream_name,
    legacy_work_stream_name,
    upgrade_gateway_work,
)
from instance_upgrades.protocol1_ids import check_ids_before_upgrade
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from runtime_settings.instance_config import GatewayInstanceConfig
from runtime_settings.security import reject_removed_signing_key_env_vars
from runtime_settings.transport import reject_removed_nats_auth_env_vars
from storage.access_repository import AccessRepository
from storage.blob_index_repository import BlobIndexRepository
from storage.change_ledger_schema import RequestState
from storage.config import SqliteStorageSettings, StorageSettings
from storage.gateway_state_repository import create_gateway_state_repository
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from storage.runtime_snapshot_layout import canonical_json, payload_digest
from storage.runtime_state_repository import create_runtime_state_repository
from storage.team_custody_repository import TeamCustodyRepository
from team_services.access_decisions import TeamAccessDecisionService
from team_services.blobs import BlobOperations, BlobService
from team_services.custody import (
    CLOCK_SKEW_SECONDS,
    CONNECTED_CUSTODY_WINDOW_SECONDS,
    TeamCustodyService,
)
from team_services.custody_operations import CustodyOperations
from team_services.person_steering import PersonSteeringService
from team_services.process import serve_team, team_operations
from team_services.profile import team_services_profile
from team_services.sessions import PLACEMENT, placement_key
from team_services.stream_withdrawal import StreamWithdrawalService
from team_services.tasks import TaskOperations, TeamTaskStopper
from team_services.team_view import TeamViewTaskWriter
from team_services.work_inbox import TeamWorkInbox
from tests import message_contract_support as fixtures
from tests.access_workflow_support import BINARY, needs_cedar
from tests.broker_access_support import forget_task_context_keys
from tests.gateway_test_support import SimpleIdGen
from tests.own_nats_server import own_nats_server
from tests.queue_limits_support import TEST_QUEUE_LIMITS, queue_limits
from tests.test_authority_token_upgrade import (
    _init_09_sqlite,
    _Legacy09Signer,
    _legacy_person_row,
    _schedule_dict,
    _task_record_dict,
)
from tests.test_live_delegation_custody import (
    ADMIN_ID,
    ADMIN_REF,
    ALICE_ID,
    ALICE_REF,
    LEAD_AGENT_ID,
    POOL_TYPE,
    WORKER1_AGENT_ID,
    WORKER2_AGENT_ID,
    _admit_into_tm,
    _connect_worker2,
    _issue_live_trust,
    _make_task_manager,
    _run_in_stack,
    _seed_people,
    _wait_until,
)
from tests.test_live_message_contract import (
    COUNT,
    EDGE_STREAM,
    INSTALLATION,
    PARTITION_STREAM,
    POOL_STREAM,
    TEAM,
    TRANSPORT,
    connect,
    consumer_config,
    consumer_name,
    consumer_stream,
    isolated_broker,  # noqa: F401 - pytest fixture
    nats_server,
    role_document,
    stream_config,
)
from tests.test_live_step7b_stops_handbacks import (
    _MutableClock,
    _provision_step7b_topology,
    _write_live_host_record,
)
from tests.test_live_step9_access_decisions import _IdentityStore
from tests.test_live_team_services import until_team_services_serve
from ua_kernel.gateway_domain.protocol1_ports import (
    GatewayCredentialFormResultDispatch,
    GatewayDeliveryReceiptDispatch,
    GatewayTaskAnswerDispatch,
    GatewayTaskRequestDispatch,
    GatewayToolSetupResultDispatch,
)
from ua_kernel.gateway_domain.request_state import (
    REQUEST_KIND_INTERACTIVE,
    RUN_STATE_RUNNING,
)
from ua_kernel.instance_layout import InstanceLayout

logger = logging.getLogger(__name__)
pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats]

# Synthetic sensitive channel identifiers planted ONLY on the gateway side.
# Zero occurrences (literal, digits-only, URL-encoded, or base64-encoded) may ever cross into
# agent-side frames, NATS headers, $O.UA1_BLOBS chunks, or agent prompts.
PLANTED_RAW_CHAT_ID = "tg_chat_900100200"
PLANTED_RAW_PHONE = "+15550199887"
PLANTED_RAW_PHONE_DIGITS = "15550199887"
PLANTED_RAW_HANDLE = "@synthetic_handle_01"
PLANTED_RAW_SESSION_KEY = f"telegram:{PLANTED_RAW_CHAT_ID}"
PLANTED_RAW_THREAD_ID = "thr_synthetic_778899"
PLANTED_IDENTIFIERS: tuple[str, ...] = (
    PLANTED_RAW_CHAT_ID,
    PLANTED_RAW_PHONE,
    PLANTED_RAW_PHONE_DIGITS,
    PLANTED_RAW_HANDLE,
    PLANTED_RAW_SESSION_KEY,
    PLANTED_RAW_THREAD_ID,
)


def _build_pii_scan_variants() -> tuple[tuple[str, bytes], ...]:
    variants: list[tuple[str, bytes]] = []
    seen: set[bytes] = set()
    for ident in PLANTED_IDENTIFIERS:
        raw_bytes = ident.encode("utf-8")
        candidates = (
            raw_bytes,
            url_quote(ident, safe="").encode("utf-8"),
            base64.b64encode(raw_bytes).rstrip(b"="),
            base64.urlsafe_b64encode(raw_bytes).rstrip(b"="),
        )
        for cand in candidates:
            if cand not in seen:
                seen.add(cand)
                variants.append((ident, cand))
    return tuple(variants)


PII_SCAN_VARIANTS: tuple[tuple[str, bytes], ...] = _build_pii_scan_variants()

LEGACY_RAW_TOKENS: tuple[bytes, ...] = (
    b"MessageEnvelope",
    b'"msg_header"',
    b'"msg_meta"',
    b'"msg_content"',
    b"AccessRequestResolvedV1",
    b"WorkerTaskHandbackV1",
)

JETSTREAM_SYSTEM_PREFIXES: tuple[str, ...] = (
    "$JS.API.",
    "$JS.ACK.",
    "$JS.EVENT.",
    "$KV.",
    "$O.",
    "_INBOX.",
)
_JS_CONTROL_PREFIXES: tuple[str, ...] = ("$JS.API.", "$JS.ACK.", "$JS.EVENT.")
_JS_REPLY_SCHEMA_KEYS: frozenset[str] = frozenset({"stream_name", "config", "ack_floor", "delivered", "streams", "limits"})
_FORBIDDEN_POOL_KEYS: frozenset[str] = frozenset({"authority", "task_context"})

_REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _cleanup_retention_state() -> Any:
    """Remove repo-root retention_run_manager.json only if this test created it (F7)."""

    retention = _REPO_ROOT / "state" / "retention_run_manager.json"
    existed_before = retention.exists()
    yield
    if not existed_before:
        retention.unlink(missing_ok=True)


def _has_forbidden_nested_key(value: Any, forbidden: frozenset[str]) -> bool:
    if isinstance(value, dict):
        return any(k in forbidden or _has_forbidden_nested_key(v, forbidden) for k, v in value.items())
    if isinstance(value, list):
        return any(_has_forbidden_nested_key(item, forbidden) for item in value)
    return False


def _iter_json_strings(value: Any) -> list[str]:
    found: list[str] = []
    if isinstance(value, str):
        found.append(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            found.append(str(k))
            found.extend(_iter_json_strings(v))
    elif isinstance(value, list):
        for item in value:
            found.extend(_iter_json_strings(item))
    return found


@dataclass
class _CapturedFrame:
    subject: str
    size_bytes: int
    raw: bytes
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class _WireTap:
    """Wildcard wire-tap observer recording counts, bytes, PII leaks, and legacy violations (F2)."""

    captured: list[_CapturedFrame] = field(default_factory=list)
    kind_counts: Counter[str] = field(default_factory=Counter)
    kind_bytes: Counter[str] = field(default_factory=Counter)
    pool_authority_leaks: list[str] = field(default_factory=list)
    access_decision_leaks: list[str] = field(default_factory=list)
    unsigned_or_bad_protocol: list[str] = field(default_factory=list)
    non_system_unexpected_subjects: list[str] = field(default_factory=list)
    pii_leaks: list[tuple[str, str]] = field(default_factory=list)
    legacy_hits: list[tuple[str, str]] = field(default_factory=list)

    def record(self, subject: str, raw: bytes, headers: Optional[Mapping[str, str]] = None) -> None:
        norm_headers = {str(k): str(v) for k, v in (headers or {}).items()}
        self.captured.append(_CapturedFrame(subject=subject, size_bytes=len(raw), raw=raw, headers=norm_headers))
        self._check_legacy_subject(subject)
        if not subject.startswith(_JS_CONTROL_PREFIXES):
            self._check_legacy_payload(subject, raw, norm_headers)
        self._scan_pii(subject, raw, norm_headers)
        self._classify_subject(subject, raw, norm_headers)

    def _check_legacy_subject(self, subject: str) -> None:
        is_legacy_work = (
            "_WORK" in subject
            and not subject.startswith(_JS_CONTROL_PREFIXES)
            and not subject.startswith("ua.v1.")
        )
        if ".operational" in subject or is_legacy_work or "_DEAD_LETTER" in subject or subject.startswith("agents.work."):
            self.legacy_hits.append((subject, "legacy_subject"))

    def _check_legacy_payload(self, subject: str, raw: bytes, headers: dict[str, str]) -> None:
        header_blob = "\n".join(f"{k}:{v}" for k, v in headers.items()).encode("utf-8")
        for token in LEGACY_RAW_TOKENS:
            if token in raw or token in header_blob:
                self.legacy_hits.append((subject, token.decode("utf-8", errors="replace")))

    def _scan_pii(self, subject: str, raw: bytes, headers: dict[str, str]) -> None:
        blobs = [subject.encode("utf-8"), raw]
        blobs.extend(f"{k}:{v}".encode("utf-8") for k, v in headers.items())
        decoded_strings = self._decoded_json_strings(raw)
        for ident, needle in PII_SCAN_VARIANTS:
            if any(needle in blob for blob in blobs):
                self.pii_leaks.append((subject, ident))
        for text in decoded_strings:
            for ident in PLANTED_IDENTIFIERS:
                if ident in text:
                    self.pii_leaks.append((subject, f"json:{ident}"))

    @staticmethod
    def _decoded_json_strings(raw: bytes) -> list[str]:
        if not raw or not raw.lstrip().startswith((b"{", b"[")):
            return []
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except Exception:
            return []
        return _iter_json_strings(parsed)

    def _classify_subject(self, subject: str, raw: bytes, headers: dict[str, str]) -> None:
        if subject.startswith("ua.v1."):
            self._inspect_protocol1_frame(subject, raw)
        elif subject.startswith("_INBOX."):
            self._inspect_inbox_reply(subject, raw, headers)
        elif not subject.startswith(JETSTREAM_SYSTEM_PREFIXES):
            self.non_system_unexpected_subjects.append(subject)

    def _inspect_protocol1_frame(self, subject: str, raw: bytes) -> None:
        doc = self._parse_json_dict(subject, raw)
        if doc is None:
            return
        if doc.get("protocol") != PROTOCOL or not doc.get("signature"):
            self.unsigned_or_bad_protocol.append(
                f"{subject}: protocol={doc.get('protocol')!r} sig={bool(doc.get('signature'))}"
            )
            return
        kind = str(doc.get("kind") or "unknown")
        self.kind_counts[kind] += 1
        self.kind_bytes[kind] += len(raw)
        if ".work.pool." in subject and _has_forbidden_nested_key(doc, _FORBIDDEN_POOL_KEYS):
            self.pool_authority_leaks.append(subject)
        if kind == "access.decision":
            self._check_access_decision_privacy(subject, doc, raw)

    def _parse_json_dict(self, subject: str, raw: bytes) -> Optional[dict[str, Any]]:
        try:
            doc = json.loads(raw.decode("utf-8"))
        except Exception:
            self.unsigned_or_bad_protocol.append(f"{subject}: non-JSON")
            return None
        if not isinstance(doc, dict):
            self.unsigned_or_bad_protocol.append(f"{subject}: non-dict")
            return None
        return doc

    def _check_access_decision_privacy(self, subject: str, doc: dict[str, Any], raw: bytes) -> None:
        if _has_forbidden_nested_key(doc, _FORBIDDEN_POOL_KEYS):
            self.access_decision_leaks.append(f"{subject}: authority")
        for raw_person in (ADMIN_ID, ALICE_ID):
            if raw_person.encode("utf-8") in raw:
                self.access_decision_leaks.append(f"{subject}: {raw_person}")

    def _inspect_inbox_reply(self, subject: str, raw: bytes, headers: dict[str, str]) -> None:
        if not raw:
            return
        # Raw JetStream object-store chunk / stream get deliveries carry JetStream headers.
        if "Nats-Stream" in headers or str(headers.get("Nats-Subject", "")).startswith(("$O.", "$KV.")):
            return
        try:
            doc = json.loads(raw.decode("utf-8"))
        except Exception:
            return
        if not isinstance(doc, dict):
            return
        # Check protocol 1 fields BEFORE JetStream exemptions so malformed replies cannot hide.
        if "protocol" in doc or "kind" in doc:
            if doc.get("protocol") != PROTOCOL or not doc.get("signature"):
                self.unsigned_or_bad_protocol.append(
                    f"{subject}: reply protocol={doc.get('protocol')!r} sig={bool(doc.get('signature'))}"
                )
            else:
                kind = str(doc.get("kind") or "reply")
                self.kind_counts[kind] += 1
                self.kind_bytes[kind] += len(raw)
            return
        if self._is_jetstream_api_reply(doc):
            return
        self.unsigned_or_bad_protocol.append(f"{subject}: unsigned non-JetStream inbox dict keys={sorted(doc)}")

    @staticmethod
    def _is_jetstream_api_reply(doc: dict[str, Any]) -> bool:
        if str(doc.get("type") or "").startswith("io.nats.jetstream."):
            return True
        if any(k in doc for k in _JS_REPLY_SCHEMA_KEYS):
            return True
        # JetStream PubAck reply schema: {"stream": "...", "seq": N, ...}.
        if "stream" in doc and "seq" in doc and set(doc) <= {"stream", "seq", "domain", "duplicate", "val"}:
            return True
        # Signed state-record / KV replies carry a JetStream message wrapper.
        return "message" in doc and isinstance(doc["message"], dict) and "subject" in doc["message"]

    @property
    def total_bytes(self) -> int:
        return sum(frame.size_bytes for frame in self.captured)


async def _connect_readonly_wiretap(
    stack: AsyncExitStack,
    nats_url: str,
    *,
    signing_key: NatsSigningKey,
    account_public_key: str,
) -> tuple[Any, Any, _WireTap]:
    """Connect a read-only wire-tap observer using real NATS JWT v2 pub.deny=['>'] (C03/F2)."""

    obs_key = NatsSigningKey.generate("user")
    obs_jwt = encode_user_jwt(
        signing_key,
        account_public_key,
        obs_key.public_key,
        "wiretap-observer",
        {"publish": [], "subscribe": [">"]},
    )
    errors: asyncio.Queue[Exception] = asyncio.Queue()
    source = NatsJwtCredentialSource(obs_jwt, obs_key)
    nc = await nats.connect(
        nats_url,
        name="parity-wiretap-observer",
        user_jwt_cb=source.user_jwt_cb,
        signature_cb=source.signature_cb,
        error_cb=errors.put,
        allow_reconnect=False,
        connect_timeout=5,
    )
    stack.push_async_callback(nc.close)

    # C03 proof: NATS JWT v2 rejects any publish from the read-only observer.
    await nc.publish(f"ua.v1.{TEAM}.wiretap.probe", b"{}")
    await nc.flush(timeout=5)
    err = await asyncio.wait_for(errors.get(), timeout=3.0)
    assert "permissions violation" in str(err).lower(), f"Expected read-only observer publish denial, got {err!r}"

    tap = _WireTap()

    async def _on_msg(msg: Any) -> None:
        tap.record(str(msg.subject), bytes(msg.data or b""), headers=msg.headers)

    sub = await nc.subscribe(">", cb=_on_msg)
    await nc.flush(timeout=5)

    async def _safe_unsub() -> None:
        try:
            await sub.unsubscribe()
        except Exception:
            pass

    stack.push_async_callback(_safe_unsub)
    return nc, sub, tap


class _ParityIdentityService:
    """Minimal identity resolver mapping planted Telegram handle and WhatsApp phone to Alice (F1)."""

    def __init__(self, bindings: Mapping[tuple[str, str], str]) -> None:
        self._bindings = dict(bindings)

    def resolve_canonical_user(
        self,
        *,
        channel_name: str,
        external_user_id: str,
        chat_scope: str = "",
        seed_default_if_missing: bool = False,
    ) -> Any:
        del chat_scope, seed_default_if_missing
        canonical = self._bindings.get((channel_name, external_user_id))
        if canonical is None:
            return None
        return SimpleNamespace(user=SimpleNamespace(canonical_user_id=canonical), memberships=())

    def resolve_user_by_id(self, canonical_user_id: str) -> Any:
        return SimpleNamespace(user=SimpleNamespace(canonical_user_id=canonical_user_id), memberships=())


class _ParityTokenSigner:
    """Adapter signing real protocol 1 root-task authority tokens for GatewayRequestContextService (F1)."""

    def __init__(self, identity: HostIdentity, clock: _MutableClock) -> None:
        self._identity = identity
        self._clock = clock

    def sign_root_task_token(
        self,
        *,
        person_ref: str,
        root_task_id: str,
        request_id: str,
        team: str | None = None,
    ) -> AuthorityTokenRecord:
        raw = root_task_token(
            self._identity,
            team=team or TEAM,
            person_ref=person_ref,
            root_task_id=root_task_id,
            request_id=request_id,
            issued=self._clock(),
        )
        return AuthorityTokenRecord.model_validate(raw)


def _assert_no_planted_pii(text: str, *, context: str) -> None:
    for planted in PLANTED_IDENTIFIERS:
        assert planted not in text, f"PII leak {planted!r} in {context}"


def _assert_rendered_prompt_clean(
    decoded_task: Task,
    decoded_meta: MessageMeta,
    *,
    expected_snippet: str,
    label: str,
) -> None:
    rendered_prompt = "\n\n".join(
        part
        for part in (
            build_request_time_context(decoded_meta),
            build_request_conversation_context(decoded_meta, request_text=decoded_task.problem_statement),
            render_current_request_context(decoded_task, decoded_meta),
        )
        if part
    )
    assert expected_snippet in rendered_prompt
    _assert_no_planted_pii(rendered_prompt, context=f"{label} rendered prompt")
    _assert_no_planted_pii(decoded_task.model_dump_json(), context=f"{label} decoded task")
    _assert_no_planted_pii(decoded_meta.model_dump_json(), context=f"{label} decoded meta")


@asynccontextmanager
async def _start_bundled_operator_authority(
    *,
    layout: InstanceLayout,
    nats_url: str,
    team_id: str,
    partitions: int,
    queues: QueueLimits,
    op_keys: BundledNatsOperatorKeys,
    signing_keys: NatsAccountSigningKeys,
    name_prefix: str,
    prepare_trust: bool = True,
) -> AsyncIterator[tuple[InstallationAuthority, NatsTransportAdapter]]:
    """Start bundled operator-mode InstallationAuthority + OperatorModeRevoker inside AsyncExitStack (F7)."""

    if prepare_trust:
        hosts = {
            GATEWAY_RUNTIME: message_hosts.expected_host(
                layout, gateway_profile(team_id), edges={team_id: (GATEWAY_RUNTIME,)}
            ),
            TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, team_services_profile(team_id)),
        }
        installation = message_hosts.prepare_message_host_trust(
            layout, hosts, partitions=partitions, credential_lifetime_seconds=300
        )
    else:
        installation = json.loads(layout.trust_bootstrap_path.read_text(encoding="utf-8"))["installation"]

    authority_keys, _ = ensure_authority_keys(layout, installation)
    auth_host_keys = load_host_keys(layout, AUTHORITY_RUNTIME)
    auth_jwt, _ = sign_authority_user_jwt(
        signing_keys,
        user_public_key=auth_host_keys.nats_public_key,
        installation=installation,
        teams=(team_id,),
        lifetime_seconds=300,
    )
    sys_jwt, _ = sign_system_user_jwt(op_keys, lifetime_seconds=300)

    async with AsyncExitStack() as stack:
        auth_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name=f"{name_prefix}-authority",
                jetstream_enabled=False,
                credential_source=NatsJwtCredentialSource(auth_jwt, auth_host_keys.nats_signing_key()),
                reply_inbox_runtime=AUTHORITY_RUNTIME,
            )
        )
        await auth_adapter.connect()
        stack.push_async_callback(auth_adapter.close)

        sys_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name=f"{name_prefix}-sys",
                jetstream_enabled=False,
                credential_source=NatsJwtCredentialSource(sys_jwt, op_keys.system_user_key),
                reply_inbox_runtime=AUTHORITY_SYS_RUNTIME,
            )
        )
        await sys_adapter.connect()
        stack.push_async_callback(sys_adapter.close)

        revoker = OperatorModeRevoker(
            op_keys.operator_signing_key,
            AccountBaseClaims(
                account_public_key=signing_keys.account_public_key,
                signing_keys=(signing_keys.signing_key.public_key,),
                mappings=account_mappings(partitions),
            ),
            sys_adapter.nats_connection,
        )
        authority = InstallationAuthority(
            layout,
            authority_keys,
            auth_host_keys,
            partitions=partitions,
            queues=queues,
            nats_account_public_key=signing_keys.account_public_key,
            nats_account_signing_key=signing_keys.signing_key,
            credential_lifetime_seconds=300,
            revoker=revoker,
        )
        await authority.start(auth_adapter.nats_connection, teams=[team_id])
        yield authority, auth_adapter


# ---------------------------------------------------------------------------
# Test 1: Wire-tap privacy & legacy-absence audit across protocol 1 flows
# ---------------------------------------------------------------------------


@dataclass
class _ParityWiretapHarness:
    """Structured state for Test 1's end-to-end protocol 1 flows and wire-tap audit."""

    clock: _MutableClock
    storage: StorageSettings
    gw_layout: InstanceLayout
    access_repo: AccessRepository
    custody_repo: TeamCustodyRepository
    conversations: ConversationStore
    gw_state_repo: Any
    gw_requests: GatewayRequestService
    gw_context_service: GatewayRequestContextService
    gw_bridge: GatewayProtocol1WorkBridge
    gw_live: LiveHost
    gw_id: HostIdentity
    lead_bridge: Any
    w1_bridge: Any
    w2_bridge: Any
    lead_tm: Any
    w1_tm: Any
    w2_tm: Any
    w2_custody: Protocol1CustodyCoordinator
    worker1_nc: Any
    worker2_nc: Any
    worker1_id: HostIdentity
    worker2_id: HostIdentity
    worker1_trust: Any
    worker2_trust: Any
    alice_delivery_ref: str
    phone_delivery_ref: str
    whatsapp_session_key: str
    ts_audience: dict[str, str]
    received_gw_envelopes: list[MessageEnvelope] = field(default_factory=list)
    lead_requests: list[DecodedProtocol1TaskRequest] = field(default_factory=list)
    lead_answers: list[DecodedProtocol1TaskAnswer] = field(default_factory=list)
    lead_form_results: list[Any] = field(default_factory=list)
    lead_setup_results: list[Any] = field(default_factory=list)
    lead_steers: list[DecodedTaskSteer] = field(default_factory=list)
    worker2_stops: list[DecodedTaskStop] = field(default_factory=list)
    worker2_access_decisions: list[DecodedAccessDecision] = field(default_factory=list)
    lead_confirmed: dict[str, int] = field(default_factory=dict)
    w1_confirmed: dict[str, int] = field(default_factory=dict)
    w2_confirmed: dict[str, int] = field(default_factory=dict)
    w1_moved: list[Any] = field(default_factory=list)
    w1_pool_ready: bool = False
    w2_pool_ready: bool = False


def _make_client_blob_store(nc: Any, live: LiveHost) -> ClientBlobStore:
    async def _get_js() -> Any:
        return nc.jetstream()

    async def _register(body: Mapping[str, Any]) -> dict[str, Any]:
        reply = await live.request(
            "blobs.register",
            dict(body),
            {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            team=TEAM,
            timeout=15.0,
        )
        return dict(reply.raw["body"])

    return ClientBlobStore(get_js=_get_js, register=_register, team=TEAM, request_ids=new_message_id)


async def _start_team_services_stack(
    stack: AsyncExitStack,
    *,
    tmp_path: Path,
    clock: _MutableClock,
    storage: StorageSettings,
    services_nc: Any,
    ts_id: HostIdentity,
    ts_trust: Any,
    ts_live: LiveHost,
) -> tuple[AccessRepository, TeamCustodyRepository, ConversationStore]:
    access_repo = AccessRepository(storage)
    people = PeopleDirectory(access_repo, team_id=TEAM)
    ts_records = StateRecords.on_connection(services_nc, lambda: ts_id, ts_trust)
    custody_repo = TeamCustodyRepository(storage)
    team_view_writer = TeamViewTaskWriter(
        team_id=TEAM,
        records_fn=lambda: ts_records,
        repository=custody_repo,
        clock=clock,
    )
    ts_outbox_repo = Protocol1DurableOutboxRepository(storage)
    ts_outbox = Protocol1DurableOutbox(
        repository=ts_outbox_repo,
        js=services_nc.jetstream(),
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: ts_id,
        clock=clock,
        partitions=COUNT,
    )
    ts_replay_ledger = Protocol1ReplayLedger(storage, receiver_scope=f"team_services:{TEAM}")
    conversations = ConversationStore(
        str(tmp_path / "ts_conv.db"),
        artifacts_dir=tmp_path / "ts_artifacts",
        storage_settings=storage,
    )
    blob_service = BlobService(
        repository=BlobIndexRepository(storage),
        people=people,
        js=services_nc.jetstream(),
        team_id=TEAM,
        clock=clock,
    )
    blob_ops = BlobOperations(blob_service, people)
    stream_withdrawal = StreamWithdrawalService(
        team_id=TEAM,
        nc_fn=lambda: services_nc,
        partition_count_fn=lambda: COUNT,
    )
    custody_service = TeamCustodyService(
        team_id=TEAM,
        repository=custody_repo,
        team_view=team_view_writer,
        outbox_fn=lambda: ts_outbox,
        installation_fn=lambda: INSTALLATION,
        blobs=blob_service,
        people=people,
        stream_withdrawal=stream_withdrawal,
        clock=clock,
    )
    custody_ops = CustodyOperations(
        team_id=TEAM,
        custody_service=custody_service,
        people=people,
        records_fn=lambda: ts_records,
        trust_fn=lambda: ts_trust,
        clock=clock,
    )
    steering_service = PersonSteeringService(
        team_id=TEAM,
        repository=custody_repo,
        outbox_fn=lambda: ts_outbox,
        installation_fn=lambda: INSTALLATION,
        clock=clock,
    )
    task_stopper = TeamTaskStopper(
        team_id=TEAM,
        custody_repository=custody_repo,
        custody_service=custody_service,
        people=people,
        clock=clock,
    )
    task_ops = TaskOperations(
        team_id=TEAM,
        custody_repository=custody_repo,
        custody_service=custody_service,
        stopper=task_stopper,
        people=people,
        steering=steering_service,
        mid_turn_steering_for=lambda _agent_id: {
            "enabled": True,
            "max_pending_messages": 8,
            "max_message_chars": 4000,
            "require_same_requester": True,
        },
        clock=clock,
    )
    access_decisions_service = TeamAccessDecisionService(
        team_id=TEAM,
        access_repository=access_repo,
        people=people,
        custody_repository=custody_repo,
        outbox_fn=lambda: ts_outbox,
        installation_fn=lambda: INSTALLATION,
        replay_ledger=ts_replay_ledger,
    )
    team_inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        conversations=conversations,
        outbox_repository=ts_outbox_repo,
        replay_ledger=ts_replay_ledger,
        blobs=blob_service,
        custody=custody_service,
        person_steering=steering_service,
        access_decisions=access_decisions_service,
        outbox=ts_outbox,
        clock=clock,
    )
    ts_ops: dict[str, Any] = {
        **blob_ops.handlers(),
        **custody_ops.family().handlers,
        **task_ops.family().handlers,
    }

    async def _dispatch_ts(verified: Any) -> Any:
        handler = ts_ops.get(verified.frame.kind)
        if handler is None:
            raise KeyError(f"Unsupported svc.team kind {verified.frame.kind!r}")
        res = handler(verified)
        return await res if asyncio.iscoroutine(res) else res

    ts_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
    await custody_ops.prepare()
    w2_sessions = ts_trust.store.agent_sessions_of_agent(INSTALLATION, TEAM, WORKER2_AGENT_ID)
    assert w2_sessions
    w2_p_key = placement_key(TEAM, WORKER2_AGENT_ID)
    w2_p_doc = ts_records.signed(
        PLACEMENT,
        w2_p_key,
        {
            "team": TEAM,
            "agent": WORKER2_AGENT_ID,
            "agent_type": POOL_TYPE,
            "host": "worker-host-2",
            "host_epoch": 1,
            "definition_sha256": "a" * 43,
            "placed_at": format_timestamp(w2_sessions[-1].started_at),
            "reason": "initial",
        },
        sequence=1,
        issued_at=clock(),
    )
    await ts_records.put(PLACEMENT, w2_p_key, w2_p_doc)
    svc_sub = await ts_live.serve(
        "svc.team",
        ts_receiver,
        _dispatch_ts,
        side_by_side_kinds=frozenset({"custody.decide"}),
    )
    stack.push_async_callback(svc_sub.unsubscribe)
    await services_nc.flush()
    await _run_in_stack(stack, team_inbox.run)
    return access_repo, custody_repo, conversations


async def _build_wiretap_harness(
    stack: AsyncExitStack,
    *,
    tmp_path: Path,
    broker: Any,
    clock: _MutableClock,
) -> tuple[_ParityWiretapHarness, Any, Any, Any, _WireTap, Any]:
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "manager.db")))
    gw_storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "gateway.db")))
    _seed_people(storage, clock())

    account = broker.account
    signing_nkey = NatsSigningKey.from_private_key("account", account.signing.private)
    admin = await connect(stack, broker, "admin")
    await _provision_step7b_topology(
        admin,
        agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID, WORKER2_AGENT_ID),
        pools=(POOL_TYPE,),
        with_blobs=True,
        with_state_buckets=True,
    )
    obs_nc, obs_sub, tap = await _connect_readonly_wiretap(
        stack,
        broker.url,
        signing_key=signing_nkey,
        account_public_key=account.account.public,
    )

    trust_env = _issue_live_trust(tmp_path / "trust", clock())
    gw_nc = (await connect(stack, broker, "gateway")).nc
    lead_nc = (await connect(stack, broker, "lead")).nc
    worker1_nc = (await connect(stack, broker, "worker")).nc
    worker2_nc = (await _connect_worker2(stack, broker)).nc
    services_nc = (await connect(stack, broker, "services")).nc

    gw_id: HostIdentity = trust_env["gw_id"]
    lead_id: HostIdentity = trust_env["lead_id"]
    worker1_id: HostIdentity = trust_env["worker1_id"]
    worker2_id: HostIdentity = trust_env["worker2_id"]
    ts_id: HostIdentity = trust_env["ts_id"]
    gw_trust = trust_env["make_store"]("gw")
    lead_trust = trust_env["make_store"]("lead")
    worker1_trust = trust_env["make_store"]("w1")
    worker2_trust = trust_env["make_store"]("w2")
    ts_trust = trust_env["make_store"]("ts")

    gw_live = LiveHost(gw_nc, gw_id, gw_trust, clock=clock)
    lead_live = LiveHost(lead_nc, lead_id, lead_trust, clock=clock)
    ts_live = LiveHost(services_nc, ts_id, ts_trust, clock=clock)
    worker1_live = LiveHost(worker1_nc, worker1_id, worker1_trust, clock=clock)
    worker2_live = LiveHost(worker2_nc, worker2_id, worker2_trust, clock=clock)

    access_repo, custody_repo, conversations = await _start_team_services_stack(
        stack,
        tmp_path=tmp_path,
        clock=clock,
        storage=storage,
        services_nc=services_nc,
        ts_id=ts_id,
        ts_trust=ts_trust,
        ts_live=ts_live,
    )

    gw_layout = InstanceLayout.at(tmp_path / "gw_instance")
    ensure_delivery_ref_key(gw_layout)
    delivery_refs = DeliveryRefs.load(gw_layout, TEAM)
    alice_delivery_ref = delivery_refs.ref(PLANTED_RAW_SESSION_KEY)
    whatsapp_session_key = f"whatsapp:{PLANTED_RAW_PHONE}"
    phone_delivery_ref = delivery_refs.ref(whatsapp_session_key)
    assert alice_delivery_ref.startswith("dr_") and phone_delivery_ref.startswith("dr_")
    assert phone_delivery_ref != alice_delivery_ref

    gw_state_repo = create_gateway_state_repository(gw_storage)
    gw_context_service = GatewayRequestContextService(
        settings=GatewayRequestContextSettings(
            instance_name="parity-gw",
            team_id=TEAM,
            default_canonical_user_id=ALICE_ID,
            default_display_name="Alice",
            default_timezone="UTC",
            heartbeat_source_id=None,
            users_enabled=True,
        ),
        identity=cast(
            Any,
            _ParityIdentityService(
                {
                    ("telegram", PLANTED_RAW_HANDLE): ALICE_ID,
                    ("whatsapp", PLANTED_RAW_PHONE): ALICE_ID,
                }
            ),
        ),
        token_signer=_ParityTokenSigner(gw_id, clock),
        person_ref_resolver={ALICE_ID: ALICE_REF, ADMIN_ID: ADMIN_REF}.get,
        delivery_refs=delivery_refs,
    )

    inbound_att_bytes = b"Quarterly operational report body (synthetic, no personal details)."
    received_gw_envelopes: list[MessageEnvelope] = []

    async def _collect_gw_envelope(env: MessageEnvelope) -> None:
        received_gw_envelopes.append(env)

    gw_delivery_service = GatewayDeliveryService(repository=gw_state_repo, unit_of_work_factory=gw_state_repo)
    gw_requests = GatewayRequestService(repository=gw_state_repo, unit_of_work_factory=gw_state_repo)
    gw_projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(default_session_key=PLANTED_RAW_SESSION_KEY),
        sessions=gw_state_repo,
        delivery=gw_delivery_service,
        presentation=GatewayDeliveryPresentation(),
        attachments=SimpleNamespace(resolve=lambda _c, *, person_id=None: ()),
        delivery_refs=delivery_refs,
    )
    gw_manager_client = GatewayManagerClient(
        settings=GatewayManagerClientSettings(
            instance_name="parity-gw",
            user_display_name="Alice",
            team_id=TEAM,
            manager_named_agent_type="TeamArchitect",
            response_route="parity_response",
            initial_manager_id=LEAD_AGENT_ID,
            leftover_attempts=2,
            leftover_retry_seconds=0.01,
        ),
        id_generator=cast(Any, SimpleIdGen("7a")),
        logger=logging.getLogger("test.parity.gw"),
        on_unsolicited=_collect_gw_envelope,
    )

    def _stage_outbound_blob(
        data: bytes,
        *,
        filename: Optional[str],
        content_type: Optional[str],
        kind: str,
        caption: Optional[str] = None,
        person_id: Optional[str] = None,
    ) -> Any:
        return stage_verified_blob_attachment(
            data,
            filename=filename or "result.txt",
            content_type=content_type or "text/plain",
            kind=kind,
            caption=caption,
            config=SimpleNamespace(layout=gw_layout),
            person_id=person_id,
        )

    gw_bridge = GatewayProtocol1WorkBridge(
        team_id=TEAM,
        edge_ids=("web",),
        outbox=Protocol1DurableOutbox(
            Protocol1DurableOutboxRepository(gw_storage),
            gw_nc.jetstream(),
            owner_scope=f"gateway:{TEAM}:gateway-1",
            identity_provider=lambda: gw_id,
            clock=clock,
            partitions=COUNT,
        ),
        replay_ledger=Protocol1ReplayLedger(gw_storage, receiver_scope=f"gateway:{TEAM}"),
        projection=gw_projection,
        requests=gw_requests,
        manager_client=gw_manager_client,
        identity_provider=lambda: gw_id,
        admin_targets_resolver=lambda: (),
        person_id_resolver=lambda pref: ALICE_ID if pref == ALICE_REF else (ADMIN_ID if pref == ADMIN_REF else None),
        blob_store=_make_client_blob_store(gw_nc, gw_live),
        attachment_bytes_loader=lambda att: inbound_att_bytes if att.attachment_id == "att_parity_1" else b"",
        outbound_attachment_stager=_stage_outbound_blob,
        clock=clock,
    )
    await _run_in_stack(stack, lambda stop: gw_bridge.run(SimpleNamespace(live=gw_live, identity=gw_id, nc=gw_nc), stop))

    lead_tm = _make_task_manager(tmp_path, "lead_tm", LEAD_AGENT_ID, "TeamArchitect")
    w1_tm = _make_task_manager(tmp_path, "w1_tm", WORKER1_AGENT_ID, POOL_TYPE)
    w2_tm = _make_task_manager(tmp_path, "w2_tm", WORKER2_AGENT_ID, POOL_TYPE)
    w2_custody = Protocol1CustodyCoordinator(
        agent_id=WORKER2_AGENT_ID,
        task_manager=w2_tm,
        on_timeout_handback=_noop_handback,
        clock=clock,
    )
    harness = _ParityWiretapHarness(
        clock=clock,
        storage=storage,
        gw_layout=gw_layout,
        access_repo=access_repo,
        custody_repo=custody_repo,
        conversations=conversations,
        gw_state_repo=gw_state_repo,
        gw_requests=gw_requests,
        gw_context_service=gw_context_service,
        gw_bridge=gw_bridge,
        gw_live=gw_live,
        gw_id=gw_id,
        lead_bridge=None,
        w1_bridge=None,
        w2_bridge=None,
        lead_tm=lead_tm,
        w1_tm=w1_tm,
        w2_tm=w2_tm,
        w2_custody=w2_custody,
        worker1_nc=worker1_nc,
        worker2_nc=worker2_nc,
        worker1_id=worker1_id,
        worker2_id=worker2_id,
        worker1_trust=worker1_trust,
        worker2_trust=worker2_trust,
        alice_delivery_ref=alice_delivery_ref,
        phone_delivery_ref=phone_delivery_ref,
        whatsapp_session_key=whatsapp_session_key,
        ts_audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
        received_gw_envelopes=received_gw_envelopes,
    )
    await _attach_agent_bridges(
        stack,
        harness,
        tmp_path=tmp_path,
        lead_nc=lead_nc,
        lead_live=lead_live,
        lead_id=lead_id,
        worker1_live=worker1_live,
        worker2_live=worker2_live,
    )
    return harness, admin, obs_nc, obs_sub, tap, lead_trust


async def _noop_handback(_task_id: str, _reason: str, _detail: str) -> None:
    return None


async def _attach_agent_bridges(
    stack: AsyncExitStack,
    h: _ParityWiretapHarness,
    *,
    tmp_path: Path,
    lead_nc: Any,
    lead_live: LiveHost,
    lead_id: HostIdentity,
    worker1_live: LiveHost,
    worker2_live: LiveHost,
) -> None:
    lead_db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lead_p1.db")))
    w1_db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w1_p1.db")))
    w2_db = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w2_p1.db")))
    lead_replay = Protocol1ReplayLedger(lead_db, receiver_scope=f"agent:{LEAD_AGENT_ID}")
    w1_replay = Protocol1ReplayLedger(w1_db, receiver_scope=f"agent:{WORKER1_AGENT_ID}")
    w2_replay = Protocol1ReplayLedger(w2_db, receiver_scope=f"agent:{WORKER2_AGENT_ID}")

    def _resolve_person(pref: str) -> Optional[str]:
        p = h.access_repo.team_person_by_ref(TEAM, pref)
        return p.person_id if p is not None else None

    lead_custody = Protocol1CustodyCoordinator(
        agent_id=LEAD_AGENT_ID,
        task_manager=h.lead_tm,
        on_timeout_handback=_noop_handback,
        clock=h.clock,
    )
    w1_custody = Protocol1CustodyCoordinator(
        agent_id=WORKER1_AGENT_ID,
        task_manager=h.w1_tm,
        on_timeout_handback=_noop_handback,
        clock=h.clock,
    )

    async def _on_lead_req(decoded: DecodedProtocol1TaskRequest, adm: ReplayAdmission) -> ReplayStatus:
        h.lead_requests.append(decoded)
        return _admit_into_tm(h.lead_tm, decoded, lead_replay, adm)[1]

    async def _on_lead_confirmed(decoded: Any, verified: Any, adm: ReplayAdmission) -> ReplayStatus:
        await lead_custody.handle_custody_confirmed(
            decoded, verified, host_connection_class="connected", person_resolver=_resolve_person
        )
        h.lead_confirmed[decoded.task_id] = int(decoded.custody_token)
        return lead_replay.record_standalone(adm)

    async def _on_lead_ans(decoded: DecodedProtocol1TaskAnswer, adm: ReplayAdmission) -> ReplayStatus:
        h.lead_answers.append(decoded)
        return lead_replay.record_standalone(adm)

    async def _on_lead_form(decoded: Any, adm: ReplayAdmission) -> ReplayStatus:
        h.lead_form_results.append(decoded)
        return lead_replay.record_standalone(adm)

    async def _on_lead_setup(decoded: Any, adm: ReplayAdmission) -> ReplayStatus:
        h.lead_setup_results.append(decoded)
        return lead_replay.record_standalone(adm)

    async def _on_lead_steer(decoded: DecodedTaskSteer, _verified: Any, adm: ReplayAdmission) -> ReplayStatus:
        h.lead_steers.append(decoded)
        return lead_replay.record_standalone(adm)

    async def _on_w1_req(decoded: DecodedProtocol1TaskRequest, adm: ReplayAdmission) -> ReplayStatus:
        h.w1_pool_ready = False
        return _admit_into_tm(h.w1_tm, decoded, w1_replay, adm)[1]

    async def _on_w1_confirmed(decoded: Any, verified: Any, adm: ReplayAdmission) -> ReplayStatus:
        await w1_custody.handle_custody_confirmed(
            decoded, verified, host_connection_class="connected", person_resolver=_resolve_person
        )
        h.w1_confirmed[decoded.task_id] = int(decoded.custody_token)
        return w1_replay.record_standalone(adm)

    async def _on_w1_moved(decoded: Any, _verified: Any, adm: ReplayAdmission) -> ReplayStatus:
        await w1_custody.handle_custody_moved(decoded)
        h.w1_moved.append(decoded)
        return w1_replay.record_standalone(adm)

    async def _on_w2_req(decoded: DecodedProtocol1TaskRequest, adm: ReplayAdmission) -> ReplayStatus:
        h.w2_pool_ready = False
        return _admit_into_tm(h.w2_tm, decoded, w2_replay, adm)[1]

    async def _on_w2_confirmed(decoded: Any, verified: Any, adm: ReplayAdmission) -> ReplayStatus:
        await h.w2_custody.handle_custody_confirmed(
            decoded, verified, host_connection_class="connected", person_resolver=_resolve_person
        )
        h.w2_confirmed[decoded.task_id] = int(decoded.custody_token)
        return w2_replay.record_standalone(adm)

    async def _on_w2_stop(decoded: DecodedTaskStop, _verified: Any, adm: ReplayAdmission) -> ReplayStatus:
        h.worker2_stops.append(decoded)
        return w2_replay.record_standalone(adm)

    async def _on_w2_access(
        decoded: DecodedAccessDecision, _verified: Any, adm: ReplayAdmission, _notice: Any
    ) -> ReplayStatus:
        h.worker2_access_decisions.append(decoded)
        return w2_replay.record_standalone(adm)

    async def _w2_custody_decide(body: dict[str, Any], timeout: float) -> dict[str, Any]:
        reply = await worker2_live.request(
            "custody.decide", body, h.ts_audience, team=TEAM, agent=WORKER2_AGENT_ID, timeout=timeout
        )
        return dict(reply.raw["body"])

    h.lead_bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id=LEAD_AGENT_ID,
        outbox_repository=Protocol1DurableOutboxRepository(lead_db),
        replay_ledger=lead_replay,
        js=lead_nc.jetstream(),
        owner_scope=f"host:{TEAM}:{lead_id.runtime}",
        identity_provider=lambda: lead_id,
        agent_role=AGENT_ROLE_TEAM_LEAD,
        custody_coordinator=lead_custody,
        blob_store=_make_client_blob_store(lead_nc, lead_live),
        on_task_request=_on_lead_req,
        on_custody_confirmed=_on_lead_confirmed,
        on_task_answer=_on_lead_ans,
        on_credential_form_result=_on_lead_form,
        on_tool_setup_result=_on_lead_setup,
        on_task_steer=_on_lead_steer,
        person_resolver=_resolve_person,
        clock=h.clock,
        partitions=COUNT,
    )
    h.w1_bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id=WORKER1_AGENT_ID,
        outbox_repository=Protocol1DurableOutboxRepository(w1_db),
        replay_ledger=w1_replay,
        js=h.worker1_nc.jetstream(),
        owner_scope=f"host:{TEAM}:{h.worker1_id.runtime}",
        identity_provider=lambda: h.worker1_id,
        agent_role=AGENT_ROLE_WORKER,
        pool_agent_type=POOL_TYPE,
        pool_ready=lambda: h.w1_pool_ready,
        custody_coordinator=w1_custody,
        on_task_request=_on_w1_req,
        on_custody_confirmed=_on_w1_confirmed,
        on_custody_moved=_on_w1_moved,
        person_resolver=_resolve_person,
        clock=h.clock,
        partitions=COUNT,
    )
    h.w2_bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id=WORKER2_AGENT_ID,
        outbox_repository=Protocol1DurableOutboxRepository(w2_db),
        replay_ledger=w2_replay,
        js=h.worker2_nc.jetstream(),
        owner_scope=f"host:{TEAM}:{h.worker2_id.runtime}",
        identity_provider=lambda: h.worker2_id,
        agent_role=AGENT_ROLE_WORKER,
        pool_agent_type=POOL_TYPE,
        pool_ready=lambda: h.w2_pool_ready,
        custody_coordinator=h.w2_custody,
        custody_decide_sender=_w2_custody_decide,
        on_task_request=_on_w2_req,
        on_custody_confirmed=_on_w2_confirmed,
        on_task_stop=_on_w2_stop,
        on_access_decision=_on_w2_access,
        person_resolver=_resolve_person,
        clock=h.clock,
        partitions=COUNT,
    )
    await _run_in_stack(stack, lambda stop: h.lead_bridge.run(SimpleNamespace(live=lead_live, identity=lead_id, nc=lead_nc), stop))
    await _run_in_stack(stack, lambda stop: h.w1_bridge.run(SimpleNamespace(live=worker1_live, identity=h.worker1_id, nc=h.worker1_nc), stop))
    await _run_in_stack(stack, lambda stop: h.w2_bridge.run(SimpleNamespace(live=worker2_live, identity=h.worker2_id, nc=h.worker2_nc), stop))


async def _run_chat_and_phone_flows(
    h: _ParityWiretapHarness,
    *,
    root_task_id: str,
    conv_id: str,
    corr_id: str,
) -> tuple[str, dict[str, Any]]:
    """Flow 1 + Flow 1B: real outbound GatewayRequestContextService sanitization for Telegram & WhatsApp (F1)."""

    root_req_id, root_auth_raw = await _run_telegram_chat_flow(
        h, root_task_id=root_task_id, conv_id=conv_id, corr_id=corr_id
    )
    await _run_whatsapp_phone_flow(h)
    return root_req_id, root_auth_raw


async def _run_telegram_chat_flow(
    h: _ParityWiretapHarness,
    *,
    root_task_id: str,
    conv_id: str,
    corr_id: str,
) -> tuple[str, dict[str, Any]]:
    """Flow 1: Telegram chat request with UA1_BLOBS attachment -> question -> answer -> notify."""

    h.gw_state_repo.upsert_session(
        session_key=PLANTED_RAW_SESSION_KEY,
        channel_name="telegram",
        user_id=PLANTED_RAW_HANDLE,
        owner_canonical_user_id=ALICE_ID,
        chat_id=PLANTED_RAW_CHAT_ID,
        thread_id=PLANTED_RAW_THREAD_ID,
        conversation_id=conv_id,
        last_task_id=None,
        manager_agent_id=LEAD_AGENT_ID,
    )
    h.conversations.ensure_thread(
        conversation_id=conv_id,
        team_id=TEAM,
        owner_agent_id=LEAD_AGENT_ID,
        owner_agent_name="TeamArchitect",
        requester_name="Alice",
        requester_id=ALICE_ID,
        root_task_id=root_task_id,
        owner_canonical_user_id=ALICE_ID,
    )
    h.conversations.append_turn(
        conversation_id=conv_id,
        task_id=root_task_id,
        followup_to_task_id=None,
        owner_agent_id=LEAD_AGENT_ID,
        requester_name="Alice",
        requester_id=ALICE_ID,
        correlation_id=corr_id,
        problem_text="Summarize the attached quarterly report.",
        owner_canonical_user_id=ALICE_ID,
    )
    h.gw_requests.record(
        correlation_id=corr_id,
        session_key=PLANTED_RAW_SESSION_KEY,
        request_kind=REQUEST_KIND_INTERACTIVE,
        request_text="Summarize the attached quarterly report.",
        conversation_id=conv_id,
        followup_to_task_id=None,
        owner_canonical_user_id=ALICE_ID,
        active_task_id=root_task_id,
        run_state=RUN_STATE_RUNNING,
        original_message_id="orig_parity_1",
    )
    inbound_att_bytes = b"Quarterly operational report body (synthetic, no personal details)."
    inbound_att = UserTaskAttachment(
        attachment_id="att_parity_1",
        sha256=hashlib.sha256(inbound_att_bytes).hexdigest(),
        filename="report.txt",
        content_type="text/plain",
        size_bytes=len(inbound_att_bytes),
    )
    inbound_task = Task(
        task_id=root_task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Summarize the attached quarterly report.",
        attachments=[inbound_att],
    )
    root_req_id = request_context_id(inbound_task, conversation_id=conv_id)

    # F1: drive Telegram planted identifiers through real GatewayRequestContextService.build_gateway_context.
    tg_gw_ctx = h.gw_context_service.build_gateway_context(
        session_key=PLANTED_RAW_SESSION_KEY,
        delivery_mode="interactive",
        route=GatewayRequestRoute(
            channel_name="telegram",
            user_id=PLANTED_RAW_HANDLE,
            chat_id=PLANTED_RAW_CHAT_ID,
            thread_id=PLANTED_RAW_THREAD_ID,
            original_message_id="orig_parity_1",
            canonical_user_id=None,
        ),
        manager_agent_id=LEAD_AGENT_ID,
        root_task_id=root_task_id,
        conversation_id=conv_id,
        context_id=root_req_id,
    )
    _assert_no_planted_pii(tg_gw_ctx.model_dump_json(), context="Telegram GatewayContext")
    assert tg_gw_ctx.delivery_ref == h.alice_delivery_ref
    assert tg_gw_ctx.canonical_user_id == ALICE_ID and tg_gw_ctx.task_context is not None

    req_pub = await h.gw_bridge.send_task_request(
        GatewayTaskRequestDispatch(
            task_id=root_task_id,
            manager_id=LEAD_AGENT_ID,
            instructions=inbound_task.problem_statement or "",
            delivery_ref=tg_gw_ctx.delivery_ref or "",
            person_ref=ALICE_REF,
            request_id=root_req_id,
            correlation_id=corr_id,
            delivery_mode="interactive",
            conversation_id=conv_id,
            source_attachments=(inbound_att,),
        )
    )
    assert req_pub.published is True
    await _wait_until(lambda: len(h.lead_requests) == 1 and h.lead_confirmed.get(root_task_id) == 1)
    decoded_root = h.lead_requests[0]
    assert decoded_root.delivery_ref == h.alice_delivery_ref and decoded_root.task_id == root_task_id
    decoded_task = decoded_root.envelope.msg_content
    decoded_meta = decoded_root.envelope.msg_meta
    assert isinstance(decoded_task, Task) and decoded_meta is not None
    assert decoded_meta.gateway_context is not None and decoded_meta.gateway_context.task_context is not None
    root_auth_raw = decoded_meta.gateway_context.task_context.model_dump(mode="json", exclude_none=True)
    _assert_rendered_prompt_clean(
        decoded_task,
        decoded_meta,
        expected_snippet="Summarize the attached quarterly report.",
        label="Telegram root",
    )

    question = TaskQuery(
        task_query_id="q_parity_1",
        parent_task_id=root_task_id,
        query_type=MessageMetaType.REQUEST,
        message="Include Q4 projections as well?",
        query_reason=TaskQueryReason.CLARIFICATION,
    )
    await h.lead_bridge.send_task_question(
        query=question,
        reply_edge="web",
        delivery_ref=h.alice_delivery_ref,
        task_id=root_task_id,
        conversation_id=conv_id,
    )
    await _wait_until(lambda: any(isinstance(e.msg_content, TaskQuery) for e in h.received_gw_envelopes))
    q_env = next(e for e in h.received_gw_envelopes if isinstance(e.msg_content, TaskQuery))
    assert q_env.msg_header.to_routing_path == PLANTED_RAW_SESSION_KEY

    await h.gw_bridge.send_task_answer(
        GatewayTaskAnswerDispatch(
            question_id="q_parity_1",
            task_id=root_task_id,
            root_task_id=root_task_id,
            person_ref=ALICE_REF,
            request_id=root_req_id,
            correlation_id=corr_id,
            asking_agent_id=LEAD_AGENT_ID,
            asking_agent_role="lead",
            text="Yes, include Q4 projections.",
        ),
        current_lead_id=LEAD_AGENT_ID,
        is_agent_live=lambda aid: aid in {LEAD_AGENT_ID, WORKER1_AGENT_ID, WORKER2_AGENT_ID},
    )
    await _wait_until(lambda: len(h.lead_answers) == 1)
    ans_content = h.lead_answers[0].envelope.msg_content
    assert (
        isinstance(ans_content, TaskQuery)
        and ans_content.query_type == MessageMetaType.RESPONSE
        and ans_content.message == "Yes, include Q4 projections."
    )

    await h.lead_bridge.send_person_notify(
        notification=UserNotification(notification_id="notif_parity_1", text="Working on the Q4 projections now."),
        reply_edge="web",
        delivery_ref=h.alice_delivery_ref,
        conversation_id=conv_id,
        authority=root_auth_raw,
    )
    await _wait_until(
        lambda: any(
            isinstance(e.msg_content, UserNotification) and e.msg_content.notification_id == "notif_parity_1"
            for e in h.received_gw_envelopes
        )
    )
    notif_env = next(
        e
        for e in h.received_gw_envelopes
        if isinstance(e.msg_content, UserNotification) and e.msg_content.notification_id == "notif_parity_1"
    )
    assert notif_env.msg_header.to_routing_path == PLANTED_RAW_SESSION_KEY
    return root_req_id, root_auth_raw


async def _run_whatsapp_phone_flow(h: _ParityWiretapHarness) -> None:
    """Flow 1B (F1): drive WhatsApp phone number through real GatewayRequestContextService.build_gateway_context."""

    phone_task_id = "task_parity_phone_1"
    phone_conv_id = "conv_parity_phone_1"
    phone_corr_id = "corr_parity_phone_1"
    h.gw_state_repo.upsert_session(
        session_key=h.whatsapp_session_key,
        channel_name="whatsapp",
        user_id=PLANTED_RAW_PHONE,
        owner_canonical_user_id=ALICE_ID,
        chat_id=PLANTED_RAW_PHONE,
        thread_id=None,
        conversation_id=phone_conv_id,
        last_task_id=None,
        manager_agent_id=LEAD_AGENT_ID,
    )
    h.gw_requests.record(
        correlation_id=phone_corr_id,
        session_key=h.whatsapp_session_key,
        request_kind=REQUEST_KIND_INTERACTIVE,
        request_text="Send a quick status update on the phone channel.",
        conversation_id=phone_conv_id,
        followup_to_task_id=None,
        owner_canonical_user_id=ALICE_ID,
        active_task_id=phone_task_id,
        run_state=RUN_STATE_RUNNING,
        original_message_id="orig_parity_phone_1",
    )
    phone_task = Task(
        task_id=phone_task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Send a quick status update on the phone channel.",
    )
    phone_req_id = request_context_id(phone_task, conversation_id=phone_conv_id)
    wa_gw_ctx = h.gw_context_service.build_gateway_context(
        session_key=h.whatsapp_session_key,
        delivery_mode="interactive",
        route=GatewayRequestRoute(
            channel_name="whatsapp",
            user_id=PLANTED_RAW_PHONE,
            chat_id=PLANTED_RAW_PHONE,
            thread_id=None,
            original_message_id="orig_parity_phone_1",
            canonical_user_id=None,
        ),
        manager_agent_id=LEAD_AGENT_ID,
        root_task_id=phone_task_id,
        conversation_id=phone_conv_id,
        context_id=phone_req_id,
    )
    _assert_no_planted_pii(wa_gw_ctx.model_dump_json(), context="WhatsApp GatewayContext")
    assert wa_gw_ctx.delivery_ref == h.phone_delivery_ref
    assert wa_gw_ctx.canonical_user_id == ALICE_ID and wa_gw_ctx.task_context is not None

    phone_pub = await h.gw_bridge.send_task_request(
        GatewayTaskRequestDispatch(
            task_id=phone_task_id,
            manager_id=LEAD_AGENT_ID,
            instructions=phone_task.problem_statement or "",
            delivery_ref=wa_gw_ctx.delivery_ref or "",
            person_ref=ALICE_REF,
            request_id=phone_req_id,
            correlation_id=phone_corr_id,
            delivery_mode="interactive",
            conversation_id=phone_conv_id,
        )
    )
    assert phone_pub.published is True
    await _wait_until(
        lambda: any(r.task_id == phone_task_id for r in h.lead_requests) and h.lead_confirmed.get(phone_task_id) == 1
    )
    decoded_phone = next(r for r in h.lead_requests if r.task_id == phone_task_id)
    assert decoded_phone.delivery_ref == h.phone_delivery_ref
    phone_decoded_task = decoded_phone.envelope.msg_content
    phone_decoded_meta = decoded_phone.envelope.msg_meta
    assert isinstance(phone_decoded_task, Task) and phone_decoded_meta is not None
    assert phone_decoded_meta.gateway_context is not None and phone_decoded_meta.gateway_context.task_context is not None
    phone_auth_raw = phone_decoded_meta.gateway_context.task_context.model_dump(mode="json", exclude_none=True)
    _assert_rendered_prompt_clean(
        phone_decoded_task,
        phone_decoded_meta,
        expected_snippet="Send a quick status update on the phone channel.",
        label="WhatsApp phone",
    )

    await h.lead_bridge.send_person_notify(
        notification=UserNotification(notification_id="notif_parity_phone_1", text="Status update ready on phone channel."),
        reply_edge="web",
        delivery_ref=h.phone_delivery_ref,
        conversation_id=phone_conv_id,
        authority=phone_auth_raw,
    )
    await _wait_until(
        lambda: any(
            isinstance(e.msg_content, UserNotification) and e.msg_content.notification_id == "notif_parity_phone_1"
            for e in h.received_gw_envelopes
        )
    )
    phone_notif_env = next(
        e
        for e in h.received_gw_envelopes
        if isinstance(e.msg_content, UserNotification) and e.msg_content.notification_id == "notif_parity_phone_1"
    )
    assert phone_notif_env.msg_header.to_routing_path == h.whatsapp_session_key


async def _run_credential_and_setup_flows(
    h: _ParityWiretapHarness,
    *,
    root_task_id: str,
    root_req_id: str,
    corr_id: str,
    root_auth_raw: dict[str, Any],
) -> None:
    """Flow 2: Credential form (with UA1_BLOBS template_variant) & tool setup with delivery_ref=None (F1/F2)."""

    collect_req = SecureCredentialCollectionRequest(
        credential_request_id="cform_parity_1",
        parent_task_id=root_task_id,
        service_name="Acme Cloud",
        credential_key="acme_api",
        purpose="Connect to Acme Cloud",
        flow="credential_collection",
        fields=[SecureCredentialFieldSpec(name="api_key", label="API Key", secret=True)],
        template_variant=CredentialTemplateVariant(
            template_id="acme_custom_v1",
            base_template_id="acme_base",
            template={"template_id": "acme_custom_v1", "fields": [{"name": "api_key"}]},
            augmentation_summary="Parity template variant.",
        ),
    )
    await h.lead_bridge.send_credential_form_request(
        request=collect_req,
        reply_edge="web",
        delivery_ref=h.alice_delivery_ref,
        authority=root_auth_raw,
        task_id=root_task_id,
        root_task_id=root_task_id,
        blob_owner=BlobOwner(person_ref=ALICE_REF, request_id=root_req_id),
    )
    await _wait_until(
        lambda: any(isinstance(e.msg_content, SecureCredentialCollectionRequest) for e in h.received_gw_envelopes)
    )
    cform_env = next(
        e for e in h.received_gw_envelopes if isinstance(e.msg_content, SecureCredentialCollectionRequest)
    )
    assert cform_env.msg_header.to_routing_path == PLANTED_RAW_SESSION_KEY
    assert isinstance(cform_env.msg_content, SecureCredentialCollectionRequest)
    assert cform_env.msg_content.template_variant == collect_req.template_variant
    await h.gw_bridge.send_credential_form_result(
        GatewayCredentialFormResultDispatch(
            manager_id=LEAD_AGENT_ID,
            correlation_id=corr_id,
            session_key=PLANTED_RAW_SESSION_KEY,
            delivery_ref=None,
            result=SecureCredentialCollectionResult(
                credential_request_id="cform_parity_1",
                status="credential_stored",
                credential_key="acme_api",
                service_name="Acme Cloud",
                parent_task_id=root_task_id,
            ),
        )
    )
    await _wait_until(lambda: len(h.lead_form_results) == 1)

    setup_req = ToolSetupRequestV1(
        setup_request_id="tsetup_parity_1",
        parent_task_id=root_task_id,
        tool_id="http:gitea",
        kind="external_step",
        owner="person",
        reason="Create a personal access token.",
        step_id="create_token",
    )
    await h.lead_bridge.send_tool_setup_request(
        request=setup_req,
        reply_edge="web",
        delivery_ref=h.alice_delivery_ref,
        authority=root_auth_raw,
        task_id=root_task_id,
        root_task_id=root_task_id,
    )
    await _wait_until(lambda: any(isinstance(e.msg_content, ToolSetupRequestV1) for e in h.received_gw_envelopes))
    tsetup_env = next(e for e in h.received_gw_envelopes if isinstance(e.msg_content, ToolSetupRequestV1))
    assert tsetup_env.msg_header.to_routing_path == PLANTED_RAW_SESSION_KEY
    # F1: pass delivery_ref=None with WhatsApp phone session_key to exercise _delivery_ref_for_result on phone.
    await h.gw_bridge.send_tool_setup_result(
        GatewayToolSetupResultDispatch(
            manager_id=LEAD_AGENT_ID,
            correlation_id=corr_id,
            session_key=h.whatsapp_session_key,
            delivery_ref=None,
            result=ToolSetupResultV1(
                setup_request_id="tsetup_parity_1",
                parent_task_id=root_task_id,
                tool_id="http:gitea",
                kind="external_step",
                owner="person",
                status="completed",
                step_id="create_token",
            ),
        )
    )
    await _wait_until(lambda: len(h.lead_setup_results) == 1)


async def _run_pool_handback_flow(
    h: _ParityWiretapHarness,
    *,
    root_task_id: str,
    conv_id: str,
    root_auth_raw: dict[str, Any],
) -> str:
    """Flow 3A: Pool delegation -> claim -> voluntary handback -> lead redispatch -> worker 2 confirm."""

    task_a_id = "task_parity_pool_handback"
    task_a = Task(
        task_id=task_a_id,
        parent_task_id=root_task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Pool task A.",
    )
    h.w1_pool_ready = True
    await h.lead_bridge.send_delegated_task_request(
        task=task_a,
        target_kind="pool",
        target_id=POOL_TYPE,
        root_task_id=root_task_id,
        reply_target="agent",
        reply_id=LEAD_AGENT_ID,
        parent_task_id=root_task_id,
        conversation_id=conv_id,
        delivery_ref=h.alice_delivery_ref,
        delivery_mode="interactive",
        authority=root_auth_raw,
    )
    await _wait_until(lambda: h.w1_confirmed.get(task_a_id) == 1)
    h.w1_pool_ready = False
    await h.w1_bridge.stop_pool_receiver()
    await h.w1_bridge.send_task_handback(
        task_id=task_a_id,
        disposition="not_started",
        reason="lease_lost",
        reply_target="agent",
        reply_id=LEAD_AGENT_ID,
        custody_token=1,
        handback_id="hb_parity_1",
    )
    await _wait_until(
        lambda: (h.custody_repo.get(TEAM, task_a_id) or SimpleNamespace(state="")).state == "handed_back"
    )

    h.w2_pool_ready = True
    pub_redispatch = await h.lead_bridge.send_delegated_task_request(
        task=task_a,
        target_kind="pool",
        target_id=POOL_TYPE,
        root_task_id=root_task_id,
        reply_target="agent",
        reply_id=LEAD_AGENT_ID,
        parent_task_id=root_task_id,
        conversation_id=conv_id,
        delivery_ref=h.alice_delivery_ref,
        delivery_mode="interactive",
        authority=root_auth_raw,
        reassignment_notice=TaskRedispatchNoticeV1(
            handback_id="hb_parity_1",
            prior_disposition="not_started",
            prior_worker_agent_id=WORKER1_AGENT_ID,
            interruption_count=1,
            interrupted_at_utc=h.clock(),
        ),
    )
    assert pub_redispatch.published is True, pub_redispatch
    await _wait_until(lambda: h.w2_confirmed.get(task_a_id) == 2)
    h.w2_pool_ready = False
    return task_a_id


async def _run_access_decision_flow(
    h: _ParityWiretapHarness,
    *,
    task_a_id: str,
    root_req_id: str,
    conv_id: str,
) -> None:
    """Flow 4: GatewayAccessInbox (with real gw_state_repo) -> access.resolved -> team_services -> access.decision."""

    catalog = load_catalog(h.gw_layout.root)
    access_service = AccessService(
        store=h.access_repo,
        catalog=catalog,
        cedar=CedarAccessClient(binary=str(BINARY)),
        team_id=TEAM,
        agent_role_of=agent_role_resolver("TeamArchitect"),
    )
    access_requests = AccessRequests(
        service=access_service,
        inbox=StoredAccessInbox(h.access_repo),
        lead_agent_type="TeamArchitect",
    )
    req_result = access_requests.submit(
        requester=AgentPrincipal(WORKER2_AGENT_ID, POOL_TYPE, AGENT_ROLE_WORKER, TEAM, work_id=root_req_id),
        person=PersonPrincipal(ADMIN_ID, TEAM, ("owner",)),
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
        level=AccessLevel.WRITE,
        reason="Update schedule status for parity test.",
        task_id=task_a_id,
        conversation_id=conv_id,
    )
    assert req_result.request is not None

    async def _noop_emit(_event: Any) -> None:
        return None

    gw_inbox = GatewayAccessInbox(
        settings=GatewayAccessInboxSettings(
            team_id=TEAM,
            instance_name="parity-live",
            lead_agent_type="TeamArchitect",
            inbox_url="https://ua.example/webchat",
            instance_root=h.gw_layout.root,
            storage_settings=h.storage,
            cedar_binary=str(BINARY),
            authorization_enabled=True,
        ),
        memberships=MembershipRoles(_IdentityStore({ADMIN_ID: "owner", ALICE_ID: "member"})),
        session_repository=h.gw_state_repo,
        proactive_session=lambda: None,
        emit_delivery_event=_noop_emit,
        protocol1_work=h.gw_bridge,
        person_ref_resolver={ADMIN_ID: ADMIN_REF, ALICE_ID: ALICE_REF}.get,
    )
    decision_res = await gw_inbox.decide(
        ADMIN_ID,
        req_result.request.request_id,
        AccessReviewChoice.APPROVE,
        note="Approved for parity verification.",
    )
    assert decision_res["status"] == "granted", decision_res
    await _wait_until(
        lambda: any(d.request_id == req_result.request.request_id for d in h.worker2_access_decisions)
    )
    decided = next(d for d in h.worker2_access_decisions if d.request_id == req_result.request.request_id)
    assert decided.state == "granted"


async def _run_takeover_cancel_and_finish_flows(
    h: _ParityWiretapHarness,
    *,
    root_task_id: str,
    conv_id: str,
    root_auth_raw: dict[str, Any],
) -> None:
    """Flow 3B + finish: tasks.steer, gone-holder custody.decide takeover, tasks.cancel, task.result, delivery.receipt."""

    await _write_live_host_record(
        nc=h.worker1_nc,
        identity=h.worker1_id,
        trust=h.worker1_trust,
        issued_at=h.clock(),
        started_at=h.clock() - timedelta(minutes=5),
    )
    await _write_live_host_record(
        nc=h.worker2_nc,
        identity=h.worker2_id,
        trust=h.worker2_trust,
        issued_at=h.clock(),
        started_at=h.clock() - timedelta(minutes=5),
    )
    task_b_id = "task_parity_pool_takeover"
    task_b = Task(
        task_id=task_b_id,
        parent_task_id=root_task_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Delegated task B for gone-holder takeover and stop.",
    )
    await h.lead_bridge.send_delegated_task_request(
        task=task_b,
        target_kind="agent",
        target_id=WORKER1_AGENT_ID,
        root_task_id=root_task_id,
        reply_target="agent",
        reply_id=LEAD_AGENT_ID,
        parent_task_id=root_task_id,
        conversation_id=conv_id,
        delivery_ref=h.alice_delivery_ref,
        delivery_mode="interactive",
        authority=root_auth_raw,
    )
    await _wait_until(lambda: h.w1_confirmed.get(task_b_id) == 1)

    steer_body = {"steer_id": "steer_parity_1", "task_id": root_task_id, "text": "Focus on operating margin."}
    steer_token = command_token(
        h.gw_id,
        team=TEAM,
        person_ref=ALICE_REF,
        command_id=command_binding_id("tasks.steer", steer_body),
        issued=h.clock(),
    )
    steer_reply = await h.gw_live.request("tasks.steer", steer_body, h.ts_audience, team=TEAM, authority=steer_token)
    assert steer_reply.raw["body"]["outcome"] == "ok", steer_reply.raw["body"]
    await _wait_until(lambda: len(h.lead_steers) == 1)

    h.clock.advance(CONNECTED_CUSTODY_WINDOW_SECONDS + CLOCK_SKEW_SECONDS + 30)
    await _write_live_host_record(
        nc=h.worker2_nc,
        identity=h.worker2_id,
        trust=h.worker2_trust,
        issued_at=h.clock(),
        started_at=h.clock() - timedelta(minutes=10),
    )
    h.w2_tm.add_task(
        task_b,
        MessageHeader(from_agent_id=LEAD_AGENT_ID, to_routing_path=WORKER2_AGENT_ID),
        MessageMeta(from_agent_name=LEAD_AGENT_ID, requester_type=RequesterType.AGENT_REQUESTER, is_response_requested=True),
        owner_person_id=None,
        protocol1_custody=True,
        protocol1_root_task_id=root_task_id,
        protocol1_origin="delegation",
        awaiting_custody=True,
        awaiting_custody_since=format_timestamp(h.clock()),
    )
    await h.w2_custody.register_awaiting_task(
        task_b_id, root_task_id=root_task_id, origin="delegation", reply_target="agent", reply_id=LEAD_AGENT_ID
    )
    decide_reply = await h.w2_bridge.request_custody_decide(task_id=task_b_id, seen_custody_token=1)
    assert decide_reply["outcome"] == "ok" and decide_reply["custody_token"] == 2, decide_reply
    await _wait_until(lambda: h.w2_confirmed.get(task_b_id) == 2)
    await _wait_until(lambda: any(m.task_id == task_b_id for m in h.w1_moved))

    cancel_body = {
        "request_id": "cancel_parity_1",
        "selector": {"by": "task", "task_id": task_b_id},
        "reason": "user_cancelled",
    }
    cancel_token = command_token(
        h.gw_id,
        team=TEAM,
        person_ref=ALICE_REF,
        command_id=command_binding_id("tasks.cancel", cancel_body),
        issued=h.clock(),
    )
    cancel_reply = await h.gw_live.request("tasks.cancel", cancel_body, h.ts_audience, team=TEAM, authority=cancel_token)
    assert cancel_reply.raw["body"]["outcome"] == "ok", cancel_reply.raw["body"]
    await _wait_until(lambda: any(s.task_id == task_b_id for s in h.worker2_stops))

    result_task = Task(
        task_id=root_task_id,
        task_type=MessageMetaType.RESPONSE,
        problem_statement="Summary complete with Q4 projections.",
    )
    await h.lead_bridge.send_task_result(
        task=result_task, reply_edge="web", delivery_ref=h.alice_delivery_ref, conversation_id=conv_id
    )
    await _wait_until(
        lambda: any(
            isinstance(e.msg_content, Task) and e.msg_content.task_type == MessageMetaType.RESPONSE
            for e in h.received_gw_envelopes
        )
    )
    result_env = next(
        e for e in h.received_gw_envelopes if isinstance(e.msg_content, Task) and e.msg_content.task_type == MessageMetaType.RESPONSE
    )
    assert result_env.msg_header.to_routing_path == PLANTED_RAW_SESSION_KEY
    await h.gw_bridge.send_delivery_receipt(
        GatewayDeliveryReceiptDispatch(
            receipt_id="receipt_parity_1",
            delivered_message_id=new_message_id(),
            task_id=root_task_id,
            conversation_id=conv_id,
            via="immediate",
        )
    )
    await _wait_until(
        lambda: (h.conversations.get_turn_by_task_id(root_task_id) or {}).get("delivery_state") == "delivered"
    )


def _assert_decoded_agent_deliveries_clean(h: _ParityWiretapHarness) -> None:
    """Scan all decoded lead and worker deliveries and task records for zero planted PII (F2)."""

    buckets: list[tuple[str, list[Any]]] = [
        ("lead_answers", h.lead_answers),
        ("lead_form_results", h.lead_form_results),
        ("lead_setup_results", h.lead_setup_results),
        ("lead_steers", h.lead_steers),
        ("worker2_stops", h.worker2_stops),
        ("worker2_access_decisions", h.worker2_access_decisions),
        ("w1_tasks", list(h.w1_tm.task_state.tasks.values())),
        ("w2_tasks", list(h.w2_tm.task_state.tasks.values())),
    ]
    for label, items in buckets:
        assert len(items) >= 1, f"Expected non-empty agent delivery bucket {label}"
        _assert_no_planted_pii(repr(items), context=f"agent-side {label}")


async def _assert_wiretap_audit(tap: _WireTap, admin: Any) -> None:
    logger.info(
        "Phase 3 wire-tap audit: total_messages=%d total_bytes=%d kinds=%s",
        len(tap.captured),
        tap.total_bytes,
        dict(sorted(tap.kind_counts.items())),
    )
    assert len(tap.captured) > 0 and tap.total_bytes > 0
    blob_chunk_frames = [f for f in tap.captured if f.subject.startswith("$O.UA1_BLOBS.C.")]
    assert len(blob_chunk_frames) >= 2, (
        f"Expected >= 2 $O.UA1_BLOBS.C.* chunk frames in wire-tap capture, saw {len(blob_chunk_frames)}"
    )
    assert any(".work.pool." in f.subject for f in tap.captured), "Expected .work.pool.* traffic in wire-tap capture"
    assert tap.pii_leaks == [], f"Planted raw identifiers leaked on wire: {tap.pii_leaks}"
    assert tap.legacy_hits == [], f"Legacy protocol/stream traffic detected on wire: {tap.legacy_hits}"
    assert tap.pool_authority_leaks == [], f"Decision 43 violation (authority in pool): {tap.pool_authority_leaks}"
    assert tap.access_decision_leaks == [], f"Privacy violation on access.decision: {tap.access_decision_leaks}"
    assert tap.unsigned_or_bad_protocol == [], (
        f"Unsigned or wrong-protocol frames detected: {tap.unsigned_or_bad_protocol}"
    )
    assert tap.non_system_unexpected_subjects == [], (
        f"Non-JetStream subjects outside ua.v1.* detected: {tap.non_system_unexpected_subjects}"
    )

    expected_kinds = {
        "task.request",
        "task.question",
        "task.answer",
        "person.notify",
        "task.result",
        "delivery.receipt",
        "credential.form.request",
        "credential.form.result",
        "tool.setup.request",
        "tool.setup.result",
        "task.claimed",
        "custody.confirmed",
        "task.handback",
        "custody.decide",
        "custody.moved",
        "tasks.steer",
        "task.steer",
        "tasks.cancel",
        "task.stop",
        "access.resolved",
        "access.decision",
        "blobs.register",
    }
    missing = expected_kinds - set(tap.kind_counts)
    assert not missing, f"Expected protocol 1 kinds missing from wire-tap: {sorted(missing)}"

    streams = [info.config.name for info in await admin.nc.jetstream().streams_info()]
    assert not any(name.endswith(("_WORK", "_DEAD_LETTER")) and not name.startswith("UA1_") for name in streams)


@needs_cedar
@pytest.mark.asyncio
async def test_live_operator_wiretap_privacy_and_legacy_absence_across_protocol1_flows(
    tmp_path: Path,
    isolated_broker: Any,  # noqa: F811 - pytest fixture
) -> None:
    """A2(a) + F1 + F2: real outbound sanitization, wire-tap header/payload/blob scan, and legacy absence."""

    clear_spelling_cache()
    clock = _MutableClock(utc_now())
    async with AsyncExitStack() as stack:
        harness, admin, obs_nc, obs_sub, tap, lead_trust = await _build_wiretap_harness(
            stack, tmp_path=tmp_path, broker=isolated_broker, clock=clock
        )
        root_task_id = "task_parity_root_1"
        conv_id = "conv_parity_1"
        corr_id = "corr_parity_root_1"

        verifier = AuthorityTokenVerifier(trust=lambda: lead_trust.store, people=harness.access_repo)
        with use_process_verifier(verifier):
            root_req_id, root_auth_raw = await _run_chat_and_phone_flows(
                harness, root_task_id=root_task_id, conv_id=conv_id, corr_id=corr_id
            )
            await _run_credential_and_setup_flows(
                harness,
                root_task_id=root_task_id,
                root_req_id=root_req_id,
                corr_id=corr_id,
                root_auth_raw=root_auth_raw,
            )
            task_a_id = await _run_pool_handback_flow(
                harness, root_task_id=root_task_id, conv_id=conv_id, root_auth_raw=root_auth_raw
            )
            # Run Flow 4 before Flow 3B advances harness.clock past wall time used by GatewayAccessInbox.
            await _run_access_decision_flow(harness, task_a_id=task_a_id, root_req_id=root_req_id, conv_id=conv_id)
            await _run_takeover_cancel_and_finish_flows(
                harness, root_task_id=root_task_id, conv_id=conv_id, root_auth_raw=root_auth_raw
            )

        # F2: drain the wire-tap subscription queue completely so no async _on_msg callbacks remain pending.
        await obs_nc.flush(timeout=5)
        await obs_sub.drain()

        _assert_decoded_agent_deliveries_clean(harness)
        await _assert_wiretap_audit(tap, admin)


# ---------------------------------------------------------------------------
# Test 2: 0.9 upgrade fixture E2E + idempotent second start (A3 + F3)
# ---------------------------------------------------------------------------


def _sqlite_canonical_snapshot(db_path: Path) -> dict[str, list[tuple[Any, ...]]]:
    """Return deterministic table -> sorted rows snapshot of a SQLite database."""

    snap: dict[str, list[tuple[Any, ...]]] = {}
    with sqlite3.connect(str(db_path)) as conn:
        tables = sorted(r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall())
        for table in tables:
            rows = conn.execute(f'SELECT * FROM "{table}"').fetchall()
            snap[table] = sorted(rows, key=lambda row: json.dumps(list(row), default=str))
    return snap


def _verify_converted_token(
    raw_token: Mapping[str, Any],
    *,
    trust_store: Any,
    now: datetime,
    expected_person_ref: str,
) -> Any:
    fields = dict(raw_token)
    verified = verify_authority_token(
        AuthorityToken.model_validate(fields), fields, trust_store, valid_at=now, now=now
    )
    assert verified.token.person == expected_person_ref
    return verified


def _seed_09_fixture_databases(
    *,
    manager_db: Path,
    gateway_db: Path,
    upgrade_team: str,
    gw_signer: _Legacy09Signer,
    sched_signer: _Legacy09Signer,
    now: datetime,
) -> None:
    _init_09_sqlite(manager_db)
    _init_09_sqlite(gateway_db)
    past_issue = now - timedelta(hours=2)
    end_3d = now + timedelta(days=3)
    end_30d = now + timedelta(days=30)

    wait_ctx = gw_signer.sign_context(
        context_id="task_context_wait_ada",
        team_id=upgrade_team,
        person_id="ada",
        person_roles=("owner",),
        root_task_id="task_wait_ada",
        conversation_id="conv_ada",
        issued_at=past_issue,
        expires_at=end_3d,
    )
    deferred_task = Task(
        task_id="task_deferred_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Inspect attached summary.",
        attachments=[
            UserTaskAttachment(attachment_id="att_09", sha256="a" * 64, filename="summary.pdf", size_bytes=256)
        ],
    )
    deferred_ctx = gw_signer.sign_context(
        context_id=request_context_id(deferred_task),
        team_id=upgrade_team,
        person_id="ada",
        root_task_id="task_deferred_1",
        conversation_id="conv_files",
        issued_at=past_issue,
        expires_at=end_3d,
    )
    deferred_envelope = {
        "msg_header": {"message_id": "msg_def_1", "from_agent_id": "gateway", "agent_signature": ""},
        "msg_meta": {
            "conversation_id": "conv_files",
            "gateway_context": {
                "canonical_user_id": "ada",
                "channel": "web",
                "chat_id": "chat_ada_09",
                "session_key": "website:ada:chat",
                "task_context": deferred_ctx,
            },
        },
        "msg_content": deferred_task.model_dump(mode="json"),
    }
    handback_ctx = gw_signer.sign_context(
        context_id="task_context_hb_1",
        team_id=upgrade_team,
        person_id="bo",
        root_task_id="task_hb_1",
        issued_at=past_issue,
        expires_at=end_3d,
    )
    handback_payload = {
        "schema_version": 1,
        "message_class": "WorkerTaskHandbackV1",
        "handback_id": "hb_1",
        "team_id": upgrade_team,
        "worker_agent_id": "worker_1",
        "worker_named_agent_type": "CodeWritingAgent",
        "evidence": {"lease_lost_at_utc": past_issue.isoformat(), "reason": "lease lost"},
        "handed_back": {
            "task_id": "task_hb_1",
            "disposition": "not_started",
            "prior_state": "ACCEPTED",
            "task": {"task_id": "task_hb_1", "task_type": "request", "problem_statement": "Continue work."},
            "header": {"from_agent_id": "lead_1", "agent_signature": ""},
            "meta": {"gateway_context": {"canonical_user_id": "bo", "task_context": handback_ctx}},
        },
    }
    sched_ada_ctx = gw_signer.sign_context(
        context_id="task_context_sched_ada",
        team_id=upgrade_team,
        person_id="ada",
        schedule_id="sched_ada_active",
        issued_at=past_issue,
        expires_at=end_3d,
    )
    sched_ada_permit = sched_signer.sign_permit(
        permit_id="schedule_permit_ada",
        team_id=upgrade_team,
        schedule_id="sched_ada_active",
        person_id="ada",
        issued_at=past_issue,
        expires_at=end_30d,
    )
    delivery_ctx = gw_signer.sign_context(
        context_id="task_context_delivery_1",
        team_id=upgrade_team,
        person_id="ada",
        root_task_id="task_wait_ada",
        issued_at=past_issue,
        expires_at=end_3d,
    )
    delivery_envelope = {
        "msg_header": {"message_id": "msg_deliv_1", "from_agent_id": "lead_1", "agent_signature": ""},
        "msg_meta": {"gateway_context": {"canonical_user_id": "ada", "task_context": delivery_ctx}},
        "msg_content": {
            "message_class": "Task",
            "task_id": "task_wait_ada",
            "task_type": "response",
            "problem_statement": "Done.",
        },
    }

    with sqlite3.connect(str(manager_db)) as conn:
        now_iso = past_issue.isoformat()
        conn.execute(
            "INSERT INTO access_people (team_id, person_id, payload_json, changed_at) VALUES (?, ?, ?, ?)",
            (upgrade_team, "ada", _legacy_person_row(upgrade_team, "ada", ["owner"], "active", now_iso), now_iso),
        )
        conn.execute(
            "INSERT INTO access_people (team_id, person_id, payload_json, changed_at) VALUES (?, ?, ?, ?)",
            (upgrade_team, "bo", _legacy_person_row(upgrade_team, "bo", ["member"], "active", now_iso), now_iso),
        )
        header = canonical_json(
            {
                "layout_version": 1,
                "task_order": ["task_wait_ada"],
                "header": {"schema_version": 3, "task_queue": [], "waiting_top_level_task_ids": ["task_wait_ada"]},
            }
        )
        conn.execute(
            "INSERT INTO active_task_runtime (owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, runtime_state_json, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("lead_1", "Lead", upgrade_team, "TeamArchitect", header, now_iso),
        )
        wait_rec_json = canonical_json(
            _task_record_dict(
                task_id="task_wait_ada",
                owner_person_id="ada",
                task_context=wait_ctx,
                conversation_id="conv_ada",
            )
        )
        conn.execute(
            "INSERT INTO active_task_runtime_records (owner_agent_id, section, record_id, payload_json, payload_digest) VALUES (?, ?, ?, ?, ?)",
            ("lead_1", "tasks", "task_wait_ada", wait_rec_json, payload_digest(wait_rec_json)),
        )
        conn.execute(
            "INSERT INTO runtime_task_custody (team_id, task_id, holder_agent_id, holder_named_agent_type, claimed_at) VALUES (?, ?, ?, ?, ?)",
            (upgrade_team, "task_wait_ada", "lead_1", "TeamArchitect", now_iso),
        )
        conn.execute(
            "INSERT INTO change_requests (team_id, request_id, person_id, start_position, state, opened_at_utc, closed_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (upgrade_team, "task_context_wait_ada", "ada", 1, RequestState.OPEN.value, now_iso, ""),
        )
        conn.execute(
            "INSERT INTO agent_deferred_messages (owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, messages_json, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            ("lead_1", "Lead", upgrade_team, "TeamArchitect", json.dumps([deferred_envelope]), now_iso),
        )
        conn.execute(
            "INSERT INTO worker_task_handbacks (handback_id, team_id, task_id, worker_agent_id, disposition, status, received_at, updated_at, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("hb_1", upgrade_team, "task_hb_1", "worker_1", "not_started", "received", now_iso, now_iso, json.dumps(handback_payload)),
        )
        conn.execute(
            "INSERT INTO conversation_task_links (conversation_id, task_id, turn_index, owner_canonical_user_id, gateway_context_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("conv_ada", "task_wait_ada", 1, "ada", json.dumps({"canonical_user_id": "ada", "task_context": wait_ctx}), now_iso, now_iso),
        )
        sdoc = _schedule_dict(
            schedule_id="sched_ada_active",
            name="Daily digest",
            owner_id="ada",
            task_context=sched_ada_ctx,
        )
        conn.execute(
            "INSERT INTO scheduled_messages (schedule_id, payload_json, schedule_json, schedule_name, next_fire_at, created_at, enabled, claim_team_id, owner_canonical_user_id, run_permit_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "sched_ada_active",
                json.dumps({"task_type": "request", "problem_statement": "Run Daily digest"}),
                json.dumps(sdoc),
                "Daily digest",
                end_3d.isoformat(),
                now_iso,
                1,
                upgrade_team,
                "ada",
                json.dumps(sched_ada_permit),
            ),
        )
        conn.commit()

    with sqlite3.connect(str(gateway_db)) as conn:
        conn.execute(
            "INSERT INTO gateway_deliveries (delivery_id, correlation_id, session_key, origin_kind, payload_json, rendered_text, available_after, owner_canonical_user_id, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "deliv_1",
                "corr_1",
                "website:ada:chat",
                "response",
                json.dumps(delivery_envelope),
                "Done.",
                now.isoformat(),
                "ada",
                "pending",
                past_issue.isoformat(),
            ),
        )
        conn.commit()


def _assert_upgrade_permissions(layout: InstanceLayout, service_root: Path, op_conf: Path) -> None:
    """Verify strict 0o700 directory and 0o600 file permissions on operator keys & configs (F3)."""

    for directory in (layout.trust_authority_dir, service_root / "auth", service_root / "jwt"):
        assert directory.is_dir(), f"Expected private directory {directory}"
        assert stat.S_IMODE(directory.stat().st_mode) == 0o700, f"Expected 0o700 on {directory}"

    private_files = [
        layout.trust_authority_dir / "nats-bundled-operator.json",
        layout.trust_authority_dir / "nats-account-signing.json",
        layout.trust_authority_dir / "authority-key.json",
        op_conf,
        service_root / "auth" / "operator.jwt",
    ]
    for host_name in (GATEWAY_RUNTIME, TEAM_SERVICES_RUNTIME, AUTHORITY_RUNTIME):
        host_dir = layout.host_trust_dir(host_name)
        for filename in ("key.json", "nats-credential.json", "bootstrap-nats.json"):
            candidate = host_dir / filename
            if candidate.is_file():
                private_files.append(candidate)
    for path in private_files:
        assert path.is_file(), f"Expected private file {path}"
        assert stat.S_IMODE(path.stat().st_mode) == 0o600, f"Expected 0o600 on {path}"


async def _assert_upgraded_rows_and_notices(
    *,
    config: GatewayInstanceConfig,
    manager_db: Path,
    gateway_db: Path,
    upgrade_team: str,
    live_trust_store: Any,
    auth_adapter: NatsTransportAdapter,
    now: datetime,
) -> tuple[int, int]:
    """Verify every upgraded SQLite table, DLQ notice frame, and Access Inbox notice (F3)."""

    access_repo = AccessRepository(config.manager_storage_settings)
    ada = access_repo.team_person(upgrade_team, "ada")
    bo = access_repo.team_person(upgrade_team, "bo")
    assert ada is not None and ada.person_ref and bo is not None and bo.person_ref

    verifier = AuthorityTokenVerifier(trust=lambda: live_trust_store, people=access_repo)
    with use_process_verifier(verifier):
        runtime_repo = create_runtime_state_repository(storage_settings=config.manager_storage_settings)
        rows = runtime_repo.load_task_runtime_by_owner("lead_1")
        snapshot = RuntimeSnapshotV3.model_validate_json(rows[0].runtime_state_json)
        waiting = next(t for t in snapshot.tasks if t.task_id == "task_wait_ada")
        assert waiting.meta.gateway_context is not None and waiting.meta.gateway_context.task_context is not None
        wait_token = waiting.meta.gateway_context.task_context
        verified_wait = _verify_converted_token(
            wait_token.model_dump(mode="json", exclude_none=True),
            trust_store=live_trust_store,
            now=now,
            expected_person_ref=ada.person_ref,
        )
        assert isinstance(verified_wait.token.bound_to, AuthorityTokenBoundToRootTask)
        assert verified_wait.token.bound_to.request_id == "task_context_wait_ada"
        resolved = resolve_task_identity(
            verifier=verifier,
            team_id=upgrade_team,
            task_context=wait_token,
            schedule_run=None,
            schedule_runs=None,
            now=now,
        )
        assert resolved.person_id == "ada" and "owner" in resolved.person_roles

    with sqlite3.connect(str(manager_db)) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        sched_row = conn.execute(
            "SELECT owner_canonical_user_id, owner_vouched, schedule_json, run_permit_json "
            "FROM scheduled_messages WHERE schedule_id = ?",
            ("sched_ada_active",),
        ).fetchone()
        deferred_rows = conn.execute("SELECT messages_json FROM agent_deferred_messages").fetchall()
        handback_row = conn.execute(
            "SELECT payload_json FROM worker_task_handbacks WHERE handback_id = ?", ("hb_1",)
        ).fetchone()
        link_row = conn.execute(
            "SELECT gateway_context_json FROM conversation_task_links WHERE conversation_id = ? AND task_id = ?",
            ("conv_ada", "task_wait_ada"),
        ).fetchone()
        cr_row = conn.execute(
            "SELECT token_digest FROM change_requests WHERE request_id = ?", ("task_context_wait_ada",)
        ).fetchone()
        custody_row = conn.execute(
            "SELECT holder_agent_id FROM team_services_task_custody WHERE team_id = ? AND task_id = ?",
            (upgrade_team, "task_wait_ada"),
        ).fetchone()

    assert "runtime_task_custody" not in tables
    assert custody_row is not None and custody_row[0] == "lead_1"
    assert cr_row is not None and bool(str(cr_row[0] or "").strip())

    # Verify schedule vouching, saved context, and converted run permit.
    assert sched_row is not None and sched_row[0] == "ada" and int(sched_row[1]) == 1 and sched_row[3]
    sched_doc = json.loads(sched_row[2])
    _verify_converted_token(
        sched_doc["payload_meta"]["gateway_context"]["task_context"],
        trust_store=live_trust_store,
        now=now,
        expected_person_ref=ada.person_ref,
    )
    _verify_converted_token(
        json.loads(sched_row[3]), trust_store=live_trust_store, now=now, expected_person_ref=ada.person_ref
    )

    # Verify agent_deferred_messages parsed JSON: task_deferred_1 + att_09 survived, opaque delivery_ref, valid token, no chat_ada_09 or website:ada:chat.
    assert len(deferred_rows) == 1
    deferred_raw = str(deferred_rows[0][0])
    assert "chat_ada_09" not in deferred_raw and "website:ada:chat" not in deferred_raw
    deferred_list = json.loads(deferred_raw)
    assert len(deferred_list) == 1
    def_env = deferred_list[0]
    assert def_env["msg_content"]["task_id"] == "task_deferred_1"
    assert [a["attachment_id"] for a in def_env["msg_content"]["attachments"]] == ["att_09"]
    def_gw_ctx = def_env["msg_meta"]["gateway_context"]
    assert str(def_gw_ctx.get("delivery_ref") or "").startswith("dr_")
    _verify_converted_token(
        def_gw_ctx["task_context"], trust_store=live_trust_store, now=now, expected_person_ref=ada.person_ref
    )

    # Verify worker_task_handbacks (hb_1) and conversation_task_links (conv_ada).
    assert handback_row is not None
    hb_doc = json.loads(handback_row[0])
    _verify_converted_token(
        hb_doc["handed_back"]["meta"]["gateway_context"]["task_context"],
        trust_store=live_trust_store,
        now=now,
        expected_person_ref=bo.person_ref,
    )
    assert link_row is not None
    _verify_converted_token(
        json.loads(link_row[0])["task_context"],
        trust_store=live_trust_store,
        now=now,
        expected_person_ref=ada.person_ref,
    )

    # Verify gateway_deliveries (deliv_1) in gateway_db.
    with sqlite3.connect(str(gateway_db)) as conn:
        deliv_row = conn.execute(
            "SELECT payload_json FROM gateway_deliveries WHERE delivery_id = ?", ("deliv_1",)
        ).fetchone()
    assert deliv_row is not None
    deliv_doc = json.loads(deliv_row[0])
    _verify_converted_token(
        deliv_doc["msg_meta"]["gateway_context"]["task_context"],
        trust_store=live_trust_store,
        now=now,
        expected_person_ref=ada.person_ref,
    )

    return await _assert_dlq_and_inbox_notices(
        access_repo=access_repo, auth_adapter=auth_adapter, upgrade_team=upgrade_team
    )


async def _assert_dlq_and_inbox_notices(
    *,
    access_repo: AccessRepository,
    auth_adapter: NatsTransportAdapter,
    upgrade_team: str,
) -> tuple[int, int]:
    """Inspect both UA1_DLQ_<team> dlq.notice frame and Access Inbox notice (no quoted raw text)."""

    js = auth_adapter.nats_connection.jetstream()
    dlq_stream = f"UA1_DLQ_{upgrade_team}"
    dlq_info = await js.stream_info(dlq_stream)
    assert dlq_info.state.messages == 2  # raw copy + dlq.notice
    notice_frames: list[dict[str, Any]] = []
    for seq in range(1, dlq_info.state.last_seq + 1):
        raw_msg = await js.get_msg(dlq_stream, seq=seq)
        if ".dlq.notice." in raw_msg.subject:
            notice_text = raw_msg.data.decode("utf-8")
            assert "Old 0.9 message." not in notice_text
            notice_frames.append(json.loads(notice_text))
    assert len(notice_frames) == 1
    assert notice_frames[0]["body"]["reason"] == "upgrade_old_format"

    notices_before = access_repo.notices_for(upgrade_team, person_id="ada", roles=("owner", "admin"))
    assert len(notices_before) >= 1
    combined_summary = "\n".join(n.summary for n, _read in notices_before)
    assert "upgrade_old_format" in combined_summary and "task_old_queued_1" in combined_summary
    assert "Old 0.9 message." not in combined_summary
    return dlq_info.state.messages, len(notices_before)


@pytest.mark.asyncio
async def test_live_operator_09_upgrade_fixture_end_to_end_and_idempotent_second_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A3 + F3 + F7: 0.9-sqlite.sql + $G upgrade once, inspect all rows & notices, restart cleanly for second start."""

    forget_task_context_keys()
    nats_bin = nats_server()
    upgrade_team = "team_upg_09"
    partitions = 8
    retired_password = "retired_09_nats_password_9911"

    config = GatewayInstanceConfig.create(
        instance_name="parity-upgrade-09",
        instance_root=str(tmp_path / "instance"),
        team_id=upgrade_team,
        timezone="UTC",
        manager_agent_id="lead_1",
        manager_storage_sqlite_path=str(tmp_path / "instance" / "state" / "manager.db"),
        state_storage_sqlite_path=str(tmp_path / "instance" / "state" / "gateway.db"),
        named_agent_type="TeamArchitect",
    )
    config.transport.subject_prefix = "agents"
    config.transport.queues.partitions = partitions
    config.transport.nats.credential_lifetime_seconds = 300
    config.layout.control_dir.mkdir(parents=True, exist_ok=True)
    config.save()

    manager_db = Path(config.manager_storage_settings.sqlite_path or "")
    gateway_db = Path(config.state_storage_settings.sqlite_path or "")
    gw_signer = _Legacy09Signer("gateway", "gateway-old01")
    sched_signer = _Legacy09Signer("scheduler", "scheduler-old01")
    old_env = {
        "ACCESS_CONTEXT_VERIFY_KEYS": json.dumps([gw_signer.verify_entry, sched_signer.verify_entry]),
        "ACCESS_GATEWAY_SIGNING_KEY": gw_signer.env_private_value,
    }
    now = datetime.now(timezone.utc).replace(microsecond=0)
    _seed_09_fixture_databases(
        manager_db=manager_db,
        gateway_db=gateway_db,
        upgrade_team=upgrade_team,
        gw_signer=gw_signer,
        sched_signer=sched_signer,
        now=now,
    )

    # 1. Start a real pre-0.10 non-operator NATS 2.15.3 server via own_nats_server and seed $G streams.
    service_root = tmp_path / "nats_service"
    service_root.mkdir(parents=True)
    store_dir = service_root / "store"
    retired_creds = service_root / "auth" / "credentials.json"
    retired_creds.parent.mkdir(parents=True, mode=0o700)
    retired_creds.write_text(json.dumps({"user": "old", "password": retired_password}) + "\n", encoding="utf-8")
    retired_creds.chmod(0o600)

    with own_nats_server(nats_bin, service_root, partitions=None) as url_09:
        nc_09 = await nats.connect(url_09, allow_reconnect=False, connect_timeout=5)
        try:
            js_09 = nc_09.jetstream()
            await js_09.add_stream(name=legacy_work_stream_name(upgrade_team, "agents"), subjects=["agents.work.>"], storage="file")
            await js_09.add_stream(name=legacy_dead_letter_stream_name(upgrade_team, "agents"), subjects=["agents.dlq.>"], storage="file")
            await js_09.publish(
                f"agents.work.{upgrade_team}.lead_1",
                json.dumps(
                    {
                        "msg_header": {"message_id": "msg_old_queued_1", "from_agent_id": "gateway"},
                        "msg_meta": {"gateway_context": {"canonical_user_id": "ada"}},
                        "msg_content": {"task_id": "task_old_queued_1", "problem_statement": "Old 0.9 message."},
                    }
                ).encode("utf-8"),
            )
            await nc_09.flush(timeout=5)
        finally:
            await nc_09.close()

    legacy_global_dir = store_dir / "jetstream" / "$G"
    assert legacy_global_dir.is_dir()

    # 2. Check protocol 1 IDs, switch bundled NATS to operator mode, and run first-start upgrades.
    assert check_ids_before_upgrade(config, lambda: config.manager_storage_settings) is None
    assert config.layout.protocol1_ids_check_path.is_file()

    layout = config.layout
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    op_conf = write_local_nats_server_config(
        service_root,
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=partitions,
    )
    assert not retired_creds.exists(), "write_local_nats_server_config must remove retired 0.9 auth/credentials.json"
    monkeypatch.setenv(BUNDLED_NATS_STORE_DIR_ENV, str(store_dir))

    with caplog.at_level(logging.INFO):
        with own_nats_server(nats_bin, service_root, "-c", str(op_conf), partitions=None) as nats_url_10:
            config.transport.nats_url = nats_url_10
            config.transport.nats_servers = [nats_url_10]
            config.save()
            async with _start_bundled_operator_authority(
                layout=layout,
                nats_url=nats_url_10,
                team_id=upgrade_team,
                partitions=partitions,
                queues=TEST_QUEUE_LIMITS,
                op_keys=op_keys,
                signing_keys=signing_keys,
                name_prefix="parity-upg1",
                prepare_trust=True,
            ) as (authority, auth_adapter):
                _assert_upgrade_permissions(layout, service_root, op_conf)
                upgrade_now = datetime.now(timezone.utc)
                tok_res = await asyncio.to_thread(upgrade_authority_tokens, config, env=old_env, now=upgrade_now)
                assert tok_res.already_done is False
                assert tok_res.counts.converted_contexts == 6
                assert tok_res.counts.vouched_schedules == 1
                assert tok_res.counts.ledger_digests_backfilled == 1
                assert tok_res.counts.expired == 0 and tok_res.counts.unverifiable == 0
                assert tok_res.issues == ()
                assert set(tok_res.removed_keys_still_set) == {
                    "ACCESS_GATEWAY_SIGNING_KEY",
                    "ACCESS_CONTEXT_VERIFY_KEYS",
                }
                assert authority_tokens_upgrade_done(config) is True

                gw_res = await asyncio.to_thread(upgrade_gateway_work, config, check_nats=True, now=upgrade_now)
                assert gw_res.already_done is False
                assert gw_res.counts.chat_contexts_converted >= 1
                assert gw_res.counts.queued_messages_set_aside == 1
                assert gw_res.counts.legacy_streams_deleted == 2
                assert len(gw_res.issues) == 1
                assert gw_res.issues[0].category == "queued_message_set_aside"
                assert gw_res.issues[0].reason == "upgrade_old_format"
                assert not legacy_global_dir.exists(), "Legacy bundled jetstream/$G directory must be removed"

                assert authority.live is not None
                dlq_count_before, notice_count_before = await _assert_upgraded_rows_and_notices(
                    config=config,
                    manager_db=manager_db,
                    gateway_db=gateway_db,
                    upgrade_team=upgrade_team,
                    live_trust_store=authority.live.trust.store,
                    auth_adapter=auth_adapter,
                    now=upgrade_now,
                )

    # F3: verify post-upgrade legacy env-var refusals and zero secret leakage into upgrade logs.
    with pytest.raises(ValueError, match="ACCESS_GATEWAY_SIGNING_KEY"):
        reject_removed_signing_key_env_vars(old_env)
    with pytest.raises(ValueError, match="NATS_PASSWORD"):
        reject_removed_nats_auth_env_vars({"NATS_USER": "old", "NATS_PASSWORD": retired_password})
    log_text = caplog.text
    for secret in (
        gw_signer.env_private_value,
        retired_password,
        op_keys.operator_signing_key.seed(),
        signing_keys.signing_key.seed(),
    ):
        assert secret not in log_text, "Secret material leaked into upgrade logs"

    # Snapshot SQLite databases BEFORE a true second start (fresh NATS server + fresh InstallationAuthority).
    mgr_snapshot_before = _sqlite_canonical_snapshot(manager_db)
    gw_snapshot_before = _sqlite_canonical_snapshot(gateway_db)

    # 3. True second start: restart NATS over persisted service_root and boot a fresh InstallationAuthority.
    with own_nats_server(nats_bin, service_root, "-c", str(op_conf), partitions=None) as nats_url_restart:
        config.transport.nats_url = nats_url_restart
        config.transport.nats_servers = [nats_url_restart]
        config.save()
        async with _start_bundled_operator_authority(
            layout=layout,
            nats_url=nats_url_restart,
            team_id=upgrade_team,
            partitions=partitions,
            queues=TEST_QUEUE_LIMITS,
            op_keys=op_keys,
            signing_keys=signing_keys,
            name_prefix="parity-upg2",
            prepare_trust=False,
        ) as (_authority2, auth_adapter2):
            assert check_ids_before_upgrade(config, lambda: config.manager_storage_settings) is None
            tok_res_2 = await asyncio.to_thread(upgrade_authority_tokens, config, env={}, now=now + timedelta(minutes=1))
            gw_res_2 = await asyncio.to_thread(
                upgrade_gateway_work, config, check_nats=True, now=now + timedelta(minutes=1)
            )
            assert tok_res_2.already_done is True
            assert gw_res_2.already_done is True

            dlq_info_after = await auth_adapter2.nats_connection.jetstream().stream_info(f"UA1_DLQ_{upgrade_team}")
            notices_after = AccessRepository(config.manager_storage_settings).notices_for(
                upgrade_team, person_id="ada", roles=("owner", "admin")
            )
            assert dlq_info_after.state.messages == dlq_count_before
            assert len(notices_after) == notice_count_before

    assert _sqlite_canonical_snapshot(manager_db) == mgr_snapshot_before
    assert _sqlite_canonical_snapshot(gateway_db) == gw_snapshot_before


# ---------------------------------------------------------------------------
# Test 3: 500,000-char Knowledge page round-trip via UA1_BLOBS (A2(b) + F7)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_operator_500k_knowledge_page_round_trip_via_ua1_blobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A2(b) + F7: 500,000-char Knowledge page & 50,000-char note via UA1_BLOBS under operator-mode JWTs."""

    from assistant_gateway import team_view

    monkeypatch.setattr(team_view, "LEAD_START_SECONDS", 1.0)
    nats_bin = nats_server()
    kb_team = "team_kb_500k"
    partitions = 8

    manager_db, gateway_db = tmp_path / "manager.db", tmp_path / "gateway.db"
    config = GatewayInstanceConfig.create(
        instance_name="parity-kb-500k",
        instance_root=str(tmp_path / "instance"),
        team_id=kb_team,
        timezone="UTC",
        display_name="Parity Reviewer",
        manager_agent_id="lead_kb",
        manager_storage_sqlite_path=str(manager_db),
        state_storage_sqlite_path=str(gateway_db),
        named_agent_type="TeamArchitect",
    )
    config.transport.queues.partitions = partitions
    config.transport.nats.credential_lifetime_seconds = 300
    config.agent.knowledge.limits.max_body_chars = 500_000
    config.agent.knowledge.limits.max_note_chars = 50_000

    layout = config.layout
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    service_root = tmp_path / "nats_kb"
    service_root.mkdir(parents=True)
    op_conf = write_local_nats_server_config(
        service_root,
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=partitions,
    )

    person = config.user.canonical_user_id
    AccessRepository(config.manager_storage_settings).record_person(
        TeamPersonV1(
            team_id=kb_team,
            person_id=person,
            person_ref="p-KbParityOwner000000001",
            standing=PersonStanding.ACTIVE,
            roles=("owner",),
            changed_at_utc=datetime.now(timezone.utc),
        )
    )

    with own_nats_server(nats_bin, service_root, "-c", str(op_conf), partitions=None) as nats_url:
        config.transport.nats_url = nats_url
        config.transport.nats_servers = [nats_url]
        async with _start_bundled_operator_authority(
            layout=layout,
            nats_url=nats_url,
            team_id=kb_team,
            partitions=partitions,
            queues=queue_limits(blobs=16 << 20),
            op_keys=op_keys,
            signing_keys=signing_keys,
            name_prefix="parity-kb",
            prepare_trust=True,
        ) as (_authority, auth_adapter):
            async with AsyncExitStack() as stack:
                ts_adapter = NatsTransportAdapter(
                    config=NatsTransportConfig(
                        servers=[nats_url],
                        name="kb-team-services",
                        jetstream_enabled=True,
                        reply_inbox_runtime=TEAM_SERVICES_RUNTIME,
                    ),
                    team_id=kb_team,
                )
                stack.push_async_callback(ts_adapter.close)
                stop = asyncio.Event()
                ts_host = MessageHost(layout, team_services_profile(kb_team), adapter=ts_adapter)
                await ts_host.start(report=False)
                serving = asyncio.create_task(
                    serve_team(
                        ts_host,
                        kb_team,
                        stop,
                        team_operations(config, ts_host.clock, js=ts_host.nc.jetstream()),
                        credentials_enforced=True,
                    )
                )

                async def _stop_serving() -> None:
                    stop.set()
                    await asyncio.wait_for(serving, timeout=5.0)

                stack.push_async_callback(_stop_serving)
                await until_team_services_serve(ts_host, serving)

                gateway = UserGateway(
                    config,
                    output_sink=None,
                    state_store=GatewayStateStore(str(gateway_db)),
                    manager_runtime=NatsGatewayManagerRuntime.for_gateway_service(config),
                )
                stack.push_async_callback(gateway.close)
                session = gateway.application.resolve_session(session_key=config.user.default_session_key)
                context = GatewayRouteContextV1(session_key=session.session_key, canonical_user_id=person)

                async def _kb_req(action: KnowledgeCommandAction, **fields: Any) -> Any:
                    return await gateway.application.knowledge.run(
                        context, KnowledgeCommandPayload(action=action, **fields)
                    )

                await gateway.connect(start_services=False)
                body_500k = ("Operator-mode handbook — ✓ section.\n" * 20_000)[:499_999] + "."
                assert len(body_500k) == 500_000
                saved = await _kb_req(KnowledgeCommandAction.WRITE, title="Operator Handbook", body=body_500k)
                assert saved.page.revision == 1 and saved.page.body == body_500k

                fetched = await _kb_req(KnowledgeCommandAction.READ, page="operator-handbook")
                assert fetched.page.body == body_500k

                note_50k = ("Detailed parity note — ✓.\n" * 2_500)[:49_999] + "."
                assert len(note_50k) == 50_000
                noted = await _kb_req(KnowledgeCommandAction.ADD_NOTE, page="operator-handbook", note=note_50k)
                assert [n.body for n in noted.page.open_notes] == [note_50k]
                assert noted.page.body == body_500k

                shortened = await _kb_req(
                    KnowledgeCommandAction.WRITE, page="operator-handbook", base_revision=1, body="Short."
                )
                assert shortened.page.revision == 2 and shortened.page.body == "Short."
                rev1 = await _kb_req(KnowledgeCommandAction.READ, page="operator-handbook", revision=1)
                assert rev1.page.body == body_500k
                reverted = await _kb_req(
                    KnowledgeCommandAction.REVERT, page="operator-handbook", revision=1, base_revision=2
                )
                assert reverted.page.revision == 3 and reverted.page.body == body_500k

                blob_stream_info = await auth_adapter.nats_connection.jetstream().stream_info("OBJ_UA1_BLOBS")
                assert blob_stream_info.state.messages > 0

    with sqlite3.connect(gateway_db) as conn:
        tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "knowledge_pages" not in tables


# ---------------------------------------------------------------------------
# Test 4: Measured real operator-mode JWT size at 96 & 128 partitions (A2(c) + F7)
# ---------------------------------------------------------------------------


def _issue_and_measure_jwt(
    *,
    role_name: str,
    placement: HostPlacement,
    signing_keys: NatsAccountSigningKeys,
    runtime_name: str,
    now_ts: int,
    max_credential_bytes: int,
    max_control_line: int,
) -> tuple[str, NatsSigningKey, int, int]:
    user_key = NatsSigningKey.generate("user")
    perms = host_permissions(role_document(role_name), placement)
    jwt_str = encode_user_jwt(
        signing_keys.signing_key,
        signing_keys.account_public_key,
        user_key.public_key,
        runtime_name,
        perms,
        issued_at=now_ts,
        expires_at=now_ts + 900,
    )
    jwt_bytes = len(jwt_str.encode("utf-8"))
    connect_payload = json.dumps(
        {
            "verbose": False,
            "pedantic": False,
            "tls_required": False,
            "name": runtime_name,
            "lang": "python3",
            "version": "2.10.0",
            "protocol": 1,
            "jwt": jwt_str,
            "sig": "A" * 86,
            "nkey": user_key.public_key,
        },
        separators=(",", ":"),
    )
    connect_line_bytes = len(f"CONNECT {connect_payload}\r\n".encode("utf-8"))
    assert jwt_bytes <= max_credential_bytes, (
        f"{role_name} JWT ({jwt_bytes} B) exceeds max_credential_bytes ({max_credential_bytes} B)"
    )
    assert connect_line_bytes <= max_control_line, (
        f"{role_name} CONNECT line ({connect_line_bytes} B) exceeds max_control_line ({max_control_line} B)"
    )
    return jwt_str, user_key, jwt_bytes, connect_line_bytes


async def _verify_live_role_connection(
    stack: AsyncExitStack,
    *,
    nats_url: str,
    role_name: str,
    jwt_str: str,
    user_key: NatsSigningKey,
    runtime: str,
    team: str,
    pool_name: str,
    edge_name: str,
    last_part: int,
    agent: str,
) -> None:
    src = NatsJwtCredentialSource(jwt_str, user_key)
    nc = await nats.connect(
        nats_url,
        name=runtime,
        inbox_prefix=f"_INBOX.{runtime}".encode("utf-8"),
        user_jwt_cb=src.user_jwt_cb,
        signature_cb=src.signature_cb,
        allow_reconnect=False,
        connect_timeout=5,
    )
    stack.push_async_callback(nc.close)
    await nc.flush(timeout=5)
    rjs = nc.jetstream()
    if role_name in {"lead_host", "worker_host"}:
        pool_info = await rjs.consumer_info(consumer_stream("pool", team), consumer_name("pool", team, pool=pool_name))
        part_info = await rjs.consumer_info(
            consumer_stream("agent_inbox", team, last_part), consumer_name("agent_inbox", team, agent=agent)
        )
        assert pool_info.num_pending == 0 and part_info.num_pending == 0
    elif role_name == "team_services":
        last_stream = consumer_stream("agent_inbox", team, last_part)
        resp = json.loads((await nc.request(f"$JS.API.STREAM.INFO.{last_stream}", b"", timeout=3)).data)
        assert "error" not in resp and resp["config"]["name"] == last_stream
    elif role_name == "gateway":
        edge_info = await rjs.consumer_info(consumer_stream("edge", team), consumer_name("edge", team, edge=edge_name))
        assert edge_info.num_pending == 0


@pytest.mark.asyncio
async def test_live_operator_jwt_byte_size_at_max_session_limit_96_partitions_10_pools(
    tmp_path: Path,
) -> None:
    """A2(c) + F7: measure real operator-mode JWTs at 96 & 128 partitions + max gateway teams and verify live connect."""

    from tests.test_message_contract import fits, gateway_credential_json

    nats_bin = nats_server()
    partitions = 96
    max_credential_bytes = int(TRANSPORT["limits"]["max_credential_bytes"])
    assert max_credential_bytes == 65_536
    _jetstream_cfg, max_control_line, _min_version = contract_server_settings()
    assert max_control_line > max_credential_bytes

    layout = InstanceLayout.at(tmp_path / "instance")
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)

    longest = {
        name: fixtures.longest_id(name)
        for name in ("team_id", "agent_type", "runtime_id", "installation_id", "token_id")
    }
    gateway_teams_3 = max(count for count in range(1, 65) if fits(gateway_credential_json(count, 3)))
    gateway_teams_1 = max(count for count in range(1, 65) if fits(gateway_credential_json(count, 1)))
    assert gateway_teams_1 == 27
    teams_3 = tuple(f"t{index}".ljust(longest["team_id"], "x") for index in range(gateway_teams_3))
    teams_1 = tuple(f"t{index}".ljust(longest["team_id"], "x") for index in range(gateway_teams_1))
    pools = tuple(f"p{index}".ljust(longest["agent_type"], "y") for index in range(10))
    routes = tuple(f"e{index}".ljust(longest["token_id"], "z") for index in range(3))
    runtime = "r" * longest["runtime_id"]
    assert len(runtime) == longest["runtime_id"] >= 32
    installation = "i" * longest["installation_id"]
    now_ts = int(time.time())

    # 1. Measure default 96 partitions + 10 pools + max gateway teams (3 edges/team).
    placements_96 = {
        "lead_host": HostPlacement(
            runtime, teams_3[:1], partitions=every_partition(teams_3[:1], partitions), pools={teams_3[0]: pools}, installation=installation
        ),
        "worker_host": HostPlacement(
            runtime, teams_3[:1], partitions=every_partition(teams_3[:1], partitions), pools={teams_3[0]: pools}, installation=installation
        ),
        "team_services": HostPlacement(
            runtime, teams_3[:1], partitions=every_partition(teams_3[:1], partitions), installation=installation
        ),
        "gateway": HostPlacement(runtime, teams_3, edges={team: routes for team in teams_3}, installation=installation),
    }
    issued_creds: dict[str, tuple[str, NatsSigningKey]] = {}
    measured_sizes: dict[str, dict[str, int]] = {}
    for role_name, placement in placements_96.items():
        jwt_str, user_key, jwt_bytes, connect_bytes = _issue_and_measure_jwt(
            role_name=role_name,
            placement=placement,
            signing_keys=signing_keys,
            runtime_name=runtime,
            now_ts=now_ts,
            max_credential_bytes=max_credential_bytes,
            max_control_line=max_control_line,
        )
        issued_creds[role_name] = (jwt_str, user_key)
        measured_sizes[role_name] = {"jwt_bytes": jwt_bytes, "connect_line_bytes": connect_bytes}

    # 2. F7: also verify gateway at 1 edge/team (27 teams) and all partitioned roles at MAX_PARTITION_COUNT (128).
    extra_placements = {
        "gateway_1_edge_27_teams": (
            "gateway",
            HostPlacement(runtime, teams_1, edges={team: routes[:1] for team in teams_1}, installation=installation),
        ),
        "lead_host_128_partitions": (
            "lead_host",
            HostPlacement(
                runtime,
                teams_3[:1],
                partitions=every_partition(teams_3[:1], MAX_PARTITION_COUNT),
                pools={teams_3[0]: pools},
                installation=installation,
            ),
        ),
        "worker_host_128_partitions": (
            "worker_host",
            HostPlacement(
                runtime,
                teams_3[:1],
                partitions=every_partition(teams_3[:1], MAX_PARTITION_COUNT),
                pools={teams_3[0]: pools},
                installation=installation,
            ),
        ),
        "team_services_128_partitions": (
            "team_services",
            HostPlacement(
                runtime,
                teams_3[:1],
                partitions=every_partition(teams_3[:1], MAX_PARTITION_COUNT),
                installation=installation,
            ),
        ),
    }
    for label, (role_name, placement) in extra_placements.items():
        _jwt, _key, jwt_bytes, connect_bytes = _issue_and_measure_jwt(
            role_name=role_name,
            placement=placement,
            signing_keys=signing_keys,
            runtime_name=runtime,
            now_ts=now_ts,
            max_credential_bytes=max_credential_bytes,
            max_control_line=max_control_line,
        )
        measured_sizes[label] = {"jwt_bytes": jwt_bytes, "connect_line_bytes": connect_bytes}

    logger.info(
        "Measured real operator-mode JWT & CONNECT line byte sizes (max_credential_bytes=%d, max_control_line=%d): %s",
        max_credential_bytes,
        max_control_line,
        measured_sizes,
    )

    # 3. Boot real operator-mode NATS 2.15.3 via own_nats_server and verify all 4 roles connect & execute JetStream ops.
    service_root = tmp_path / "nats_scale"
    service_root.mkdir(parents=True)
    op_conf = write_local_nats_server_config(
        service_root,
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=partitions,
    )
    with own_nats_server(nats_bin, service_root, "-c", str(op_conf), partitions=None) as nats_url:
        admin_key = NatsSigningKey.generate("user")
        admin_jwt = encode_user_jwt(
            signing_keys.signing_key,
            signing_keys.account_public_key,
            admin_key.public_key,
            "scale-admin",
            None,
            issued_at=now_ts,
            expires_at=now_ts + 900,
        )
        async with AsyncExitStack() as stack:
            admin_src = NatsJwtCredentialSource(admin_jwt, admin_key)
            admin_nc = await nats.connect(
                nats_url,
                user_jwt_cb=admin_src.user_jwt_cb,
                signature_cb=admin_src.signature_cb,
                allow_reconnect=False,
                connect_timeout=5,
            )
            stack.push_async_callback(admin_nc.close)
            js = admin_nc.jetstream()
            team = teams_3[0]
            last_part = partitions - 1
            await js.add_stream(config=stream_config(POOL_STREAM, team))
            await js.add_consumer(consumer_stream("pool", team), config=consumer_config("pool", team, pool=pools[-1]))
            await js.add_stream(config=stream_config(PARTITION_STREAM, team, last_part))
            agent = next(f"a{i}" for i in range(10_000) if agent_partition(team, f"a{i}", partitions) == last_part)
            await js.add_consumer(
                consumer_stream("agent_inbox", team, last_part),
                config=consumer_config("agent_inbox", team, agent=agent),
            )
            await js.add_stream(config=stream_config(EDGE_STREAM, team))
            await js.add_consumer(consumer_stream("edge", team), config=consumer_config("edge", team, edge=routes[0]))

            for role_name, (jwt_str, user_key) in issued_creds.items():
                await _verify_live_role_connection(
                    stack,
                    nats_url=nats_url,
                    role_name=role_name,
                    jwt_str=jwt_str,
                    user_key=user_key,
                    runtime=runtime,
                    team=team,
                    pool_name=pools[-1],
                    edge_name=routes[0],
                    last_part=last_part,
                    agent=agent,
                )


@pytest.mark.live
@pytest.mark.asyncio
async def test_live_gateway_to_lead_real_admission_and_refusal_end_to_end(
    tmp_path: Path,
    isolated_broker: Any,  # noqa: F811 - pytest fixture
) -> None:
    """F3 + F1 live proof: real gateway -> NATS -> team_services -> AgentProtocol1WorkBridge -> real handle_task_request.

    Covers:
    1. Genuine inline request with conversation_id, replied_message (offset sent_at, padded author_name), and attachment.
    2. Genuine oversized request offloaded to real UA1_BLOBS (work.root_request) with replied_message and conversation_id.
    3. Refused request with mismatched digest: real copy-first outbox -> lead DeliveryRefused('edge_not_allowed') ->
       real delivery.refused over NATS -> team_services closes custody to rejected -> failed task.result reaches gateway.
    """
    from access_control.authority_verifier import (
        AuthorityTokenVerifier,
        set_process_verifier,
    )
    from custom_agents import access_runtime, task_message_runtime
    from custom_messages.contracts.replied_message_v1 import RepliedMessage
    from storage.team_custody_repository import STATE_REJECTED
    from tests.test_request_context_binding import _make_lead

    clear_spelling_cache()
    clock = _MutableClock(utc_now())
    async with AsyncExitStack() as stack:
        h, _admin, _obs_nc, _obs_sub, _tap, lead_trust = await _build_wiretap_harness(
            stack, tmp_path=tmp_path, broker=isolated_broker, clock=clock
        )
        verifier = AuthorityTokenVerifier(
            lead_trust,
            people=h.access_repo,
            installation=INSTALLATION,
            clock=clock,
        )
        set_process_verifier(verifier)
        lead_agent = _make_lead(tmp_path / "real_lead", team_id=TEAM)
        lead_agent.id = LEAD_AGENT_ID
        lead_agent.task_manager.set_owner_identity(LEAD_AGENT_ID, "TeamArchitect", TEAM, "TeamArchitect")
        access_runtime.runtime_access(lead_agent).verifier = verifier
        lead_agent.task_manager.runtime_state_store._repository._authority_verifier = verifier

        lead_replay = h.lead_bridge._replay_ledger

        async def _real_lead_admission(
            decoded: DecodedProtocol1TaskRequest, adm: ReplayAdmission
        ) -> ReplayStatus:
            env = decoded.envelope
            status = await task_message_runtime.handle_task_request(
                lead_agent,
                env.msg_content,
                env.msg_header,
                env.msg_meta,
                source_queue_name=f"protocol1:agent:{LEAD_AGENT_ID}",
                message_stored_at=decoded.stored_at,
                replay_admission=adm,
                replay_ledger=lead_replay,
                protocol1_custody=True,
                awaiting_custody=True,
                protocol1_root_task_id=decoded.root_task_id,
                protocol1_origin=decoded.origin,
                from_pool=decoded.from_pool,
            )
            h.lead_requests.append(decoded)
            return status

        h.lead_bridge._on_task_request = _real_lead_admission
        # Also point lead custody coordinator at lead_agent.task_manager so custody.confirmed settles cleanly
        h.lead_bridge._custody_coordinator._task_manager = lead_agent.task_manager

        conv_id = "conv_live_bind_1"
        h.gw_state_repo.upsert_session(
            session_key=PLANTED_RAW_SESSION_KEY,
            channel_name="telegram",
            user_id=PLANTED_RAW_HANDLE,
            owner_canonical_user_id=ALICE_ID,
            chat_id=PLANTED_RAW_CHAT_ID,
            thread_id=PLANTED_RAW_THREAD_ID,
            conversation_id=conv_id,
            last_task_id=None,
            manager_agent_id=LEAD_AGENT_ID,
        )

        # 1. Genuine inline request with conversation_id, replied_message, and attachment
        inline_task_id = "task_live_inline_1"
        inline_reply = RepliedMessage(
            text="Invoice  #202 \n quarterly details",
            author="other",
            author_name="Some   Member\tName",
            sent_at="2026-12-01T12:00:00.123456+02:00",
        )
        att_bytes = b"Quarterly operational report body (synthetic, no personal details)."
        att = UserTaskAttachment(
            attachment_id="att_parity_1",
            sha256=hashlib.sha256(att_bytes).hexdigest(),
            filename="notes.txt",
            content_type="text/plain",
            size_bytes=len(att_bytes),
        )
        inline_task = Task(
            task_id=inline_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Review the replied invoice and attached notes.",
            replied_message=inline_reply,
            attachments=[att.to_blob_attachment()],
        )
        inline_req_id = request_context_id(inline_task, conversation_id=conv_id)
        h.gw_requests.record(
            correlation_id="corr_live_inline_1",
            session_key=PLANTED_RAW_SESSION_KEY,
            request_kind=REQUEST_KIND_INTERACTIVE,
            request_text=inline_task.problem_statement or "",
            conversation_id=conv_id,
            followup_to_task_id=None,
            owner_canonical_user_id=ALICE_ID,
            active_task_id=inline_task_id,
            run_state=RUN_STATE_RUNNING,
            original_message_id="orig_live_1",
        )
        pub_inline = await h.gw_bridge.send_task_request(
            GatewayTaskRequestDispatch(
                task_id=inline_task_id,
                manager_id=LEAD_AGENT_ID,
                instructions=inline_task.problem_statement or "",
                delivery_ref=h.alice_delivery_ref,
                person_ref=ALICE_REF,
                request_id=inline_req_id,
                correlation_id="corr_live_inline_1",
                delivery_mode="interactive",
                conversation_id=conv_id,
                replied_message=inline_reply,
                source_attachments=(att,),
            )
        )
        assert pub_inline.published is True
        await _wait_until(
            lambda: lead_agent.task_manager.get_task_info(inline_task_id) is not None
            and h.lead_confirmed.get(inline_task_id) == 1
        )
        inline_info = lead_agent.task_manager.get_task_info(inline_task_id)
        assert inline_info is not None
        assert inline_info.owner_person_id == ALICE_ID
        assert inline_info.task.replied_message is not None
        assert inline_info.task.replied_message.text == inline_reply.text

        # 2. Genuine oversized request offloaded to real UA1_BLOBS (work.root_request)
        blob_conv_id = "conv_live_blob_1"
        blob_task_id = "task_live_blob_1"
        long_instructions = "Oversized live request payload " * 2500
        blob_reply = RepliedMessage(
            text="Quoted oversized reply " * 150,
            author="requester",
            sent_at="2026-12-01T15:30:00Z",
        )
        blob_task = Task(
            task_id=blob_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=long_instructions,
            replied_message=blob_reply,
        )
        blob_req_id = request_context_id(blob_task, conversation_id=blob_conv_id)
        h.gw_requests.record(
            correlation_id="corr_live_blob_1",
            session_key=PLANTED_RAW_SESSION_KEY,
            request_kind=REQUEST_KIND_INTERACTIVE,
            request_text=long_instructions[:120],
            conversation_id=blob_conv_id,
            followup_to_task_id=None,
            owner_canonical_user_id=ALICE_ID,
            active_task_id=blob_task_id,
            run_state=RUN_STATE_RUNNING,
            original_message_id="orig_live_blob_1",
        )
        pub_blob = await h.gw_bridge.send_task_request(
            GatewayTaskRequestDispatch(
                task_id=blob_task_id,
                manager_id=LEAD_AGENT_ID,
                instructions=long_instructions,
                delivery_ref=h.alice_delivery_ref,
                person_ref=ALICE_REF,
                request_id=blob_req_id,
                correlation_id="corr_live_blob_1",
                delivery_mode="interactive",
                conversation_id=blob_conv_id,
                replied_message=blob_reply,
            )
        )
        assert pub_blob.published is True
        await _wait_until(
            lambda: lead_agent.task_manager.get_task_info(blob_task_id) is not None
            and h.lead_confirmed.get(blob_task_id) == 1
        )
        blob_info = lead_agent.task_manager.get_task_info(blob_task_id)
        assert blob_info is not None
        assert blob_info.owner_person_id == ALICE_ID
        assert blob_info.task.problem_statement == long_instructions
        assert blob_info.task.replied_message is not None
        assert blob_info.task.replied_message.text == blob_reply.text

        # 3. Refused request with mismatched digest -> real delivery.refused -> team_services closes custody ->
        #    failed task.result delivered over NATS to gateway for Alice (proves F1 + F3 live end-to-end)
        refused_conv_id = "conv_live_refused_1"
        refused_task_id = "task_live_refused_1"
        h.gw_requests.record(
            correlation_id="corr_live_refused_1",
            session_key=PLANTED_RAW_SESSION_KEY,
            request_kind=REQUEST_KIND_INTERACTIVE,
            request_text="Legacy digest request",
            conversation_id=refused_conv_id,
            followup_to_task_id=None,
            owner_canonical_user_id=ALICE_ID,
            active_task_id=refused_task_id,
            run_state=RUN_STATE_RUNNING,
            original_message_id="orig_live_refused_1",
        )
        pub_refused = await h.gw_bridge.send_task_request(
            GatewayTaskRequestDispatch(
                task_id=refused_task_id,
                manager_id=LEAD_AGENT_ID,
                instructions="Legacy digest request",
                delivery_ref=h.alice_delivery_ref,
                person_ref=ALICE_REF,
                request_id="message_context_" + "0" * 64,
                correlation_id="corr_live_refused_1",
                delivery_mode="interactive",
                conversation_id=refused_conv_id,
            )
        )
        assert pub_refused.published is True

        def _gateway_got_failed_result() -> bool:
            for env in h.received_gw_envelopes:
                content = env.msg_content
                if isinstance(content, Task) and content.task_id == refused_task_id:
                    return content.failure is not None or bool(content.errors)
            return False

        await _wait_until(
            lambda: (
                (row := h.custody_repo.get(TEAM, refused_task_id)) is not None
                and row.state == STATE_REJECTED
                and _gateway_got_failed_result()
            ),
            timeout=15.0,
        )
        assert lead_agent.task_manager.get_task_info(refused_task_id) is None
        final_row = h.custody_repo.get(TEAM, refused_task_id)
        assert final_row is not None and final_row.state == STATE_REJECTED
        failed_env = next(
            env
            for env in h.received_gw_envelopes
            if isinstance(env.msg_content, Task) and env.msg_content.task_id == refused_task_id
        )
        assert failed_env.msg_header.to_routing_path == PLANTED_RAW_SESSION_KEY
