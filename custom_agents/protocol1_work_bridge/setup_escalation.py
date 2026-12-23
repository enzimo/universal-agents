"""Setup, question/answer validation, escalation, and question-close handler for the agent Protocol 1 work bridge (DP3)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Optional

from custom_agents.nested_delegation import PEER_TOPOLOGIES, validate_peer_exchange
from custom_agents.protocol1_custody_runtime import verify_report_or_question_holder
from custom_agents.protocol1_delegation import (
    DecodedAgentTaskQuestion,
    DecodedQuestionClosed,
    persist_trusted_peer_question_metadata,
)
from custom_agents.protocol1_work_bridge.context import AgentBridgeHostContext
from custom_agents.protocol1_work_bridge.helpers import (
    derive_escalation_provenance_meta,
    run_task_manager_op,
    verified_sender_gateway_info,
)
from custom_messages.contracts.credentials_v1 import (
    DELEGATE_CREDENTIAL_REQUEST_REFUSAL,
    SecureCredentialCollectionResult,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import ManagerEscalationContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task, TaskQuery
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType, TaskQueryReason
from custom_messages.wire.frame import VerifiedFrame
from storage.protocol1_durable_types import DeferDelivery, DeliveryRefused
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus


class AgentBridgeSetupAndEscalationHandler:
    """Single owner of pending setup request state and question/answer/escalation/setup handlers."""

    def __init__(
        self,
        context: AgentBridgeHostContext,
        *,
        custody_coordinator: Any,
        on_admitted: Callable[[], None],
        pending_setup_requests: Optional[dict[tuple[str, str], tuple[str, str]]] = None,
    ) -> None:
        self._ctx = context
        self._custody_coordinator = custody_coordinator
        self._on_admitted = on_admitted
        self.pending_setup_requests: dict[tuple[str, str], tuple[str, str]] = (
            pending_setup_requests if pending_setup_requests is not None else {}
        )

    def open_blocking_escalation_subtask(self, task_id: str, question_id: str) -> Any:
        agent = self._ctx.agent
        sub_info = agent.task_manager.get_task_info(question_id)
        if (
            sub_info is not None
            and sub_info.task.parent_task_id == task_id
            and getattr(sub_info.meta, "manager_escalation", None) is not None
            and not agent.task_manager.is_terminal_state(sub_info.state)
        ):
            return sub_info
        return None

    def is_waiting_worker_setup_answer(self, parent_task_info: Any, task_id: str, question_id: str) -> bool:
        """Whether ``(task_id, question_id)`` matches a worker waiting on a credential/signup setup refusal."""
        agent = self._ctx.agent
        if (
            parent_task_info is None
            or getattr(agent, "is_team_lead", False)
            or getattr(parent_task_info.meta, "requester_type", None) == RequesterType.USER_REQUESTER
            or getattr(parent_task_info, "state", None) != ProgressState.WAITING
        ):
            return False
        if agent.task_manager.get_pending_recoverable_pause(task_id) is not None:
            return False
        return question_id.startswith(("cred_req_", "signup_req_")) or (
            (task_id, question_id) in self.pending_setup_requests
        )

    @staticmethod
    def find_open_question_request(
        queries: Sequence[TaskQuery],
        question_id: str,
    ) -> Optional[TaskQuery]:
        open_request: Optional[TaskQuery] = None
        for query in queries:
            if query.task_query_id != question_id:
                continue
            if query.query_type == MessageMetaType.REQUEST:
                open_request = query
            elif query.query_type == MessageMetaType.RESPONSE:
                open_request = None
        return open_request

    def validate_task_answer(
        self,
        verified: VerifiedFrame,
        decoded: Any,
    ) -> None:
        """Enforce gateway authority for person questions/pauses and open-question/escalation matching for agent answers (F3 / Step 7a)."""

        agent = self._ctx.agent
        agent_id = self._ctx.agent_id
        agent_logger = self._ctx.logger
        sender_is_gateway, issuer_agent = verified_sender_gateway_info(verified)
        parent_task_info = agent.task_manager.get_task_info(decoded.task_id)

        if sender_is_gateway:
            authority = verified.authority
            bound_to = getattr(getattr(authority, "token", None), "bound_to", None) if authority is not None else None
            authority_root = str(getattr(bound_to, "id", "") or "").strip()
            if authority is None or getattr(bound_to, "type", None) != "root_task" or not authority_root:
                raise DeliveryRefused("not_holder", task_id=decoded.task_id)
            if parent_task_info is None and (
                self._custody_coordinator.has_pending_pre_adoption_takeover(decoded.task_id)
                or self._custody_coordinator.has_pending_pre_adoption_takeover(authority_root)
            ):
                # C43 (Probe Q): Keep gateway task.answer durable in JetStream while takeover is pending!
                raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
            if parent_task_info is not None:
                if parent_task_info.owner_person_id and decoded.canonical_user_id != parent_task_info.owner_person_id:
                    agent_logger.warning(
                        "Agent refused gateway task.answer whose authority person disagreed with task owner. "
                        "event=agent_task_answer_owner_mismatch agent_id=%s task_id=%s "
                        "expected_owner=%s actual_owner=%s message_id=%s",
                        agent_id,
                        decoded.task_id,
                        parent_task_info.owner_person_id,
                        decoded.canonical_user_id or "-",
                        verified.frame.message_id,
                    )
                    raise DeliveryRefused("not_holder", task_id=decoded.task_id)
                task_gw_ctx = getattr(parent_task_info.meta, "gateway_context", None)
                task_token = getattr(task_gw_ctx, "task_context", None)
                task_bound = getattr(task_token, "bound_to", None)
                expected_root = str(getattr(task_bound, "id", "") or "").strip()
                if not expected_root and parent_task_info.task.parent_task_id is None:
                    expected_root = parent_task_info.task.task_id
                if expected_root and authority_root != expected_root:
                    agent_logger.warning(
                        "Agent refused gateway task.answer whose authority root_task_id disagreed with task. "
                        "event=agent_task_answer_root_task_mismatch agent_id=%s task_id=%s "
                        "expected_root=%s actual_root=%s message_id=%s",
                        agent_id,
                        decoded.task_id,
                        expected_root,
                        authority_root,
                        verified.frame.message_id,
                    )
                    raise DeliveryRefused("not_holder", task_id=decoded.task_id)
            return

        if not issuer_agent or parent_task_info is None or issuer_agent == agent_id:
            if (
                parent_task_info is None
                and issuer_agent
                and issuer_agent != agent_id
                and self._custody_coordinator.has_pending_pre_adoption_takeover(decoded.task_id)
            ):
                raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
            agent_logger.warning(
                "Agent refused non-gateway task.answer for unknown task or invalid issuer. "
                "event=agent_task_answer_not_holder agent_id=%s task_id=%s issuer_agent=%s message_id=%s",
                agent_id,
                decoded.task_id,
                issuer_agent or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)

        # Step 7a (C03): Check pending blocking manager_escalation subtasks FIRST (works even on
        # top-level scheduled worker tasks whose parent_task_id is None).
        session_role = getattr(verified.session, "agent_role", None) if verified.session is not None else None
        cert_roles = frozenset(getattr(verified.certificate, "roles", ()) or ())
        is_lead_sender = session_role == "lead" and "lead_host" in cert_roles
        escalation_sub = self.open_blocking_escalation_subtask(decoded.task_id, decoded.question_id)
        if escalation_sub is not None:
            expected_route = str(getattr(escalation_sub.header, "to_routing_path", "") or "").strip()
            if is_lead_sender or (expected_route and expected_route == issuer_agent):
                return
            agent_logger.warning(
                "Agent refused non-lead task.answer targeting a pending manager_escalation subtask. "
                "event=agent_task_answer_escalation_non_lead agent_id=%s task_id=%s question_id=%s "
                "issuer_agent=%s session_role=%s message_id=%s",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                issuer_agent,
                session_role or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)

        # Step 7a (C32): Accept a requester or TeamLead refusal task.answer for a worker task
        # waiting on a stray SecureCredentialCollectionRequest / SignupAutomationRequest.
        if self.is_waiting_worker_setup_answer(parent_task_info, decoded.task_id, decoded.question_id):
            asked_agent = str(getattr(parent_task_info.header, "from_agent_id", "") or "").strip()
            if is_lead_sender or (asked_agent and asked_agent == issuer_agent):
                return
            agent_logger.warning(
                "Agent refused task.answer for a waiting setup request from non-requester/non-lead issuer. "
                "event=agent_task_answer_setup_non_requester agent_id=%s task_id=%s question_id=%s "
                "issuer_agent=%s expected_agent=%s message_id=%s",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                issuer_agent,
                asked_agent or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)

        if (
            parent_task_info.meta.requester_type == RequesterType.USER_REQUESTER
            or parent_task_info.task.parent_task_id is None
        ):
            agent_logger.warning(
                "Agent refused non-gateway task.answer on a top-level person task. "
                "event=agent_task_answer_person_task_forged agent_id=%s task_id=%s issuer_agent=%s message_id=%s",
                agent_id,
                decoded.task_id,
                issuer_agent,
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)
        if agent.task_manager.get_pending_recoverable_pause(decoded.task_id) is not None:
            agent_logger.warning(
                "Agent refused non-gateway task.answer while task has a pending recoverable runtime pause. "
                "event=agent_task_answer_pause_forged agent_id=%s task_id=%s issuer_agent=%s message_id=%s",
                agent_id,
                decoded.task_id,
                issuer_agent,
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)
        queries = list(agent.task_manager.get_task_queries(decoded.task_id))
        open_request = self.find_open_question_request(queries, decoded.question_id)
        peer_edge = getattr(decoded, "peer_edge", None)
        if isinstance(peer_edge, Mapping):
            if agent.task_manager.is_terminal_state(parent_task_info.state):
                agent_logger.warning(
                    "Agent refused peer task.answer because asking task has already closed. "
                    "event=agent_peer_answer_task_closed agent_id=%s task_id=%s question_id=%s "
                    "issuer_agent=%s state=%s message_id=%s",
                    agent_id,
                    decoded.task_id,
                    decoded.question_id,
                    issuer_agent,
                    getattr(parent_task_info.state, "value", parent_task_info.state),
                    verified.frame.message_id,
                )
                raise DeliveryRefused("not_holder", task_id=decoded.task_id)
            if (
                open_request is None
                or open_request.query_reason == TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE
            ):
                agent_logger.warning(
                    "Agent refused peer task.answer without a matching open peer question. "
                    "event=agent_peer_answer_no_open_question agent_id=%s task_id=%s question_id=%s "
                    "issuer_agent=%s message_id=%s",
                    agent_id,
                    decoded.task_id,
                    decoded.question_id,
                    issuer_agent,
                    verified.frame.message_id,
                )
                raise DeliveryRefused("not_holder", task_id=decoded.task_id)
            peer_expected_root = self._resolve_task_root_id(decoded.task_id, parent_task_info)
            active_topology = self._resolve_task_topology(decoded.task_id, peer_expected_root)
            verified_sender_type = (
                getattr(verified.session, "agent_type", None) if verified.session is not None else None
            )
            verified_target_type = str(getattr(agent, "named_agent_type", "") or "").strip() or None
            err = validate_peer_exchange(
                kind="task.answer",
                body={"peer_edge": dict(peer_edge)},
                active_topology=active_topology,
                sender_agent_id=issuer_agent,
                target_agent_id=agent_id,
                expected_root_task_id=peer_expected_root,
                verified_sender_agent_type=verified_sender_type,
                verified_target_agent_type=verified_target_type,
            )
            if err is not None:
                agent_logger.warning(
                    "Agent refused invalid peer task.answer. "
                    "event=agent_peer_answer_invalid agent_id=%s task_id=%s question_id=%s "
                    "issuer_agent=%s reason=%s message_id=%s",
                    agent_id,
                    decoded.task_id,
                    decoded.question_id,
                    issuer_agent,
                    err,
                    verified.frame.message_id,
                )
                raise DeliveryRefused("not_holder", task_id=decoded.task_id)
            expected_peer_id = self._expected_peer_responder_id(
                question_id=decoded.question_id,
                root_task_id=peer_expected_root,
            )
            if expected_peer_id and expected_peer_id != issuer_agent:
                agent_logger.warning(
                    "Agent refused peer task.answer from unexpected colleague. "
                    "event=agent_peer_answer_responder_mismatch agent_id=%s task_id=%s question_id=%s "
                    "issuer_agent=%s expected_peer=%s message_id=%s",
                    agent_id,
                    decoded.task_id,
                    decoded.question_id,
                    issuer_agent,
                    expected_peer_id,
                    verified.frame.message_id,
                )
                raise DeliveryRefused("not_holder", task_id=decoded.task_id)
            return

        asked_agent = str(getattr(parent_task_info.header, "from_agent_id", "") or "").strip()
        if (
            open_request is None
            or open_request.query_reason == TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE
            or not asked_agent
            or asked_agent != issuer_agent
        ):
            agent_logger.warning(
                "Agent refused non-gateway task.answer that did not match an open agent question to issuer. "
                "event=agent_task_answer_agent_mismatch agent_id=%s task_id=%s question_id=%s "
                "issuer_agent=%s expected_agent=%s message_id=%s",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                issuer_agent,
                asked_agent or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)

    def _bridge_thread_store(self) -> Any:
        bridge = self._ctx.bridge
        if bridge is None:
            return None
        return bridge.thread_store

    def _expected_peer_responder_id(
        self,
        *,
        question_id: str,
        root_task_id: Optional[str],
    ) -> Optional[str]:
        peer_ledger = getattr(self._ctx.agent, "peer_exchange_ledger", None)
        if peer_ledger is not None and root_task_id and callable(getattr(peer_ledger, "get_entries", None)):
            for entry in peer_ledger.get_entries(root_task_id):
                if getattr(entry, "question_id", None) == question_id:
                    target_id = str(getattr(entry, "target_agent_id", "") or "").strip()
                    if target_id:
                        return target_id
        thread_store = self._bridge_thread_store()
        if thread_store is not None and callable(getattr(thread_store, "get_question", None)):
            q_row = thread_store.get_question(question_id)
            peer_id = str(getattr(q_row, "peer_id", "") or "").strip() if q_row is not None else ""
            if peer_id:
                return peer_id
        return None

    def _get_thread_record(self, task_id: str) -> Optional[Any]:
        thread_store = self._bridge_thread_store()
        if thread_store is None:
            return None
        getter = getattr(thread_store, "get", None)
        if not callable(getter):
            return None
        rec = getter(task_id)
        if rec is None:
            return None
        return getattr(rec, "row", rec)

    def _resolve_task_root_id(self, task_id: str, task_info: Any = None) -> Optional[str]:
        agent = self._ctx.agent
        rec = self._get_thread_record(task_id)
        if rec is not None and getattr(rec, "root_task_id", None):
            return str(rec.root_task_id).strip()
        if task_info is not None:
            pkt = getattr(getattr(task_info, "task", None), "worker_handoff_packet", None)
            if pkt is not None and getattr(pkt, "root_task_id", None):
                return str(pkt.root_task_id).strip()
        ops = getattr(agent.task_manager, "runtime_operations_coordinator", None)
        if ops is not None and callable(getattr(ops, "resolve_root_task_id", None)):
            resolved = ops.resolve_root_task_id(task_id)
            if isinstance(resolved, str) and resolved.strip():
                return resolved.strip()
        if task_info is not None:
            parent_id = getattr(getattr(task_info, "task", None), "parent_task_id", None)
            if parent_id:
                return str(parent_id).strip()
        return task_id

    def _resolve_task_topology(self, task_id: str, root_task_id: Optional[str]) -> str:
        rec = self._get_thread_record(task_id)
        if rec is not None and getattr(rec, "topology", None):
            return str(rec.topology).strip()
        thread_store = self._bridge_thread_store()
        if thread_store is not None and root_task_id and callable(getattr(thread_store, "find_by_root_task_id", None)):
            root_rec = thread_store.find_by_root_task_id(root_task_id)
            if root_rec is not None and getattr(root_rec, "topology", None):
                return str(root_rec.topology).strip()
        return "hub_and_spoke"

    async def _find_peer_root_record_and_topology(
        self, root_task_id: str
    ) -> tuple[Optional[Any], str, Optional[str]]:
        """Resolve receiver's own active thread record or held task sharing ``root_task_id``.

        Refuses closed thread records so late peer questions after root/task closure never
        re-open or re-populate the peer exchange ledger.
        """

        agent = self._ctx.agent
        thread_store = self._bridge_thread_store()
        if thread_store is not None and callable(getattr(thread_store, "find_by_root_task_id", None)):
            rec = await asyncio.to_thread(thread_store.find_by_root_task_id, root_task_id)
            if rec is not None:
                rec_status = str(getattr(rec, "status", "") or "").strip().lower()
                if rec_status not in {"open", "active"}:
                    return None, "hub_and_spoke", None
                rec_task_id = str(getattr(rec, "task_id", "") or "").strip() or None
                return rec, str(getattr(rec, "topology", "hub_and_spoke") or "hub_and_spoke").strip(), rec_task_id
        active_tasks = await run_task_manager_op(
            agent.task_manager,
            agent.task_manager.list_tasks_for_root,
            root_task_id,
            active_only=True,
        )
        for info in active_tasks or ():
            tid = str(getattr(getattr(info, "task", None), "task_id", "") or "").strip()
            if not tid:
                continue
            topo = await asyncio.to_thread(self._resolve_task_topology, tid, root_task_id)
            return info, topo, tid
        return None, "hub_and_spoke", None

    def validate_question_closed(
        self,
        verified: VerifiedFrame,
        decoded: DecodedQuestionClosed,
    ) -> bool:
        """Validate ``question.closed`` against trusted open-question state before waking (C22).

        Returns ``True`` when the question is still open and sender is authorized to close it;
        returns ``False`` (without waking) when the question is unknown, already answered, or
        already closed; raises ``DeliveryRefused('not_holder')`` on forged senders or attempts
        to close a ``RECOVERABLE_RUNTIME_PAUSE`` wait.
        """

        agent = self._ctx.agent
        agent_id = self._ctx.agent_id
        agent_logger = self._ctx.logger
        parent_task_info = agent.task_manager.get_task_info(decoded.task_id)
        if parent_task_info is None:
            if self._custody_coordinator.has_pending_pre_adoption_takeover(decoded.task_id):
                raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
            agent_logger.info(
                "Ignored stale question.closed for absent task without waking. "
                "event=agent_question_closed_stale agent_id=%s task_id=%s question_id=%s reason=%s detail=task_absent",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                decoded.reason,
            )
            return False

        if agent.task_manager.is_terminal_state(parent_task_info.state):
            agent_logger.info(
                "Ignored stale question.closed for already-terminal task without waking. "
                "event=agent_question_closed_stale agent_id=%s task_id=%s question_id=%s reason=%s detail=task_terminal",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                decoded.reason,
            )
            return False

        pending_pause = agent.task_manager.get_pending_recoverable_pause(decoded.task_id)
        queries = list(agent.task_manager.get_task_queries(decoded.task_id))
        open_request = self.find_open_question_request(queries, decoded.question_id)

        # C22 / C29: Never allow question.closed to forge a resume of a RECOVERABLE_RUNTIME_PAUSE
        # when the incoming question_id targets that pause wait itself (while still allowing a
        # legitimate close of a separate open question on the same task).
        is_pause_target = (
            (open_request is not None and open_request.query_reason == TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE)
            or (
                pending_pause is not None
                and getattr(pending_pause, "query_id", None) == decoded.question_id
            )
        )
        if is_pause_target:
            agent_logger.warning(
                "Agent refused question.closed targeting or colliding with a recoverable runtime pause. "
                "event=agent_question_closed_pause_forged agent_id=%s task_id=%s question_id=%s "
                "sender_kind=%s sender_agent=%s message_id=%s",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                decoded.sender_kind,
                decoded.sender_agent_id or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)

        escalation_sub = self.open_blocking_escalation_subtask(decoded.task_id, decoded.question_id)
        if escalation_sub is not None:
            if decoded.sender_kind in ("lead_host", "team_services"):
                return True
            agent_logger.warning(
                "Agent refused gateway question.closed targeting an agent-to-lead escalation. "
                "event=agent_question_closed_escalation_sender_refused agent_id=%s task_id=%s "
                "question_id=%s sender_kind=%s message_id=%s",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                decoded.sender_kind,
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)

        if self.is_waiting_worker_setup_answer(parent_task_info, decoded.task_id, decoded.question_id):
            if decoded.sender_kind in ("lead_host", "team_services"):
                return True
            agent_logger.warning(
                "Agent refused gateway question.closed targeting a worker setup wait. "
                "event=agent_question_closed_setup_sender_refused agent_id=%s task_id=%s "
                "question_id=%s sender_kind=%s message_id=%s",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                decoded.sender_kind,
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)

        if open_request is None:
            agent_logger.info(
                "Ignored stale or already-answered question.closed without waking. "
                "event=agent_question_closed_stale agent_id=%s task_id=%s question_id=%s reason=%s detail=not_open",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                decoded.reason,
            )
            return False

        is_person_task = (
            parent_task_info.meta.requester_type == RequesterType.USER_REQUESTER
            or parent_task_info.task.parent_task_id is None
        )
        if is_person_task:
            if decoded.sender_kind in ("gateway", "team_services"):
                return True
            agent_logger.warning(
                "Agent refused lead_host question.closed on a top-level person task. "
                "event=agent_question_closed_person_task_forged agent_id=%s task_id=%s "
                "question_id=%s sender_agent=%s message_id=%s",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                decoded.sender_agent_id or "-",
                verified.frame.message_id,
            )
            raise DeliveryRefused("not_holder", task_id=decoded.task_id)

        # C29: Delegated agent task: allow team_services, the asking agent
        # (parent_task_info.header.from_agent_id), or the verified team lead (which sends
        # question.closed(request_ended) when a root request stops across delegated subtasks).
        if decoded.sender_kind == "team_services":
            return True
        asked_agent = str(getattr(parent_task_info.header, "from_agent_id", "") or "").strip()
        resolved_lead = self._ctx.resolve_team_lead_id()
        if (
            decoded.sender_kind == "lead_host"
            and decoded.sender_agent_id
            and decoded.sender_agent_id != agent_id
            and (
                (asked_agent and decoded.sender_agent_id == asked_agent)
                or (resolved_lead and decoded.sender_agent_id == resolved_lead)
            )
        ):
            return True
        agent_logger.warning(
            "Agent refused question.closed from unauthorized sender for delegated agent question. "
            "event=agent_question_closed_sender_refused agent_id=%s task_id=%s question_id=%s "
            "sender_kind=%s sender_agent=%s message_id=%s",
            agent_id,
            decoded.task_id,
            decoded.question_id,
            decoded.sender_kind,
            decoded.sender_agent_id or "-",
            verified.frame.message_id,
        )
        raise DeliveryRefused("not_holder", task_id=decoded.task_id)

    async def admit_answer(
        self,
        decoded: Any,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        agent = self._ctx.agent
        # C43 (Probe Q): Never acknowledge/admit a protocol 1 task.answer while its target task has
        # a pending pre-adoption takeover; keep it durable in JetStream until adoption completes.
        if self._custody_coordinator.has_pending_pre_adoption_takeover(decoded.task_id):
            raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
        # Resolve pending blocking manager_escalation subtask first (C03), else TaskQuery wait.
        escalation_sub = self.open_blocking_escalation_subtask(decoded.task_id, decoded.question_id)
        if escalation_sub is not None:
            query_msg = decoded.envelope.msg_content
            assert isinstance(query_msg, TaskQuery)
            answer_text = str(query_msg.message or "")
            attachments = list(query_msg.attachments or ())
            sub_response = Task(
                task_id=decoded.question_id,
                parent_task_id=decoded.task_id,
                task_type=MessageMetaType.RESPONSE,
                problem_statement=escalation_sub.task.problem_statement,
                answer=answer_text,
                attachments=attachments,
            )
            synth_envelope = MessageEnvelope(
                msg_content=sub_response,
                msg_header=decoded.envelope.msg_header,
                msg_meta=decoded.envelope.msg_meta,
            )
            status: ReplayStatus = await agent.deferred_inbox.admit_with_replay(
                synth_envelope,
                replay_admission=replay_admission,
            )
            if status is ReplayStatus.NEW:
                self._on_admitted()
            return status

        # Translate a requester/lead refusal task.answer for a worker credential/signup request
        # into SecureCredentialCollectionResult so handle_secure_credential_collection_result
        # resumes the waiting specialist with escalation guidance (C32).
        parent_task_info = agent.task_manager.get_task_info(decoded.task_id)
        if self.is_waiting_worker_setup_answer(parent_task_info, decoded.task_id, decoded.question_id):
            query_msg = decoded.envelope.msg_content
            assert isinstance(query_msg, TaskQuery)
            answer_text = str(query_msg.message or "").strip() or DELEGATE_CREDENTIAL_REQUEST_REFUSAL
            setup_meta = self.pending_setup_requests.pop((decoded.task_id, decoded.question_id), None)
            service_name = setup_meta[0] if setup_meta else "requested_service"
            credential_key = setup_meta[1] if setup_meta else "unavailable"
            cred_result = SecureCredentialCollectionResult(
                credential_request_id=decoded.question_id,
                status="credential_unavailable",
                credential_key=credential_key,
                service_name=service_name,
                parent_task_id=decoded.task_id,
                error=answer_text,
                continue_task=True,
            )
            cred_envelope = MessageEnvelope(
                msg_content=cred_result,
                msg_header=decoded.envelope.msg_header,
                msg_meta=decoded.envelope.msg_meta,
            )
            status = await agent.deferred_inbox.admit_with_replay(
                cred_envelope,
                replay_admission=replay_admission,
            )
            if status is ReplayStatus.NEW:
                self._on_admitted()
            return status

        peer_edge = getattr(decoded, "peer_edge", None)
        if isinstance(peer_edge, Mapping):
            peer_root = str(peer_edge.get("root_task_id") or "").strip()
            peer_ledger = getattr(agent, "peer_exchange_ledger", None)
            if peer_ledger is not None and peer_root:
                responder_id = str(getattr(decoded.envelope.msg_header, "from_agent_id", "") or "").strip()
                peer_ledger.record_answer(
                    root_task_id=peer_root,
                    question_id=decoded.question_id,
                    answer_text=decoded.text,
                    responder_agent_id=responder_id,
                    responder_agent_type=str(peer_edge.get("sender_agent_type") or ""),
                    topology=str(peer_edge.get("topology") or "all_peers"),
                    finding_refs=peer_edge.get("finding_refs") or (),
                )

        status = await agent.deferred_inbox.admit_with_replay(
            decoded.envelope,
            replay_admission=replay_admission,
        )
        if status is ReplayStatus.NEW:
            self._on_admitted()
        return status

    async def handle_task_question(
        self,
        decoded: DecodedAgentTaskQuestion,
        verified: VerifiedFrame,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        agent = self._ctx.agent
        team_id = self._ctx.team_id
        agent_id = self._ctx.agent_id
        is_lead = self._ctx.is_lead
        agent_logger = self._ctx.logger
        team_custody_repo = self._ctx.team_custody_repo
        replay_ledger = self._ctx.replay_ledger

        # Protocol 1.3 verified sideways peer task.question receive path:
        # validate peer_edge against receiver's own root_task_id + active topology,
        # record in the root-scoped PeerExchangeLedger, durably persist trusted peer-question
        # metadata (so restart/deferred-inbox restore re-derives worker_peer), and admit the
        # TaskQuery(REQUEST) envelope for a minimal worker_peer answering turn.
        if decoded.can_answer == "peer" and isinstance(decoded.peer_edge, Mapping):
            if is_lead or not decoded.sender_agent_id or decoded.sender_agent_id == agent_id:
                agent_logger.warning(
                    "Refused peer task.question targeting lead or self. "
                    "event=agent_peer_question_invalid_receiver agent_id=%s is_lead=%s sender=%s question_id=%s",
                    agent_id,
                    is_lead,
                    decoded.sender_agent_id or "-",
                    decoded.question_id,
                )
                raise DeliveryRefused("not_holder", task_id=decoded.task_id)
            claimed_root = str(decoded.peer_edge.get("root_task_id") or "").strip()
            if not claimed_root:
                raise DeliveryRefused("not_holder", task_id=decoded.task_id)
            if self._custody_coordinator.has_pending_pre_adoption_takeover(claimed_root):
                raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
            root_record, active_topology, local_task_id = await self._find_peer_root_record_and_topology(
                claimed_root
            )
            if root_record is None or active_topology not in PEER_TOPOLOGIES:
                agent_logger.warning(
                    "Refused peer task.question because receiver holds no open peer-topology task for root_task_id. "
                    "event=agent_peer_question_root_missing agent_id=%s root_task_id=%s topology=%s question_id=%s",
                    agent_id,
                    claimed_root,
                    active_topology,
                    decoded.question_id,
                )
                raise DeliveryRefused("not_holder", task_id=decoded.task_id)
            if team_custody_repo is None or not decoded.task_id:
                agent_logger.warning(
                    "Refused peer task.question without authoritative custody repository or asking task_id. "
                    "event=agent_peer_question_custody_unavailable agent_id=%s task_id=%s root_task_id=%s question_id=%s",
                    agent_id,
                    decoded.task_id or "-",
                    claimed_root,
                    decoded.question_id,
                )
                raise DeliveryRefused("not_holder", task_id=decoded.task_id)
            sender_custody = await asyncio.to_thread(team_custody_repo.get, team_id, decoded.task_id)
            sender_custody_state = str(getattr(sender_custody, "state", "") or "").strip().lower()
            sender_custody_holder = str(getattr(sender_custody, "holder_agent_id", "") or "").strip()
            sender_custody_root = str(getattr(sender_custody, "root_task_id", "") or "").strip()
            if (
                sender_custody is None
                or sender_custody_state != "claimed"
                or sender_custody_holder != decoded.sender_agent_id
                or sender_custody_root != claimed_root
            ):
                agent_logger.warning(
                    "Refused peer task.question because sender custody row does not match claimed holder and root_task_id. "
                    "event=agent_peer_question_custody_mismatch agent_id=%s task_id=%s sender=%s "
                    "claimed_root=%s custody_state=%s custody_holder=%s custody_root=%s question_id=%s",
                    agent_id,
                    decoded.task_id,
                    decoded.sender_agent_id,
                    claimed_root,
                    sender_custody_state or "missing",
                    sender_custody_holder or "-",
                    sender_custody_root or "-",
                    decoded.question_id,
                )
                raise DeliveryRefused("not_holder", task_id=decoded.task_id)
            verified_target_type = str(getattr(agent, "named_agent_type", "") or "").strip() or None
            err = validate_peer_exchange(
                kind="task.question",
                body={
                    "can_answer": decoded.can_answer,
                    "purpose": dict(decoded.purpose),
                    "peer_edge": dict(decoded.peer_edge),
                },
                active_topology=active_topology,
                sender_agent_id=decoded.sender_agent_id,
                target_agent_id=agent_id,
                expected_root_task_id=claimed_root,
                verified_sender_agent_type=decoded.sender_agent_type,
                verified_target_agent_type=verified_target_type,
            )
            if err is not None or decoded.task_query_envelope is None:
                agent_logger.warning(
                    "Refused invalid peer task.question. "
                    "event=agent_peer_question_invalid agent_id=%s root_task_id=%s question_id=%s reason=%s",
                    agent_id,
                    claimed_root,
                    decoded.question_id,
                    err or "missing_task_query_envelope",
                )
                raise DeliveryRefused("not_holder", task_id=decoded.task_id)
            # Commit the deferred inbox row, replay entry, and durable WorkLedger peer-question
            # metadata in a single DB transaction (when admit_with_replay supports work_ledger_changes)
            # so a crash immediately after admission can never lose peer_edge across restart, failed
            # admission leaves zero orphaned state, and duplicates never overwrite retry state.
            import inspect

            from custom_agents.protocol1_delegation import (
                build_trusted_peer_question_metadata_and_ledger_changes,
                cache_trusted_peer_question_metadata,
            )

            peer_meta_record, peer_wl_changes = build_trusted_peer_question_metadata_and_ledger_changes(
                question_id=decoded.question_id,
                root_task_id=claimed_root,
                asking_task_id=decoded.task_id,
                sender_agent_id=decoded.sender_agent_id,
                peer_edge=decoded.peer_edge,
                purpose_type=decoded.purpose_type,
                question_text=decoded.text,
                local_task_id=local_task_id,
            )
            admit_fn = agent.deferred_inbox.admit_with_replay
            try:
                admit_params = inspect.signature(admit_fn).parameters
                atomic_inbox = "work_ledger_changes" in admit_params
            except (TypeError, ValueError):
                atomic_inbox = False
            if atomic_inbox:
                peer_status: ReplayStatus = await admit_fn(
                    decoded.task_query_envelope,
                    replay_admission=replay_admission,
                    work_ledger_changes=peer_wl_changes,
                )
            else:
                peer_status = await admit_fn(
                    decoded.task_query_envelope,
                    replay_admission=replay_admission,
                )
            if peer_status is ReplayStatus.NEW:
                peer_ledger = getattr(agent, "peer_exchange_ledger", None)
                if peer_ledger is not None:
                    peer_ledger.record_question(
                        root_task_id=claimed_root,
                        question_id=decoded.question_id,
                        sender_agent_id=decoded.sender_agent_id,
                        sender_agent_type=str(
                            decoded.peer_edge.get("sender_agent_type") or decoded.sender_agent_type or ""
                        ),
                        target_agent_id=agent_id,
                        target_agent_type=str(
                            decoded.peer_edge.get("target_agent_type") or verified_target_type or ""
                        ),
                        question_text=decoded.text,
                        purpose=decoded.purpose_type,
                        topology=active_topology,
                        finding_refs=decoded.peer_edge.get("finding_refs") or (),
                    )
                if atomic_inbox:
                    cache_trusted_peer_question_metadata(agent, peer_meta_record)
                else:
                    await asyncio.to_thread(
                        persist_trusted_peer_question_metadata,
                        agent,
                        question_id=decoded.question_id,
                        root_task_id=claimed_root,
                        asking_task_id=decoded.task_id,
                        sender_agent_id=decoded.sender_agent_id,
                        peer_edge=decoded.peer_edge,
                        purpose_type=decoded.purpose_type,
                        question_text=decoded.text,
                        local_task_id=local_task_id,
                    )
                self._on_admitted()
            return peer_status

        # C43 / C50.3: Defer direct task.question durably while target task, parent, or root has
        # a pending pre-adoption takeover (matching admit_delegated_result).
        envelope_parent_id = getattr(
            getattr(decoded.task_query_envelope, "msg_content", None), "parent_task_id", None
        )
        if self._custody_coordinator.has_pending_pre_adoption_takeover(decoded.task_id) or (
            isinstance(envelope_parent_id, str)
            and envelope_parent_id
            and self._custody_coordinator.has_pending_pre_adoption_takeover(envelope_parent_id)
        ):
            raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
        # TaskQuery clarification / runtime_pause / recovery_checkpoint from a delegated worker:
        # Real TaskQuery ids default to 'task_query_id_<hex>' (plus 'query_' in tests, C32).
        task_info_for_query = (
            await run_task_manager_op(agent.task_manager, agent.task_manager.get_task_info, decoded.task_id)
            if (
                decoded.purpose_type == "input"
                and decoded.task_query_envelope is not None
                and decoded.question_id.startswith(("task_query_id_", "query_"))
            )
            else None
        )
        is_direct_task_query = decoded.purpose_type in {"runtime_pause", "recovery_checkpoint"} or (
            decoded.purpose_type == "input"
            and decoded.task_query_envelope is not None
            and decoded.question_id.startswith(("task_query_id_", "query_"))
            and task_info_for_query is not None
        )
        from custom_agents.worker_mediation import is_direct_worker_credential_request_id

        is_direct_setup_refusal = (
            decoded.purpose_type == "setup"
            and is_direct_worker_credential_request_id(decoded.question_id)
        )
        provenance = await asyncio.to_thread(
            verify_report_or_question_holder,
            team_custody_repo,
            agent.stores.schedule_store,
            team_id=team_id,
            task_id=decoded.task_id,
            sender_agent_id=decoded.sender_agent_id,
            receiver_agent_id=agent_id,
            receiver_is_lead=is_lead,
            require_lead_receiver=not (is_direct_setup_refusal or is_direct_task_query),
            logger=agent_logger,
        )
        if (
            provenance.parent_task_id
            and self._custody_coordinator.has_pending_pre_adoption_takeover(provenance.parent_task_id)
        ) or (
            provenance.root_task_id
            and self._custody_coordinator.has_pending_pre_adoption_takeover(provenance.root_task_id)
        ):
            raise DeferDelivery(delay_seconds=0.5, reason="pending_custody_takeover")
        # Raw worker credential/signup form requests (cred_req_/signup_req_) are refused directly
        # with DELEGATE_CREDENTIAL_REQUEST_REFUSAL (C32); Phase 4 mediated setup task.question
        # turns proceed to the lead so the lead opens the form while secrets stay person->gateway->broker.
        if is_direct_setup_refusal:
            existing_digest = await asyncio.to_thread(replay_ledger.lookup, replay_admission.replay_key)
            if existing_digest is not None:
                return (
                    ReplayStatus.DUPLICATE
                    if existing_digest == replay_admission.frame_digest
                    else ReplayStatus.CONFLICT
                )
            if self._ctx.bridge is not None:
                await self._ctx.bridge.send_task_answer(
                    recipient_agent_id=decoded.sender_agent_id,
                    question_id=decoded.question_id,
                    task_id=decoded.task_id,
                    text=DELEGATE_CREDENTIAL_REQUEST_REFUSAL,
                )
            agent_logger.info(
                "Refused worker setup task.question with DELEGATE_CREDENTIAL_REQUEST_REFUSAL. "
                "event=agent_setup_question_refused agent_id=%s task_id=%s question_id=%s sender_agent_id=%s",
                agent_id,
                decoded.task_id,
                decoded.question_id,
                decoded.sender_agent_id,
            )
            return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

        if is_direct_task_query and decoded.task_query_envelope is not None:
            if self._ctx.bridge is not None:
                await self._ctx.bridge._apply_registry_ledger_effect(
                    "task.question",
                    verified,
                    event_id=f"task.question:{decoded.question_id}",
                    task_id=decoded.task_id,
                )
            status: ReplayStatus = await agent.deferred_inbox.admit_with_replay(
                decoded.task_query_envelope,
                replay_admission=replay_admission,
            )
            if status is ReplayStatus.NEW:
                self._on_admitted()
            return status

        # Blocking manager_escalation / setup question: check question_id idempotency and admit a
        # lead model turn carrying reply_question_id so its terminal response emits task.answer (C03).
        existing_q = await run_task_manager_op(
            agent.task_manager, agent.task_manager.get_task_info, decoded.question_id
        )
        if existing_q is not None:
            return await asyncio.to_thread(replay_ledger.record_standalone, replay_admission)

        esc_ctx = (
            decoded.escalation_context.model_copy(
                update={
                    "source_schedule_id": provenance.schedule_id,
                    "original_requester": "worker_schedule" if provenance.schedule_id else "worker_task",
                    "reply_question_id": decoded.question_id,
                    "reply_worker_agent_id": decoded.sender_agent_id,
                    "reply_worker_task_id": decoded.task_id,
                },
                deep=True,
            )
            if decoded.escalation_context is not None
            else ManagerEscalationContext(
                escalation_id=decoded.question_id,
                escalation_type="needs_user_input",
                source_task_id=decoded.task_id,
                source_schedule_id=provenance.schedule_id,
                source_agent_id=decoded.sender_agent_id,
                source_agent_name=decoded.sender_agent_id,
                source_named_agent_type=decoded.sender_agent_type,
                original_requester="worker_schedule" if provenance.schedule_id else "worker_task",
                reply_question_id=decoded.question_id,
                reply_worker_agent_id=decoded.sender_agent_id,
                reply_worker_task_id=decoded.task_id,
            )
        )
        escalation_task = Task(
            task_id=decoded.question_id,
            parent_task_id=decoded.task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=decoded.text,
        )
        base_meta = MessageMeta(
            from_agent_name=decoded.sender_agent_id,
            requester_type=RequesterType.AGENT_REQUESTER,
            is_response_requested=True,
            manager_escalation=esc_ctx,
        )
        enriched_meta = derive_escalation_provenance_meta(
            agent,
            team_id=team_id,
            worker_task_id=decoded.task_id,
            provenance=provenance,
            team_custody_repo=team_custody_repo,
            person_resolver=self._ctx.person_resolver,
            base_meta=base_meta,
        )
        question_envelope = MessageEnvelope(
            msg_content=escalation_task,
            msg_header=MessageHeader(
                message_id=verified.frame.message_id,
                idempotency_key=verified.frame.idempotency_key,
                from_agent_id=decoded.sender_agent_id,
                to_routing_path=agent_id,
                response_routing_key=decoded.sender_agent_id,
                agent_signature="",
                verified_issuer_kind="agent",
            ),
            msg_meta=enriched_meta,
        )
        if self._ctx.bridge is not None:
            await self._ctx.bridge._apply_registry_ledger_effect(
                "task.question",
                verified,
                event_id=f"task.question:{decoded.question_id}",
                task_id=decoded.task_id,
            )
        status = await agent.deferred_inbox.admit_with_replay(
            question_envelope,
            replay_admission=replay_admission,
        )
        if status is ReplayStatus.NEW:
            self._on_admitted()
        return status

    async def read_open_inbound_questions_for_task(self, task_id: str) -> list[Any]:
        """Load open inbound thread questions for ``task_id`` and its delegated children BEFORE stop closes rows (C21)."""

        agent = self._ctx.agent
        team_id = self._ctx.team_id
        agent_id = self._ctx.agent_id
        agent_logger = self._ctx.logger
        store = getattr(agent.task_manager, "runtime_state_store", None)
        list_questions = getattr(store, "list_task_thread_questions", None)
        if not callable(list_questions):
            agent_logger.warning(
                "Skipped question.closed lookup because runtime_state_store lacks list_task_thread_questions. "
                "event=protocol1_question_closed_lookup_unavailable agent_id=%s task_id=%s",
                agent_id,
                task_id,
            )
            return []
        candidate_task_ids: list[str] = [task_id]
        list_delegations = getattr(store, "list_task_thread_delegations", None)
        if callable(list_delegations):
            try:
                delegations = await asyncio.to_thread(
                    list_delegations,
                    team_id=team_id,
                    owner_agent_id=agent_id,
                    parent_task_id=task_id,
                )
                for del_row in delegations or ():
                    child_id = str(getattr(del_row, "child_task_id", "") or "").strip()
                    if child_id and child_id not in candidate_task_ids:
                        candidate_task_ids.append(child_id)
            except Exception as exc:  # noqa: BLE001 - preserve broad catch from build_agent_protocol1_work_bridge (C05)
                agent_logger.warning(
                    "Failed to list delegated subtasks when scanning inbound questions for question.closed. "
                    "event=protocol1_question_closed_delegation_lookup_failed agent_id=%s task_id=%s error=%s",
                    agent_id,
                    task_id,
                    exc,
                )
        matched: list[Any] = []
        seen_qids: set[str] = set()
        for tid in candidate_task_ids:
            try:
                open_questions = await asyncio.to_thread(
                    list_questions,
                    team_id=team_id,
                    owner_agent_id=agent_id,
                    task_id=tid,
                    status="open",
                )
            except Exception as exc:  # noqa: BLE001 - preserve broad catch from build_agent_protocol1_work_bridge (C05)
                agent_logger.warning(
                    "Failed to read open thread questions for question.closed trigger. "
                    "event=protocol1_question_closed_lookup_failed agent_id=%s task_id=%s error=%s",
                    agent_id,
                    tid,
                    exc,
                )
                continue
            local_queries = list(
                await run_task_manager_op(agent.task_manager, agent.task_manager.get_task_queries, tid)
            )
            local_pause = await run_task_manager_op(
                agent.task_manager, agent.task_manager.get_pending_recoverable_pause, tid
            )
            local_info = await run_task_manager_op(
                agent.task_manager, agent.task_manager.get_task_info, tid
            )
            for q_row in open_questions or ():
                if q_row.direction != "inbound":
                    continue
                if q_row.peer_target not in ("agent", "edge") or not q_row.peer_id:
                    continue
                if q_row.question_id in seen_qids:
                    continue
                # C29: Skip RECOVERABLE_RUNTIME_PAUSE and setup waits (task.stop ends those directly).
                local_open = self.find_open_question_request(local_queries, str(q_row.question_id))
                if (
                    (local_open is not None and local_open.query_reason == TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE)
                    or (local_pause is not None and getattr(local_pause, "query_id", None) == q_row.question_id)
                    or (
                        local_info is not None
                        and self.is_waiting_worker_setup_answer(local_info, tid, str(q_row.question_id))
                    )
                ):
                    continue
                seen_qids.add(q_row.question_id)
                matched.append(q_row)
        return matched

    async def emit_question_closed_for_rows(
        self,
        rows: Sequence[Any],
        *,
        reason: str = "request_ended",
    ) -> int:
        if self._ctx.bridge is None or not self._ctx.is_lead or not rows:
            return 0
        closed_sent = 0
        for q_row in rows:
            try:
                await self._ctx.bridge.send_question_closed(
                    question_id=str(q_row.question_id),
                    task_id=str(q_row.task_id),
                    reason=reason,
                    recipient_target=str(q_row.peer_target),
                    recipient_id=str(q_row.peer_id),
                    deduplicate_unsent=True,
                )
                closed_sent += 1
            except Exception as exc:  # noqa: BLE001 - preserve broad catch from build_agent_protocol1_work_bridge (C05)
                self._ctx.logger.warning(
                    "Failed to emit question.closed while closing task. "
                    "event=protocol1_question_closed_send_failed task_id=%s question_id=%s reason=%s error=%s",
                    getattr(q_row, "task_id", "-"),
                    getattr(q_row, "question_id", "-"),
                    reason,
                    exc,
                )
        return closed_sent

    async def admit_credential_form_result(
        self,
        decoded: Any,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        status: ReplayStatus = await self._ctx.agent.deferred_inbox.admit_with_replay(
            decoded.envelope,
            replay_admission=replay_admission,
        )
        if status is ReplayStatus.NEW:
            self._on_admitted()
        return status

    async def admit_tool_setup_result(
        self,
        decoded: Any,
        replay_admission: ReplayAdmission,
    ) -> ReplayStatus:
        status: ReplayStatus = await self._ctx.agent.deferred_inbox.admit_with_replay(
            decoded.envelope,
            replay_admission=replay_admission,
        )
        if status is ReplayStatus.NEW:
            self._on_admitted()
        return status


__all__ = ["AgentBridgeSetupAndEscalationHandler"]
