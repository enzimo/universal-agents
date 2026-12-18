"""``set_up_tools``: TeamLead sets up the tools a request needs in one call (owner's decision 2026-09-28).

When a request needs a tool that acts with an account and TeamLead's context
does not list it as ready, TeamLead calls ``set_up_tools`` straight away,
never asking the person whether to start: the approval cards and setup pages
are where the person agrees. Trusted code does the whole routine:

1. checks each tool, and the tools its catalog ``setup`` data names as
   prerequisites (``custom_tools.tool_setup_check``);
2. plans the pieces (``custom_messages.records.tool_setup_runs``); a piece only an
   administrator can do, for a person who is not one, ends the call with a
   plain explanation before anything is asked;
3. publishes one access workflow when there are two or more pieces (or an
   external step the person marks done), with TeamLead's own extra steps and
   a final work step;
4. pre-checks every unsubmitted access piece for a denied covering step,
   asks for TeamLead's missing access (``AccessRequests.submit``, one request
   per tool, found again by the tool call's id), stores the run only after
   workflow publish/attach and access submission succeed (rolling back waiting
   requests belonging to this call and cancelling its own unstarted workflow on
   failure so refusals leave no waiting setup run, access request, or open
   workflow), and
   pauses the task with a local Strands interrupt. ``custom_agents.tool_setup_run_runtime``
   then opens the setup pages, hands the worker its access, offers expired
   pages again, and resumes the task when everything is done or the person
   closed a page or denied a request;
5. returns a compact per-tool result: ready or not, and what happened.

Crash-window retry reuse and superseding: if the process crashes after creating
a run or submitting access requests and before the task's wait blocker is saved,
a retried call reuses an existing ``WAITING`` run of the same task when the
planned pieces match (keeping its workflow, step links, and open cards). If the
retry asks for a different tool set or level, it reuses any shared ``WAITING``
access requests through ``AccessRequests.submit`` and supersedes the orphaned
``WAITING`` run in a crash-safe order: it moves matching workflow step links
onto the replacement run and saves it first, closes leftover setup steps as
superseded (``setup_superseded``), withdraws unreferenced ``WAITING`` requests,
and marks the orphaned run ``stopped`` (``STOP_REASON_SUPERSEDED``) last.

The person is always the one in the task's signed context. Only the team
lead holds the tool (``fn:tool_setup`` in ``team_lead_runtime``), because only
it may ask the person; specialists escalate to it. Nothing here grants access.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping
from typing import Any

from strands import tool
from strands.interrupt import InterruptException
from strands.types.tools import ToolContext

from access_control.identity import IdentityRejected
from ua_kernel.person_roles import is_administrator
from custom_messages.contracts.access_v2 import AccessLevel, AccessRequestStatus, TargetKind, TargetRefV1
from access_control.call_arg_rules.tool_setup import (
    normalize_tool_setup_ids,
    parse_tool_setup_level,
)
from ua_kernel.provider_contract import ToolProvider
from custom_tools.runtime_context import get_agent_ref

logger = logging.getLogger(__name__)

STATUS_REFUSED = "refused"


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, default=str, sort_keys=True)


def _names(catalog: Any, tool_ids: list[str]) -> dict[str, str]:
    from custom_messages.records.tool_setup_runs import service_name

    return {
        tool_id: service_name(tool_id, catalog.tools[tool_id].display_name if tool_id in catalog.tools else "")
        for tool_id in tool_ids
    }


def _ready_answer(reports: list[dict[str, Any]], names: dict[str, str], notes: list[str]) -> dict[str, Any]:
    tools = []
    for report in reports:
        account = ((report.get("sign_in") or {}).get("account")) or ((report.get("known_state") or {}).get("account_label"))
        tools.append({
            "tool_id": report["tool_id"],
            "name": names.get(report["tool_id"], report["tool_id"]),
            "ready": True,
            **({"account": account} if account else {}),
        })
    return {
        "status": "ready",
        "tools": tools,
        **({"notes": notes} if notes else {}),
        "next_step": "Everything is set up: do the work now.",
    }


def _stop_answer(stops: list[str]) -> dict[str, Any]:
    return {
        "status": "needs_administrator",
        "say": list(dict.fromkeys(stops)),
        "next_step": "Tell the person these lines in plain words and end the task. Nothing was asked or opened.",
    }


def _piece_signature(pieces: Iterable[Any]) -> tuple[tuple[str, str, str, str | None], ...]:
    """Structural identity of a setup run's planned pieces (independent of run_id or status)."""

    return tuple((piece.tool_id, piece.kind, piece.owner, piece.step_id) for piece in pieces)


def _transfer_workflow_steps(active_run: Any, orphan: Any) -> tuple[Any, set[str]]:
    """Carry matching workflow step links from a superseded run onto the replacement run."""

    from custom_messages.records.tool_setup_runs import PIECE_ACCESS

    transferred: set[str] = set()
    for orphan_piece in orphan.pieces:
        if not orphan_piece.workflow_step_id:
            continue
        orphan_key = (orphan_piece.tool_id, orphan_piece.kind, orphan_piece.owner, orphan_piece.step_id)
        for piece in active_run.pieces:
            if piece.workflow_step_id is not None:
                continue
            if (piece.tool_id, piece.kind, piece.owner, piece.step_id) != orphan_key:
                continue
            if (
                orphan_piece.kind == PIECE_ACCESS
                and orphan_piece.request_id is not None
                and piece.request_id != orphan_piece.request_id
            ):
                continue
            active_run = active_run.with_piece(
                piece.model_copy(update={"workflow_step_id": orphan_piece.workflow_step_id})
            )
            transferred.add(orphan_piece.workflow_step_id)
            break
    return active_run, transferred


# -- starting a run -----------------------------------------------------------------------


class _Start:
    """One first call of the tool: check, plan, publish, ask, store (module docstring)."""

    def __init__(self, agent: Any, tool_context: ToolContext, *, level: str, worker: str, purpose: str) -> None:
        from custom_agents.access_runtime import runtime_access

        self.agent = agent
        self.access = runtime_access(agent)
        self.catalog = self.access.catalog
        self.tool_use_id = str(tool_context.tool_use.get("toolUseId") or "")
        if not self.tool_use_id:
            raise RuntimeError("This tool call has no id, so its setup cannot be found again.")
        self.level = level
        self.worker = worker
        self.purpose = purpose

    def run(self, tool_ids: list[str], extra_steps: list[dict[str, Any]]) -> Any:
        from custom_agents.tool_setup_run_runtime import (
            complete_access_steps,
            reconcile_own_workflow,
            run_repository,
        )
        from custom_messages.records.tool_setup_runs import (
            RUN_WAITING,
            ToolSetupRunV1,
            needs_workflow,
            plan_run,
            run_id_for,
            settle,
        )
        from custom_tools.tool_setup_check import check_tools

        context, reports, problem = check_tools(tool_ids, self.level, self.worker)
        person = context["person"]
        plan = plan_run(reports, self.catalog, is_admin=is_administrator(person.roles))
        names = _names(self.catalog, tool_ids)
        notes = plan.notes + ([problem] if problem else [])
        if plan.unknown:
            raise ValueError(
                f"{', '.join(plan.unknown)} is not in the tool catalog. find_tools lists tools; for a service the "
                "catalog lacks, propose it with propose_access_change."
            )
        if plan.stops:
            return _stop_answer(plan.stops)
        task_id = str(context["task_id"])
        run_id = run_id_for(person.team_id, task_id, self.tool_use_id)
        if not plan.pieces:
            self._complete_approved_own_workflow(
                team_id=person.team_id,
                person_id=person.person_id,
                task_id=task_id,
                run_id=run_id,
            )
            return _ready_answer(reports, names, notes)

        repository = run_repository(self.agent)
        stored_runs, unreadable_runs = repository.for_task_partitioned(
            team_id=person.team_id, task_id=task_id
        )
        if unreadable_runs:
            logger.warning(
                "Ignoring unreadable historical setup run(s) while starting set_up_tools. "
                "event=tool_setup_unreadable_historical_run_ignored task_id=%s count=%s run_ids=%s",
                task_id,
                len(unreadable_runs),
                ",".join(err.run_id or "-" for err in unreadable_runs),
            )
        waiting_runs = [
            reconcile_own_workflow(self.agent, item, start_pending_access_steps=False)
            for item in stored_runs
            if item.status == RUN_WAITING and item.run_id != run_id
        ]
        reusable = self._find_reusable_run(
            waiting_runs, person=person, tool_ids=tool_ids, plan_pieces=plan.pieces
        )
        if reusable is not None:
            return self._reuse_run(
                repository,
                reusable,
                other_orphans=[item for item in waiting_runs if item.run_id != reusable.run_id],
                person=person,
                names=names,
                extra_steps=extra_steps,
            )

        run = ToolSetupRunV1(
            run_id=run_id,
            team_id=person.team_id,
            person_id=person.person_id,
            person_roles=tuple(person.roles),
            task_id=task_id,
            agent_id=str(self.agent.id),
            agent_type=str(self.agent.named_agent_type),
            tool_ids=tuple(tool_ids),
            level=self.level,
            worker_type=self.worker,
            purpose=self.purpose,
            pieces=tuple(plan.pieces),
            notes=tuple(notes),
        )
        existing_workflow = self._existing_workflow(run)
        own_attempt = (
            self._own_workflow_attempt(existing_workflow, run.task_id, run.run_id)
            if existing_workflow is not None
            else None
        )
        attempt = own_attempt if own_attempt is not None else self._next_open_attempt(run)
        # Cancel on rollback only when this tool call owns the workflow: either an earlier
        # crashed attempt of this same tool_use_id (cancel_aborted preserves any denial or
        # completed step) or a workflow newly inserted by _publish below.
        rollback_workflow_id: str | None = (
            existing_workflow.workflow_id if existing_workflow is not None and own_attempt is not None else None
        )
        submitted_waiting: list[tuple[Any, str, str]] = []
        denied: list[Any] = []
        try:
            # Validate every access piece before publishing a workflow or submitting any
            # request so a refused call leaves no waiting request, workflow, or setup run.
            self._check_access_pieces(run, attempt=attempt, reused_waiting=submitted_waiting)
            if existing_workflow is not None and own_attempt is not None:
                # Replaying the same tool call after a crash between workflow publish and run
                # persistence re-links directly onto that existing workflow without rebuilding a
                # new proposal (pieces may have changed if a request was approved while down).
                run = self._resume_own_workflow(run, existing_workflow)
            elif existing_workflow is not None:
                run = self._attach_existing_workflow(run, existing_workflow, repository=repository)
            elif needs_workflow(run.pieces):
                run, rollback_workflow_id = self._publish(run, names, extra_steps, attempt=attempt)
            if not run.workflow_id and waiting_runs:
                prior_workflow = next((item.workflow_id for item in reversed(waiting_runs) if item.workflow_id), None)
                if prior_workflow:
                    run = run.model_copy(update={"workflow_id": prior_workflow, "workflow_announced": True})
            run, denied = self._ask_for_access(run, attempt=attempt, submitted_waiting=submitted_waiting)
            run = settle(run)
            # Persist the setup run only after workflow attach/publish and access submission
            # succeed so no refusal leaves a waiting setup run behind.
            run = repository.create(run)
        except Exception:
            self._withdraw_submitted_requests(submitted_waiting, task_id=run.task_id)
            if rollback_workflow_id is not None:
                self._cancel_published_workflow(rollback_workflow_id, task_id=run.task_id)
            raise
        more_denied: list[Any] = []
        if waiting_runs:
            run = self._supersede_orphaned_runs(repository, run, waiting_runs)
            run, more_denied = self._save_settled(repository, run)
        self._finish_workflow_effects(run, [*denied, *more_denied])
        if own_attempt is not None and run.workflow_id:
            self._complete_approved_workflow_access_steps(run.workflow_id)
        complete_access_steps(self.agent, run)
        logger.info(
            "Tool setup started. event=tool_setup_run_started run_id=%s task_id=%s tools=%s pieces=%s workflow_id=%s",
            run.run_id,
            run.task_id,
            ",".join(run.tool_ids),
            len(run.pieces),
            run.workflow_id or "-",
        )
        return run

    def _all_attached_requests_waiting(self, run: Any) -> bool:
        """Every access request already attached to ``run`` must still be WAITING in the access store."""

        from custom_agents.access_runtime import AuthorizationOff, runtime_requests

        attached = [piece.request_id for piece in run.pieces if piece.request_id]
        if not attached:
            return True
        try:
            requests = runtime_requests(self.agent)
        except AuthorizationOff:
            return False
        for request_id in attached:
            stored = requests.service.store.get_request(request_id)
            if stored is None or stored.status is not AccessRequestStatus.WAITING:
                return False
        return True

    def _find_reusable_run(
        self, waiting_runs: list[Any], *, person: Any, tool_ids: list[str], plan_pieces: list[Any]
    ) -> Any | None:
        """Find a matching orphaned WAITING setup run to reuse after a crash before blocker persistence."""

        want_sig = _piece_signature(plan_pieces)
        want_tools = tuple(tool_ids)
        agent_type = str(self.agent.named_agent_type)
        for candidate in reversed(waiting_runs):
            if (
                candidate.person_id == person.person_id
                and candidate.agent_type == agent_type
                and candidate.tool_ids == want_tools
                and candidate.level == self.level
                and candidate.worker_type == self.worker
                and _piece_signature(candidate.pieces) == want_sig
                and not candidate.results_applied
                and all(piece.setup_request_id is None for piece in candidate.pieces)
                and self._all_attached_requests_waiting(candidate)
            ):
                return candidate
        return None

    def _save_merged(self, repository: Any, run: Any) -> Any:
        from custom_agents.tool_setup_run_runtime import save_setup_run_with_retry

        return save_setup_run_with_retry(repository, run)

    def _save_settled(self, repository: Any, run: Any) -> tuple[Any, list[Any]]:
        from custom_agents.tool_setup_run_runtime import reconcile_setup_run, save_setup_run_with_retry
        from custom_messages.records.tool_setup_runs import settle

        denied_all: list[Any] = []

        def _prepare(latest: Any) -> Any:
            reconciled, denied = reconcile_setup_run(
                self.agent,
                latest,
                start_pending_access_steps=False,
                relink_access_requests=False,
                update_agent_id=True,
                person_roles=latest.person_roles,
            )
            denied_all.extend(denied)
            return settle(reconciled)

        saved = save_setup_run_with_retry(repository, settle(run), prepare=_prepare)
        return saved, denied_all

    def _finish_workflow_effects(self, run: Any, denied_requests: list[Any]) -> None:
        from custom_agents.tool_setup_run_runtime import record_denial

        if not run.workflow_id:
            return
        seen: set[str] = set()
        for req in denied_requests:
            if req.request_id in seen:
                continue
            seen.add(req.request_id)
            record_denial(self.agent, run, req)

    def _reuse_run(
        self,
        repository: Any,
        run: Any,
        *,
        other_orphans: list[Any],
        person: Any,
        names: dict[str, str],
        extra_steps: list[dict[str, Any]],
    ) -> Any:
        """Reuse a matching orphaned run via shared reconciliation so links, decisions, and saves stay consistent."""

        from custom_agents.tool_setup_run_runtime import complete_access_steps, reconcile_setup_run
        from custom_messages.records.tool_setup_runs import needs_workflow

        run, denied = reconcile_setup_run(
            self.agent,
            run,
            start_pending_access_steps=True,
            relink_access_requests=True,
            update_agent_id=True,
            person_roles=tuple(person.roles),
        )
        if needs_workflow(run.pieces) and not run.workflow_id:
            existing_workflow = self._existing_workflow(run)
            if existing_workflow is not None:
                run = self._attach_existing_workflow(run, existing_workflow, repository=repository)
            else:
                run, _created_wf_id = self._publish(run, names, extra_steps)
            run = self._save_merged(repository, run)
        run, ask_denied = self._ask_for_access(run)
        if other_orphans:
            run = self._supersede_orphaned_runs(repository, run, other_orphans)
        run, save_denied = self._save_settled(repository, run)
        self._finish_workflow_effects(run, [*denied, *ask_denied, *save_denied])
        complete_access_steps(self.agent, run)
        logger.info(
            "Reused existing tool setup run on retry. event=tool_setup_run_reused "
            "run_id=%s task_id=%s tools=%s workflow_id=%s",
            run.run_id,
            run.task_id,
            ",".join(run.tool_ids),
            run.workflow_id or "-",
        )
        return run

    def _mark_orphan_superseded(self, repository: Any, orphan_run_id: str) -> None:
        """Mark an orphaned run RUN_STOPPED (superseded), retrying version conflicts from concurrent decisions."""

        from custom_agents.tool_setup_run_runtime import RUN_SAVE_ATTEMPTS
        from custom_messages.records.tool_setup_runs import (
            RUN_STOPPED,
            RUN_WAITING,
            STOP_REASON_SUPERSEDED,
        )
        from storage.tool_setup_run_repository import ToolSetupRunConflict

        for attempt in range(RUN_SAVE_ATTEMPTS):
            latest = repository.get(orphan_run_id)
            if latest is None or latest.status != RUN_WAITING:
                return
            try:
                repository.save(
                    latest.model_copy(update={"status": RUN_STOPPED, "stop_reason": STOP_REASON_SUPERSEDED})
                )
                return
            except ToolSetupRunConflict:
                if attempt == RUN_SAVE_ATTEMPTS - 1:
                    raise

    def _supersede_one_orphan(
        self, repository: Any, active_run: Any, orphan: Any, active_request_ids: set[str]
    ) -> Any:
        from custom_agents.tool_setup_run_runtime import reconcile_setup_run, start_pending_workflow_access_steps

        transferred_steps: set[str] = set()
        if orphan.workflow_id and active_run.workflow_id == orphan.workflow_id:
            active_run, transferred_steps = _transfer_workflow_steps(active_run, orphan)
        active_run = self._save_merged(repository, active_run)
        if transferred_steps:
            start_pending_workflow_access_steps(self.agent, active_run)
            active_run, _ = reconcile_setup_run(
                self.agent,
                active_run,
                start_pending_access_steps=False,
                relink_access_requests=True,
                update_agent_id=False,
            )
        if orphan.workflow_id:
            active_step_ids = {piece.workflow_step_id for piece in active_run.pieces if piece.workflow_step_id}
            remaining_steps = {
                piece.workflow_step_id
                for piece in orphan.pieces
                if piece.workflow_step_id
                and piece.workflow_step_id not in transferred_steps
                and piece.workflow_step_id not in active_step_ids
            }
            if remaining_steps and not self._omit_superseded_steps(
                orphan.workflow_id, remaining_steps, run_id=orphan.run_id
            ):
                logger.warning(
                    "Leaving orphaned tool setup run WAITING because not all superseded workflow steps closed; "
                    "a later call will finish cleanup. event=tool_setup_run_supersede_deferred "
                    "superseded_run_id=%s active_run_id=%s task_id=%s",
                    orphan.run_id,
                    active_run.run_id,
                    active_run.task_id,
                )
                return active_run
        self._withdraw_superseded_requests(orphan, keep_request_ids=active_request_ids)
        self._mark_orphan_superseded(repository, orphan.run_id)
        logger.info(
            "Superseded orphaned tool setup run. event=tool_setup_run_superseded "
            "superseded_run_id=%s active_run_id=%s task_id=%s transferred_steps=%s",
            orphan.run_id,
            active_run.run_id,
            active_run.task_id,
            len(transferred_steps),
        )
        return active_run

    def _supersede_orphaned_runs(self, repository: Any, active_run: Any, orphaned_runs: list[Any]) -> Any:
        """Stop superseded orphaned runs in crash-safe order.

        Moves matching workflow step links onto ``active_run`` and saves
        ``active_run`` first (including its ``workflow_id`` and ``request_id``s),
        then closes leftover orphan workflow steps (excluding any step linked
        by ``active_run``) and withdraws unreferenced ``WAITING`` requests, and
        marks each orphan ``RUN_STOPPED`` (``STOP_REASON_SUPERSEDED``) last.
        """

        active_request_ids = {piece.request_id for piece in active_run.pieces if piece.request_id}
        for orphan in orphaned_runs:
            active_run = self._supersede_one_orphan(repository, active_run, orphan, active_request_ids)
        return active_run

    def _withdraw_superseded_requests(self, orphan: Any, *, keep_request_ids: set[str]) -> None:
        """Withdraw WAITING access requests belonging only to a superseded run.

        On Protocol 1 custody-tracked tasks, requests owned by another ``agent_id``
        (for example before the previous holder processes ``custody.moved``) are
        left untouched via ``expected_requester_agent_id=str(self.agent.id)`` so
        custody release or verified predecessor cleanup handles them with
        ``task_moved``. On non-custody local restarts where ``agent.id`` changed
        within the same ``named_agent_type``, withdraws the matching agent type's
        orphaned waiting requests using their stored ``requester_agent_id``.
        """

        from access_control.decisions import HandDownRefused
        from access_control.requests import SETUP_SUPERSEDED_WITHDRAWAL_REASON
        from custom_agents.access_runtime import AuthorizationOff, runtime_requests

        unreferenced = [
            piece.request_id for piece in orphan.pieces if piece.request_id and piece.request_id not in keep_request_ids
        ]
        if not unreferenced:
            return
        try:
            requests = runtime_requests(self.agent)
        except AuthorizationOff:
            return
        agent_id = str(self.agent.id)
        agent_type = str(getattr(self.agent, "named_agent_type", "") or "").strip()
        task_manager = getattr(self.agent, "task_manager", None)
        task_info = task_manager.get_task_info(orphan.task_id) if task_manager is not None else None
        protocol1_custody = bool(getattr(task_info, "protocol1_custody", False))
        for request_id in dict.fromkeys(unreferenced):
            stored = requests.service.store.get_request(request_id)
            if stored is None or stored.status is not AccessRequestStatus.WAITING:
                continue
            expected_owner: str | None
            if protocol1_custody:
                expected_owner = agent_id
            elif stored.requester_agent_id == agent_id or (
                agent_type and stored.requester_agent_type == agent_type
            ):
                expected_owner = stored.requester_agent_id
            else:
                continue
            try:
                requests.withdraw(
                    request_id,
                    why=SETUP_SUPERSEDED_WITHDRAWAL_REASON,
                    expected_requester_agent_id=expected_owner,
                )
            except HandDownRefused:
                continue

    def _omit_superseded_steps(self, workflow_id: str, step_ids: Iterable[str], *, run_id: str) -> bool:
        """Close open workflow steps from a superseded run so the completion guard never stalls."""

        from custom_agents.access_workflows import SAVE_ATTEMPTS, workflow_service_for
        from custom_messages.records.tool_setup_runs import SETUP_SUPERSEDED_CODE
        from custom_messages.contracts.access_workflow_v2 import CLOSED_STEP_STATES
        from storage.access_workflow_repository import WorkflowConflict

        service = workflow_service_for(self.agent)
        all_closed = True
        for step_id in sorted(step_ids):
            for attempt in range(SAVE_ATTEMPTS):
                try:
                    record = service.repository.get(workflow_id)
                    step = record.step(step_id) if record is not None else None
                    if (
                        record is None
                        or record.terminal
                        or step is None
                        or step.state in CLOSED_STEP_STATES
                        or step.blocked_by_person
                    ):
                        break
                    service.supersede_step(
                        record,
                        step_id,
                        summary="Superseded by a newer setup run.",
                        code=SETUP_SUPERSEDED_CODE,
                    )
                    break
                except WorkflowConflict as exc:
                    if attempt < SAVE_ATTEMPTS - 1:
                        logger.warning(
                            "Workflow changed while closing a superseded step; retrying. "
                            "event=tool_setup_superseded_step_close_retry run_id=%s workflow_id=%s "
                            "step_id=%s attempt=%s",
                            run_id,
                            workflow_id,
                            step_id,
                            attempt + 1,
                        )
                        continue
                    logger.warning(
                        "Could not close a superseded workflow step after retries. "
                        "event=tool_setup_superseded_step_close_failed run_id=%s workflow_id=%s "
                        "step_id=%s error=%s",
                        run_id,
                        workflow_id,
                        step_id,
                        type(exc).__name__,
                    )
                    all_closed = False
                except Exception as exc:  # noqa: BLE001 - superseded run cleanup must not break the replacement run
                    logger.warning(
                        "Could not close a superseded workflow step. event=tool_setup_superseded_step_close_failed "
                        "run_id=%s workflow_id=%s step_id=%s error=%s",
                        run_id,
                        workflow_id,
                        step_id,
                        type(exc).__name__,
                    )
                    all_closed = False
                    break
        return all_closed

    @staticmethod
    def _attempt_suffix(attempt: int) -> str:
        return "" if attempt <= 0 else f":retry{attempt}"

    @staticmethod
    def _own_workflow_attempt(workflow: Any, task_id: str, run_id: str) -> int | None:
        base_key = f"{task_id}:set_up_tools:{run_id}"
        if workflow.idempotency_key == base_key:
            return 0
        prefix = f"{base_key}:retry"
        if workflow.idempotency_key.startswith(prefix):
            tail = workflow.idempotency_key[len(prefix) :]
            if tail.isdigit() and int(tail) > 0:
                return int(tail)
        return None

    def _next_open_attempt(self, run: Any) -> int:
        """Advance past any earlier attempt whose workflow was cancelled or whose requests were rolled back."""

        from access_control.requests import is_setup_aborted_withdrawal, is_setup_superseded_withdrawal
        from custom_agents.access_runtime import AuthorizationOff, runtime_access, runtime_requests, task_access
        from custom_agents.access_workflows import workflow_service_for
        from custom_messages.records.tool_setup_runs import PIECE_ACCESS
        from custom_messages.contracts.access_workflow_v2 import WorkflowPhase

        wf_repo = workflow_service_for(self.agent).repository
        access_pieces = [piece for piece in run.pieces if piece.kind == PIECE_ACCESS and piece.request_id is None]
        store = None
        agent_id = ""
        if access_pieces:
            try:
                requests = runtime_requests(self.agent)
                principal, _person, _task_id = task_access(self.agent, runtime_access(self.agent))
                store = requests.service.store
                agent_id = principal.agent_id
            except AuthorizationOff:
                store = None
        attempt = 0
        while True:
            suffix = self._attempt_suffix(attempt)
            prior_wf = wf_repo.get_by_idempotency_key(
                team_id=run.team_id,
                owner_id=run.person_id,
                idempotency_key=f"{run.task_id}:set_up_tools:{run.run_id}{suffix}",
            )
            if prior_wf is not None and prior_wf.phase is WorkflowPhase.CANCELLED:
                attempt += 1
                continue
            if store is not None and any(
                (existing := store.request_for_tool_use(
                    team_id=run.team_id,
                    agent_id=agent_id,
                    task_id=run.task_id,
                    tool_use_id=f"{self.tool_use_id}:access:{piece.tool_id}{suffix}",
                )) is not None
                and (is_setup_aborted_withdrawal(existing) or is_setup_superseded_withdrawal(existing))
                for piece in access_pieces
            ):
                attempt += 1
                continue
            return attempt

    def _access_request_reason(self, tool_id: str) -> str:
        return f"To {self.purpose}"[:2000] if self.purpose else f"The request needs {tool_id}."

    def _iter_access_pieces(
        self, run: Any, requests: Any, principal: Any, person: Any, *, attempt: int = 0
    ) -> list[tuple[Any, Any, dict[str, Any]]]:
        """Build shared check/submit arguments for each unsubmitted access piece of ``run``."""

        from access_control.requests import is_setup_aborted_withdrawal, is_setup_superseded_withdrawal
        from custom_messages.records.tool_setup_runs import PIECE_ACCESS

        entries: list[tuple[Any, Any, dict[str, Any]]] = []
        for piece in run.pieces:
            if piece.kind != PIECE_ACCESS or piece.request_id is not None:
                continue
            piece_attempt = attempt
            while True:
                call_id = f"{self.tool_use_id}:access:{piece.tool_id}{self._attempt_suffix(piece_attempt)}"
                existing = requests.service.store.request_for_tool_use(
                    team_id=run.team_id,
                    agent_id=principal.agent_id,
                    task_id=run.task_id,
                    tool_use_id=call_id,
                )
                if existing is not None and (
                    is_setup_aborted_withdrawal(existing) or is_setup_superseded_withdrawal(existing)
                ):
                    piece_attempt += 1
                    continue
                break
            submit_kwargs = {
                "requester": principal,
                "person": person,
                "target": TargetRefV1(kind=TargetKind.TOOL, id=piece.tool_id),
                "level": AccessLevel(run.level),
                "reason": self._access_request_reason(piece.tool_id),
                "task_id": run.task_id,
                "tool_use_id": call_id,
                # A worker does the work: its tasks get the access from TeamLead.
                "hand_on": bool(run.worker_type),
            }
            entries.append((piece, existing, submit_kwargs))
        return entries

    @staticmethod
    def _is_stopping_request(request: Any) -> bool:
        return request is not None and request.status not in {
            AccessRequestStatus.WAITING,
            AccessRequestStatus.GRANTED,
        }

    @staticmethod
    def _track_waiting(
        tracked: list[tuple[Any, str, str]],
        requests: Any,
        agent_id: str,
        request: Any,
    ) -> None:
        if request is None or request.status is not AccessRequestStatus.WAITING:
            return
        if any(rid == request.request_id for _reqs, _aid, rid in tracked):
            return
        tracked.append((requests, agent_id, request.request_id))

    def _check_access_pieces(
        self,
        run: Any,
        *,
        attempt: int = 0,
        reused_waiting: list[tuple[Any, str, str]] | None = None,
    ) -> None:
        """Check every access piece up front so a refusal leaves no partial side effects."""

        from access_control.entities import PersonPrincipal
        from custom_agents.access_runtime import AuthorizationOff, runtime_access, runtime_requests, task_access
        from custom_messages.records.tool_setup_runs import PIECE_ACCESS

        if not any(item.kind == PIECE_ACCESS and item.request_id is None for item in run.pieces):
            return
        try:
            requests = runtime_requests(self.agent)
        except AuthorizationOff:
            return
        principal, _person, _task_id = task_access(self.agent, runtime_access(self.agent))
        person = PersonPrincipal(run.person_id, run.team_id, run.person_roles)
        entries = self._iter_access_pieces(run, requests, principal, person, attempt=attempt)
        if reused_waiting is not None:
            for _piece, existing, _kwargs in entries:
                self._track_waiting(reused_waiting, requests, principal.agent_id, existing)
        if any(self._is_stopping_request(existing) for _piece, existing, _kwargs in entries):
            return
        for _piece, existing, submit_kwargs in entries:
            if existing is not None:
                continue
            requests.check_submit(**submit_kwargs)

    @staticmethod
    def _step_access_approved(store: Any, step: Any) -> bool:
        from custom_messages.contracts.access_workflow_v2 import OPEN_STEP_STATES

        if (
            step.kind != "capability"
            or step.state not in OPEN_STEP_STATES
            or step.blocked_by_person
            or not step.request_ids
        ):
            return False
        linked = [store.get_request(rid) for rid in step.request_ids]
        has_grant = any(req is not None and req.status is AccessRequestStatus.GRANTED for req in linked)
        has_pending_or_denied = any(
            req is None or req.status in {AccessRequestStatus.WAITING, AccessRequestStatus.DENIED}
            for req in linked
        )
        return has_grant and not has_pending_or_denied

    def _complete_approved_workflow_access_steps(self, workflow_id: str) -> None:
        """Complete any open capability steps on ``workflow_id`` whose linked requests are already approved."""

        from custom_agents.access_workflows import workflow_service_for
        from custom_messages.records.tool_setup_runs import ACCESS_APPROVED_CODE
        from custom_messages.contracts.access_workflow_v2 import WorkflowProgressV2
        from storage.access_workflow_repository import WorkflowConflict

        service = workflow_service_for(self.agent)
        record = service.repository.get(workflow_id)
        if record is None or record.terminal:
            return
        store = service.access_store()
        for step in record.steps:
            if not self._step_access_approved(store, step):
                continue
            current = service.repository.get(workflow_id)
            if current is None or current.terminal:
                return
            try:
                service.trusted_progress(
                    current,
                    WorkflowProgressV2(step_id=step.step_id, state="complete", summary="Access approved."),
                    code=ACCESS_APPROVED_CODE,
                )
            except WorkflowConflict:
                continue

    def _complete_approved_own_workflow(
        self, *, team_id: str, person_id: str, task_id: str, run_id: str
    ) -> None:
        from custom_agents.access_workflows import workflow_service_for

        service = workflow_service_for(self.agent)
        for wf in service.repository.for_task(task_id=task_id, team_id=team_id):
            if wf.owner_person_id == person_id and self._own_workflow_attempt(wf, task_id, run_id) is not None:
                self._complete_approved_workflow_access_steps(wf.workflow_id)
                return

    def _advance_pending_access_steps(self, service: Any, workflow_id: str, run: Any) -> None:
        from custom_messages.records.tool_setup_runs import ACCESS_REQUESTED_CODE, PIECE_ACCESS
        from custom_messages.contracts.access_workflow_v2 import WorkflowPhase, WorkflowProgressV2, WorkflowStepState

        for step_id in dict.fromkeys(
            p.workflow_step_id for p in run.pieces if p.kind == PIECE_ACCESS and p.workflow_step_id
        ):
            current = service.repository.get(workflow_id)
            if current is None or current.terminal or current.phase is WorkflowPhase.FAILED:
                break
            step = current.step(step_id)
            if step is None or step.state is not WorkflowStepState.PENDING:
                continue
            service.trusted_progress(
                current,
                WorkflowProgressV2(step_id=step_id, state="running", summary="Asking for access."),
                code=ACCESS_REQUESTED_CODE,
            )

    def _resume_own_workflow(self, run: Any, workflow: Any) -> Any:
        """Resume an open workflow published by an earlier crashed attempt of this same tool call."""

        from custom_agents.access_workflows import workflow_service_for
        from custom_messages.records.tool_setup_runs import piece_step_id

        service = workflow_service_for(self.agent)
        updated_pieces = [
            piece.model_copy(update={"workflow_step_id": step.step_id})
            if piece.workflow_step_id is None and (step := workflow.step(piece_step_id(piece))) is not None
            else piece
            for piece in run.pieces
        ]
        run = run.model_copy(update={"workflow_id": workflow.workflow_id, "pieces": tuple(updated_pieces)})
        self._advance_pending_access_steps(service, workflow.workflow_id, run)
        return run

    def _existing_workflow(self, run: Any) -> Any | None:
        """An open workflow already tracking this task for the same person, if any."""

        from custom_agents.access_workflows import workflow_service_for

        service = workflow_service_for(self.agent)
        existing = [
            wf
            for wf in service.repository.for_task(task_id=run.task_id, team_id=run.team_id)
            if wf.owner_person_id == run.person_id
        ]
        return existing[0] if existing else None

    def _attach_existing_workflow(self, run: Any, workflow: Any, *, repository: Any) -> Any:
        """Attach ``run`` to an existing task workflow when pieces link or the run needs a workflow.

        After a custody move (``custody.moved`` ``reassigned``), the new team lead
        starts a fresh ``set_up_tools`` run with a new tool call id on the same
        task. Each ``PIECE_ACCESS`` piece is re-linked to its matching open
        unblocked ``capability`` step so ``complete_access_steps`` closes the step
        once the new request is approved, without touching manual ``work`` steps
        or denied steps. A single-piece run whose piece matches no step stays
        unattached, and attaching to an already-announced workflow marks
        ``workflow_announced=True`` so chat does not repeat the workflow notice.
        """

        from custom_agents.access_workflows import workflow_service_for
        from custom_messages.records.tool_setup_runs import (
            PIECE_ACCESS,
            needs_workflow,
            piece_step_id,
        )
        from custom_messages.contracts.access_workflow_v2 import OPEN_STEP_STATES

        service = workflow_service_for(self.agent)
        requested_level = AccessLevel(run.level)
        updated_pieces = []
        linked_any = False
        for piece in run.pieces:
            if piece.kind == PIECE_ACCESS and piece.workflow_step_id is None:
                step = workflow.step(piece_step_id(piece))
                if (
                    step is not None
                    and step.kind == "capability"
                    and step.state in OPEN_STEP_STATES
                    and not step.blocked_by_person
                    and any(
                        item.tool_id == piece.tool_id and item.level is requested_level
                        for item in step.tool_access
                    )
                    and service.denied_request_id(step) is None
                ):
                    piece = piece.model_copy(update={"workflow_step_id": step.step_id})
                    linked_any = True
            updated_pieces.append(piece)
        if not linked_any and not needs_workflow(run.pieces):
            return run
        earlier_runs, _unreadable = repository.for_task_partitioned(team_id=run.team_id, task_id=run.task_id)
        already_announced = (
            not workflow.idempotency_key.startswith(f"{run.task_id}:set_up_tools:")
            or any(
                item.run_id != run.run_id
                and item.workflow_id == workflow.workflow_id
                and item.workflow_announced
                for item in earlier_runs
            )
        )
        note = "This task already has a workflow; setup pages show on its steps that expect them."
        return run.model_copy(
            update={
                "workflow_id": workflow.workflow_id,
                "workflow_announced": already_announced or not needs_workflow(run.pieces),
                "pieces": tuple(updated_pieces),
                "notes": (*run.notes, note),
            }
        )

    def _publish(
        self, run: Any, names: dict[str, str], extra_steps: list[dict[str, Any]], *, attempt: int = 0
    ) -> tuple[Any, str | None]:
        """One access workflow for the run, plus its id when this call newly inserted it."""

        from custom_agents.access_runtime import verified_context_id
        from custom_agents.access_workflows import WorkflowRequester, workflow_service_for
        from custom_messages.records.tool_setup_runs import (
            ACCESS_REQUESTED_CODE,
            PIECE_ACCESS,
            workflow_proposal,
        )
        from custom_messages.contracts.access_workflow_v2 import (
            WorkflowProgressV2,
            WorkflowProposalV2,
            WorkflowStepState,
        )
        from custom_tools.runtime_context import active_task_context
        from storage.access_workflow_repository import WorkflowConflict

        service = workflow_service_for(self.agent)
        listed = ", ".join(names.get(tool_id, tool_id) for tool_id in run.tool_ids)
        proposal, run = workflow_proposal(
            run,
            names,
            title=f"Set up {listed}",
            goal=self.purpose or f"Set up {listed} for this request, then do the work.",
            target_agent_type=self.worker or run.agent_type,
            extra_steps=extra_steps,
        )
        _task, meta = active_task_context(self.agent)
        record, created = service.submit_with_status(
            WorkflowProposalV2.model_validate(proposal),
            requester=WorkflowRequester(
                agent_id=run.agent_id,
                agent_type=run.agent_type,
                team_id=run.team_id,
                person_id=run.person_id,
                context_id=verified_context_id(self.agent),
            ),
            task_id=run.task_id,
            idempotency_key=f"set_up_tools:{run.run_id}{self._attempt_suffix(attempt)}",
            catalog=self.catalog,
            conversation_id=getattr(meta, "conversation_id", None),
            correlation_id=getattr(meta, "msg_correlation_id", None),
        )
        if record.terminal:
            raise WorkflowConflict("The workflow for this tool setup call is already closed.")
        # Access steps run now, so the requests asked for next are shown on them.
        # On a replay after a crash, leave steps that already moved past pending untouched.
        try:
            for step_id in dict.fromkeys(p.workflow_step_id for p in run.pieces if p.kind == PIECE_ACCESS):
                current = service.repository.get(record.workflow_id) or record
                step = current.step(step_id)
                if step is None or step.state is not WorkflowStepState.PENDING:
                    record = current
                    continue
                record = service.trusted_progress(
                    current,
                    WorkflowProgressV2(step_id=step_id, state="running", summary="Asking for access."),
                    code=ACCESS_REQUESTED_CODE,
                )
        except Exception:
            if created:
                self._cancel_published_workflow(record.workflow_id, task_id=run.task_id)
            raise
        return run.model_copy(update={"workflow_id": record.workflow_id}), (record.workflow_id if created else None)

    def _cancel_published_workflow(self, workflow_id: str, *, task_id: str) -> None:
        """Close the workflow this call just published when a later step fails or is refused."""

        from custom_agents.access_workflows import workflow_service_for
        from custom_messages.records.tool_setup_runs import SETUP_ABORTED_CODE

        try:
            workflow_service_for(self.agent).cancel_aborted(
                workflow_id,
                summary="The tool setup call was refused.",
                code=SETUP_ABORTED_CODE,
            )
        except Exception:  # noqa: BLE001 - preserve the original refusal
            logger.warning(
                "Could not close the workflow published before set_up_tools failed. "
                "event=tool_setup_aborted_workflow_cancel_failed workflow_id=%s task_id=%s",
                workflow_id,
                task_id,
                exc_info=True,
            )

    @staticmethod
    def _piece_after_access_request(piece: Any, request: Any) -> Any:
        from custom_messages.records.tool_setup_runs import DENIED, DONE, FAILED, WAITING

        if request is None or request.status is AccessRequestStatus.GRANTED:
            return piece.model_copy(update={"status": DONE, "request_id": getattr(request, "request_id", None)})
        if request.status is AccessRequestStatus.WAITING:
            return piece.model_copy(update={"status": WAITING, "request_id": request.request_id})
        if request.status is AccessRequestStatus.DENIED:
            return piece.model_copy(update={"status": DENIED, "request_id": request.request_id})
        note = getattr(request, "apply_error", "") or ""
        return piece.model_copy(update={"status": FAILED, "request_id": request.request_id, "note": note})

    @staticmethod
    def _withdraw_submitted_requests(
        submitted: list[tuple[Any, str, str]], *, task_id: str
    ) -> None:
        from access_control.decisions import HandDownRefused
        from access_control.requests import SETUP_ABORTED_WITHDRAWAL_REASON

        for requests, agent_id, request_id in submitted:
            try:
                requests.withdraw(
                    request_id,
                    why=SETUP_ABORTED_WITHDRAWAL_REASON,
                    expected_requester_agent_id=agent_id,
                )
            except HandDownRefused:
                continue
            except Exception:  # noqa: BLE001 - preserve the original refusal
                logger.warning(
                    "Could not withdraw an access request created before set_up_tools failed. "
                    "event=tool_setup_partial_request_withdraw_failed task_id=%s request_id=%s",
                    task_id,
                    request_id,
                    exc_info=True,
                )

    def _record_stopped_replay_pieces(
        self,
        run: Any,
        requests: Any,
        agent_id: str,
        entries: list[tuple[Any, Any, dict[str, Any]]],
    ) -> Any:
        """Stop a replayed run when an earlier crashed attempt's request is already denied/stopped."""

        from custom_agents.access_workflows import workflow_service_for

        stale_waiting = [
            (requests, agent_id, existing.request_id)
            for _piece, existing, _kwargs in entries
            if existing is not None and existing.status is AccessRequestStatus.WAITING
        ]
        if stale_waiting:
            self._withdraw_submitted_requests(stale_waiting, task_id=run.task_id)
        wf_service = workflow_service_for(self.agent) if run.workflow_id else None
        for piece, existing, _kwargs in entries:
            if existing is None or existing.status is AccessRequestStatus.WAITING:
                continue
            if wf_service is not None and existing.status is AccessRequestStatus.DENIED:
                try:
                    wf_service.record_denial(run.workflow_id, existing.request_id)
                except Exception:  # noqa: BLE001 - workflow view records denial on next read
                    logger.warning(
                        "Could not record a denied request on the workflow during set_up_tools replay. "
                        "event=tool_setup_replay_denial_record_failed workflow_id=%s request_id=%s task_id=%s",
                        run.workflow_id,
                        existing.request_id,
                        run.task_id,
                        exc_info=True,
                    )
            run = run.with_piece(self._piece_after_access_request(piece, existing))
        return run

    def _ask_for_access(
        self,
        run: Any,
        *,
        attempt: int = 0,
        submitted_waiting: list[tuple[Any, str, str]] | None = None,
    ) -> tuple[Any, list[Any]]:
        """One access request per unsubmitted access piece; attached pieces reconcile without re-submitting."""

        from access_control.entities import PersonPrincipal
        from custom_agents.access_runtime import AuthorizationOff, runtime_access, runtime_requests, task_access
        from custom_agents.tool_setup_run_runtime import reconcile_setup_run
        from custom_tools.runtime_context import active_task_context

        try:
            requests = runtime_requests(self.agent)
        except AuthorizationOff:
            return run, []

        run, denied = reconcile_setup_run(
            self.agent,
            run,
            start_pending_access_steps=False,
            relink_access_requests=True,
            update_agent_id=True,
        )
        # With the request it works on (work_id), which task-only access is bound to.
        principal, _person, _task_id = task_access(self.agent, runtime_access(self.agent))
        person = PersonPrincipal(run.person_id, run.team_id, run.person_roles)
        _task, meta = active_task_context(self.agent)
        conversation_id = getattr(meta, "conversation_id", None)
        tracked = submitted_waiting if submitted_waiting is not None else []
        entries = self._iter_access_pieces(run, requests, principal, person, attempt=attempt)
        if any(self._is_stopping_request(existing) for _piece, existing, _kwargs in entries):
            for _piece, existing, _kwargs in entries:
                if existing is not None and existing.status is AccessRequestStatus.DENIED:
                    denied.append(existing)
            return self._record_stopped_replay_pieces(run, requests, principal.agent_id, entries), denied
        for piece, request, submit_kwargs in entries:
            if request is None:
                outcome = requests.submit(**submit_kwargs, conversation_id=conversation_id)
                request = outcome.request
                if not outcome.reused:
                    self._track_waiting(tracked, requests, principal.agent_id, request)
            else:
                self._track_waiting(tracked, requests, principal.agent_id, request)
            if request is not None and request.status is AccessRequestStatus.DENIED:
                denied.append(request)
            run = run.with_piece(self._piece_after_access_request(piece, request))
        return run, denied


def _team_lead() -> Any:
    agent = get_agent_ref()
    if agent is None:
        raise RuntimeError("No agent is running this tool.")
    if not bool(getattr(agent, "is_team_lead", False)):
        raise PermissionError("Only the team lead sets tools up; escalate to TeamArchitect with the tool ids.")
    return agent


def _level(level: str) -> str:
    return parse_tool_setup_level(level).value


def _wait(agent: Any, run: Any, tool_context: ToolContext) -> Any:
    """Pause the turn until trusted code ends the run (the answer is a wake-up; the run is re-read)."""

    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_messages.records.tool_setup_runs import TOOL_SETUP_RUN_KIND

    waiting = sum(1 for piece in run.pieces if piece.status in {"pending", "waiting"})
    tool_context.interrupt(
        TOOL_SETUP_RUN_KIND,
        reason={
            "kind": TOOL_SETUP_RUN_KIND,
            "run_id": run.run_id,
            "summary": f"Waiting for {waiting} setup step(s) for {', '.join(run.tool_ids)}.",
        },
    )
    return run_repository(agent).get(run.run_id) or run


def interrupt_setup_run_id(tool_context: Any) -> str | None:
    """Return the ``run_id`` already bound on a live Strands interrupt for this ``set_up_tools`` call, if any.

    When a crash-window retry reused an existing setup run whose ``run_id`` was
    derived from an earlier ``tool_use_id``, the resumed live Strands turn calls
    ``set_up_tools`` again with the retry's ``tool_use_id``. Reading the bound
    ``run_id`` from the Strands ``ToolContext`` interrupt state ensures the
    resumed call returns that run's outcome instead of planning a second setup
    run.
    """

    from custom_messages.records.tool_setup_runs import (
        TOOL_SETUP_RUN_KIND,
        TOOL_SETUP_RUN_RESPONSE_KIND,
    )

    def _run_id_from(mapping: Any, *, require_response_kind: bool = False) -> str | None:
        if not isinstance(mapping, Mapping):
            return None
        if require_response_kind and mapping.get("kind") != TOOL_SETUP_RUN_RESPONSE_KIND:
            return None
        raw = mapping.get("run_id")
        return str(raw).strip() if isinstance(raw, str) and raw.strip() else None

    interrupt_id_fn = getattr(tool_context, "_interrupt_id", None)
    if not callable(interrupt_id_fn):
        return None
    owner = getattr(tool_context, "agent", None)
    state = getattr(owner, "_interrupt_state", None) if owner is not None else None
    interrupts = getattr(state, "interrupts", None)
    if not isinstance(interrupts, Mapping):
        return None
    try:
        interrupt_id = interrupt_id_fn(TOOL_SETUP_RUN_KIND)
    except Exception as exc:  # noqa: BLE001 - log unexpected Strands tool_context mismatch
        logger.warning(
            "Could not compute Strands interrupt id for set_up_tools. "
            "event=tool_setup_interrupt_id_failed error_type=%s",
            type(exc).__name__,
            exc_info=exc,
        )
        return None
    interrupt_obj = interrupts.get(interrupt_id) if interrupt_id is not None else None
    if interrupt_obj is None:
        return None
    return _run_id_from(getattr(interrupt_obj, "response", None), require_response_kind=True) or _run_id_from(
        getattr(interrupt_obj, "reason", None)
    )


def _set_up(
    tool_ids: list[str], tool_context: ToolContext, *, agent_type: str, purpose: str, level: str,
    extra_steps: list[dict[str, Any]],
) -> dict[str, Any]:
    from custom_agents.access_runtime import task_person
    from custom_agents.tool_setup_run_runtime import outcome_for, run_repository
    from custom_messages.records.tool_setup_runs import RUN_WAITING, run_id_for

    agent = _team_lead()
    start = _Start(agent, tool_context, level=_level(level), worker=str(agent_type or "").strip(), purpose=str(purpose or "").strip())
    wanted = normalize_tool_setup_ids(tool_ids)
    person, task_id = task_person(agent, start.access)
    if person is None or not task_id:
        raise IdentityRejected("This task works for no person, so there is nobody to set tools up for.")
    # A resumed call finds the run it paused on (even when crash-window reuse kept an earlier run_id),
    # falling back to this tool call's deterministic run_id.
    repo = run_repository(agent)
    resumed_run_id = interrupt_setup_run_id(tool_context)
    run = repo.get(resumed_run_id) if resumed_run_id else None
    if run is not None and run.task_id != task_id:
        run = None
    if run is None:
        run = repo.get(run_id_for(person.team_id, task_id, start.tool_use_id))
    if run is None:
        started = start.run(start.catalog.setup_order(wanted), list(extra_steps or []))
        if isinstance(started, dict):
            return started
        run = started
    if run.status == RUN_WAITING:
        run = _wait(agent, run, tool_context)
    return outcome_for(agent, run)


@tool(context=True)
def set_up_tools(
    tool_ids: list[str],
    tool_context: ToolContext,
    agent_type: str = "",
    purpose: str = "",
    level: str = "read",
    extra_steps: list[dict[str, Any]] | None = None,
) -> str:
    """Set up the tools a request needs for the person you work for, then do the work.

    Call it immediately when a request needs a tool that acts with an account
    (GitHub, Google, X, linked web API tools, MCP servers with credentials)
    and your context does not list it as ready, or a call failed for a setup
    reason. Never ask the person whether to start: the approval cards and
    setup pages are where they agree. A question about what you can access
    counts as a request to set up and answer.

    tool_ids: catalog tool ids (find_tools lists them). agent_type: the worker
    you will delegate to, if any. purpose: the request in a few plain words,
    such as "check your GitHub for new repos". level: read (default), write
    or full. extra_steps: optional workflow steps of your own (the shape of
    submit_access_workflow steps), shown before the final work step.

    Trusted code asks for missing access, opens every sign-in, account link
    and team sign-in app page in the person's chat (in order where one needs
    another), shows one workflow page when there are two or more things to
    do, offers an expired page again up to three times, and pauses your task
    until everything is done or the person closes a page or denies a request.
    It returns per tool whether it is ready and what happened. status
    needs_administrator: tell the person the say lines and end the task.
    not_ready: tell them plainly what is not set up; never ask again for
    something they closed or denied.
    """

    from custom_agents.access_runtime import AuthorizationOff
    from storage.access_workflow_repository import WorkflowConflict

    try:
        return _json(
            _set_up(
                tool_ids, tool_context, agent_type=agent_type, purpose=purpose, level=level,
                extra_steps=list(extra_steps or []),
            )
        )
    except InterruptException:
        raise
    except (AuthorizationOff, IdentityRejected, PermissionError, RuntimeError, ValueError, WorkflowConflict) as exc:
        logger.warning("set_up_tools was refused. event=tool_setup_refused error=%s", exc)
        return _json({"status": STATUS_REFUSED, "reason": str(exc)})


PROVIDER = ToolProvider("tool_setup", (set_up_tools,))

__all__ = ["PROVIDER", "set_up_tools"]
