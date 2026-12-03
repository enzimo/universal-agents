"""``set_up_tools``: TeamLead sets up the tools a request needs in one call (owner's decision 2026-09-28).

When a request needs a tool that acts with an account and TeamLead's context
does not list it as ready, TeamLead calls ``set_up_tools`` straight away,
never asking the person whether to start: the approval cards and setup pages
are where the person agrees. Trusted code does the whole routine:

1. checks each tool, and the tools its catalog ``setup`` data names as
   prerequisites (``custom_tools.tool_setup_check``);
2. plans the pieces (``custom_agents.tool_setup_runs``); a piece only an
   administrator can do, for a person who is not one, ends the call with a
   plain explanation before anything is asked;
3. publishes one access workflow when there are two or more pieces (or an
   external step the person marks done), with TeamLead's own extra steps and
   a final work step;
4. asks for TeamLead's missing access (``AccessRequests.submit``, one request
   per tool), stores the run, and pauses
   the task durably (``durable_wait_runtime``) without an in-process Strands
   interrupt. ``custom_agents.tool_setup_run_runtime`` then opens the setup
   pages, hands the worker its access, offers expired pages again, and resumes
   the task onto a fresh turn when everything is done or the person closed a
   page or denied a request;
5. when everything is already ready (or stopped before waiting), returns the
   compact per-tool result immediately; when waiting, returns
   ``status: "waiting"`` and the resumed turn receives the compact per-tool
   result in its continuation note.

Crash-window retry reuse and superseding: if the worker crashes after creating
a run or submitting access requests and before the task's durable wait blocker
is saved, the retried call reuses an existing ``WAITING`` run of the same task
when the planned pieces match (keeping its workflow, step links, and open
cards). If the retry asks for a different tool set or level, it reuses any
shared ``WAITING`` access requests through ``AccessRequests.submit`` and
supersedes the orphaned ``WAITING`` run in a crash-safe order: it moves
matching workflow step links onto the replacement run and saves it first,
closes leftover setup steps as superseded (``setup_superseded``), withdraws
unreferenced ``WAITING`` requests, and marks the orphaned run ``stopped``
(``STOP_REASON_SUPERSEDED``) last.

The person is always the one in the task's signed context. Only the team
lead holds the tool (``fn:tool_setup`` in ``team_lead_runtime``), because only
it may ask the person; specialists escalate to it. Nothing here grants access.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from typing import Any

from strands import tool
from strands.types.tools import ToolContext

from access_control.identity import IdentityRejected
from access_control.people import is_administrator
from custom_messages.contracts.access_v2 import AccessLevel, AccessRequestStatus, TargetKind, TargetRefV1
from custom_tools.provider_contract import ToolProvider
from custom_tools.runtime_context import (
    check_can_start_durable_wait,
    durable_wait_reservation,
    get_agent_ref,
    request_durable_wait,
)

logger = logging.getLogger(__name__)

STATUS_REFUSED = "refused"


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, default=str, sort_keys=True)


def _names(catalog: Any, tool_ids: list[str]) -> dict[str, str]:
    from custom_agents.tool_setup_runs import service_name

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

    from custom_agents.tool_setup_runs import PIECE_ACCESS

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
    """Start one tool setup run: check, plan, publish, ask, store (module docstring)."""

    def __init__(self, agent: Any, tool_context: ToolContext, *, level: str, worker: str, purpose: str) -> None:
        from custom_agents.access_runtime import runtime_access

        self.agent = agent
        self.access = runtime_access(agent)
        self.catalog = self.access.catalog
        self.tool_use_id = str(tool_context.tool_use.get("toolUseId") or "") or None
        self.level = level
        self.worker = worker
        self.purpose = purpose

    def run(self, tool_ids: list[str], extra_steps: list[dict[str, Any]]) -> Any:
        from custom_agents.tool_setup_run_runtime import (
            reconcile_own_workflow,
            run_repository,
        )
        from custom_agents.tool_setup_runs import (
            RUN_WAITING,
            TOOL_SETUP_RUN_KIND,
            plan_run,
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
        if not plan.pieces:
            return _ready_answer(reports, names, notes)

        check_can_start_durable_wait(
            TOOL_SETUP_RUN_KIND,
            cannot_pause_reason=(
                "This turn answers a question and cannot wait for tool setup. "
                "Say what is not set up in your answer; set it up from the task itself."
            ),
        )
        task_id = str(context["task_id"])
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
            if item.status == RUN_WAITING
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
        return self._create_new_run(
            repository,
            person=person,
            task_id=task_id,
            tool_ids=tool_ids,
            plan_pieces=plan.pieces,
            notes=notes,
            names=names,
            extra_steps=extra_steps,
            waiting_runs=waiting_runs,
        )

    def _create_new_run(
        self,
        repository: Any,
        *,
        person: Any,
        task_id: str,
        tool_ids: list[str],
        plan_pieces: list[Any],
        notes: list[str],
        names: dict[str, str],
        extra_steps: list[dict[str, Any]],
        waiting_runs: list[Any],
    ) -> Any:
        from custom_agents.tool_setup_run_runtime import complete_access_steps
        from custom_agents.tool_setup_runs import ToolSetupRunV1, needs_workflow, new_run_id

        run = ToolSetupRunV1(
            run_id=new_run_id(),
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
            pieces=tuple(plan_pieces),
            notes=tuple(notes),
        )
        run = repository.create(run)
        if needs_workflow(run.pieces):
            run = self._save_merged(repository, self._publish(run, names, extra_steps))
        else:
            prior_workflow = next((item.workflow_id for item in reversed(waiting_runs) if item.workflow_id), None)
            if prior_workflow:
                run = run.model_copy(update={"workflow_id": prior_workflow})
        run, denied = self._ask_for_access(run)
        if waiting_runs:
            run = self._supersede_orphaned_runs(repository, run, waiting_runs)
        run, more_denied = self._save_settled(repository, run)
        self._finish_workflow_effects(run, [*denied, *more_denied])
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
        from custom_agents.tool_setup_runs import settle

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
        from custom_agents.tool_setup_run_runtime import _record_denial

        if not run.workflow_id:
            return
        seen: set[str] = set()
        for req in denied_requests:
            if req.request_id in seen:
                continue
            seen.add(req.request_id)
            _record_denial(self.agent, run, req)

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
        from custom_agents.tool_setup_runs import needs_workflow

        run, denied = reconcile_setup_run(
            self.agent,
            run,
            start_pending_access_steps=True,
            relink_access_requests=True,
            update_agent_id=True,
            person_roles=tuple(person.roles),
        )
        if needs_workflow(run.pieces) and not run.workflow_id:
            run = self._save_merged(repository, self._publish(run, names, extra_steps))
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
        from custom_agents.tool_setup_runs import RUN_STOPPED, RUN_WAITING, STOP_REASON_SUPERSEDED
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
        marks each orphan ``RUN_STOPPED`` (``STOP_REASON_SUPERSEDED``) last. A
        crash or a failed step close leaves the orphan ``WAITING`` without
        withdrawing its requests, so the next retry reuses ``active_run`` and
        finishes cleanup without omitting active steps or stranding an open
        workflow step.
        """

        active_request_ids = {piece.request_id for piece in active_run.pieces if piece.request_id}
        for orphan in orphaned_runs:
            active_run = self._supersede_one_orphan(repository, active_run, orphan, active_request_ids)
        return active_run

    def _withdraw_superseded_requests(self, orphan: Any, *, keep_request_ids: set[str]) -> None:
        """Withdraw WAITING access requests belonging only to a superseded run."""

        from access_control.decisions import HandDownRefused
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
        for request_id in dict.fromkeys(unreferenced):
            stored = requests.service.store.get_request(request_id)
            if stored is None or stored.status is not AccessRequestStatus.WAITING:
                continue
            try:
                requests.withdraw(request_id, why="Superseded by a newer tool setup run.")
            except HandDownRefused:
                continue

    def _omit_superseded_steps(self, workflow_id: str, step_ids: Iterable[str], *, run_id: str) -> bool:
        """Close open workflow steps from a superseded run so the completion guard never stalls.

        Retries version conflicts up to ``SAVE_ATTEMPTS`` (re-reading the
        workflow each time). Returns ``True`` only when every listed step is
        closed or gone; returning ``False`` leaves the orphan ``WAITING`` so a
        later call finishes cleanup without withdrawing requests early.
        """

        from custom_agents.access_workflows import SAVE_ATTEMPTS, workflow_service_for
        from custom_agents.tool_setup_runs import SETUP_SUPERSEDED_CODE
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

    def _publish(self, run: Any, names: dict[str, str], extra_steps: list[dict[str, Any]]) -> Any:
        """One access workflow for the run (recognising this run's own workflow on crash recovery)."""

        from custom_agents.access_runtime import verified_context_id
        from custom_agents.access_workflows import WorkflowRequester, workflow_service_for
        from custom_agents.tool_setup_run_runtime import (
            reconcile_own_workflow,
            start_pending_workflow_access_steps,
        )
        from custom_agents.tool_setup_runs import workflow_idempotency_key, workflow_proposal
        from custom_messages.contracts.access_workflow_v2 import WorkflowProposalV2
        from custom_tools.runtime_context import active_task_context

        reconciled = reconcile_own_workflow(self.agent, run, start_pending_access_steps=True)
        if reconciled.workflow_id:
            return reconciled
        service = workflow_service_for(self.agent)
        existing = service.repository.for_task(task_id=run.task_id, team_id=run.team_id)
        if existing:
            note = "This task already has a workflow; setup pages show on its steps that expect them."
            return run.model_copy(update={"workflow_id": existing[0].workflow_id, "notes": (*run.notes, note)})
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
        record = service.submit(
            WorkflowProposalV2.model_validate(proposal),
            requester=WorkflowRequester(
                agent_id=run.agent_id,
                agent_type=run.agent_type,
                team_id=run.team_id,
                person_id=run.person_id,
                context_id=verified_context_id(self.agent),
            ),
            task_id=run.task_id,
            # Required unique key for this run's workflow record.
            idempotency_key=workflow_idempotency_key(run.run_id),
            catalog=self.catalog,
            conversation_id=getattr(meta, "conversation_id", None),
            correlation_id=getattr(meta, "msg_correlation_id", None),
            session_key=getattr(getattr(meta, "gateway_context", None), "session_key", None),
        )
        run = run.model_copy(update={"workflow_id": record.workflow_id})
        # Access steps run now, so the requests asked for next are shown on them.
        start_pending_workflow_access_steps(self.agent, run)
        return run

    def _ask_for_access(self, run: Any) -> tuple[Any, list[Any]]:
        """One access request per unsubmitted access piece; attached pieces reconcile without re-submitting."""

        from access_control.entities import PersonPrincipal
        from custom_agents.access_runtime import AuthorizationOff, runtime_access, runtime_requests, task_access
        from custom_agents.tool_setup_run_runtime import reconcile_setup_run
        from custom_agents.tool_setup_runs import DENIED, DONE, FAILED, PENDING, PIECE_ACCESS, WAITING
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
        for piece in [
            item
            for item in run.pieces
            if item.kind == PIECE_ACCESS and item.request_id is None and item.status == PENDING
        ]:
            request = requests.submit(
                requester=principal,
                person=person,
                target=TargetRefV1(kind=TargetKind.TOOL, id=piece.tool_id),
                level=AccessLevel(run.level),
                reason=f"To {self.purpose}"[:2000] if self.purpose else f"The request needs {piece.tool_id}.",
                task_id=run.task_id,
                conversation_id=getattr(meta, "conversation_id", None),
                tool_use_id=self.tool_use_id,
                # A worker does the work: its tasks get the access from TeamLead.
                hand_on=bool(run.worker_type),
            ).request
            if request is None or request.status is AccessRequestStatus.GRANTED:
                changed = piece.model_copy(update={"status": DONE, "request_id": getattr(request, "request_id", None)})
            elif request.status is AccessRequestStatus.WAITING:
                changed = piece.model_copy(update={"status": WAITING, "request_id": request.request_id})
            elif request.status is AccessRequestStatus.DENIED:
                changed = piece.model_copy(update={"status": DENIED, "request_id": request.request_id})
                denied.append(request)
            else:
                changed = piece.model_copy(update={"status": FAILED, "request_id": request.request_id})
            run = run.with_piece(changed)
        return run, denied


def _team_lead() -> Any:
    agent = get_agent_ref()
    if agent is None:
        raise RuntimeError("No agent is running this tool.")
    if not bool(getattr(agent, "is_team_lead", False)):
        raise PermissionError("Only the team lead sets tools up; escalate to TeamArchitect with the tool ids.")
    return agent


def _level(level: str) -> str:
    try:
        return AccessLevel(str(level or "read").strip().lower()).value
    except ValueError as exc:
        raise ValueError("level is read, write or full.") from exc


def _wait(run: Any, tool_context: ToolContext) -> dict[str, Any]:
    """Request a durable pause until trusted code ends the run."""

    from custom_agents.tool_setup_runs import TOOL_SETUP_RUN_KIND

    waiting = sum(1 for piece in run.pieces if piece.status in {"pending", "waiting"})
    summary = f"Waiting for {waiting} setup step(s) for {', '.join(run.tool_ids)}."
    tool_use_id = str(tool_context.tool_use.get("toolUseId") or "")
    request_durable_wait(
        kind=TOOL_SETUP_RUN_KIND,
        wait_id=run.run_id,
        reason={
            "kind": TOOL_SETUP_RUN_KIND,
            "run_id": run.run_id,
            "summary": summary,
        },
        tool_name="set_up_tools",
        tool_use_id=tool_use_id,
    )
    return {
        "status": "waiting",
        "run_id": run.run_id,
        **({"workflow_id": run.workflow_id} if run.workflow_id else {}),
        "tool_ids": list(run.tool_ids),
        "message": (
            f"{summary} The task is pausing and will continue automatically on a fresh turn "
            "with the setup result once every step finishes or stops."
        ),
    }


def _set_up(
    tool_ids: list[str], tool_context: ToolContext, *, agent_type: str, purpose: str, level: str,
    extra_steps: list[dict[str, Any]],
) -> dict[str, Any]:
    from custom_agents.access_runtime import task_person
    from custom_agents.tool_setup_run_runtime import outcome_for
    from custom_agents.tool_setup_runs import RUN_WAITING

    agent = _team_lead()
    start = _Start(agent, tool_context, level=_level(level), worker=str(agent_type or "").strip(), purpose=str(purpose or "").strip())
    wanted = list(dict.fromkeys(str(item or "").strip() for item in (tool_ids or []) if str(item or "").strip()))
    person, task_id = task_person(agent, start.access)
    if person is None or not task_id:
        raise IdentityRejected("This task works for no person, so there is nobody to set tools up for.")
    with durable_wait_reservation():
        started = start.run(start.catalog.setup_order(wanted), list(extra_steps or []))
        if isinstance(started, dict):
            return started
        run = started
        if run.status == RUN_WAITING:
            return _wait(run, tool_context)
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
    When waiting, this call returns status "waiting" and the task resumes on
    a fresh turn with the per-tool result. status needs_administrator: tell
    the person the say lines and end the task. not_ready: tell them plainly
    what is not set up; never ask again for something they closed or denied.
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
    except (AuthorizationOff, IdentityRejected, PermissionError, RuntimeError, ValueError, WorkflowConflict) as exc:
        logger.warning("set_up_tools was refused. event=tool_setup_refused error=%s", exc)
        return _json({"status": STATUS_REFUSED, "reason": str(exc)})


PROVIDER = ToolProvider("tool_setup", (set_up_tools,))

__all__ = ["PROVIDER", "set_up_tools"]
