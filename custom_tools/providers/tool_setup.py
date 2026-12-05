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

Task custody moves: when a task moves to another agent while waiting on a
setup run, the old holder withdraws its ``WAITING`` access requests with
``CUSTODY_MOVE_WITHDRAWAL_REASON``. When the new holder calls ``set_up_tools``
again, ``WorkflowRequestWatcher`` swaps each replacement request onto the
existing open workflow step (or clears it when the access is already held),
and ``_transfer_workflow_steps`` carries eligible open, unblocked step links
onto the new run — both when the earlier run is still ``WAITING`` and when it
already transitioned to ``RUN_STOPPED`` solely because of a store-confirmed
custody-move withdrawal (runs stopped by a denial, a declined or failed setup
page, a person withdrawal, task end, or superseding never donate their
workflow or steps).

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
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestKind,
    AccessRequestStatus,
    TargetKind,
    TargetRefV1,
)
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


def _can_transfer_access_piece(
    piece: Any,
    prior_piece: Any,
    step_id: str,
    *,
    open_step_requests: dict[str, tuple[str, ...]] | None,
    replaceable_withdrawn_requests: frozenset[str],
) -> bool:
    """Whether an access piece may inherit ``step_id`` from ``prior_piece``."""

    from custom_agents.tool_setup_runs import DONE, WAITING

    if prior_piece.request_id is None:
        return True
    if piece.request_id == prior_piece.request_id:
        return True
    step_requests = open_step_requests.get(step_id, ()) if open_step_requests is not None else ()
    if piece.request_id is not None and piece.request_id in step_requests:
        return True
    return prior_piece.request_id in replaceable_withdrawn_requests and (
        (piece.status == DONE and piece.request_id is None)
        or (piece.status in {WAITING, DONE} and piece.request_id is not None)
    )


def _eligible_prior_piece(
    prior_piece: Any,
    blocked_steps: frozenset[str],
    open_step_requests: dict[str, tuple[str, ...]] | None,
) -> str | None:
    """Return ``prior_piece.workflow_step_id`` when eligible to transfer, else ``None``."""

    from custom_agents.tool_setup_runs import DECLINED, DENIED, FAILED, PIECE_ACCESS

    step_id = prior_piece.workflow_step_id
    if not step_id or step_id in blocked_steps or prior_piece.status in {DENIED, DECLINED}:
        return None
    if prior_piece.kind != PIECE_ACCESS and prior_piece.status == FAILED:
        return None
    if open_step_requests is not None and step_id not in open_step_requests:
        return None
    return step_id


def _matching_transfer_piece(
    active_run: Any,
    prior_piece: Any,
    step_id: str,
    *,
    open_step_requests: dict[str, tuple[str, ...]] | None,
    replaceable_withdrawn_requests: frozenset[str],
) -> Any | None:
    """Find the first unlinked piece on ``active_run`` eligible to inherit ``step_id``."""

    from custom_agents.tool_setup_runs import PIECE_ACCESS

    prior_key = (prior_piece.tool_id, prior_piece.kind, prior_piece.owner, prior_piece.step_id)
    for piece in active_run.pieces:
        if piece.workflow_step_id is not None:
            continue
        if (piece.tool_id, piece.kind, piece.owner, piece.step_id) != prior_key:
            continue
        if prior_piece.kind == PIECE_ACCESS and not _can_transfer_access_piece(
            piece,
            prior_piece,
            step_id,
            open_step_requests=open_step_requests,
            replaceable_withdrawn_requests=replaceable_withdrawn_requests,
        ):
            continue
        return piece
    return None


def _transfer_workflow_steps(
    active_run: Any,
    prior: Any,
    *,
    open_step_requests: dict[str, tuple[str, ...]] | None = None,
    replaceable_withdrawn_requests: frozenset[str] = frozenset(),
    reserved_step_ids: frozenset[str] = frozenset(),
) -> tuple[Any, set[str]]:
    """Carry eligible open, unblocked workflow step links from a prior run onto ``active_run``.

    Pure function over the two runs and pre-read snapshots:
    - ``open_step_requests``: ``step_id -> request_ids`` for open/pending,
      unblocked steps on the workflow record. When supplied, any closed,
      omitted, failed or person-blocked step is skipped.
    - ``replaceable_withdrawn_requests``: prior request ids confirmed in the
      access store as custody-move or superseded withdrawals matching the new
      access piece's ``SupersededAccessKey``.
    - ``reserved_step_ids``: step ids already owned by another live run.

    Never transfers from a prior piece whose request was denied or whose setup
    page was declined or failed.
    """

    already_linked = frozenset(piece.workflow_step_id for piece in active_run.pieces if piece.workflow_step_id)
    blocked_steps = reserved_step_ids | already_linked
    transferred: set[str] = set()
    for prior_piece in prior.pieces:
        step_id = _eligible_prior_piece(prior_piece, blocked_steps, open_step_requests)
        if step_id is None:
            continue
        piece = _matching_transfer_piece(
            active_run,
            prior_piece,
            step_id,
            open_step_requests=open_step_requests,
            replaceable_withdrawn_requests=replaceable_withdrawn_requests,
        )
        if piece is None:
            continue
        active_run = active_run.with_piece(piece.model_copy(update={"workflow_step_id": step_id}))
        transferred.add(step_id)
        blocked_steps = blocked_steps | {step_id}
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
            RUN_STOPPED,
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
            self._close_ready_prior_runs(person=person, task_id=str(context["task_id"]), tool_ids=tool_ids)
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
        stopped_runs = [item for item in stored_runs if item.status == RUN_STOPPED]
        reusable = self._find_reusable_run(
            waiting_runs, person=person, tool_ids=tool_ids, plan_pieces=plan.pieces
        )
        if reusable is not None:
            return self._reuse_run(
                repository,
                reusable,
                other_orphans=[item for item in waiting_runs if item.run_id != reusable.run_id],
                stopped_runs=stopped_runs,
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
            stopped_runs=stopped_runs,
        )

    def _reconcile_and_finish_run(
        self,
        repository: Any,
        run: Any,
        *,
        names: dict[str, str],
        extra_steps: list[dict[str, Any]],
        waiting_orphans: list[Any],
        stopped_runs: list[Any],
        prior_denied: list[Any] = (),
    ) -> Any:
        """Ensure workflow linkage, submit access requests, reconcile prior runs, and settle."""

        from custom_agents.tool_setup_run_runtime import complete_access_steps
        from custom_agents.tool_setup_runs import needs_workflow

        if not run.workflow_id:
            if needs_workflow(run.pieces):
                run = self._save_merged(repository, self._publish(run, names, extra_steps))
            else:
                prior_workflow = self._prior_open_workflow_id(waiting_orphans, list(stopped_runs))
                if prior_workflow:
                    run = self._save_merged(repository, run.model_copy(update={"workflow_id": prior_workflow}))
        run, ask_denied = self._ask_for_access(run)
        if waiting_orphans:
            run = self._supersede_orphaned_runs(repository, run, waiting_orphans)
        if stopped_runs and run.workflow_id:
            run = self._attach_stopped_workflow_steps(repository, run, list(stopped_runs))
        run, save_denied = self._save_settled(repository, run)
        self._finish_workflow_effects(run, [*prior_denied, *ask_denied, *save_denied])
        complete_access_steps(self.agent, run)
        return run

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
        stopped_runs: list[Any] = (),
    ) -> Any:
        from custom_agents.tool_setup_runs import ToolSetupRunV1, new_run_id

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
        run = self._reconcile_and_finish_run(
            repository,
            run,
            names=names,
            extra_steps=extra_steps,
            waiting_orphans=waiting_runs,
            stopped_runs=list(stopped_runs),
        )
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
        stopped_runs: list[Any] = (),
        person: Any,
        names: dict[str, str],
        extra_steps: list[dict[str, Any]],
    ) -> Any:
        """Reuse a matching orphaned run via shared reconciliation so links, decisions, and saves stay consistent."""

        from custom_agents.tool_setup_run_runtime import reconcile_setup_run

        run, denied = reconcile_setup_run(
            self.agent,
            run,
            start_pending_access_steps=True,
            relink_access_requests=True,
            update_agent_id=True,
            person_roles=tuple(person.roles),
        )
        run = self._reconcile_and_finish_run(
            repository,
            run,
            names=names,
            extra_steps=extra_steps,
            waiting_orphans=other_orphans,
            stopped_runs=list(stopped_runs),
            prior_denied=denied,
        )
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

    def _open_unblocked_step_requests(self, workflow_id: str | None) -> dict[str, tuple[str, ...]]:
        """Map open/pending unblocked step ids of ``workflow_id`` to their current request ids."""

        from custom_agents.access_workflows import workflow_service_for
        from custom_messages.contracts.access_workflow_v2 import OPEN_STEP_STATES, WorkflowStepState

        if not workflow_id:
            return {}
        record = workflow_service_for(self.agent).repository.get(workflow_id)
        if record is None or record.terminal:
            return {}
        eligible_states = OPEN_STEP_STATES | {WorkflowStepState.PENDING}
        return {
            step.step_id: tuple(step.request_ids)
            for step in record.steps
            if step.state in eligible_states and not step.blocked_by_person
        }

    def _replaceable_withdrawn_requests(self, active_run: Any, prior: Any) -> frozenset[str]:
        """Prior request ids confirmed in the access store as matching custody-move/superseded withdrawals."""

        from access_control.requests import SupersededAccessKey
        from custom_agents.access_runtime import AuthorizationOff, runtime_requests
        from custom_agents.tool_setup_runs import DONE, PIECE_ACCESS, WAITING

        needed_tools = {
            piece.tool_id
            for piece in active_run.pieces
            if piece.kind == PIECE_ACCESS
            and piece.status in {DONE, WAITING}
            and piece.workflow_step_id is None
        }
        if not needed_tools:
            return frozenset()
        try:
            store = runtime_requests(self.agent).service.store
        except AuthorizationOff:
            return frozenset()
        matched: set[str] = set()
        level = AccessLevel(active_run.level)
        hand_on = bool(active_run.worker_type)
        for prior_piece in prior.pieces:
            if (
                prior_piece.kind != PIECE_ACCESS
                or not prior_piece.request_id
                or prior_piece.tool_id not in needed_tools
            ):
                continue
            stored = store.get_request(prior_piece.request_id)
            if stored is None:
                continue
            key = SupersededAccessKey(
                team_id=active_run.team_id,
                task_id=active_run.task_id,
                person_id=active_run.person_id,
                requester_agent_type=active_run.agent_type,
                target=TargetRefV1(kind=TargetKind.TOOL, id=prior_piece.tool_id),
                level=level,
                hand_on=hand_on,
                kind=AccessRequestKind.ACCESS,
            )
            if key.matches_withdrawn(stored):
                matched.add(prior_piece.request_id)
        return frozenset(matched)

    def _live_waiting_step_ids(
        self, repository: Any, active_run: Any, *, exclude_run_ids: set[str]
    ) -> frozenset[str]:
        """Step ids currently owned by other live WAITING setup runs of the same task."""

        from custom_agents.tool_setup_runs import RUN_WAITING

        stored_runs, _ = repository.for_task_partitioned(
            team_id=active_run.team_id, task_id=active_run.task_id
        )
        return frozenset(
            piece.workflow_step_id
            for item in stored_runs
            if item.status == RUN_WAITING and item.run_id not in exclude_run_ids
            for piece in item.pieces
            if piece.workflow_step_id
        )

    def _eligible_stopped_prior(self, prior: Any) -> bool:
        """Whether a stopped prior run ended solely from a custody-move withdrawal and may donate open steps."""

        from access_control.requests import is_custody_move_withdrawal
        from custom_agents.access_runtime import AuthorizationOff, runtime_requests
        from custom_agents.tool_setup_runs import (
            DECLINED,
            DENIED,
            FAILED,
            PIECE_ACCESS,
            STOP_REASON_SUPERSEDED,
            STOP_REASON_TASK_ENDED,
        )

        if not prior.workflow_id or prior.stop_reason in {STOP_REASON_SUPERSEDED, STOP_REASON_TASK_ENDED}:
            return False
        if any(piece.status in {DENIED, DECLINED} for piece in prior.pieces):
            return False
        failed_pieces = [piece for piece in prior.pieces if piece.status == FAILED]
        if not failed_pieces or any(piece.kind != PIECE_ACCESS or not piece.request_id for piece in failed_pieces):
            return False
        try:
            store = runtime_requests(self.agent).service.store
        except AuthorizationOff:
            return False
        return all(is_custody_move_withdrawal(store.get_request(piece.request_id)) for piece in failed_pieces)

    def _prior_open_workflow_id(self, waiting_runs: list[Any], stopped_runs: list[Any]) -> str | None:
        """Inherit an open workflow from a waiting run or a custody-move stopped run (never a denied/closed one)."""

        from_waiting = next((item.workflow_id for item in reversed(waiting_runs) if item.workflow_id), None)
        if from_waiting:
            return from_waiting
        for prior in reversed(stopped_runs):
            if self._eligible_stopped_prior(prior) and self._open_unblocked_step_requests(prior.workflow_id):
                return prior.workflow_id
        return None

    def _close_ready_prior_runs(self, *, person: Any, task_id: str, tool_ids: list[str]) -> None:
        """Close open setup steps of orphaned waiting or custody-move stopped runs for tools now ready."""

        from custom_agents.tool_setup_run_runtime import reconcile_own_workflow, run_repository
        from custom_agents.tool_setup_runs import RUN_STOPPED, RUN_WAITING

        repository = run_repository(self.agent)
        stored_runs, _ = repository.for_task_partitioned(team_id=person.team_id, task_id=task_id)
        if not stored_runs:
            return
        ready_tools = set(tool_ids)
        waiting_runs = [
            reconcile_own_workflow(self.agent, item, start_pending_access_steps=False)
            for item in stored_runs
            if item.status == RUN_WAITING
        ]
        for orphan in waiting_runs:
            self._close_ready_waiting_orphan(repository, orphan, ready_tools)
        live_reserved = frozenset(
            piece.workflow_step_id
            for item in waiting_runs
            if item.status == RUN_WAITING
            for piece in item.pieces
            if piece.workflow_step_id and piece.tool_id not in ready_tools
        )
        for prior in stored_runs:
            if prior.status != RUN_STOPPED or not self._eligible_stopped_prior(prior):
                continue
            self._close_ready_stopped_prior(prior, ready_tools, reserved_step_ids=live_reserved)

    def _close_ready_waiting_orphan(self, repository: Any, orphan: Any, ready_tools: set[str]) -> None:
        open_steps = self._open_unblocked_step_requests(orphan.workflow_id)
        steps_to_omit = {
            piece.workflow_step_id
            for piece in orphan.pieces
            if piece.workflow_step_id and piece.tool_id in ready_tools and piece.workflow_step_id in open_steps
        }
        if steps_to_omit and orphan.workflow_id and not self._omit_superseded_steps(
            orphan.workflow_id, steps_to_omit, run_id=orphan.run_id
        ):
            return
        keep_ids = {
            piece.request_id for piece in orphan.pieces if piece.request_id and piece.tool_id not in ready_tools
        }
        self._withdraw_superseded_requests(orphan, keep_request_ids=keep_ids)
        if all(piece.tool_id in ready_tools for piece in orphan.pieces):
            self._mark_orphan_superseded(repository, orphan.run_id)

    def _close_ready_stopped_prior(
        self, prior: Any, ready_tools: set[str], *, reserved_step_ids: frozenset[str]
    ) -> None:
        open_steps = self._open_unblocked_step_requests(prior.workflow_id)
        steps_to_omit = {
            piece.workflow_step_id
            for piece in prior.pieces
            if piece.workflow_step_id
            and piece.tool_id in ready_tools
            and piece.workflow_step_id in open_steps
            and piece.workflow_step_id not in reserved_step_ids
        }
        if steps_to_omit and prior.workflow_id:
            self._omit_superseded_steps(prior.workflow_id, steps_to_omit, run_id=prior.run_id)
        keep_ids = {
            piece.request_id for piece in prior.pieces if piece.request_id and piece.tool_id not in ready_tools
        }
        self._withdraw_superseded_requests(prior, keep_request_ids=keep_ids)

    def _attach_stopped_workflow_steps(
        self, repository: Any, active_run: Any, stopped_runs: list[Any]
    ) -> Any:
        """Attach open, unblocked workflow steps from custody-move stopped prior runs and close leftover ones."""

        from custom_agents.tool_setup_run_runtime import reconcile_setup_run, start_pending_workflow_access_steps

        open_step_requests = self._open_unblocked_step_requests(active_run.workflow_id)
        if not open_step_requests:
            return active_run
        eligible_priors = [
            prior
            for prior in reversed(stopped_runs)
            if prior.workflow_id == active_run.workflow_id and self._eligible_stopped_prior(prior)
        ]
        if not eligible_priors:
            return active_run
        reserved = self._live_waiting_step_ids(repository, active_run, exclude_run_ids={active_run.run_id})
        transferred_all: set[str] = set()
        for prior in eligible_priors:
            replaceable = self._replaceable_withdrawn_requests(active_run, prior)
            active_run, transferred = _transfer_workflow_steps(
                active_run,
                prior,
                open_step_requests=open_step_requests,
                replaceable_withdrawn_requests=replaceable,
                reserved_step_ids=reserved,
            )
            transferred_all.update(transferred)
        if transferred_all:
            active_run = self._save_merged(repository, active_run)
            start_pending_workflow_access_steps(self.agent, active_run)
            active_run, _ = reconcile_setup_run(
                self.agent,
                active_run,
                start_pending_access_steps=False,
                relink_access_requests=True,
                update_agent_id=False,
            )
        self._close_stopped_prior_leftovers(
            active_run,
            eligible_priors,
            open_step_requests=open_step_requests,
            transferred_steps=transferred_all,
            reserved_step_ids=reserved,
        )
        return active_run

    def _close_stopped_prior_leftovers(
        self,
        active_run: Any,
        eligible_priors: list[Any],
        *,
        open_step_requests: dict[str, tuple[str, ...]],
        transferred_steps: set[str],
        reserved_step_ids: frozenset[str],
    ) -> None:
        """Omit remaining unheld open steps from custody-move stopped priors so do_the_work is never stalled."""

        active_step_ids = {piece.workflow_step_id for piece in active_run.pieces if piece.workflow_step_id}
        active_request_ids = {piece.request_id for piece in active_run.pieces if piece.request_id}
        protected_steps = transferred_steps | active_step_ids | reserved_step_ids
        for prior in eligible_priors:
            remaining_steps = {
                piece.workflow_step_id
                for piece in prior.pieces
                if piece.workflow_step_id
                and piece.workflow_step_id in open_step_requests
                and piece.workflow_step_id not in protected_steps
            }
            if remaining_steps:
                self._omit_superseded_steps(prior.workflow_id, remaining_steps, run_id=prior.run_id)
            self._withdraw_superseded_requests(prior, keep_request_ids=active_request_ids)

    def _supersede_one_orphan(
        self,
        repository: Any,
        active_run: Any,
        orphan: Any,
        active_request_ids: set[str],
        *,
        reserved_step_ids: frozenset[str] = frozenset(),
    ) -> Any:
        from custom_agents.tool_setup_run_runtime import reconcile_setup_run, start_pending_workflow_access_steps

        transferred_steps: set[str] = set()
        if orphan.workflow_id and active_run.workflow_id == orphan.workflow_id:
            open_step_requests = self._open_unblocked_step_requests(active_run.workflow_id)
            replaceable = self._replaceable_withdrawn_requests(active_run, orphan)
            active_run, transferred_steps = _transfer_workflow_steps(
                active_run,
                orphan,
                open_step_requests=open_step_requests,
                replaceable_withdrawn_requests=replaceable,
                reserved_step_ids=reserved_step_ids,
            )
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
        excluded = {active_run.run_id} | {orphan.run_id for orphan in orphaned_runs}
        reserved_step_ids = self._live_waiting_step_ids(repository, active_run, exclude_run_ids=excluded)
        for orphan in orphaned_runs:
            active_run = self._supersede_one_orphan(
                repository,
                active_run,
                orphan,
                active_request_ids,
                reserved_step_ids=reserved_step_ids,
            )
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
