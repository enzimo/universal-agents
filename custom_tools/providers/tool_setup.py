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
4. pre-checks every unsubmitted access piece for a denied covering step,
   asks for TeamLead's missing access (``AccessRequests.submit``, one request
   per tool, found again by the tool call's id), stores the run only after
   workflow publish/attach and access submission succeed (rolling back newly
   submitted requests and cancelling a newly published workflow on failure so
   refusals leave no waiting setup run, access request, or open workflow), and
   pauses the task with a local Strands interrupt. ``custom_agents.tool_setup_run_runtime``
   then opens the setup pages, hands the worker its access, offers expired
   pages again, and resumes the task when everything is done or the person
   closed a page or denied a request;
5. returns a compact per-tool result: ready or not, and what happened.

The person is always the one in the task's signed context. Only the team
lead holds the tool (``fn:tool_setup`` in ``team_lead_runtime``), because only
it may ask the person; specialists escalate to it. Nothing here grants access.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from strands import tool
from strands.interrupt import InterruptException
from strands.types.tools import ToolContext

from access_control.identity import IdentityRejected
from access_control.people import is_administrator
from custom_messages.contracts.access_v2 import AccessLevel, AccessRequestStatus, TargetKind, TargetRefV1
from custom_tools.provider_contract import ToolProvider
from custom_tools.runtime_context import get_agent_ref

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
        from custom_agents.tool_setup_run_runtime import complete_access_steps, run_repository
        from custom_agents.tool_setup_runs import ToolSetupRunV1, needs_workflow, plan_run, run_id_for, settle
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
        run = ToolSetupRunV1(
            run_id=run_id_for(person.team_id, str(context["task_id"]), self.tool_use_id),
            team_id=person.team_id,
            person_id=person.person_id,
            person_roles=tuple(person.roles),
            task_id=str(context["task_id"]),
            agent_id=str(self.agent.id),
            agent_type=str(self.agent.named_agent_type),
            tool_ids=tuple(tool_ids),
            level=self.level,
            worker_type=self.worker,
            purpose=self.purpose,
            pieces=tuple(plan.pieces),
            notes=tuple(notes),
        )
        repository = run_repository(self.agent)
        # Validate every access piece before publishing a workflow or submitting any
        # request so a refused call leaves no waiting request, workflow, or setup run.
        self._check_access_pieces(run)
        existing_workflow = self._existing_workflow(run)
        own_workflow_key = f"{run.task_id}:set_up_tools:{run.run_id}"
        published_workflow_id: str | None = None
        if (
            existing_workflow is not None
            and existing_workflow.idempotency_key == own_workflow_key
            and needs_workflow(run.pieces)
        ):
            # Replaying the same tool call after a crash between workflow publish and run
            # persistence re-runs _publish so every piece (not only access) regains its step link.
            run = self._publish(run, names, extra_steps)
            published_workflow_id = run.workflow_id
        elif existing_workflow is not None:
            run = self._attach_existing_workflow(run, existing_workflow, repository=repository)
        elif needs_workflow(run.pieces):
            run = self._publish(run, names, extra_steps)
            published_workflow_id = run.workflow_id
        submitted_waiting: list[tuple[Any, str, str]] = []
        try:
            run = settle(self._ask_for_access(run, submitted_waiting=submitted_waiting))
            # Persist the setup run only after workflow attach/publish and access submission
            # succeed so no refusal leaves a waiting setup run behind.
            run = repository.create(run)
        except Exception:
            self._withdraw_submitted_requests(submitted_waiting, task_id=run.task_id)
            if published_workflow_id is not None:
                self._cancel_published_workflow(published_workflow_id, task_id=run.task_id)
            raise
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

    def _access_request_reason(self, tool_id: str) -> str:
        return f"To {self.purpose}"[:2000] if self.purpose else f"The request needs {tool_id}."

    def _iter_access_pieces(
        self, run: Any, requests: Any, principal: Any, person: Any
    ) -> list[tuple[Any, Any, dict[str, Any]]]:
        """Build shared check/submit arguments for each unsubmitted access piece of ``run``."""

        from custom_agents.tool_setup_runs import PIECE_ACCESS

        entries: list[tuple[Any, Any, dict[str, Any]]] = []
        for piece in run.pieces:
            if piece.kind != PIECE_ACCESS or piece.request_id is not None:
                continue
            call_id = f"{self.tool_use_id}:access:{piece.tool_id}"
            existing = requests.service.store.request_for_tool_use(
                team_id=run.team_id,
                agent_id=principal.agent_id,
                task_id=run.task_id,
                tool_use_id=call_id,
            )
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

    def _check_access_pieces(self, run: Any) -> None:
        """Check every access piece up front so a refusal leaves no partial side effects."""

        from access_control.entities import PersonPrincipal
        from custom_agents.access_runtime import AuthorizationOff, runtime_access, runtime_requests, task_access
        from custom_agents.tool_setup_runs import PIECE_ACCESS

        if not any(item.kind == PIECE_ACCESS and item.request_id is None for item in run.pieces):
            return
        try:
            requests = runtime_requests(self.agent)
        except AuthorizationOff:
            return
        principal, _person, _task_id = task_access(self.agent, runtime_access(self.agent))
        person = PersonPrincipal(run.person_id, run.team_id, run.person_roles)
        for _piece, existing, submit_kwargs in self._iter_access_pieces(run, requests, principal, person):
            if existing is not None:
                continue
            requests.check_submit(**submit_kwargs)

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
        from custom_agents.tool_setup_runs import PIECE_ACCESS, needs_workflow, piece_step_id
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
        earlier_runs = repository.for_task(team_id=run.team_id, task_id=run.task_id)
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

    def _publish(self, run: Any, names: dict[str, str], extra_steps: list[dict[str, Any]]) -> Any:
        """One access workflow for the run."""

        from custom_agents.access_runtime import verified_context_id
        from custom_agents.access_workflows import WorkflowRequester, workflow_service_for
        from custom_agents.tool_setup_runs import ACCESS_REQUESTED_CODE, PIECE_ACCESS, workflow_proposal
        from custom_messages.contracts.access_workflow_v2 import (
            WorkflowProgressV2,
            WorkflowProposalV2,
            WorkflowStepState,
        )
        from custom_tools.runtime_context import active_task_context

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
            idempotency_key=f"set_up_tools:{run.run_id}",
            catalog=self.catalog,
            conversation_id=getattr(meta, "conversation_id", None),
            correlation_id=getattr(meta, "msg_correlation_id", None),
        )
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
            self._cancel_published_workflow(record.workflow_id, task_id=run.task_id)
            raise
        return run.model_copy(update={"workflow_id": record.workflow_id})

    def _cancel_published_workflow(self, workflow_id: str, *, task_id: str) -> None:
        """Close the workflow this call just published when a later step fails or is refused."""

        from custom_agents.access_workflows import workflow_service_for
        from custom_agents.tool_setup_runs import SETUP_ABORTED_CODE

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
        from custom_agents.tool_setup_runs import DENIED, DONE, WAITING

        if request is None or request.status is AccessRequestStatus.GRANTED:
            return piece.model_copy(update={"status": DONE, "request_id": getattr(request, "request_id", None)})
        if request.status is AccessRequestStatus.WAITING:
            return piece.model_copy(update={"status": WAITING, "request_id": request.request_id})
        return piece.model_copy(update={"status": DENIED, "request_id": request.request_id})

    @staticmethod
    def _withdraw_submitted_requests(
        submitted: list[tuple[Any, str, str]], *, task_id: str
    ) -> None:
        from access_control.requests import HandDownRefused

        for requests, agent_id, request_id in submitted:
            try:
                requests.withdraw(
                    request_id,
                    why="The tool setup call was refused before it could start.",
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

    def _ask_for_access(
        self, run: Any, *, submitted_waiting: list[tuple[Any, str, str]] | None = None
    ) -> Any:
        """One access request per tool TeamLead lacks, found again by the call's id."""

        from access_control.entities import PersonPrincipal
        from custom_agents.access_runtime import AuthorizationOff, runtime_access, runtime_requests, task_access
        from custom_tools.runtime_context import active_task_context

        try:
            requests = runtime_requests(self.agent)
        except AuthorizationOff:
            return run

        # With the request it works on (work_id), which task-only access is bound to.
        principal, _person, _task_id = task_access(self.agent, runtime_access(self.agent))
        person = PersonPrincipal(run.person_id, run.team_id, run.person_roles)
        _task, meta = active_task_context(self.agent)
        conversation_id = getattr(meta, "conversation_id", None)
        tracked = submitted_waiting if submitted_waiting is not None else []
        for piece, request, submit_kwargs in self._iter_access_pieces(run, requests, principal, person):
            if request is None:
                request = requests.submit(**submit_kwargs, conversation_id=conversation_id).request
            if request is not None and request.status is AccessRequestStatus.WAITING:
                tracked.append((requests, principal.agent_id, request.request_id))
            run = run.with_piece(self._piece_after_access_request(piece, request))
        return run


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


def _wait(agent: Any, run: Any, tool_context: ToolContext) -> Any:
    """Pause the turn until trusted code ends the run (the answer is a wake-up; the run is re-read)."""

    from custom_agents.tool_setup_run_runtime import run_repository
    from custom_agents.tool_setup_runs import TOOL_SETUP_RUN_KIND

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


def _set_up(
    tool_ids: list[str], tool_context: ToolContext, *, agent_type: str, purpose: str, level: str,
    extra_steps: list[dict[str, Any]],
) -> dict[str, Any]:
    from custom_agents.access_runtime import task_person
    from custom_agents.tool_setup_run_runtime import outcome_for, run_repository
    from custom_agents.tool_setup_runs import RUN_WAITING, run_id_for

    agent = _team_lead()
    start = _Start(agent, tool_context, level=_level(level), worker=str(agent_type or "").strip(), purpose=str(purpose or "").strip())
    wanted = list(dict.fromkeys(str(item or "").strip() for item in (tool_ids or []) if str(item or "").strip()))
    person, task_id = task_person(agent, start.access)
    if person is None or not task_id:
        raise IdentityRejected("This task works for no person, so there is nobody to set tools up for.")
    # A resumed call finds the run it started by the tool call's id.
    run = run_repository(agent).get(run_id_for(person.team_id, task_id, start.tool_use_id))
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
