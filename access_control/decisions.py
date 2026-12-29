"""The access decision service: one answer for every enforcement point.

For one operation (a catalog resolution: tool, operation, level) it:

1. collects the grants valid *now* for the agent's subjects (the agent, its
   type, its role, its team): active, unexpired, uses left, bound to this task
   when task-bound, and every grant up the parent chain valid too (ancestors
   are batch-loaded via ``AccessRepository.get_many`` in at most 8 BFS rounds
   per ``valid_grants`` or ``plan_grants`` call; grant stores must implement
   ``get_many``, with intentionally no fallback to per-id ``get``);
2. links one Cedar template per valid grant and asks for ``use.<level>`` on the
   operation (the agent side);
3. asks the same for the person the task works for (the person side, decision
   D6), so an agent never exceeds its person; a personal-login tool counts as
   the person's own there;
4. consumes one-time grants that justified either side (agent and person),
   immediately before the effect; a use taken for one tool call is bound to
   that call (``operation_id``), so when Strands runs a paused call again as it
   resumes and the call is decided again, it keeps its use and takes no second
   one, while every other call finds the grant used up;
5. records the decision and returns a reason with a next step.

Any evaluation error denies. Hand-downs follow the plan's rules (section 5.2):
Cedar proves the grantor holds delegable access covering the target, and
trusted code checks that the child only narrows a covering parent, trying every
covering parent.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Literal

from access_catalog.catalog import ToolCatalog
from access_control.cedar import AccessEvaluationError, CedarAccessClient
from access_control.folders import (
    FOLDER_ROOT_USERS,
    FolderGrantOnFileError,
    FolderIdError,
    FolderRoots,
    PathSpellingError,
    PathSpellingUnverifiableError,
    check_folder_id_spelling,
    check_folder_target,
    covers,
    folder_chain,
    folder_owner,
    grantable_folder_id,
    paths_inside,
)
from access_control.grant_entries import GrantPlan, entry_key, plan_grants
from ua_kernel.person_roles import is_administrator
from access_control.standard_grants import is_standard_grant, standard_grants
from access_control.stale_blocks import decided_grant
from access_control.entities import (
    BLOCK_POLICY_PREFIX,
    FILE_BLOCK_POLICY_PREFIX,
    agent_role_resolver,
    AgentPrincipal,
    PersonPrincipal,
    agent_entities,
    folder_entities,
    grant_links,
    person_entities,
    target_entities,
    target_uid,
    uid,
)
from ua_kernel.agent_constants import AGENT_ROLE_SYSTEM, AGENT_ROLE_TEAM_LEAD, AGENT_ROLE_WORKER
from custom_messages.contracts.access_v2 import (
    LIFETIME_RANK,
    TASK_BOUND_LIFETIMES,
    AccessDecisionV1,
    AccessLevel,
    AccessRequestV1,
    AccountMode,
    ClassificationSource,
    DelegationMode,
    GrantKind,
    GrantLifetime,
    GrantStatus,
    GrantV1,
    OperationResolutionV1,
    OwnerScope,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from id_generation import new_id
from storage.access_repository import (
    AccessRepository,
    AccessStoreConflict,
    ChangeClaimConflict,
    GrantUseScope,
    HeldUseMatch,
)

logger = logging.getLogger(__name__)

# Stands in for the owner of a person's own tool when no person is known, so
# the owner policy never matches it (no User has this id).
PERSON_OWNED_BY_NOBODY = "person-owned:nobody"

# The tool id recorded on file and folder decisions (the catalog's file tools).
FILES_TOOL_ID = "fn:files"
# Shared reason code for access refusals across the broker and access helpers.
REASON_ACCESS_DENIED = "access_denied"
# Running code outside any sandbox (decision D9): the code sandbox launcher
# (custom_agents.code_access) and jobs on a host-execution profile
# (access_control.execution_authorization) decide this operation at full.
UNCONFINED_EXECUTION_TOOL_ID = "code:unconfined"
UNCONFINED_EXECUTION_OPERATION = "run"
# Ids of the per-decision copies of what people shared with the task's person.
SHARED_GRANT_PREFIX = "shared-"
_GRANT_POLICY_PREFIXES = ("grant:", "deleg:", "cred:")
_MAX_PARENT_GRANT_DEPTH = 8
_FAR_FUTURE = datetime.max.replace(tzinfo=timezone.utc)
_TARGET_NARROWNESS: dict[TargetKind, int] = {
    TargetKind.OPERATION: 0,
    TargetKind.FILE: 1,
    TargetKind.FOLDER: 2,
    TargetKind.TOOL: 2,
    TargetKind.TOOL_SET: 3,
}
_GrantPriority = tuple[int, int, int, int, int, datetime, datetime, str]


@dataclass(frozen=True)
class OperationCheck:
    """One operation access check inside a multi-check ``decide_all`` call."""

    resolution: OperationResolutionV1
    hand_on_for_task: bool = False
    broker_claimable: bool = False


@dataclass(frozen=True)
class FolderCheck:
    """One file or folder access check inside a multi-check ``decide_all`` call."""

    target_id: str
    is_file: bool
    level: AccessLevel
    hand_on_for_task: bool = False


@dataclass(frozen=True)
class PlannedFolderChecks:
    """Normalized ``FolderCheck`` items for valid paths plus the first local path-policy/syntax failure."""

    checks: tuple[FolderCheck, ...] = ()
    invalid_reason: str | None = None
    invalid_reason_code: str | None = None


class MissingEvaluatedGrantsError(RuntimeError):
    """Cedar matched grant ids that were missing from the evaluated grant list."""

    def __init__(self, missing_grant_ids: tuple[str, ...]) -> None:
        super().__init__(
            "Evaluated grant list is missing determining grant ids: "
            + (", ".join(missing_grant_ids) or "<none>")
        )
        self.missing_grant_ids = missing_grant_ids


class AccessDenied(PermissionError):
    """An access check denied the operation; ``decision`` says why."""

    def __init__(self, decision: AccessDecisionV1) -> None:
        super().__init__(decision.reason)
        self.decision = decision


# How a hand-down treats the disk (``AccessService.hand_down``): "always" checks
# the folder target, "never" skips it (in-memory previews), and "pending_only"
# is for a requester that cannot read the folder holding the target
# (``AccessRequests.submit``): no reply may then depend on the disk, so only a
# hand-down that waits for approval is made (its target is checked when it is
# approved) and one that would be active at once is refused, sending the
# request to a person.
HandDownDiskCheck = Literal["always", "pending_only", "never"]


class HandDownRefused(PermissionError):
    """A grant could not be created or handed down; the message says why."""


class FolderTargetRefused(HandDownRefused):
    """A folder or file target failed a confirmed on-disk rule (file-path grant or exact-spelling mismatch).

    Distinct from plain ``HandDownRefused`` (authority refusals and checks that
    could not run: ``PathSpellingUnverifiableError``, including
    ``FolderTargetUnverifiableError`` for a folder that cannot be opened) so apply-time refusal
    closes a request as refused only when the target itself is confirmed invalid.
    """


class HandDownBlockedInside(HandDownRefused):
    """A folder was not handed on because its grantor is blocked from a path inside it.

    Raised by ``_refuse_folder_with_block_inside``. Agents get it as a plain
    refusal; a person's approval that keeps a worker's folder request for the
    team lead catches it and gives the worker this task's access on the
    person's own authority (``AccessRequests._give_specs``).
    """

    def __init__(self, message: str, *, blocked_paths: tuple[str, ...], block_ids: tuple[str, ...]) -> None:
        super().__init__(message)
        self.blocked_paths = blocked_paths
        self.block_ids = block_ids


@dataclass(frozen=True)
class _SideResult:
    allowed: bool
    grant_ids: tuple[str, ...]
    blocking: tuple[str, ...]
    error: str = ""
    policy_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class _SideRequirement:
    """One allowed side (agent or person) that must consume (or verify held) one of ``grant_priorities`` one-time grants."""

    grant_priorities: tuple[tuple[str, _GrantPriority], ...]


@dataclass(frozen=True)
class _EvaluatedDecision:
    decision: AccessDecisionV1
    to_consume: tuple[str, ...] = ()
    side_requirements: tuple[_SideRequirement, ...] = ()
    has_active_one_time_folder_grant: bool = False
    broker_claimable: bool = False


@dataclass(frozen=True)
class _FolderVerdict:
    """Result of evaluating folder access across the agent and person sides without recording or consuming."""

    allowed: bool
    chain: list[str]
    folder_id: str
    other_person: bool
    missing_person: bool = False
    agent_result: _SideResult | None = None
    agent_grants: list[GrantV1] = field(default_factory=list)
    person_result: _SideResult | None = None
    person_grants: list[GrantV1] = field(default_factory=list)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _empty_held_ids() -> frozenset[str]:
    return frozenset()


@dataclass
class AccessService:
    """Decides, creates hand-downs, and revokes, for one team."""

    store: AccessRepository
    catalog: ToolCatalog
    cedar: CedarAccessClient
    team_id: str
    clock: Callable[[], datetime] = field(default=_now)
    # The role an agent type holds (team_lead or worker); callers pass the
    # configured lead type through entities.agent_role_resolver.
    agent_role_of: Callable[[str], str] = field(default_factory=lambda: agent_role_resolver("TeamArchitect"))
    # The team lead's agent type: the one holder of lasting access for a
    # person, and where workers' task access comes from (hand_on_for_task).
    lead_agent_type: str = "TeamArchitect"
    # Live folder roots for on-disk spelling and file-path grant checks.
    folder_roots: Callable[[], FolderRoots] | None = None

    def current_folder_roots(self) -> FolderRoots | None:
        """Current folder roots for this instance, or None when unconfigured."""

        return self.folder_roots() if self.folder_roots is not None else None

    def check_folder_target(self, target: TargetRefV1, *, for_block: bool = False) -> None:
        """Raise ``FolderTargetRefused`` on confirmed target defects or ``HandDownRefused`` when unverifiable.

        Called only after authority checks pass (no existence or spelling oracle
        for unauthorized callers). ``TargetKind.FILE`` (single-file shares) and
        blocks (``for_block=True``) check exact on-disk spelling only;
        ``TargetKind.FOLDER`` access grants also refuse existing file paths.
        """

        if target.kind not in {TargetKind.FOLDER, TargetKind.FILE}:
            return
        roots = self.current_folder_roots()
        if roots is None:
            logger.warning(
                "Skipping folder target disk check because AccessService has no folder_roots configured. "
                "event=folder_target_check_skipped target_kind=%s target=%s for_block=%s",
                target.kind.value,
                target.id,
                for_block,
            )
            return
        try:
            if for_block or target.kind is TargetKind.FILE:
                check_folder_id_spelling(roots, target.id)
            else:
                check_folder_target(roots, target.id, for_block=False)
        except PathSpellingUnverifiableError as exc:
            raise HandDownRefused(str(exc)) from exc
        except (PathSpellingError, FolderGrantOnFileError, FolderIdError) as exc:
            raise FolderTargetRefused(str(exc)) from exc

    def folder_target_refusal(self, target: TargetRefV1, *, for_block: bool = False) -> str | None:
        """Why a folder or file target fails on-disk spelling or file-path grant rules, or None."""

        try:
            self.check_folder_target(target, for_block=for_block)
        except HandDownRefused as exc:
            return str(exc)
        return None

    # -- validity -----------------------------------------------------------------

    def _load_parent_grants(self, seeds: Sequence[GrantV1]) -> dict[str, GrantV1]:
        """Batch-load ancestor grants up to ``_MAX_PARENT_GRANT_DEPTH`` hops via BFS ``get_many``.

        Stores passed to ``AccessService`` must implement ``get_many``; there is
        deliberately no fallback to per-id ``get`` so N+1 parent queries cannot return.
        """
        cache: dict[str, GrantV1] = {grant.grant_id: grant for grant in seeds}
        frontier: list[str] = [
            grant.parent_grant_id
            for grant in seeds
            if grant.parent_grant_id is not None and grant.parent_grant_id not in cache
        ]
        for _ in range(_MAX_PARENT_GRANT_DEPTH):
            unique_frontier = list(dict.fromkeys(frontier))
            if not unique_frontier:
                break
            fetched = self.store.get_many(unique_frontier)
            cache.update(fetched)
            frontier = [
                parent.parent_grant_id
                for parent in fetched.values()
                if parent.parent_grant_id is not None and parent.parent_grant_id not in cache
            ]
        return cache

    def _valid(
        self,
        grant: GrantV1,
        *,
        now: datetime,
        task_id: str | None,
        person_id: str | None,
        parent_cache: Mapping[str, GrantV1],
        agent_type: str | None = None,
        include_one_time: bool = True,
        depth: int = 0,
        operation_id: str | None = None,
        held_match: HeldUseMatch | None = None,
    ) -> bool:
        if depth > _MAX_PARENT_GRANT_DEPTH or grant.status is not GrantStatus.ACTIVE:
            return False
        # Decision D13: a grant for one person's work is valid only while the
        # task works for that person.
        if grant.for_person_id is not None and grant.for_person_id != person_id:
            return False
        # A person_lacks_access one-time grant belongs to the requesting agent
        # type's call, so another agent in the same request cannot spend it.
        if grant.for_agent_type is not None and grant.for_agent_type != agent_type:
            return False
        if not include_one_time and grant.uses_remaining is not None:
            return False
        if grant.expires_at_utc is not None and now >= grant.expires_at_utc:
            return False
        if grant.lifetime in {GrantLifetime.TASK, GrantLifetime.ONE_TIME} and grant.task_id != task_id:
            return False
        if (
            grant.uses_remaining is not None
            and grant.uses_remaining <= 0
            and not self._use_held(
                grant,
                operation_id,
                held_match=held_match,
            )
        ):
            return False
        if grant.parent_grant_id is None:
            return True
        if depth >= _MAX_PARENT_GRANT_DEPTH:
            return False
        parent = parent_cache.get(grant.parent_grant_id)
        if parent is None:
            return False
        # A task-bound child of a parent without a task keeps the child's task.
        # A parent is never one-time (one-time grants are never delegable), so
        # the call's uses do not apply to it.
        return self._valid(
            parent,
            now=now,
            task_id=parent.task_id or task_id,
            person_id=person_id,
            parent_cache=parent_cache,
            agent_type=agent_type,
            include_one_time=include_one_time,
            depth=depth + 1,
        )

    def _use_held(
        self,
        grant: GrantV1,
        operation_id: str | None,
        *,
        held_match: HeldUseMatch | None = None,
    ) -> bool:
        """Whether this tool call already took a matching use of the grant (``AccessRepository.consume``)."""

        return operation_id is not None and self.store.use_held(
            grant.grant_id,
            operation_id,
            held_match=held_match,
        )

    def valid_grants(
        self,
        subjects: Iterable[SubjectRefV1],
        *,
        task_id: str | None,
        person_id: str | None = None,
        agent_type: str | None = None,
        include_one_time: bool = True,
        now: datetime | None = None,
        operation_id: str | None = None,
        held_match: HeldUseMatch | None = None,
    ) -> list[GrantV1]:
        """Grants valid now for the subjects, on a task working for ``person_id``.

        For an agent, ``person_id`` is the person its task works for (None for
        work for nobody): grants for another person's work are left out
        (decision D13). A person's own grants never name a person to work for;
        when ``agent_type`` is given, a person's one-time grant bound to a
        requesting agent type counts only for that agent type.
        Agents' grants come from ``agent_grants``, which also applies where
        an agent's access comes from ("access follows the work").
        ``operation_id`` (one tool call, see ``decide``) keeps a used-up grant
        valid for the call that took its use. Set ``include_one_time=False``
        to exclude limited-use grants (blocks are always kept).
        """

        moment = now or self.clock()
        wanted = list(subjects)
        standard = [grant for grant in standard_grants(self.team_id) if grant.subject in wanted]
        candidates = self.store.for_subjects(self.team_id, wanted)
        parent_cache = self._load_parent_grants(candidates)
        return standard + [
            grant
            for grant in candidates
            if self._valid(
                grant,
                now=moment,
                task_id=task_id,
                person_id=person_id,
                agent_type=agent_type,
                include_one_time=include_one_time,
                operation_id=operation_id,
                held_match=held_match,
                parent_cache=parent_cache,
            )
        ]

    def _principal_grants(
        self,
        principal: AgentPrincipal | PersonPrincipal,
        *,
        task_id: str | None,
        person_id: str | None,
        agent_type: str | None = None,
        include_one_time: bool = True,
        operation_id: str | None = None,
        held_match: HeldUseMatch | None = None,
    ) -> list[GrantV1]:
        """Valid grants of an agent (on work for ``person_id``) or of a person."""

        if isinstance(principal, AgentPrincipal):
            return self.agent_grants(
                principal,
                task_id=task_id,
                person_id=person_id,
                include_one_time=include_one_time,
                operation_id=operation_id,
                held_match=held_match,
            )
        return self.valid_grants(
            principal.subjects(),
            task_id=task_id,
            agent_type=agent_type,
            include_one_time=include_one_time,
            operation_id=operation_id,
            held_match=held_match,
        )

    def agent_grants(
        self,
        agent: AgentPrincipal,
        *,
        task_id: str | None,
        person_id: str | None,
        include_one_time: bool = True,
        now: datetime | None = None,
        operation_id: str | None = None,
        held_match: HeldUseMatch | None = None,
    ) -> list[GrantV1]:
        """The grants an agent's current work counts ("access follows the work", owner's decision 2026-09-30).

        An agent's access is its role's standard access, the team's defaults
        (access given for everyone's work) and what its current task was given,
        plus the lasting access of whom it works for: the team lead's lasting
        access for a person counts in all the team lead's work for that person
        (the person gave it to the team lead, also for its scheduled runs); in
        a scheduled job's run the schedule's access counts as well (the agent
        is in the schedule only then). Lasting access for one person's work
        never counts for a worker: a worker inherits what the team lead hands
        on to its task (``hand_on_for_task``), or, in a job run, the
        schedule's access. Blocks always count. ``operation_id`` as in
        ``valid_grants``.
        """

        lead = agent.role == AGENT_ROLE_TEAM_LEAD
        return [
            grant
            for grant in self.valid_grants(
                agent.subjects(),
                task_id=task_id,
                person_id=person_id,
                include_one_time=include_one_time,
                now=now,
                operation_id=operation_id,
                held_match=held_match,
            )
            if lead or not _lasting_consent(grant)
        ]

    def _shared_grants_for_agent(self, agent: AgentPrincipal, person_grants: list[GrantV1]) -> list[GrantV1]:
        agent_subject = SubjectRefV1(kind=SubjectKind.AGENT, id=agent.agent_id)
        return [
            grant.model_copy(update={"grant_id": f"{SHARED_GRANT_PREFIX}{grant.grant_id}", "subject": agent_subject})
            for grant in person_grants
            if grant.kind is GrantKind.ACCESS
            and grant.target.kind in {TargetKind.FOLDER, TargetKind.FILE}
            and grant.target.id.split("/", 1)[0] == FOLDER_ROOT_USERS
        ]

    def shared_with(
        self,
        agent: AgentPrincipal,
        person: PersonPrincipal | None,
        task_id: str | None,
        *,
        operation_id: str | None = None,
        held_match: HeldUseMatch | None = None,
    ) -> list[GrantV1]:
        """What people shared with the task's person, as grants for the agent (decision D15).

        An agent may use the folder of the person its task works for
        (``std:task-person-folder``); in the same way it may use what other
        people shared with that person, at the shared level. These copies live
        for one decision only; blocks on the agent still apply to them.
        """

        if person is None:
            return []
        return self._shared_grants_for_agent(
            agent,
            self.valid_grants(
                person.subjects(),
                task_id=task_id,
                agent_type=agent.agent_type,
                operation_id=operation_id,
                held_match=held_match,
            ),
        )

    # -- evaluation -------------------------------------------------------------

    def _evaluate(
        self,
        *,
        principal: dict[str, str],
        principal_entities: list[dict[str, Any]],
        grants: list[GrantV1],
        action: str,
        resource: dict[str, str],
        resource_entities: list[dict[str, Any]],
        task_id: str | None,
        context_person: str | None = None,
    ) -> _SideResult:
        # A block on an operation the catalog no longer has blocks its whole
        # tool (access_control.stale_blocks), so a rename never lifts it.
        links = [link for grant in grants for link in grant_links(decided_grant(self.catalog, grant))]
        entities = _merge_entities(principal_entities + resource_entities)
        context: dict[str, Any] = {"taskId": task_id} if task_id else {}
        if context_person:
            # Who the task works for, from its signed context (std:task-person-folder).
            context["person"] = {"__entity": uid("User", context_person)}
        try:
            decision = self.cedar.decide(
                links=links,
                entities=entities,
                principal=principal,
                action=action,
                resource=resource,
                context=context,
            )
        except AccessEvaluationError as exc:
            logger.error("Access evaluation failed; denying. event=access_evaluation_failed error=%s", exc)
            return _SideResult(False, (), (), error=str(exc))
        policy_ids = _normalize_policy_ids(decision.determining_policy_ids)
        grant_ids = tuple(
            item.split(":", 1)[1] for item in policy_ids if item.startswith(_GRANT_POLICY_PREFIXES)
        )
        blocking = tuple(
            item
            for item in policy_ids
            if not decision.allowed
            and (item.startswith(BLOCK_POLICY_PREFIX) or item.startswith(("guard:", "std:team")))
        )
        if decision.errors:
            logger.error(
                "Access evaluation reported errors; denying. event=access_evaluation_errors errors=%s",
                "; ".join(decision.errors)[:500],
            )
        return _SideResult(
            decision.allowed, grant_ids, blocking, error="; ".join(decision.errors), policy_ids=policy_ids
        )

    def _agent_side(
        self,
        agent: AgentPrincipal,
        resolution: OperationResolutionV1,
        task_id: str | None,
        person_id: str | None,
        operation_id: str | None = None,
        *,
        include_one_time: bool = True,
        held_match: HeldUseMatch | None = None,
    ) -> tuple[_SideResult, list[GrantV1]]:
        grants = self._principal_grants(
            agent,
            task_id=task_id,
            person_id=person_id,
            include_one_time=include_one_time,
            operation_id=operation_id,
            held_match=held_match,
        )
        resource, entities = target_entities(
            self.catalog, self.team_id, resolution, owner=self.person_owner(resolution.tool_id, person_id)
        )
        result = self._evaluate(
            principal=agent.uid(),
            principal_entities=agent_entities(agent),
            grants=grants,
            action=f"use.{resolution.level.value}",
            resource=resource,
            resource_entities=entities,
            task_id=task_id,
        )
        return result, grants

    def _person_side(
        self,
        person: PersonPrincipal,
        resolution: OperationResolutionV1,
        task_id: str | None,
        operation_id: str | None = None,
        *,
        agent_type: str | None = None,
        include_one_time: bool = True,
        held_match: HeldUseMatch | None = None,
    ) -> tuple[_SideResult, list[GrantV1]]:
        grants = self.valid_grants(
            person.subjects(),
            task_id=task_id,
            agent_type=agent_type,
            include_one_time=include_one_time,
            operation_id=operation_id,
            held_match=held_match,
        )
        tool = self.catalog.tools.get(resolution.tool_id)
        personal = tool is not None and tool.account is AccountMode.PERSONAL_LOGIN
        owner = person.person_id if personal else self.person_owner(resolution.tool_id, person.person_id)
        resource, entities = target_entities(self.catalog, self.team_id, resolution, owner=owner)
        result = self._evaluate(
            principal=person.uid(),
            principal_entities=person_entities(person),
            grants=grants,
            action=f"use.{resolution.level.value}",
            resource=resource,
            resource_entities=entities,
            task_id=task_id,
        )
        return result, grants

    def _evaluate_operation(
        self,
        *,
        agent: AgentPrincipal | None,
        person: PersonPrincipal | None,
        resolution: OperationResolutionV1,
        task_id: str | None,
        hand_on_for_task: bool = False,
        include_one_time: bool = True,
        operation_id: str | None = None,
        held_ids_loader: Callable[[], frozenset[str]] = _empty_held_ids,
        held_match: HeldUseMatch | None = None,
    ) -> _EvaluatedDecision:
        """Evaluate one operation on both sides without consuming grants or recording yet."""

        tool = self.catalog.tools.get(resolution.tool_id)
        tool_name = tool.display_name if tool is not None else resolution.tool_id
        base = {"tool_id": resolution.tool_id, "operation": resolution.operation, "level": resolution.level}
        if tool is None:
            return _EvaluatedDecision(
                AccessDecisionV1(
                    allowed=False,
                    **base,
                    reason=f"{resolution.tool_id} is not in the tool catalog, so nobody can be given access to it.",
                    next_step="Ask TeamLead to propose a tool definition for it.",
                )
            )
        # Work with no person runs only for built-in system agents, on the agent
        # side alone (their fixed duties); anything else needs an accountable person.
        system_work = person is None and agent is not None and agent.role == AGENT_ROLE_SYSTEM
        if person is None and not system_work:
            return _EvaluatedDecision(
                AccessDecisionV1(
                    allowed=False,
                    **base,
                    reason="This task works for no person, so no access can be checked against one.",
                    next_step="Run it for a person; only built-in system agents work without one.",
                )
            )
        agent_result: _SideResult | None = None
        agent_grants: list[GrantV1] = []
        if agent is not None:
            agent_result, agent_grants = self._agent_side(
                agent,
                resolution,
                task_id,
                _person_id(person),
                operation_id,
                include_one_time=include_one_time,
                held_match=held_match,
            )
            if (
                hand_on_for_task
                and not agent_result.allowed
                and not agent_result.blocking
                and self.hand_on_for_task(
                    agent, person, TargetRefV1(kind=TargetKind.TOOL, id=resolution.tool_id), resolution.level, task_id
                )
                is not None
            ):
                agent_result, agent_grants = self._agent_side(
                    agent,
                    resolution,
                    task_id,
                    _person_id(person),
                    operation_id,
                    include_one_time=include_one_time,
                    held_match=held_match,
                )
            if not agent_result.allowed:
                blocked = _blocks(agent_result.blocking)
                return _EvaluatedDecision(
                    AccessDecisionV1(
                        allowed=False,
                        **base,
                        reason=(
                            f"{agent.agent_type} needs {resolution.level.value} access to {tool_name} "
                            f"for {resolution.operation}."
                            + (" It is blocked." if agent_result.blocking else "")
                            + (" The access check could not run." if agent_result.error else "")
                        ),
                        next_step=(
                            # A grant never overrides a block, so asking again cannot help.
                            f"A block stops {agent.agent_type} from using {tool_name}; asking for access "
                            "will not change that. Tell the person you work for; only a person can "
                            "remove the block."
                            if blocked
                            else f"Call request_access with tool_id={resolution.tool_id!r} and "
                            f"level={resolution.level.value!r}, saying why you need it; TeamLead or a "
                            f"person who can give {resolution.level.value} access to {tool_name} decides."
                        ),
                        blocking_policy_ids=agent_result.blocking,
                    )
                )
        person_result: _SideResult | None = None
        person_grants: list[GrantV1] = []
        if person is not None:
            person_result, person_grants = self._person_side(
                person,
                resolution,
                task_id,
                operation_id,
                agent_type=agent.agent_type if agent is not None else None,
                include_one_time=include_one_time,
                held_match=held_match,
            )
            if not person_result.allowed:
                person_blocked = bool(_blocks(person_result.blocking))
                return _EvaluatedDecision(
                    AccessDecisionV1(
                        allowed=False,
                        **base,
                        reason=(
                            f"The person this task works for is blocked from {tool_name}, and agents never "
                            "exceed their person."
                            if person_blocked
                            else f"The person this task works for does not have {resolution.level.value} access to "
                            f"{tool_name}, and agents never exceed their person."
                        ),
                        next_step=(
                            f"Ask a team administrator to remove the block on {tool_name} for them."
                            if person_blocked
                            else f"Ask a team administrator to give them {resolution.level.value} access to {tool_name}."
                        ),
                        agent_grant_ids=agent_result.grant_ids if agent_result else (),
                        blocking_policy_ids=person_result.blocking,
                    )
                )
        return _build_allowed_evaluation(
            base,
            agent_result,
            agent_grants,
            person_result,
            person_grants,
            held_ids_loader=held_ids_loader,
        )

    @staticmethod
    def _already_used_decision(decision: AccessDecisionV1, exc: AccessStoreConflict) -> AccessDecisionV1:
        return AccessDecisionV1(
            allowed=False,
            tool_id=decision.tool_id,
            operation=decision.operation,
            level=decision.level,
            folder_id=decision.folder_id,
            reason=f"The one-time access for this was already used ({exc}).",
            next_step="Ask again for access.",
        )

    def _record_allowed(
        self,
        evaluated: tuple[_EvaluatedDecision, ...],
        *,
        consume: bool,
        agent: AgentPrincipal | None,
        person: PersonPrincipal | None,
        task_id: str | None,
    ) -> tuple[AccessDecisionV1, ...]:
        recorded: list[AccessDecisionV1] = []
        for item in evaluated:
            decision = (
                item.decision.model_copy(update={"consumed_grant_ids": item.to_consume})
                if consume and item.to_consume
                else item.decision
            )
            recorded.append(self._finish(decision, agent, person, task_id))
        return tuple(recorded)

    @staticmethod
    def _conflict_item(
        minimized: tuple[_EvaluatedDecision, ...], grant_id: str | None
    ) -> _EvaluatedDecision:
        if grant_id:
            matched = next((item for item in minimized if grant_id in item.to_consume), None)
            if matched is not None:
                return matched
        return next((item for item in minimized if item.to_consume), minimized[0])

    @staticmethod
    def _log_kept_uses(kept: tuple[str, ...], operation_id: str | None) -> None:
        for grant_id in kept:
            logger.info(
                "A tool call decided again keeps the one-time use it took. event=one_time_use_kept "
                "grant_id=%s operation_id=%s",
                grant_id,
                operation_id,
            )

    def _use_scope(
        self,
        *,
        agent: AgentPrincipal | None,
        person: PersonPrincipal | None,
        task_id: str | None,
        tool_id: str | None = None,
        operation: str | None = None,
    ) -> GrantUseScope:
        return GrantUseScope(
            team_id=self.team_id,
            agent_id=agent.agent_id if agent is not None else None,
            task_id=task_id,
            person_id=person.person_id if person is not None else None,
            tool_id=tool_id,
            operation=operation,
        )

    def _build_use_scopes(
        self,
        minimized: tuple[_EvaluatedDecision, ...],
        *,
        agent: AgentPrincipal | None,
        person: PersonPrincipal | None,
        task_id: str | None,
    ) -> dict[str, GrantUseScope]:
        use_scopes: dict[str, GrantUseScope] = {}
        # When one grant (for example a tool_set grant) covers both the
        # hook's fn:* check and a predicted broker-claimable backing
        # check in one decide_all batch, record the backing check's
        # (tool_id, operation) so the broker claims that row once.
        ordered_items = sorted(minimized, key=lambda item: not item.broker_claimable)
        for item in ordered_items:
            for grant_id in item.to_consume:
                if grant_id not in use_scopes:
                    use_scopes[grant_id] = self._use_scope(
                        agent=agent,
                        person=person,
                        task_id=task_id,
                        tool_id=item.decision.tool_id,
                        operation=item.decision.operation,
                    )
        return use_scopes

    def _commit_evaluated_with_claim(
        self,
        evaluated: tuple[_EvaluatedDecision, ...],
        *,
        agent: AgentPrincipal | None,
        person: PersonPrincipal | None,
        task_id: str | None,
        consume: bool,
        operation_id: str | None = None,
        held_ids_loader: Callable[[], frozenset[str]] = _empty_held_ids,
        before_consume: Callable[[frozenset[str]], AccessDecisionV1 | None] | None = None,
        held_match: HeldUseMatch | None = None,
        claim_request_id: str | None = None,
    ) -> tuple[tuple[AccessDecisionV1, ...], AccessRequestV1 | None]:
        """Consume (or verify held) selected one-time grants and optionally claim an approved change in one write.

        When a concurrent call wins a non-held one-time grant between Cedar
        evaluation and ``store.consume_all`` / ``store.consume_and_claim_change``,
        exclude that grant and re-cover from the remaining candidate grants
        already matched by Cedar before refusing. A ``ChangeClaimConflict``
        always rolls back without retrying and raises ``HandDownRefused`` so
        no one-time grant is spent on an already-claimed or unapproved change.
        """

        denied_item = next((item for item in evaluated if not item.decision.allowed), None)
        if denied_item is not None:
            return (self._finish(denied_item.decision, agent, person, task_id),), None
        current = evaluated
        excluded: set[str] = set()
        while True:
            minimized = _minimize_batch_consumption(current, held_ids_loader) if consume else current
            to_consume = (
                tuple(dict.fromkeys(grant_id for item in minimized for grant_id in item.to_consume))
                if consume
                else ()
            )
            if not to_consume and claim_request_id is None:
                return (
                    self._record_allowed(
                        minimized, consume=consume, agent=agent, person=person, task_id=task_id
                    ),
                    None,
                )
            held = held_ids_loader()
            if to_consume and before_consume is not None:
                pending = frozenset(grant_id for grant_id in to_consume if grant_id not in held)
                refusal = before_consume(pending)
                if refusal is not None:
                    # If before_consume rejected one specific candidate grant (e.g. C02 action_digest
                    # or custody_token mismatch on an earlier one-time grant), try remaining Cedar
                    # candidates before refusing so a stale one-time grant cannot shadow a fresh one.
                    rejected_ids = [
                        gid for gid in refusal.blocking_policy_ids if gid in pending and gid not in excluded
                    ]
                    if rejected_ids:
                        fallback_current: Any = current
                        for bad_id in rejected_ids:
                            excluded.add(bad_id)
                            if fallback_current is not None:
                                fallback_current = _drop_grant_candidate(fallback_current, bad_id)
                        if fallback_current is not None:
                            current = fallback_current
                            continue
                    return (self._finish(refusal, agent, person, task_id),), None
            use_scopes = (
                self._build_use_scopes(minimized, agent=agent, person=person, task_id=task_id)
                if operation_id is not None and to_consume
                else None
            )
            claimed: AccessRequestV1 | None = None
            try:
                if claim_request_id is not None:
                    claimed, _newly_consumed, kept = self.store.consume_and_claim_change(
                        to_consume,
                        claim_request_id,
                        at=self.clock(),
                        operation_id=operation_id,
                        use_scopes=use_scopes,
                        held_match=held_match,
                    )
                else:
                    _newly_consumed, kept = self.store.consume_all(
                        to_consume,
                        at=self.clock(),
                        operation_id=operation_id,
                        use_scopes=use_scopes,
                        held_match=held_match,
                    )
            except ChangeClaimConflict as exc:
                raise HandDownRefused(str(exc)) from exc
            except AccessStoreConflict as exc:
                lost_id = exc.grant_id
                if lost_id and lost_id not in held and lost_id not in excluded:
                    excluded.add(lost_id)
                    fallback = _drop_grant_candidate(current, lost_id)
                    if fallback is not None:
                        current = fallback
                        continue
                refusal = self._already_used_decision(
                    self._conflict_item(minimized, lost_id).decision, exc
                )
                return (self._finish(refusal, agent, person, task_id),), None
            self._log_kept_uses(kept, operation_id)
            return (
                self._record_allowed(
                    minimized, consume=consume, agent=agent, person=person, task_id=task_id
                ),
                claimed,
            )

    def _commit_evaluated(
        self,
        evaluated: tuple[_EvaluatedDecision, ...],
        *,
        agent: AgentPrincipal | None,
        person: PersonPrincipal | None,
        task_id: str | None,
        consume: bool,
        operation_id: str | None = None,
        held_ids_loader: Callable[[], frozenset[str]] = _empty_held_ids,
        before_consume: Callable[[frozenset[str]], AccessDecisionV1 | None] | None = None,
        held_match: HeldUseMatch | None = None,
    ) -> tuple[AccessDecisionV1, ...]:
        decisions, _claimed = self._commit_evaluated_with_claim(
            evaluated,
            agent=agent,
            person=person,
            task_id=task_id,
            consume=consume,
            operation_id=operation_id,
            held_ids_loader=held_ids_loader,
            before_consume=before_consume,
            held_match=held_match,
        )
        return decisions

    def _held_ids_loader(
        self,
        operation_id: str | None,
        *,
        held_match: HeldUseMatch | None = None,
    ) -> Callable[[], frozenset[str]]:
        """Return a lazy per-call loader for grant ids already held by ``operation_id``."""

        if operation_id is None:
            return _empty_held_ids
        cached: list[frozenset[str]] = []

        def _load() -> frozenset[str]:
            if not cached:
                cached.append(
                    self.store.held_grant_ids(
                        operation_id,
                        held_match=held_match,
                    )
                )
            return cached[0]

        return _load

    def _evaluate_check(
        self,
        *,
        agent: AgentPrincipal | None,
        person: PersonPrincipal | None,
        check: OperationCheck | FolderCheck,
        task_id: str | None,
        operation_id: str | None,
        held_ids_loader: Callable[[], frozenset[str]],
        held_match: HeldUseMatch | None = None,
    ) -> _EvaluatedDecision:
        if isinstance(check, FolderCheck):
            return self._evaluate_folder_check(
                agent=agent,
                person=person,
                check=check,
                task_id=task_id,
                operation_id=operation_id,
                held_ids_loader=held_ids_loader,
                held_match=held_match,
            )
        evaluated = self._evaluate_operation(
            agent=agent,
            person=person,
            resolution=check.resolution,
            task_id=task_id,
            hand_on_for_task=check.hand_on_for_task,
            operation_id=operation_id,
            held_ids_loader=held_ids_loader,
            held_match=held_match,
        )
        if check.broker_claimable and evaluated.decision.allowed:
            return replace(evaluated, broker_claimable=True)
        return evaluated

    def _evaluate_checks(
        self,
        checks: Sequence[OperationCheck | FolderCheck],
        *,
        agent: AgentPrincipal | None,
        person: PersonPrincipal | None,
        task_id: str | None,
        operation_id: str | None,
        held_ids_loader: Callable[[], frozenset[str]],
        evaluated: list[_EvaluatedDecision],
        held_match: HeldUseMatch | None = None,
    ) -> _EvaluatedDecision | None:
        for check in checks:
            item = self._evaluate_check(
                agent=agent,
                person=person,
                check=check,
                task_id=task_id,
                operation_id=operation_id,
                held_ids_loader=held_ids_loader,
                held_match=held_match,
            )
            evaluated.append(item)
            if not item.decision.allowed:
                return item
        return None

    def decide(
        self,
        *,
        agent: AgentPrincipal | None,
        person: PersonPrincipal | None,
        resolution: OperationResolutionV1,
        task_id: str | None,
        consume: bool = True,
        hand_on_for_task: bool = False,
        include_one_time: bool = True,
        operation_id: str | None = None,
        claim_broker_use: bool = False,
        allowed_source_operations: Iterable[str] | None = None,
        before_consume: Callable[[frozenset[str]], AccessDecisionV1 | None] | None = None,
    ) -> AccessDecisionV1:
        """Decide one operation for an agent working for a person (or a person alone).

        ``hand_on_for_task`` (the decision points for agents' calls): when a
        worker lacks access its task needs and the team lead may hand it on
        for this person's work, trusted code adds it to the worker's task and
        decides again (``hand_on_for_task``), with no extra turn for the agent.

        ``operation_id`` names the one tool call decided
        (``custom_agents.access_runtime.call_operation_id``). A one-time use
        it takes is bound to it (and to the agent, task, person, tool, and
        operation), so a decision of the same call again (a paused call that
        Strands runs again as it resumes, an in-tool check after the hook, or
        a broker-backed call carrying the hook's id) counts the grant whose
        use it holds and takes no second use. When ``claim_broker_use`` is
        True, the broker claims a matching unclaimed hook-held use once and
        never creates a reusable use for a forged or mismatched id.
        ``consumed_grant_ids`` names that grant too: the decision rests on a
        one-time use. Without an id, each decision that relies on a one-time
        grant takes its own use.
        """

        held_match: HeldUseMatch | None = None
        if operation_id is not None:
            use_scope = self._use_scope(
                agent=agent,
                person=person,
                task_id=task_id,
                tool_id=resolution.tool_id,
                operation=resolution.operation,
            )
            allowed_ops = (
                frozenset(allowed_source_operations)
                if allowed_source_operations is not None
                else (frozenset({resolution.operation}) if claim_broker_use else None)
            )
            held_match = HeldUseMatch(
                scope=use_scope,
                broker_claim=claim_broker_use,
                allowed_operations=allowed_ops,
            )
        held_ids_loader = self._held_ids_loader(operation_id, held_match=held_match)
        evaluated = self._evaluate_operation(
            agent=agent,
            person=person,
            resolution=resolution,
            task_id=task_id,
            hand_on_for_task=hand_on_for_task,
            include_one_time=include_one_time,
            operation_id=operation_id,
            held_ids_loader=held_ids_loader,
            held_match=held_match,
        )
        return self._commit_evaluated(
            (evaluated,),
            agent=agent,
            person=person,
            task_id=task_id,
            consume=consume,
            operation_id=operation_id,
            held_ids_loader=held_ids_loader,
            before_consume=before_consume,
            held_match=held_match,
        )[0]

    def decide_all(
        self,
        *,
        agent: AgentPrincipal | None,
        person: PersonPrincipal | None,
        checks: Sequence[OperationCheck | FolderCheck],
        task_id: str | None,
        consume: bool = True,
        operation_id: str | None = None,
        extra_checks_if_consuming: Callable[[], Sequence[OperationCheck | FolderCheck]] | None = None,
        before_consume: Callable[[frozenset[str]], AccessDecisionV1 | None] | None = None,
    ) -> tuple[AccessDecisionV1, ...]:
        """Decide one or more operation/folder checks together with all-or-nothing one-time consumption.

        Every check is evaluated on both sides before any one-time grant is
        spent: one-time grant consumption is all-or-nothing (no one-time use is
        consumed if any check refuses or a store conflict occurs). Automatic
        task hand-on grants (``hand_on_for_task=True``) may still be stored
        while evaluating earlier checks if a later check refuses.

        When ``consume`` is True and ``extra_checks_if_consuming`` is provided,
        if the primary ``checks`` all pass and either rely on a one-time grant
        or either side holds an unspent one-time folder/file grant for the task,
        the callback's extra checks are evaluated and committed in the same
        atomic ``consume_all`` transaction so a secondary refusal never wastes
        a primary or earlier folder one-time grant.

        When ``before_consume`` is provided and one or more one-time grants
        would be consumed, it runs right before ``store.consume_all`` with the
        grant ids about to be decremented (excluding grants already held by
        ``operation_id``). Returning a refused ``AccessDecisionV1`` refuses the
        whole call with zero consumption (used by execution/SSH pre-checks that
        call ``ExecutionAccessGuard`` directly).

        Returns one allowed decision per evaluated check when every check
        passes and the minimal cover of selected one-time grants on both sides
        is consumed/verified together, or a single-element tuple holding the
        refusal (naming the check that failed or lost its race) when any check
        is denied or a one-time grant was already used or revoked. Callers
        must check ``all(d.allowed for d in decisions)`` (or
        ``decisions[0].allowed``) before indexing by check position; on refusal
        the tuple always has length 1 and does not align with check indices.
        """

        if not checks:
            return ()
        held_match = (
            HeldUseMatch.for_scope(self._use_scope(agent=agent, person=person, task_id=task_id))
            if operation_id is not None
            else None
        )
        held_ids_loader = self._held_ids_loader(operation_id, held_match=held_match)
        evaluated: list[_EvaluatedDecision] = []
        denied = self._evaluate_checks(
            checks,
            agent=agent,
            person=person,
            task_id=task_id,
            operation_id=operation_id,
            held_ids_loader=held_ids_loader,
            evaluated=evaluated,
            held_match=held_match,
        )
        if (
            denied is None
            and consume
            and extra_checks_if_consuming is not None
            and any(item.to_consume or item.has_active_one_time_folder_grant for item in evaluated)
        ):
            denied = self._evaluate_checks(
                extra_checks_if_consuming(),
                agent=agent,
                person=person,
                task_id=task_id,
                operation_id=operation_id,
                held_ids_loader=held_ids_loader,
                evaluated=evaluated,
                held_match=held_match,
            )
        if denied is not None:
            return self._commit_evaluated(
                (denied,),
                agent=agent,
                person=person,
                task_id=task_id,
                consume=False,
                operation_id=operation_id,
                held_ids_loader=held_ids_loader,
            )
        return self._commit_evaluated(
            tuple(evaluated),
            agent=agent,
            person=person,
            task_id=task_id,
            consume=consume,
            operation_id=operation_id,
            held_ids_loader=held_ids_loader,
            before_consume=before_consume,
            held_match=held_match,
        )

    def decide_and_claim_change(
        self,
        *,
        agent: AgentPrincipal | None,
        person: PersonPrincipal | None,
        resolution: OperationResolutionV1,
        task_id: str | None,
        request_id: str,
        hand_on_for_task: bool = False,
        operation_id: str | None = None,
        before_consume: Callable[[frozenset[str]], AccessDecisionV1 | None] | None = None,
    ) -> tuple[AccessDecisionV1, AccessRequestV1 | None]:
        """Decide one operation and atomically consume its one-time grant(s) while claiming an approved change.

        Evaluates ``resolution`` on both sides without writing. When denied,
        records the denial and returns ``(decision, None)`` without touching
        ``request_id``. When allowed, consumes any selected one-time grant(s)
        and claims ``request_id`` in one store write transaction:
        - ``ChangeClaimConflict`` -> rolls back and raises ``HandDownRefused``
          (keeping every one-time grant intact);
        - any other ``AccessStoreConflict`` -> rolls back (keeping the approved
          change unclaimed), retries remaining candidate grants, and if none
          remain returns ``(denied_decision, None)``;
        - success -> records the allowed decision with ``consumed_grant_ids``
          and returns ``(decision, claimed_request)``.
        """

        held_match = (
            HeldUseMatch.for_scope(self._use_scope(agent=agent, person=person, task_id=task_id))
            if operation_id is not None
            else None
        )
        held_ids_loader = self._held_ids_loader(operation_id, held_match=held_match)
        evaluated: list[_EvaluatedDecision] = []
        denied = self._evaluate_checks(
            (OperationCheck(resolution=resolution, hand_on_for_task=hand_on_for_task),),
            agent=agent,
            person=person,
            task_id=task_id,
            operation_id=operation_id,
            held_ids_loader=held_ids_loader,
            evaluated=evaluated,
            held_match=held_match,
        )
        if denied is not None:
            decisions, _claimed = self._commit_evaluated_with_claim(
                (denied,),
                agent=agent,
                person=person,
                task_id=task_id,
                consume=False,
                operation_id=operation_id,
                held_ids_loader=held_ids_loader,
            )
            return decisions[0], None
        decisions, claimed = self._commit_evaluated_with_claim(
            tuple(evaluated),
            agent=agent,
            person=person,
            task_id=task_id,
            consume=True,
            operation_id=operation_id,
            held_ids_loader=held_ids_loader,
            before_consume=before_consume,
            held_match=held_match,
            claim_request_id=request_id,
        )
        return decisions[0], claimed

    def hand_on_sources(self, agent: AgentPrincipal, person_id: str | None) -> list[GrantV1]:
        """The team lead's access a worker's delegated task can draw on without asking (``hand_on_for_task``).

        Empty for anyone but a worker on a task for a person outside a
        scheduled job's runs (``task_identity.job_schedule_id``). The worker's tool list shows these tools, so the first call to
        one adds it to the task; the call is decided as usual.
        """

        if agent.role != AGENT_ROLE_WORKER or agent.schedule_id is not None or person_id is None:
            return []
        lead = AgentPrincipal(self.lead_agent_type, self.lead_agent_type, AGENT_ROLE_TEAM_LEAD, self.team_id)
        return [
            grant
            for grant in self.agent_grants(lead, task_id=None, person_id=person_id)
            if grant.kind is GrantKind.ACCESS
            and grant.delegation_depth >= 1
            and grant.delegation_mode is DelegationMode.AUTOMATIC
            and not is_standard_grant(grant.grant_id)
        ]

    def _task_hand_on_spec(
        self,
        agent: AgentPrincipal,
        person: PersonPrincipal | None,
        target: TargetRefV1,
        level: AccessLevel,
        task_id: str | None,
    ) -> tuple[AgentPrincipal, GrantV1] | None:
        """The bounded grant a delegated task needs; identity rules are shared by preview and decision."""

        if agent.role != AGENT_ROLE_WORKER or agent.schedule_id is not None or person is None or not task_id:
            return None
        if target.kind is TargetKind.TOOL and target.id not in self.catalog.tools:
            return None
        lead = AgentPrincipal(self.lead_agent_type, self.lead_agent_type, AGENT_ROLE_TEAM_LEAD, self.team_id)
        return lead, GrantV1(
            grant_id="new",
            team_id=self.team_id,
            subject=agent.type_subject(),
            target=target,
            level=level,
            lifetime=GrantLifetime.TASK,
            task_id=task_id,
            granted_by=lead.type_subject(),
            reason=f"{agent.agent_type}'s task needed it; {self.lead_agent_type} may hand it on.",
            created_at_utc=self.clock(),
        )

    def _preview_task_hand_on(
        self,
        agent: AgentPrincipal,
        person: PersonPrincipal | None,
        target: TargetRefV1,
        level: AccessLevel,
        task_id: str | None,
        *,
        disk: HandDownDiskCheck = "never",
    ) -> GrantV1 | None:
        """Build the in-memory automatic task hand-down candidate without storing anything."""

        prepared = self._task_hand_on_spec(agent, person, target, level, task_id)
        if prepared is None or person is None:
            return None
        lead, spec = prepared
        try:
            return self._prepare_hand_down(
                lead, spec, task_id=task_id, person_id=person.person_id, automatic_only=True, disk=disk
            )
        except HandDownRefused:
            return None

    def may_hand_on_for_task(
        self,
        agent: AgentPrincipal,
        person: PersonPrincipal | None,
        target: TargetRefV1,
        level: AccessLevel,
        task_id: str | None,
    ) -> bool:
        """Read-only eligibility for showing/loading a tool before its first call.

        Use the actual hand-down preparation and Cedar checks, including the
        worker's blocks and the person's access. The candidate exists only in
        memory: no grant, audit event, disk probe, or one-time use is written.
        Every actual call must still reach the decision, which rechecks and
        stores access.
        """

        child = self._preview_task_hand_on(agent, person, target, level, task_id, disk="never")
        if child is None or person is None:
            return False
        grants = self.agent_grants(agent, task_id=task_id, person_id=person.person_id)
        return self.holds(person, target, level, task_id=task_id, agent_type=agent.agent_type) and self.holds(
            agent, target, level, task_id=task_id, person_id=person.person_id, grants=[*grants, child]
        )

    def hand_on_for_task(
        self,
        agent: AgentPrincipal,
        person: PersonPrincipal | None,
        target: TargetRefV1,
        level: AccessLevel,
        task_id: str | None,
    ) -> GrantV1 | None:
        """Add access the team lead may hand on to a worker's task ("access follows the work").

        Only for a worker on a task delegated for a person, outside a
        scheduled job's runs (there the worker works for the schedule, whose
        access is its source). The access is the
        whole tool (or the folder used) at the level the call needs, for this
        task only; returns the grant, or None when the team lead may not hand it
        on without asking (the worker then asks with request_access and a person
        decides). Not announced: the person's consent is the team lead's lasting
        access it comes from.
        """

        prepared = self._task_hand_on_spec(agent, person, target, level, task_id)
        if prepared is None:
            return None
        lead, spec = prepared
        try:
            grant = self.hand_down(lead, spec, task_id=task_id, person_id=person.person_id, automatic_only=True)
        except HandDownRefused as exc:
            logger.info(
                "The team lead may not hand this on to the worker's task; the worker can ask. "
                "event=task_hand_on_refused agent_type=%s target=%s level=%s task_id=%s why=%s",
                agent.agent_type,
                target.id,
                level.value,
                task_id,
                exc,
            )
            return None
        logger.info(
            "Access added to a worker's task from what the team lead may hand on. event=task_hand_on "
            "agent_type=%s target=%s level=%s task_id=%s grant_id=%s",
            agent.agent_type,
            target.id,
            level.value,
            task_id,
            grant.grant_id,
        )
        return grant

    def _finish(
        self,
        decision: AccessDecisionV1,
        agent: AgentPrincipal | None,
        person: PersonPrincipal | None,
        task_id: str | None,
    ) -> AccessDecisionV1:
        detail = {
            **decision.model_dump(mode="json"),
            "agent_id": agent.agent_id if agent else None,
            "agent_type": agent.agent_type if agent else None,
            "person_id": person.person_id if person else None,
            "task_id": task_id,
        }
        if not decision.allowed:
            try:
                self.store.record_decision(self.team_id, detail, at=self.clock())
            except Exception:  # noqa: BLE001 - audit failure must not hide the decision
                logger.exception("Could not record an access decision. event=access_decision_record_failed")
        log = logger.info if decision.allowed else logger.warning
        log(
            "Access decision. event=access_decision allowed=%s tool_id=%s operation=%s level=%s agent_id=%s person_id=%s task_id=%s",
            decision.allowed,
            decision.tool_id,
            decision.operation,
            decision.level.value,
            detail["agent_id"],
            detail["person_id"],
            task_id,
        )
        return decision

    def require(self, **kwargs: Any) -> AccessDecisionV1:
        decision = self.decide(**kwargs)
        if not decision.allowed:
            raise AccessDenied(decision)
        return decision

    def _evaluate_person_folder(
        self,
        person: PersonPrincipal,
        *,
        resource: dict[str, str],
        entities: list[dict[str, Any]],
        level: AccessLevel,
        task_id: str | None,
        grants: list[GrantV1],
    ) -> _SideResult:
        return self._evaluate(
            principal=person.uid(),
            principal_entities=person_entities(person),
            grants=grants,
            action=f"use.{level.value}",
            resource=resource,
            resource_entities=entities,
            task_id=task_id,
        )

    def _evaluate_agent_folder_once(
        self,
        agent: AgentPrincipal,
        person: PersonPrincipal | None,
        *,
        resource: dict[str, str],
        entities: list[dict[str, Any]],
        level: AccessLevel,
        task_id: str | None,
        person_id: str | None,
        person_grants: list[GrantV1] | None = None,
        extra_grants: tuple[GrantV1, ...] = (),
        operation_id: str | None = None,
        held_match: HeldUseMatch | None = None,
    ) -> tuple[_SideResult, list[GrantV1]]:
        grants = self._principal_grants(
            agent,
            task_id=task_id,
            person_id=person_id,
            operation_id=operation_id,
            held_match=held_match,
        )
        if person_grants is not None:
            grants += self._shared_grants_for_agent(agent, person_grants)
        else:
            grants += self.shared_with(
                agent, person, task_id, operation_id=operation_id, held_match=held_match
            )
        if extra_grants:
            grants = [*grants, *extra_grants]
        result = self._evaluate(
            principal=agent.uid(),
            principal_entities=agent_entities(agent),
            grants=grants,
            action=f"use.{level.value}",
            resource=resource,
            resource_entities=entities,
            task_id=task_id,
            context_person=person_id,
        )
        return result, grants

    def _evaluate_agent_folder(
        self,
        agent: AgentPrincipal,
        person: PersonPrincipal | None,
        *,
        folder_id: str,
        resource: dict[str, str],
        entities: list[dict[str, Any]],
        level: AccessLevel,
        task_id: str | None,
        person_id: str | None,
        other_person: bool,
        hand_on_for_task: bool,
        persist_hand_on: bool,
        person_grants: list[GrantV1] | None = None,
        operation_id: str | None = None,
        held_match: HeldUseMatch | None = None,
    ) -> tuple[_SideResult, list[GrantV1]]:
        result, grants = self._evaluate_agent_folder_once(
            agent,
            person,
            resource=resource,
            entities=entities,
            level=level,
            task_id=task_id,
            person_id=person_id,
            person_grants=person_grants,
            operation_id=operation_id,
            held_match=held_match,
        )
        if not hand_on_for_task or result.allowed or result.blocking or other_person:
            return result, grants
        hand_on_target = TargetRefV1(kind=TargetKind.FOLDER, id=folder_id)
        if persist_hand_on:
            if self.hand_on_for_task(agent, person, hand_on_target, level, task_id) is None:
                return result, grants
            return self._evaluate_agent_folder_once(
                agent,
                person,
                resource=resource,
                entities=entities,
                level=level,
                task_id=task_id,
                person_id=person_id,
                person_grants=person_grants,
                operation_id=operation_id,
                held_match=held_match,
            )
        # Answer as the real read would (hand_on_for_task checks the folder on
        # disk): a folder that has become a file is not readable here either.
        candidate = self._preview_task_hand_on(agent, person, hand_on_target, level, task_id, disk="always")
        if candidate is None:
            return result, grants
        return self._evaluate_agent_folder_once(
            agent,
            person,
            resource=resource,
            entities=entities,
            level=level,
            task_id=task_id,
            person_id=person_id,
            person_grants=person_grants,
            extra_grants=(candidate,),
            operation_id=operation_id,
            held_match=held_match,
        )

    def _evaluate_folder(
        self,
        *,
        agent: AgentPrincipal | None,
        person: PersonPrincipal | None,
        target_id: str,
        is_file: bool,
        level: AccessLevel,
        task_id: str | None,
        hand_on_for_task: bool,
        persist_hand_on: bool,
        operation_id: str | None = None,
        held_match: HeldUseMatch | None = None,
    ) -> _FolderVerdict:
        """Shared agent-and-person folder evaluation for ``decide_folder`` and ``can_read_folder``.

        When ``persist_hand_on`` is ``False``, automatic task hand-on eligibility is
        evaluated in memory so nothing is stored, consumed or recorded; the
        hand-on's folder is checked on disk as ``hand_on_for_task`` would, so
        the answer matches a real read.
        """

        chain = folder_chain(target_id)
        folder_id = chain[1] if is_file and len(chain) > 1 else chain[0]
        person_id = _person_id(person)
        system_work = person is None and agent is not None and agent.role == AGENT_ROLE_SYSTEM
        if person is None and not system_work:
            return _FolderVerdict(
                allowed=False,
                chain=chain,
                folder_id=folder_id,
                other_person=False,
                missing_person=True,
            )
        resource, entities = folder_entities(
            self.team_id, chain[0], is_file=is_file, owner=folder_owner(chain[0], person_id)
        )
        other_person = chain[0].split("/", 1)[0] == FOLDER_ROOT_USERS and folder_owner(chain[0], person_id) != person_id
        # Load person grants once (with operation_id/held_match) so both the
        # agent's D15 shared-folder copies and the person side see held
        # one-time grants without querying the store twice.
        person_grants = (
            self.valid_grants(
                person.subjects(),
                task_id=task_id,
                agent_type=agent.agent_type if agent is not None else None,
                operation_id=operation_id,
                held_match=held_match,
            )
            if person is not None
            else []
        )
        agent_result: _SideResult | None = None
        agent_grants: list[GrantV1] = []
        if agent is not None:
            agent_result, agent_grants = self._evaluate_agent_folder(
                agent,
                person,
                folder_id=folder_id,
                resource=resource,
                entities=entities,
                level=level,
                task_id=task_id,
                person_id=person_id,
                other_person=other_person,
                hand_on_for_task=hand_on_for_task,
                persist_hand_on=persist_hand_on,
                person_grants=person_grants,
                operation_id=operation_id,
                held_match=held_match,
            )
            if not agent_result.allowed:
                return _FolderVerdict(
                    allowed=False,
                    chain=chain,
                    folder_id=folder_id,
                    other_person=other_person,
                    agent_result=agent_result,
                    agent_grants=agent_grants,
                    person_grants=person_grants,
                )
        person_result = (
            self._evaluate_person_folder(
                person,
                resource=resource,
                entities=entities,
                level=level,
                task_id=task_id,
                grants=person_grants,
            )
            if person is not None
            else None
        )
        return _FolderVerdict(
            allowed=True if person_result is None else person_result.allowed,
            chain=chain,
            folder_id=folder_id,
            other_person=other_person,
            agent_result=agent_result,
            agent_grants=agent_grants,
            person_result=person_result,
            person_grants=person_grants,
        )

    def can_read_folder(
        self,
        *,
        agent: AgentPrincipal | None,
        person: PersonPrincipal | None,
        folder_id: str,
        task_id: str | None,
    ) -> bool:
        """Whether ``agent`` working for ``person`` can already read ``folder_id`` (no writes, no consumption).

        Answers as a real read would: the disk is consulted only for the team
        lead's automatic hand-on to the worker's task, on ``folder_id`` itself,
        which that read would check too.
        """

        try:
            verdict = self._evaluate_folder(
                agent=agent,
                person=person,
                target_id=folder_id,
                is_file=False,
                level=AccessLevel.READ,
                task_id=task_id,
                hand_on_for_task=True,
                persist_hand_on=False,
            )
        except FolderIdError:
            return False
        return verdict.allowed

    def _evaluate_folder_check(
        self,
        *,
        agent: AgentPrincipal | None,
        person: PersonPrincipal | None,
        check: FolderCheck,
        task_id: str | None,
        operation_id: str | None = None,
        held_ids_loader: Callable[[], frozenset[str]] = _empty_held_ids,
        held_match: HeldUseMatch | None = None,
    ) -> _EvaluatedDecision:
        """Evaluate one file or folder check on both sides without consuming grants or recording yet."""

        verdict = self._evaluate_folder(
            agent=agent,
            person=person,
            target_id=check.target_id,
            is_file=check.is_file,
            level=check.level,
            task_id=task_id,
            hand_on_for_task=check.hand_on_for_task,
            persist_hand_on=True,
            operation_id=operation_id,
            held_match=held_match,
        )
        chain = verdict.chain
        folder_id = verdict.folder_id
        base = {
            "tool_id": FILES_TOOL_ID,
            "operation": f"{'file' if check.is_file else 'folder'}.{check.level.value}",
            "level": check.level,
            "folder_id": chain[0],
        }
        if verdict.missing_person:
            return _EvaluatedDecision(
                AccessDecisionV1(
                    allowed=False,
                    **base,
                    reason="This task works for no person, so no access can be checked against one.",
                    next_step="Run it for a person; only built-in system agents work without one.",
                )
            )
        agent_result = verdict.agent_result
        agent_grants = verdict.agent_grants
        if agent is not None and agent_result is not None and not agent_result.allowed:
            block_targets = _blocking_targets(agent_result.blocking, agent_grants)
            return _EvaluatedDecision(
                AccessDecisionV1(
                    allowed=False,
                    **base,
                    reason=_folder_refusal(
                        agent.agent_type,
                        check.level,
                        folder_id,
                        chain[0],
                        agent_result,
                        verdict.other_person,
                        block_targets,
                    ),
                    next_step=_folder_next_step(
                        agent.agent_type,
                        check.level,
                        folder_id,
                        chain[0],
                        agent_result,
                        verdict.other_person,
                        block_targets,
                    ),
                    blocking_policy_ids=agent_result.blocking,
                )
            )
        person_result = verdict.person_result
        if person_result is not None and not person_result.allowed:
            reason, next_step = _person_folder_refusal(
                check.level,
                folder_id,
                chain[0],
                bool(_blocks(person_result.blocking)),
                verdict.other_person,
                _blocking_targets(person_result.blocking, verdict.person_grants),
            )
            return _EvaluatedDecision(
                AccessDecisionV1(
                    allowed=False,
                    **base,
                    reason=reason,
                    next_step=next_step,
                    agent_grant_ids=agent_result.grant_ids if agent_result else (),
                    blocking_policy_ids=person_result.blocking,
                )
            )
        return _build_allowed_evaluation(
            base,
            agent_result,
            agent_grants,
            person_result,
            verdict.person_grants,
            held_ids_loader=held_ids_loader,
        )

    def decide_folder(
        self,
        *,
        agent: AgentPrincipal | None,
        person: PersonPrincipal | None,
        target_id: str,
        is_file: bool,
        level: AccessLevel,
        task_id: str | None,
        consume: bool = True,
        hand_on_for_task: bool = False,
        operation_id: str | None = None,
    ) -> AccessDecisionV1:
        """Decide one file or folder use (``target_id`` from ``access_control.folders``).

        Same order as ``decide``: the agent side, with the task's person in the
        context so the agent may use that person's own folder; then the person
        side, so an agent never exceeds its person. ``hand_on_for_task`` as in
        ``decide``, for the folder used (a file's own folder). ``operation_id``
        (as in ``decide``) names one operation (for example one tool call or
        broker call) so several folder checks for that operation share one use
        of any one-time grant.
        """

        return self.decide_all(
            agent=agent,
            person=person,
            checks=(
                FolderCheck(
                    target_id=target_id,
                    is_file=is_file,
                    level=level,
                    hand_on_for_task=hand_on_for_task,
                ),
            ),
            task_id=task_id,
            consume=consume,
            operation_id=operation_id,
        )[0]

    def holds(
        self,
        principal: AgentPrincipal | PersonPrincipal,
        target: TargetRefV1,
        level: AccessLevel,
        *,
        task_id: str | None,
        person_id: str | None = None,
        agent_type: str | None = None,
        grants: list[GrantV1] | None = None,
        include_one_time: bool = True,
    ) -> bool:
        """Whether the agent or person may already use the whole target at the level.

        For an agent, ``person_id`` is the person its task works for (decision
        D13). For a person, ``agent_type`` identifies which agent acts for them
        so agent-bound one-time person grants count only for that agent. Pass
        ``grants`` (from ``valid_grants``) when checking many targets at once.
        Set ``include_one_time=False`` to count only reusable grants
        (``uses_remaining is None``) and built-in permits.
        """

        owner_hint = principal.person_id if isinstance(principal, PersonPrincipal) else person_id
        resource, entities = self.target_entities_for_ref(target, person_id=owner_hint)
        if isinstance(principal, AgentPrincipal):
            principal_entities = agent_entities(principal)
        else:
            principal_entities = person_entities(principal)
        evaluated_grants = (
            grants
            if grants is not None
            else self._principal_grants(
                principal,
                task_id=task_id,
                person_id=person_id,
                agent_type=agent_type,
                include_one_time=include_one_time,
            )
        )
        if not include_one_time:
            evaluated_grants = [
                grant
                for grant in evaluated_grants
                if grant.kind is not GrantKind.ACCESS or grant.uses_remaining is None
            ]
        return self._evaluate(
            principal=principal.uid(),
            principal_entities=principal_entities,
            grants=evaluated_grants,
            action=f"use.{level.value}",
            resource=resource,
            resource_entities=entities,
            task_id=task_id,
            context_person=person_id if isinstance(principal, AgentPrincipal) else None,
        ).allowed

    def blocks_on(
        self,
        principal: AgentPrincipal | PersonPrincipal,
        target: TargetRefV1,
        *,
        task_id: str | None = None,
        person_id: str | None = None,
    ) -> tuple[str, ...]:
        """Ids of the blocks that stop the agent or person from using the target at all.

        A block denies every action, so asking for the lowest level shows it.
        """

        resource, entities = self.target_entities_for_ref(target)
        if isinstance(principal, AgentPrincipal):
            principal_entities = agent_entities(principal)
        else:
            principal_entities = person_entities(principal)
        result = self._evaluate(
            principal=principal.uid(),
            principal_entities=principal_entities,
            grants=self._principal_grants(principal, task_id=task_id, person_id=person_id),
            action=f"use.{AccessLevel.READ.value}",
            resource=resource,
            resource_entities=entities,
            task_id=task_id,
        )
        return _blocks(result.blocking)

    def may_give(
        self,
        grantor: AgentPrincipal | PersonPrincipal,
        target: TargetRefV1,
        level: AccessLevel,
        *,
        task_id: str | None,
        person_id: str | None = None,
        for_person_id: str | None = None,
    ) -> bool:
        """Whether the agent or person could give (so also restrict) the access.

        For an agent, ``person_id`` is the person its task works for: it may
        hand on only what it holds for that person's work (decision D13).
        ``for_person_id`` is whose work the access would serve when a person
        decides someone's request: a person's own tool (``OwnerScope.PERSON``)
        then belongs to that person, not to the one deciding. Without it a
        person gives for their own work.
        """

        if isinstance(grantor, AgentPrincipal):
            principal_entities = agent_entities(grantor)
            owner_hint = None
        else:
            principal_entities = person_entities(grantor)
            owner_hint = for_person_id or grantor.person_id
        return self._delegate_check(
            principal=grantor.uid(),
            principal_entities=principal_entities,
            grants=self._principal_grants(grantor, task_id=task_id, person_id=person_id),
            level=level,
            target=target,
            task_id=task_id,
            owner_hint=owner_hint,
        ).allowed

    def chain(self, grant: GrantV1) -> list[GrantV1]:
        """The grant and its parents, root first."""

        chain = [grant]
        while chain[0].parent_grant_id and len(chain) <= 8:
            parent = self.store.get(chain[0].parent_grant_id)
            if parent is None:
                break
            chain.insert(0, parent)
        return chain

    # -- creating grants ---------------------------------------------------------

    def _delegate_check(
        self,
        *,
        principal: dict[str, str],
        principal_entities: list[dict[str, Any]],
        grants: list[GrantV1],
        level: AccessLevel,
        target: TargetRefV1,
        task_id: str | None,
        owner_hint: str | None = None,
    ) -> _SideResult:
        resource, entities = self.target_entities_for_ref(target, person_id=owner_hint)
        return self._evaluate(
            principal=principal,
            principal_entities=principal_entities,
            grants=grants,
            action=f"delegate.{level.value}",
            resource=resource,
            resource_entities=entities,
            task_id=task_id,
        )

    def _folder_side_grants(
        self,
        *,
        agent: AgentPrincipal,
        person: PersonPrincipal | None,
        task_id: str | None,
    ) -> tuple[list[GrantV1], list[GrantV1]]:
        person_id = person.person_id if person else None
        agent_grants = self._principal_grants(agent, task_id=task_id, person_id=person_id)
        person_grants = (
            self.valid_grants(person.subjects(), task_id=task_id, agent_type=agent.agent_type)
            if person is not None
            else []
        )
        return agent_grants, person_grants

    def _folder_allowance_sides(
        self,
        *,
        agent: AgentPrincipal,
        person: PersonPrincipal | None,
        folder_id: str,
        level: AccessLevel,
        task_id: str | None,
    ) -> list[GrantV1] | None:
        """Evaluate ``Folder::<folder_id>`` on both sides without one-time grants.

        Loads each side's grants once and evaluates ``Folder::<folder_id>`` once
        per side. Returns all loaded grants from both sides when both allow the
        whole folder at ``level``, or ``None`` if either side denies. Nothing is
        recorded or consumed.
        """

        chain = folder_chain(folder_id)
        person_id = person.person_id if person else None
        if person is None and agent.role != AGENT_ROLE_SYSTEM:
            return None
        resource, entities = folder_entities(
            self.team_id, chain[0], is_file=False, owner=folder_owner(chain[0], person_id)
        )
        agent_grants, person_grants = self._folder_side_grants(agent=agent, person=person, task_id=task_id)
        shared = self._shared_grants_for_agent(agent, person_grants)
        sides: list[tuple[dict[str, str], list[dict[str, Any]], list[GrantV1], str | None]] = [
            (agent.uid(), agent_entities(agent), agent_grants + shared, person_id)
        ]
        if person is not None:
            sides.append((person.uid(), person_entities(person), person_grants, None))
        for principal, principal_entities, side_grants, context_person in sides:
            grants = [grant for grant in side_grants if grant.uses_remaining is None]
            if not self._evaluate(
                principal=principal,
                principal_entities=principal_entities,
                grants=grants,
                action=f"use.{level.value}",
                resource=resource,
                resource_entities=entities,
                task_id=task_id,
                context_person=context_person,
            ).allowed:
                return None
        return agent_grants + person_grants

    def may_use_folder(
        self,
        *,
        agent: AgentPrincipal,
        person: PersonPrincipal | None,
        folder_id: str,
        level: AccessLevel,
        task_id: str | None,
    ) -> bool:
        """Whether the agent and its person may both use a whole folder at the level.

        For planning code sandbox mounts: nothing is recorded or used up, and
        one-time grants never count, because a mount lasts a whole command.
        """

        return (
            self._folder_allowance_sides(
                agent=agent, person=person, folder_id=folder_id, level=level, task_id=task_id
            )
            is not None
        )

    def reusable_folder_allowance(
        self,
        *,
        agent: AgentPrincipal,
        person: PersonPrincipal | None,
        folder_id: str,
        level: AccessLevel,
        task_id: str | None,
        folder_decision: AccessDecisionV1 | None = None,
    ) -> frozenset[str] | None:
        """Direct-child paths blocked inside ``folder_id`` when a folder answer is reusable, or ``None``.

        A folder-level allowance covers direct file children ``File::<child>`` of
        ``Folder::<folder_id>`` at ``level`` (excluding one-time grants) except
        for children targeted by an active block on either side. When the caller
        just received an allowed folder-level decision for ``folder_id`` and
        ``level`` that consumed no grant, passing ``folder_decision`` skips the
        redundant Cedar pair whenever neither side holds a one-time grant.
        Returns ``None`` when either side denies ``Folder::<folder_id>`` or any
        folder id cannot be normalized.
        """

        try:
            canonical_folder = folder_chain(folder_id)[0]
        except FolderIdError:
            return None
        if (
            folder_decision is not None
            and folder_decision.allowed
            and not folder_decision.consumed_grant_ids
            and folder_decision.folder_id == canonical_folder
            and folder_decision.operation == f"folder.{level.value}"
            and folder_decision.level is level
            and (person is not None or agent.role == AGENT_ROLE_SYSTEM)
        ):
            agent_grants, person_grants = self._folder_side_grants(agent=agent, person=person, task_id=task_id)
            if not any(grant.uses_remaining is not None for grant in (*agent_grants, *person_grants)):
                return _blocked_direct_children(canonical_folder, agent_grants + person_grants)
        grants = self._folder_allowance_sides(
            agent=agent, person=person, folder_id=canonical_folder, level=level, task_id=task_id
        )
        if grants is None:
            return None
        return _blocked_direct_children(canonical_folder, grants)

    def person_owned(self, tool_id: str) -> bool:
        """Whether a tool is each person's own (``OwnerScope.PERSON``, such as their history clean-up)."""

        tool = self.catalog.tools.get(tool_id.partition("#")[0])
        return tool is not None and tool.owner_scope is OwnerScope.PERSON

    def person_owner(self, tool_id: str, person_id: str | None) -> str | None:
        """The owner Cedar sees on a tool: for a person's own tool, the person whose work or request it is.

        Never whoever acts: an administrator deciding someone else's request
        does not own that person's tool, so ``std:admin`` (which skips owned
        targets) and ``std:owner`` both leave them out. With no person the
        owner is one no principal is, so nobody holds it.
        """

        if not self.person_owned(tool_id):
            return None
        return person_id or PERSON_OWNED_BY_NOBODY

    def target_entities_for_ref(
        self, target: TargetRefV1, *, person_id: str | None = None
    ) -> tuple[dict[str, str], list[dict[str, Any]]]:
        """Cedar entities for a grant target.

        ``person_id`` is the person acting (or the person an agent's task works
        for): a folder or file inside their own folder is marked as theirs, so
        the owner policy lets them share it (decision D15). Anyone else's
        folder gets an owner nobody is. A person's own tool
        (``OwnerScope.PERSON``) is marked as that person's the same way.
        """

        if target.kind in {TargetKind.FOLDER, TargetKind.FILE}:
            return self._folder_target_entities(target, person_id)
        if target.kind is TargetKind.OPERATION:
            tool_id, _, operation = target.id.partition("#")
            tool = self.catalog.tools.get(tool_id)
            definition = tool.operation(operation) if tool else None
            if definition is None:
                raise HandDownRefused(f"{target.id} is not an operation in the tool catalog.")
            resolution = OperationResolutionV1(
                tool_id=tool_id, operation=operation, level=definition.level, source=definition.source
            )
            return target_entities(
                self.catalog, self.team_id, resolution, owner=self.person_owner(tool_id, person_id)
            )
        if target.kind is TargetKind.TOOL:
            if target.id not in self.catalog.tools:
                raise HandDownRefused(f"{target.id} is not in the tool catalog.")
            probe = OperationResolutionV1(
                tool_id=target.id, operation="probe", level=AccessLevel.FULL, source=ClassificationSource.TRUSTED
            )
            _operation, entities = target_entities(
                self.catalog, self.team_id, probe, owner=self.person_owner(target.id, person_id)
            )
            return target_uid(target), [entity for entity in entities if entity["uid"]["type"] != "Operation"]
        if target.kind is TargetKind.TOOL_SET:
            if target.id not in self.catalog.tool_sets:
                raise HandDownRefused(f"{target.id} is not a tool set.")
            return target_uid(target), [
                {
                    "uid": target_uid(target),
                    "attrs": {
                        "team": {"__entity": {"type": "Team", "id": self.team_id}},
                        "adminRole": {"__entity": {"type": "Role", "id": f"{self.team_id}/admin"}},
                    },
                    "parents": [],
                }
            ]
        raise HandDownRefused(f"Grants on {target.kind.value} targets are not supported yet.")

    def _folder_target_entities(
        self, target: TargetRefV1, person_id: str | None
    ) -> tuple[dict[str, str], list[dict[str, Any]]]:
        try:
            folder_id = grantable_folder_id(target.id)
        except ValueError as exc:
            raise HandDownRefused(str(exc)) from exc
        return folder_entities(
            self.team_id, folder_id, is_file=target.kind is TargetKind.FILE, owner=folder_owner(folder_id, person_id)
        )

    def grant_by_person(self, person: PersonPrincipal, spec: GrantV1) -> GrantV1:
        """A person gives access they may give (see ``grant_refusal``)."""

        authority_refusal = self.grant_authority_refusal(person, spec)
        if authority_refusal:
            raise HandDownRefused(authority_refusal)
        self.check_folder_target(spec.target, for_block=spec.kind is GrantKind.BLOCK)
        grant = spec.model_copy(
            update={
                "grant_id": new_id("grant"),
                "team_id": self.team_id,
                "granted_by": SubjectRefV1(kind=SubjectKind.USER, id=person.person_id),
                "status": GrantStatus.ACTIVE,
                "created_at_utc": self.clock(),
            }
        )
        return self._store_grant(GrantV1.model_validate(grant.model_dump()))

    # -- one entry per tool (access_control.grant_entries) -------------------------

    def _tools_in_set(self, tool_set_id: str) -> frozenset[str]:
        return frozenset(tool.tool_id for tool in self.catalog.tools_in_set(tool_set_id))

    def _in_force(
        self,
        grant: GrantV1,
        now: datetime,
        depth: int = 0,
        *,
        parent_cache: Mapping[str, GrantV1],
    ) -> bool:
        """Active, unexpired, with uses left, and so is every grant up its chain (task and person aside)."""

        if depth > _MAX_PARENT_GRANT_DEPTH or grant.status is not GrantStatus.ACTIVE:
            return False
        if grant.expires_at_utc is not None and now >= grant.expires_at_utc:
            return False
        if grant.uses_remaining is not None and grant.uses_remaining <= 0:
            return False
        if grant.parent_grant_id is None:
            return True
        if depth >= _MAX_PARENT_GRANT_DEPTH:
            return False
        parent = parent_cache.get(grant.parent_grant_id)
        return parent is not None and self._in_force(parent, now, depth + 1, parent_cache=parent_cache)

    def plan_grants(self, grants: list[GrantV1], *, ending: Iterable[str] = ()) -> GrantPlan:
        """How new grants combine with their holders' access in force (``grant_entries.plan_grants``).

        ``ending`` are grants the same change removes (a proposal that lowers
        access removes the old grant and gives a narrower one), so they
        neither cover nor get replaced by the new grants.
        """

        now = self.clock()
        gone = set(ending)
        subjects = list(dict.fromkeys(grant.subject for grant in grants))
        candidates = [
            grant
            for grant in self.store.for_subjects(self.team_id, subjects)
            if grant.kind is GrantKind.ACCESS and grant.grant_id not in gone
        ]
        parent_cache = self._load_parent_grants(candidates)
        existing = [
            grant
            for grant in candidates
            if self._in_force(grant, now, parent_cache=parent_cache)
        ]
        return plan_grants(grants, existing, self._tools_in_set)

    def covering_grant(self, spec: GrantV1) -> GrantV1 | None:
        """The grant in force that already gives everything ``spec`` would, or None."""

        return self.plan_grants([spec.model_copy(update={"status": GrantStatus.ACTIVE})]).covered.get(spec.grant_id)

    def _store_grant(self, grant: GrantV1) -> GrantV1:
        """Store one new grant as one entry: returns the stored grant, or the one that already covers it.

        The plan runs inside the store's write transaction
        (``AccessRepository.store_planned``), so a grant stored at the same
        moment by another process is seen: the two never sit side by side in
        one entry, and a tool grant never stays outside its tool set's entry.
        Inside a person's decision (``AccessRepository.decision_transaction``)
        the whole decision is that transaction.
        """

        stored, plan = self.store.store_planned(grant, lambda: self.plan_grants([grant]))
        cover = plan.covered.get(grant.grant_id)
        # Logged once stored: inside a decision that rolls back, nothing was.
        if cover is not None:
            self.store.after_commit(
                lambda: logger.info(
                    "Access already covered; nothing new stored. event=grant_already_covered subject=%s:%s "
                    "target=%s level=%s covered_by=%s",
                    grant.subject.kind.value,
                    grant.subject.id,
                    grant.target.id,
                    grant.level.value,
                    cover.grant_id,
                )
            )
            return cover
        replaced = plan.replaced_by(grant.grant_id)
        if replaced:
            self.store.after_commit(
                lambda: logger.info(
                    "Broader access replaced narrower access. event=grants_replaced grant_id=%s replaced=%s",
                    stored.grant_id,
                    ",".join(replaced),
                )
            )
        return stored

    def entry_grants(self, grant: GrantV1) -> list[GrantV1]:
        """Every active or pending access grant in ``grant``'s entry (itself included)."""

        if grant.kind is not GrantKind.ACCESS:
            return [grant]
        key = entry_key(grant)
        found = [
            held
            for held in self.store.for_subjects(
                self.team_id, [grant.subject], statuses=(GrantStatus.ACTIVE, GrantStatus.PENDING)
            )
            if held.kind is GrantKind.ACCESS and entry_key(held) == key
        ]
        return found if any(held.grant_id == grant.grant_id for held in found) else [grant, *found]

    def _is_lead_subject(self, subject: SubjectRefV1) -> bool:
        if subject.kind is SubjectKind.AGENT_TYPE:
            return self.agent_role_of(subject.id.split("/", 1)[-1]) == AGENT_ROLE_TEAM_LEAD
        return subject.kind is SubjectKind.ROLE and subject.id.split("/", 1)[-1] == AGENT_ROLE_TEAM_LEAD

    @staticmethod
    def operation_refusal(spec: GrantV1) -> str | None:
        """Access is a level on a whole tool, never one operation (owner's decision 2026-09-30).

        Operation names are fragile (sending mail is both ``gmail_send`` and
        ``command:gmail.send``), so a grant on one operation could refuse the
        very thing it was meant to allow. Blocks may still name one operation.
        """

        if spec.kind is GrantKind.ACCESS and spec.target.kind is TargetKind.OPERATION:
            return (
                f"Access is given for a whole tool at a level, not for one operation: give "
                f"{spec.target.id.partition('#')[0]} at the level the operation needs."
            )
        return None

    def worker_lasting_refusal(self, spec: GrantV1) -> str | None:
        """Why lasting access for a person's work may not go to this holder, or None.

        Only the team lead keeps lasting access for a person ("access follows
        the work"): workers get access through their tasks and schedules, so
        such a grant to a worker would never count (``agent_grants``). Refusing
        it here keeps every path from creating access that silently does nothing.
        """

        if not _lasting_consent(spec) or spec.subject.kind is SubjectKind.USER or self._is_lead_subject(spec.subject):
            return None
        return (
            "Workers keep no lasting access for a person's work; they get it through their tasks, from what the "
            "team lead may hand on, or through a scheduled job. Give it to the team lead (with handing on) or to "
            "the schedule instead."
        )

    def person_owned_refusal(self, person: PersonPrincipal, spec: GrantV1) -> str | None:
        """Why this grant or block on a person's own tool (``OwnerScope.PERSON``) is refused, or None.

        Such a tool acts on one person's own records, so only that person
        opens it, only to the team lead, only for their own work, and the team
        lead keeps it to itself: no grants for everyone or for someone else's
        work, none to workers, schedules, roles or people, and no handing on.
        A block on it is team-wide, so it is an administrator's choice; a
        person stops it for their own work by removing the access they gave.
        """

        if spec.target.kind not in {TargetKind.TOOL, TargetKind.OPERATION} or not self.person_owned(spec.target.id):
            return None
        name = spec.target.id.partition("#")[0]
        if spec.kind is GrantKind.BLOCK:
            if is_administrator(person.roles):
                return None
            return (
                f"A block on {name} stops it for everyone, so only an administrator adds one. To stop TeamLead "
                "using it for your own work, remove the access you gave it."
            )
        if spec.kind is not GrantKind.ACCESS:
            return f"{name} acts on each person's own records; it has no credentials to use."
        if not self._is_lead_subject(spec.subject):
            return f"{name} acts on each person's own records, so only TeamLead can be given it, by that person."
        if spec.for_person_id != person.person_id:
            return f"{name} acts on each person's own records: each person gives it only for their own work."
        if spec.delegation_depth:
            return f"TeamLead keeps {name} to itself: it cannot be handed on to workers."
        return None

    def grant_authority_refusal(self, person: PersonPrincipal, spec: GrantV1) -> str | None:
        """Authority and scope checks for ``grant_refusal``, ``grant_by_person`` and ``approve_pending``, without touching disk."""

        worker_refusal = (
            self.operation_refusal(spec) or self.worker_lasting_refusal(spec) or self.person_owned_refusal(person, spec)
        )
        if worker_refusal:
            return worker_refusal
        agent_subject = spec.subject.kind in {
            SubjectKind.AGENT,
            SubjectKind.AGENT_TYPE,
            SubjectKind.ROLE,
            SubjectKind.TEAM,
            SubjectKind.SCHEDULE,
        }
        if agent_subject and spec.kind is GrantKind.ACCESS and _in_person_folder(spec.target):
            return (
                "Agents reach a person's folder only while working for that person, or for someone it "
                "was shared with; share it with a person instead."
            )
        if agent_subject and spec.kind is GrantKind.ACCESS:
            if spec.for_person_id is None and not is_administrator(person.roles):
                return "Only an administrator can give agents access for everyone's work."
            if spec.for_person_id == person.person_id and self.holds(
                person, spec.target, spec.level, task_id=spec.task_id
            ):
                return None
        check = self._delegate_check(
            principal=person.uid(),
            principal_entities=person_entities(person),
            grants=self.valid_grants(person.subjects(), task_id=spec.task_id),
            level=spec.level,
            target=spec.target,
            task_id=spec.task_id,
            owner_hint=person.person_id,
        )
        if not check.allowed:
            return f"You cannot give {spec.level.value} access to {spec.target.id}: it is beyond your own authority."
        return None

    def grant_refusal(self, person: PersonPrincipal, spec: GrantV1) -> str | None:
        """Why the person may not create this grant, or None when they may.

        - Agents working for the person, for the person's own work (decision
          D13): the person authorizes what they hold themselves. Agents never
          exceed their person, so this is the person's consent, not new
          authority.
        - Agents working for someone else: only who could give the access
          (administrators for team targets) and only when approving that
          person's request (``AccessRequests``), which also gives the person
          the access when they lack it.
        - Agents for everyone's work: administrators only.
        - People, and blocks: who could give the access (administrator or
          owner authority, or a delegable grant). A person shares their own
          folder through owner authority (decision D15).
        - A person's own tool (``OwnerScope.PERSON``): see
          ``person_owned_refusal``.
        - On-disk folder checks run only after authority checks pass so
          unauthorized callers never get an existence or spelling oracle.
        """

        authority_refusal = self.grant_authority_refusal(person, spec)
        if authority_refusal:
            return authority_refusal
        return self.folder_target_refusal(spec.target, for_block=spec.kind is GrantKind.BLOCK)

    def hand_down(
        self,
        grantor: AgentPrincipal,
        spec: GrantV1,
        *,
        task_id: str | None,
        person_id: str | None = None,
        automatic_only: bool = False,
        disk: HandDownDiskCheck = "always",
    ) -> GrantV1:
        """An agent hands on access it holds for ``person_id``'s work; returns the grant (active or pending).

        The child serves the same person's work as its parent (decision D13,
        rule 8 of section 5.2), so a worker never gets from a hand-down what
        another person authorized. ``disk`` controls on-disk folder validation:
        ``"always"`` checks every hand-down; ``"pending_only"`` never touches
        the disk and makes only a ``PENDING`` hand-down (its target is checked
        when it is approved), refusing one that would be ``ACTIVE`` at once,
        because storing active access unchecked could grant a file path; and
        ``"never"`` skips disk checks.
        """

        stored = self._prepare_hand_down(
            grantor, spec, task_id=task_id, person_id=person_id, automatic_only=automatic_only, disk=disk
        )
        # A hand-down waiting for approval is not access yet; it joins the
        # entry when approved (approve_pending).
        return self._store_grant(stored) if stored.status is GrantStatus.ACTIVE else self.store.create(stored)

    @staticmethod
    def _automatic_hand_down_parents(grants: list[GrantV1], covering_ids: tuple[str, ...]) -> tuple[str, ...]:
        parents = tuple(
            grant.grant_id
            for grant in grants
            if grant.grant_id in covering_ids and grant.delegation_mode is DelegationMode.AUTOMATIC
        )
        if not parents:
            raise HandDownRefused("The access it could come from says to ask a person each time.")
        return parents

    def _prepare_hand_down(
        self,
        grantor: AgentPrincipal,
        spec: GrantV1,
        *,
        task_id: str | None,
        person_id: str | None,
        automatic_only: bool,
        disk: HandDownDiskCheck = "always",
    ) -> GrantV1:
        """Check delegation and construct its child without changing stored authority."""

        if spec.subject in grantor.subjects()[:2]:
            raise HandDownRefused("Nobody hands access to themselves.")
        if spec.lifetime is GrantLifetime.ONE_TIME and spec.delegation_depth:
            raise HandDownRefused("One-time access cannot be handed on.")
        if spec.kind is not GrantKind.ACCESS:
            raise HandDownRefused("Only access can be handed on.")
        worker_refusal = self.operation_refusal(spec) or self.worker_lasting_refusal(
            spec.model_copy(update={"for_person_id": person_id})
        )
        if worker_refusal:
            raise HandDownRefused(worker_refusal)
        grants = self._principal_grants(grantor, task_id=task_id, person_id=person_id)
        check = self._delegate_check(
            principal=grantor.uid(),
            principal_entities=agent_entities(grantor),
            grants=grants,
            level=spec.level,
            target=spec.target,
            task_id=task_id,
        )
        if not check.allowed:
            raise HandDownRefused(
                f"{grantor.agent_type} holds no {spec.level.value} access to {spec.target.id} that it may hand on."
            )
        _refuse_folder_with_block_inside(grantor, spec.target, grants)
        parents = self._automatic_hand_down_parents(grants, check.grant_ids) if automatic_only else check.grant_ids
        parent, spec = self._hand_down_parent(
            grantor, spec.model_copy(update={"for_person_id": person_id}), grants, parents
        )
        status = GrantStatus.PENDING if parent.delegation_mode is DelegationMode.ASK_OWNER else GrantStatus.ACTIVE
        if disk == "pending_only" and status is GrantStatus.ACTIVE:
            # The requester cannot read the folder holding the target, so its
            # reply must not depend on the disk, and active access is never
            # stored without the folder check: a person decides instead.
            raise HandDownRefused(
                "The requester cannot read the folder holding this path, so a person checks and decides it."
            )
        if disk == "always":
            self.check_folder_target(spec.target, for_block=False)
        child = spec.model_copy(
            update={
                "grant_id": new_id("grant"),
                "team_id": self.team_id,
                "parent_grant_id": parent.grant_id,
                "for_person_id": parent.for_person_id,
                # Recorded by agent type: grants go to types, and an agent's
                # instance id changes when it restarts.
                "granted_by": grantor.type_subject(),
                "status": status,
                "created_at_utc": self.clock(),
            }
        )
        return GrantV1.model_validate(child.model_dump())

    def _hand_down_parent(
        self, grantor: AgentPrincipal, spec: GrantV1, grants: list[GrantV1], covering_ids: tuple[str, ...]
    ) -> tuple[GrantV1, GrantV1]:
        """The broadest covering delegable grant whose rules the child satisfies, and the child for it.

        Every covering parent is tried, not only the broadest (lab finding 6).
        Access for one task handed down from access that lasts until a set time
        ends then at the latest (its expiry is capped at the parent's), since a
        hand-down never outlives what it comes from.
        """

        by_id = {grant.grant_id: grant for grant in grants}
        parents = [by_id[grant_id] for grant_id in covering_ids if grant_id in by_id and by_id[grant_id].delegation_depth >= 1]
        parents.sort(
            key=lambda grant: (
                LIFETIME_RANK[grant.lifetime],
                grant.expires_at_utc or datetime.max.replace(tzinfo=timezone.utc),
                grant.delegation_depth,
            ),
            reverse=True,
        )
        def capped(parent: GrantV1) -> GrantV1:
            if spec.lifetime not in TASK_BOUND_LIFETIMES or parent.expires_at_utc is None:
                return spec
            ends = min(spec.expires_at_utc or parent.expires_at_utc, parent.expires_at_utc)
            return spec.model_copy(update={"expires_at_utc": ends})

        problems_by_parent = [
            (parent, child, attenuation_problems(parent, child, grantor=grantor, role_of=self.agent_role_of))
            for parent in parents
            for child in [capped(parent)]
        ]
        passing = [(parent, child) for parent, child, problems in problems_by_parent if not problems]
        if not passing:
            detail = ", ".join(problems_by_parent[0][2]) if problems_by_parent else "no covering grant"
            raise HandDownRefused(f"The hand-down must narrow the access it comes from ({detail}).")
        return passing[0]

    def approve_pending(self, person: PersonPrincipal, grant_id: str) -> GrantV1:
        """The target's approver approves a pending hand-down within the rules."""

        grant = self.store.get(grant_id)
        # The store finds a grant by id alone. The reviewer's authority below is
        # decided in this team, so another team's hand-down is refused here like
        # a missing one (as ``revoke_by_person`` does).
        if grant is None or grant.team_id != self.team_id or grant.status is not GrantStatus.PENDING:
            raise HandDownRefused("That hand-down is not waiting for approval.")
        if self.grant_authority_refusal(person, grant) is not None:
            raise HandDownRefused("Only the target's approver can approve this hand-down.")
        self.check_folder_target(grant.target, for_block=grant.kind is GrantKind.BLOCK)
        actor = SubjectRefV1(kind=SubjectKind.USER, id=person.person_id)
        active = grant.model_copy(update={"status": GrantStatus.ACTIVE})
        # Planned inside the store's write transaction, as in _store_grant.
        approved, activated = self.store.approve_pending(
            grant_id, actor=actor, at=self.clock(), plan=lambda: self.plan_grants([active])
        )
        if not activated:
            # Access already in force covers it: the waiting hand-down was not needed and is denied.
            self.store.after_commit(
                lambda: logger.info(
                    "An approved hand-down was already covered. event=grant_already_covered grant_id=%s "
                    "covered_by=%s",
                    grant_id,
                    approved.grant_id,
                )
            )
        return approved

    def revoke(self, grant_id: str, *, actor: SubjectRefV1) -> list[str]:
        """Revoke without an authority check; for trusted code that already checked."""

        return self.store.revoke(grant_id, actor=actor, at=self.clock())

    def end_task_grants(self, task_ids: Iterable[str]) -> list[str]:
        """End the grants bound to tasks that ended (lifetime task or one time).

        Such a grant only ever counted inside its own task, so ending it takes
        nothing away; it keeps the Access page and ``/access list`` from
        showing access that no longer works.
        """

        wanted = sorted({task_id for task_id in task_ids if task_id})
        ended = self.store.end_task_grants(self.team_id, wanted, at=self.clock())
        if ended:
            logger.info(
                "Task-bound access ended with its task. event=task_grants_ended task_ids=%s grant_ids=%s",
                ",".join(wanted),
                ",".join(ended),
            )
        return ended

    def may_revoke(
        self,
        person: PersonPrincipal,
        grant: GrantV1,
        *,
        could_give: Callable[[TargetRefV1, AccessLevel, str | None, str | None], bool] | None = None,
    ) -> bool:
        """Whether a person may revoke a grant: they gave it, or they could give it.

        Blocks have their own, narrower rule (``AccessRequests.may_unblock``).
        ``could_give`` lets a caller that checks many grants reuse its own
        cached ``may_give`` answers, including whose work the grant serves;
        the rule stays this one.
        """

        if grant.kind is GrantKind.BLOCK:
            return False
        if grant.granted_by == SubjectRefV1(kind=SubjectKind.USER, id=person.person_id):
            return True
        # A person may always withdraw what serves their own work (decision D13).
        if grant.for_person_id == person.person_id:
            return True
        check = could_give or (
            lambda target, level, task_id, for_person_id: self.may_give(
                person, target, level, task_id=task_id, for_person_id=for_person_id
            )
        )
        return check(grant.target, grant.level, grant.task_id, grant.for_person_id)

    def revoke_by_person(self, person: PersonPrincipal, grant_id: str) -> list[str]:
        """A person removes access: the grant's whole entry (``entry_grants``) and what was handed on from it.

        Removing one grant of an entry while another kept giving the access is
        what people could not see, so the entry goes as a whole. The person
        must be allowed to revoke every grant in it; otherwise nothing changes.
        """

        grant = self.store.get(grant_id)
        if grant is None or grant.team_id != self.team_id:
            raise HandDownRefused("There is no such grant in this team.")
        if grant.kind is GrantKind.BLOCK:
            # Removing a block widens access, so it has its own rule
            # (access_control.requests.AccessRequests.unblock).
            raise HandDownRefused(f"{grant_id} is a block; remove it with unblock.")
        entry = self.entry_grants(grant)
        refused = [held for held in entry if not self.may_revoke(person, held)]
        if refused:
            if any(held.grant_id == grant_id for held in refused):
                raise HandDownRefused(
                    "Only the person who gave this access, or someone who could give it, can revoke it."
                )
            raise HandDownRefused(
                "Part of this access was given by someone whose access you cannot remove, so none of it was "
                "removed. Ask a team administrator to remove it."
            )
        actor = SubjectRefV1(kind=SubjectKind.USER, id=person.person_id)
        return self.store.revoke_all(self.team_id, [held.grant_id for held in entry], actor=actor, at=self.clock())


def _one_time_grant_priority(grant: GrantV1, held_ids: frozenset[str]) -> _GrantPriority:
    """Deterministic preference order when multiple one-time grants allow a side.

    Lower tuple wins: grants already held by this call's ``operation_id`` first
    (zero new uses spent), then person grants bound to this requesting agent
    type (preserving general unbound person grants), then lowest access level
    (preserving higher-privilege one-time grants), then narrowest target
    (deepest folder first), then soonest-expiring, then oldest (FIFO), then
    grant id.
    """

    folder_depth = -grant.target.id.count("/") if grant.target.kind is TargetKind.FOLDER else 0
    return (
        0 if grant.grant_id in held_ids else 1,
        0 if grant.for_agent_type is not None else 1,
        grant.level.rank,
        _TARGET_NARROWNESS.get(grant.target.kind, 4),
        folder_depth,
        grant.expires_at_utc or _FAR_FUTURE,
        grant.created_at_utc,
        grant.grant_id,
    )


def _deduplicated_grant_priorities(
    matched: Sequence[GrantV1], held_ids: frozenset[str]
) -> tuple[tuple[str, _GrantPriority], ...]:
    priorities: dict[str, _GrantPriority] = {}
    for grant in matched:
        prio = _one_time_grant_priority(grant, held_ids)
        existing = priorities.get(grant.grant_id)
        if existing is None or prio < existing:
            priorities[grant.grant_id] = prio
    return tuple(sorted(priorities.items(), key=lambda pair: pair[1]))


def _has_active_one_time_folder_grant(grants: Sequence[GrantV1]) -> bool:
    """Whether ``grants`` contains an unspent one-time folder or file access grant."""

    return any(
        grant.kind is GrantKind.ACCESS
        and grant.lifetime is GrantLifetime.ONE_TIME
        and grant.uses_remaining is not None
        and grant.uses_remaining > 0
        and not grant.grant_id.startswith(SHARED_GRANT_PREFIX)
        and grant.target.kind in {TargetKind.FOLDER, TargetKind.FILE}
        for grant in grants
    )


def _select_side_grant(
    result: _SideResult,
    grants: list[GrantV1],
    *,
    held_ids_loader: Callable[[], frozenset[str]] = _empty_held_ids,
) -> _SideRequirement | None:
    """Return the one-time grant requirement for an allowed side, or ``None`` if no one-time use is needed.

    - Any grant id in ``result.grant_ids`` missing from ``grants`` fails closed
      (raises ``MissingEvaluatedGrantsError``).
    - Any built-in unlimited Cedar permit (``std:admin``, ``std:owner``,
      ``std:task-person-folder``, ``std:owner-credential``) means consume nothing.
    - Any matched grant without a use limit (``uses_remaining is None``,
      including standard role grants and lasting/task grants) or synthetic
      shared-folder copy (``SHARED_GRANT_PREFIX``) means consume nothing.
    - Otherwise every matched permit is a one-time grant; record the full
      matched set with priorities (preferring grants already held by
      ``operation_id`` first) so batch minimization can pick one minimal cover.
    """

    if not result.allowed:
        return None
    unique_ids = tuple(dict.fromkeys(result.grant_ids))
    by_id = {grant.grant_id: grant for grant in grants}
    missing = tuple(grant_id for grant_id in unique_ids if grant_id not in by_id)
    if missing:
        logger.error(
            "Access evaluation matched grant ids missing from the evaluated grant list; refusing fail-closed. "
            "event=missing_evaluated_grants missing_grant_ids=%s",
            ",".join(missing),
        )
        raise MissingEvaluatedGrantsError(missing)
    if any(not policy_id.startswith(_GRANT_POLICY_PREFIXES) for policy_id in result.policy_ids):
        return None
    matched = [by_id[grant_id] for grant_id in unique_ids]
    if not matched:
        logger.error(
            "Access evaluation returned allow with no determining policies or grants; refusing fail-closed. "
            "event=missing_evaluated_grants policy_ids=%s",
            ",".join(result.policy_ids),
        )
        raise MissingEvaluatedGrantsError(())
    if any(
        grant.uses_remaining is None or grant.grant_id.startswith(SHARED_GRANT_PREFIX)
        for grant in matched
    ):
        return None
    ordered = _deduplicated_grant_priorities(matched, held_ids_loader())
    return _SideRequirement(grant_priorities=ordered)


def _build_allowed_evaluation(
    base: dict[str, Any],
    agent_result: _SideResult | None,
    agent_grants: list[GrantV1],
    person_result: _SideResult | None,
    person_grants: list[GrantV1],
    *,
    held_ids_loader: Callable[[], frozenset[str]] = _empty_held_ids,
) -> _EvaluatedDecision:
    try:
        agent_req = (
            _select_side_grant(agent_result, agent_grants, held_ids_loader=held_ids_loader)
            if agent_result is not None
            else None
        )
        person_req = (
            _select_side_grant(person_result, person_grants, held_ids_loader=held_ids_loader)
            if person_result is not None
            else None
        )
    except MissingEvaluatedGrantsError:
        return _EvaluatedDecision(
            AccessDecisionV1(
                allowed=False,
                **base,
                reason="The access check could not verify the grants that allowed this call, so it was refused.",
                next_step="Try again or ask a team administrator to check the access state.",
            )
        )
    side_requirements = tuple(req for req in (agent_req, person_req) if req is not None)
    to_consume = tuple(dict.fromkeys(req.grant_priorities[0][0] for req in side_requirements))
    return _EvaluatedDecision(
        AccessDecisionV1(
            allowed=True,
            **base,
            reason="allowed",
            agent_grant_ids=agent_result.grant_ids if agent_result else (),
            person_grant_ids=person_result.grant_ids if person_result else (),
        ),
        to_consume=to_consume,
        side_requirements=side_requirements,
        has_active_one_time_folder_grant=_has_active_one_time_folder_grant((*agent_grants, *person_grants)),
    )


def _collect_batch_requirements(
    evaluated: tuple[_EvaluatedDecision, ...],
) -> tuple[list[frozenset[str]], dict[str, _GrantPriority]]:
    requirements: list[frozenset[str]] = []
    priorities: dict[str, _GrantPriority] = {}
    all_reqs = [req for item in evaluated for req in item.side_requirements if req.grant_priorities]
    for req in all_reqs:
        requirements.append(frozenset(gid for gid, _ in req.grant_priorities))
        for gid, prio in req.grant_priorities:
            if gid not in priorities or prio < priorities[gid]:
                priorities[gid] = prio
    return requirements, priorities


def _greedy_best_grant(
    uncovered: Sequence[frozenset[str]],
    priorities: dict[str, _GrantPriority],
) -> str:
    counts: dict[str, int] = {}
    for req in uncovered:
        for gid in req:
            counts[gid] = counts.get(gid, 0) + 1
    return min(counts, key=lambda gid: (-counts[gid], priorities[gid]))


def _greedy_cover_into(
    uncovered: list[frozenset[str]],
    priorities: dict[str, _GrantPriority],
    selected: list[str],
    selected_set: set[str],
) -> None:
    while uncovered:
        best = _greedy_best_grant(uncovered, priorities)
        selected.append(best)
        selected_set.add(best)
        uncovered = [req for req in uncovered if best not in req]


def _prune_redundant_grants(
    selected: Sequence[str],
    selected_set: set[str],
    requirements: Sequence[frozenset[str]],
    priorities: dict[str, _GrantPriority],
) -> frozenset[str]:
    pruned = set(selected_set)
    for gid in sorted(selected, key=priorities.__getitem__, reverse=True):
        without = pruned - {gid}
        if all(not req.isdisjoint(without) for req in requirements):
            pruned = without
    return frozenset(pruned)


def _solve_grant_cover(
    requirements: Sequence[frozenset[str]],
    priorities: dict[str, _GrantPriority],
    held_ids: frozenset[str],
) -> frozenset[str]:
    selected: list[str] = []
    selected_set: set[str] = set()

    # 1. Cover requirements that already have a grant held by operation_id using held grants only.
    held_uncovered = [req & held_ids for req in requirements if not req.isdisjoint(held_ids)]
    _greedy_cover_into(held_uncovered, priorities, selected, selected_set)

    # 2. Forced unspent grants: any remaining requirement with only one grant must spend it.
    uncovered = [req for req in requirements if req.isdisjoint(selected_set)]
    forced = sorted({next(iter(req)) for req in uncovered if len(req) == 1}, key=priorities.__getitem__)
    for gid in forced:
        if gid not in selected_set:
            selected.append(gid)
            selected_set.add(gid)

    # 3. Greedy set cover on remaining uncovered requirements (ties broken by priority).
    _greedy_cover_into([req for req in requirements if req.isdisjoint(selected_set)], priorities, selected, selected_set)

    # 4. Redundancy prune: drop lower-priority (unspent first, held last) grants while keeping full coverage.
    return _prune_redundant_grants(selected, selected_set, requirements, priorities)


def _assign_item_cover(
    item: _EvaluatedDecision,
    selected_set: frozenset[str],
) -> _EvaluatedDecision:
    if not item.side_requirements:
        return item
    picks: list[str] = []
    for req in item.side_requirements:
        # req.grant_priorities is already sorted by priority ascending.
        chosen = next((gid for gid, _ in req.grant_priorities if gid in selected_set), None)
        if chosen is None:
            raise RuntimeError("Batch one-time grant cover did not satisfy a side requirement.")
        picks.append(chosen)
    new_consume = tuple(dict.fromkeys(picks))
    if new_consume == item.to_consume:
        return item
    return replace(item, to_consume=new_consume)


def _drop_grant_candidate(
    evaluated: tuple[_EvaluatedDecision, ...],
    lost_grant_id: str,
) -> tuple[_EvaluatedDecision, ...] | None:
    """Remove ``lost_grant_id`` from every side requirement, or return None if any side has no alternative."""

    updated: list[_EvaluatedDecision] = []
    removed_any = False
    for item in evaluated:
        if not item.side_requirements:
            updated.append(item)
            continue
        new_reqs: list[_SideRequirement] = []
        for req in item.side_requirements:
            filtered = tuple((gid, prio) for gid, prio in req.grant_priorities if gid != lost_grant_id)
            if len(filtered) != len(req.grant_priorities):
                removed_any = True
            if not filtered:
                return None
            new_reqs.append(_SideRequirement(grant_priorities=filtered))
        new_consume = tuple(dict.fromkeys(req.grant_priorities[0][0] for req in new_reqs))
        updated.append(
            replace(
                item,
                to_consume=new_consume,
                side_requirements=tuple(new_reqs),
            )
        )
    return tuple(updated) if removed_any else None


def _minimize_batch_consumption(
    evaluated: tuple[_EvaluatedDecision, ...],
    held_ids_loader: Callable[[], frozenset[str]],
) -> tuple[_EvaluatedDecision, ...]:
    """Solve a greedy set cover over every check's matched one-time grants in the batch.

    Prefers grants already held by ``operation_id`` (zero new uses spent), then
    forced singletons, then grants covering the most remaining checks (ties
    broken by ``_one_time_grant_priority``), followed by redundancy pruning.
    """

    requirements, priorities = _collect_batch_requirements(evaluated)
    if len(requirements) <= 1:
        return evaluated

    selected_set = _solve_grant_cover(requirements, priorities, held_ids_loader())
    return tuple(_assign_item_cover(item, selected_set) for item in evaluated)


def _person_id(person: PersonPrincipal | None) -> str | None:
    return person.person_id if person is not None else None


def _in_person_folder(target: TargetRefV1) -> bool:
    return target.kind in {TargetKind.FOLDER, TargetKind.FILE} and target.id.split("/", 1)[0] == FOLDER_ROOT_USERS


def _lasting_consent(grant: GrantV1) -> bool:
    """A lasting agent grant for one person's work: the team lead's standing access (see ``agent_grants``).

    Task-bound grants, a schedule's access, the team's defaults (for everyone's
    work) and standard access are not.
    """

    return (
        grant.kind is GrantKind.ACCESS
        and grant.for_person_id is not None
        and grant.lifetime not in TASK_BOUND_LIFETIMES
        and grant.subject.kind is not SubjectKind.SCHEDULE
        and not is_standard_grant(grant.grant_id)
    )


def _target_covers(parent: TargetRefV1, child: TargetRefV1) -> bool:
    if parent == child:
        return True
    folder_kinds = {TargetKind.FOLDER, TargetKind.FILE}
    if parent.kind in folder_kinds or child.kind in folder_kinds:
        # A folder covers itself and everything below it; a file covers only itself.
        if parent.kind is TargetKind.FILE:
            return parent == child
        return parent.kind is TargetKind.FOLDER and child.kind in folder_kinds and covers(parent.id, child.id)
    if parent.kind is TargetKind.TOOL and child.kind is TargetKind.OPERATION:
        return child.id.split("#", 1)[0] == parent.id
    # Tool sets cover their tools; the catalog decides membership and Cedar
    # already proved coverage, so a narrower child under a set is accepted.
    return parent.kind is TargetKind.TOOL_SET and child.kind in {TargetKind.TOOL, TargetKind.OPERATION, TargetKind.TOOL_SET} and parent != child


def attenuation_problems(
    parent: GrantV1,
    child: GrantV1,
    *,
    grantor: AgentPrincipal,
    role_of: Callable[[str], str] = lambda agent_type: "worker",
) -> list[str]:
    """Why ``child`` does not narrow ``parent`` (empty when it does); rules 2-9."""

    problems: list[str] = []
    if not _target_covers(parent.target, child.target):
        problems.append("target")
    if child.level.rank > parent.level.rank:
        problems.append("level")
    if LIFETIME_RANK[child.lifetime] > LIFETIME_RANK[parent.lifetime]:
        problems.append("lifetime")
    if parent.expires_at_utc is not None and (
        child.expires_at_utc is None or child.expires_at_utc > parent.expires_at_utc
    ):
        problems.append("expiry")
    if parent.task_id and child.task_id != parent.task_id:
        problems.append("task")
    if parent.for_person_id is not None and child.for_person_id != parent.for_person_id:
        problems.append("person")
    if child.delegation_depth > parent.delegation_depth - 1:
        problems.append("delegation_depth")
    if parent.delegate_to and not _recipient_allowed(parent.delegate_to, child.subject, grantor.team_id, role_of):
        problems.append("recipient")
    return problems


def _recipient_allowed(
    allowed: tuple[SubjectRefV1, ...], recipient: SubjectRefV1, team_id: str, role_of: Callable[[str], str]
) -> bool:
    """Whether ``recipient`` is one of the allowed subjects or inside one of them."""

    if recipient in allowed:
        return True
    covering = {SubjectRefV1(kind=SubjectKind.TEAM, id=team_id)}
    if recipient.kind is SubjectKind.AGENT_TYPE:
        agent_type = recipient.id.split("/", 1)[-1]
        covering.add(SubjectRefV1(kind=SubjectKind.ROLE, id=f"{team_id}/{role_of(agent_type)}"))
    return any(subject in covering for subject in allowed)


def _blocking_targets(blocking: tuple[str, ...], grants: Iterable[GrantV1]) -> tuple[str, ...]:
    """Target ids of the active block grants named in ``blocking``, in order without duplicates."""

    by_id = {grant.grant_id: grant.target.id for grant in grants}
    targets: list[str] = []
    seen: set[str] = set()
    for grant_id in _blocks(blocking):
        target_id = by_id.get(grant_id)
        if target_id and target_id not in seen:
            seen.add(target_id)
            targets.append(target_id)
    return tuple(targets)


def _folder_refusal(
    agent_type: str,
    level: AccessLevel,
    folder_id: str,
    target_id: str,
    result: _SideResult,
    other_person: bool,
    block_targets: tuple[str, ...] = (),
) -> str:
    if other_person:
        return f"{target_id} is in another person's private folder, and its owner has not shared it at this level."
    if _blocks(result.blocking):
        if block_targets and block_targets != (target_id,):
            text = (
                f"{agent_type} needs {level.value} access to {target_id}. "
                f"It is blocked by a block on {', '.join(block_targets)}."
            )
        else:
            text = f"{agent_type} needs {level.value} access to {target_id}. It is blocked."
    else:
        text = f"{agent_type} needs {level.value} access to the folder {folder_id}."
    if result.error:
        text += " The access check could not run."
    return text


def _folder_next_step(
    agent_type: str,
    level: AccessLevel,
    folder_id: str,
    target_id: str,
    result: _SideResult,
    other_person: bool,
    block_targets: tuple[str, ...] = (),
) -> str:
    if other_person:
        return (
            "Only its owner can share it, with the person you work for (/share in chat or the workspace "
            "browser). Work in this person's folder or the shared team/ and agents/ folders meanwhile."
        )
    if _blocks(result.blocking):
        by_block = f" on {', '.join(block_targets)}" if block_targets and block_targets != (target_id,) else ""
        return (
            f"A block{by_block} stops {agent_type} from using {target_id}; asking for access will not change that. "
            "Tell the person you work for; only a person can remove the block."
        )
    return (
        f"Call request_access with folder={folder_id!r} and level={level.value!r}, saying why you need it; "
        f"TeamLead or a person who can give {level.value} access to it decides."
    )


def _person_folder_refusal(
    level: AccessLevel,
    folder_id: str,
    target_id: str,
    blocked: bool,
    other_person: bool,
    block_targets: tuple[str, ...] = (),
) -> tuple[str, str]:
    shown = target_id if blocked or other_person else folder_id
    if blocked:
        if block_targets and block_targets != (target_id,):
            block_desc = ", ".join(block_targets)
            return (
                f"The person this task works for is blocked from {target_id} by a block on {block_desc}, "
                "and agents never exceed their person.",
                f"Ask a team administrator to remove the block on {block_desc} for them.",
            )
        return (
            f"The person this task works for is blocked from {shown}, and agents never exceed their person.",
            f"Ask a team administrator to remove the block on {shown} for them.",
        )
    return (
        f"The person this task works for does not have {level.value} access to {shown}, "
        "and agents never exceed their person.",
        f"Ask a team administrator to give them {level.value} access to {shown}.",
    )


def _refuse_folder_with_block_inside(grantor: AgentPrincipal, target: TargetRefV1, grants: Iterable[GrantV1]) -> None:
    """Raise ``HandDownBlockedInside`` when the grantor is blocked from a path inside the folder it would hand on.

    Cedar refuses the hand-down of a folder the grantor is blocked from, or
    one below such a folder, but a block on a file or subfolder inside it does
    not stop the folder itself. The folder handed on would carry that path to
    the worker, who holds no block on it, so a worker would get what its
    grantor may not use (AGENTS.md: a worker gets what the team lead may hand
    on). Same rule as the sandbox's (``access_control.folders.paths_inside``).
    Fails closed: a block whose target id cannot be read refuses the hand-down
    with a plain ``HandDownRefused``, which no caller turns into a grant.
    """

    if target.kind is not TargetKind.FOLDER:
        return
    blocks = [
        grant
        for grant in grants
        if grant.kind is GrantKind.BLOCK and grant.target.kind in {TargetKind.FOLDER, TargetKind.FILE}
    ]
    try:
        inside = paths_inside(target.id, [grant.target.id for grant in blocks])
    except FolderIdError as exc:
        logger.warning(
            "A block's target is not a folder id, so a folder cannot be handed on. "
            "event=hand_down_invalid_block_target grantor_type=%s target=%s why=%s",
            grantor.agent_type,
            target.id,
            exc,
        )
        raise HandDownRefused(
            f"{target.id} cannot be handed on: a block on {grantor.agent_type} names a path that cannot be read ({exc})."
        ) from exc
    if not inside:
        return
    block_ids = tuple(grant.grant_id for grant in blocks if grant.target.id in inside)
    logger.info(
        "A folder holding a path the grantor is blocked from is not handed on. "
        "event=hand_down_refused_block_inside grantor_type=%s target=%s blocked_paths=%s block_ids=%s",
        grantor.agent_type,
        target.id,
        ",".join(inside),
        ",".join(block_ids),
    )
    raise HandDownBlockedInside(
        f"{grantor.agent_type} is blocked from {', '.join(inside)} inside {target.id}, so it may not hand on "
        f"{target.id}. Hand on a folder that does not contain the blocked path, or ask a person.",
        blocked_paths=tuple(inside),
        block_ids=block_ids,
    )


def _blocked_direct_children(folder_id: str, grants: Iterable[GrantV1]) -> frozenset[str] | None:
    """Direct child paths of ``folder_id`` targeted by an active block grant, or ``None`` on invalid ids."""

    blocked: set[str] = set()
    for grant in grants:
        if grant.kind is not GrantKind.BLOCK or grant.target.kind not in {TargetKind.FOLDER, TargetKind.FILE}:
            continue
        try:
            target_chain = folder_chain(grant.target.id)
        except FolderIdError:
            logger.warning(
                "Skipping folder allowance reuse due to invalid block target id. "
                "event=folder_allowance_invalid_block_target grant_id=%s target_id=%s",
                grant.grant_id,
                grant.target.id,
            )
            return None
        if len(target_chain) > 1 and target_chain[1] == folder_id:
            blocked.add(target_chain[0])
    return frozenset(blocked)


def _normalize_policy_ids(policy_ids: Iterable[str]) -> tuple[str, ...]:
    """Map secondary ``block-file:<id>`` links onto ``block:<id>`` and deduplicate in order."""

    normalized: list[str] = []
    seen: set[str] = set()
    for item in policy_ids:
        if item.startswith(FILE_BLOCK_POLICY_PREFIX):
            item = f"{BLOCK_POLICY_PREFIX}{item[len(FILE_BLOCK_POLICY_PREFIX):]}"
        if item not in seen:
            seen.add(item)
            normalized.append(item)
    return tuple(normalized)


def _blocks(policy_ids: tuple[str, ...]) -> tuple[str, ...]:
    """The block grant ids among the policies that denied a request."""

    return tuple(item.split(":", 1)[1] for item in policy_ids if item.startswith(BLOCK_POLICY_PREFIX))


def _merge_entities(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate entities by uid (the same role or team may appear twice)."""

    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for entity in entities:
        key = (entity["uid"]["type"], entity["uid"]["id"])
        if key in merged:
            existing = merged[key]
            parents = existing["parents"] + [p for p in entity["parents"] if p not in existing["parents"]]
            merged[key] = {**existing, "attrs": {**entity["attrs"], **existing["attrs"]}, "parents": parents}
        else:
            merged[key] = entity
    return list(merged.values())


__all__ = [
    "FILES_TOOL_ID",
    "REASON_ACCESS_DENIED",
    "UNCONFINED_EXECUTION_OPERATION",
    "UNCONFINED_EXECUTION_TOOL_ID",
    "AccessDenied",
    "AccessService",
    "FolderCheck",
    "PlannedFolderChecks",
    "FolderTargetRefused",
    "HandDownBlockedInside",
    "HandDownDiskCheck",
    "HandDownRefused",
    "MissingEvaluatedGrantsError",
    "OperationCheck",
    "attenuation_problems",
]
