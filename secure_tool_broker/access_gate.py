"""The broker's access check for every agent broker action and MCP operation.

For each request it:

1. checks that the calling process may act as the named agent type
   (``access_control.caller_tokens``: a separately started agent process may
   only act as its own type; the manager process runs the team lead and the
   workers inside it);
2. checks who the task works for, from its signed task context or its
   scheduled run identity (``access_control.task_identity``, the same check
   the agents' access hook uses), and that the person and team it names are
   the ones the request claims to act for; identity is enforced in both
   authorization modes (plan section 11);
3. resolves the operation and level from the current tool catalog;
4. refuses requests to hosts no web API tool (``http:*``) covers and
   unparsed CLI command lines (``command_line_rejected``), in both modes;
5. when authorization is enabled, asks the access service for the agent side
   and the person side (``access_control.decisions``), evaluating Cedar fresh
   on every request and — only for the explicit hook-handoff allowlist
   (``fn:execution_control``, ``http:exa``, ``http:brave-search``,
   ``http:crawl4ai``, ``procedure:tool_setup``) when a trusted caller carries
   its active hook ``call_operation_id`` — claiming a matching unclaimed
   hook-held one-time use at most once via ``HeldUseMatch``;
6. for a tool that uses a linked credential, finds the account link: the
   person's own link first, then the team's (``AccountLinkV1``) while the team
   shares the service (``access_control.account_sharing``; a private
   service never uses the team's account). Links choose the credential; they
   never grant access. A tool a person signs in to that also takes the team's
   account (X, ``ua_kernel.auth_methods``) gets only the team's link here,
   and only while shared: the executor uses the person's own sign-in first.

The person and their roles come only from the signed context, never from
request fields. People acting directly through the gateway (sign-in, credential
forms, approved sign-ups) do not pass through this check: the gateway is the
authority that vouches for people, and those actions concern the person's own
accounts, not tools used by agents.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from access_catalog.catalog import (
    BROKER_HOOK_HANDOFF_TOOL_IDS,
    EXECUTION_CONTROL_TOOL_ID,
    UNLISTED_WEB_TOOL,
    CatalogSource,
    ToolCatalog,
    mcp_tool_id,
)
from access_control.account_sharing import TeamAccountSharing, fixed_sharing, fixed_sharing_text
from access_control.action_binding import compute_action_digest, verify_one_time_grant_binding
from access_control.caller_tokens import BrokerCaller
from access_control.cedar import CedarAccessClient
from access_control.data_folders import folder_roots_provider
from access_control.decisions import FILES_TOOL_ID, REASON_ACCESS_DENIED, AccessService
from access_control.entities import AgentPrincipal, PersonPrincipal, agent_role_resolver
from access_control.authority_verifier import AuthorityTokenVerifier, TrustProvider
from ua_kernel.ports.identity import IdentityRejected
from access_control.task_identity import (
    ScheduleRunLookup,
    job_schedule_id,
    resolve_task_identity,
    resolve_task_identity_async,
)
from custom_messages.contracts.access_v2 import (
    REASON_ACCOUNT_LINK_CREDENTIAL_EXPIRED,
    REASON_ACCOUNT_LINK_MISSING,
    REASON_ACCOUNT_LINK_OUTDATED,
    REASON_GATE_LINK_MISSING,
    AccessDecisionV1,
    AccessLevel,
    AccountLinkV1,
    AccountMode,
    AccountSharing,
    GrantLifetime,
    LinkOwnerKind,
    LinkPurpose,
    OperationResolutionV1,
    ToolDefinitionV1,
    injections_match,
)
from secure_tool_broker.account_links import ACCESS_STORE_MISSING_NEXT_STEP, ACCESS_STORE_MISSING_TEXT
from secure_tool_broker.cli_passthrough import REASON_COMMAND_LINE_REJECTED
from secure_tool_broker.credential_catalog import linked_credential_state
from secure_tool_broker.tool_setup_tracking import note_gate_link_missing, note_link_missing
from ua_kernel.auth_methods import tool_sign_in
from custom_messages.contracts.chat_commands import link_command
from storage.access_repository import AccessRepository
from storage.config import StorageSettings
from storage.team_custody_fsm import STATE_CLAIMED
from storage.team_custody_repository import TeamCustodyRepository

logger = logging.getLogger(__name__)

REASON_IDENTITY_REJECTED = "access_identity_rejected"
REASON_UNLISTED_HOST = "access_unlisted_host"
_EXECUTION_CONTROL_TOOL_ID = EXECUTION_CONTROL_TOOL_ID
# Backing broker tools whose agent-side function tools bundle the broker check
# into the pre-tool hook's decide_all batch and forward the active call's
# call_operation_id so the broker claims the hook-held one-time use once.
_BROKER_HOOK_HANDOFF_TOOL_IDS = BROKER_HOOK_HANDOFF_TOOL_IDS
_MAX_CALL_OPERATION_ID_LEN = 256
# Hook operations whose held one-time use may be claimed by a broker action
# executed inside that same tool call (in addition to exact operation matches).
_BROKER_HOOK_OPERATION_ALIASES: Mapping[tuple[str, str], tuple[str, ...]] = {
    (_EXECUTION_CONTROL_TOOL_ID, "probe_execution_ssh_host_key"): (
        "probe_execution_ssh_host_key",
        "plan_execution_ssh_target",
    ),
}


@dataclass(frozen=True)
class GateResult:
    allowed: bool
    reason_code: str = ""
    message: str = ""
    next_step: str = ""
    resolution: OperationResolutionV1 | None = None
    person_id: str | None = None
    work_id: str | None = None
    person_roles: tuple[str, ...] = ()
    schedule_id: str | None = None
    account_link: AccountLinkV1 | None = None
    gate_link: AccountLinkV1 | None = None
    action_digest: str | None = None

    def as_error(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"error": self.message, "reason_code": self.reason_code}
        if self.next_step:
            payload["next_step"] = self.next_step
        if self.resolution is not None:
            payload.update(
                tool_id=self.resolution.tool_id,
                operation=self.resolution.operation,
                level=self.resolution.level.value,
            )
        if self.action_digest:
            payload["action_digest"] = self.action_digest
        return payload


def _text(context: Mapping[str, Any], key: str) -> str | None:
    return str(context.get(key) or "").strip() or None


def _broker_call_operation_id(
    resolution: OperationResolutionV1, context: Mapping[str, Any]
) -> str | None:
    """Return the hook's call operation id for allowlisted broker-backed tools, or None."""

    if resolution.tool_id not in _BROKER_HOOK_HANDOFF_TOOL_IDS:
        return None
    raw = context.get("call_operation_id")
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > _MAX_CALL_OPERATION_ID_LEN:
        return None
    return cleaned


def _allowed_hook_operations(resolution: OperationResolutionV1) -> tuple[str, ...]:
    """Hook operations whose held one-time use may be claimed by this broker operation."""

    return _BROKER_HOOK_OPERATION_ALIASES.get(
        (resolution.tool_id, resolution.operation),
        (resolution.operation,),
    )


@dataclass
class BrokerAccessGate:
    catalogs: CatalogSource
    verifier: AuthorityTokenVerifier
    team_id: str
    access: AccessService | None  # None when authorization is disabled
    links: AccessRepository | None = None  # account links; used in both modes
    # Live checks of scheduled runs that carry a schedule permit; without
    # them such runs are refused (task_identity).
    schedule_runs: ScheduleRunLookup | None = None
    # Live custody lookup for verifying C02/F1 custody_token-bound ONE_TIME grants.
    custody_repository: TeamCustodyRepository | None = None

    @property
    def catalog(self) -> ToolCatalog:
        catalog = self.catalogs.current()
        if self.access is not None and self.access.catalog is not catalog:
            self.access.catalog = catalog
        return catalog

    def _refuse(self, reason_code: str, message: str, context: Mapping[str, Any], **extra: Any) -> GateResult:
        result = GateResult(False, reason_code, message, **extra)
        resolution = result.resolution
        logger.warning(
            "Broker access refused. event=broker_access_refused reason_code=%s tool_id=%s operation=%s "
            "agent_id=%s named_agent_type=%s task_id=%s",
            reason_code,
            resolution.tool_id if resolution else None,
            resolution.operation if resolution else None,
            context.get("agent_id"),
            context.get("named_agent_type"),
            context.get("task_id"),
        )
        return result

    def _identity_problem(self, caller: BrokerCaller, context: Mapping[str, Any]) -> str | None:
        if not caller.runs_agents:
            return "This process does not run agents, so it cannot use tools for one."
        agent_type = _text(context, "named_agent_type")
        if not agent_type or not _text(context, "agent_id"):
            return "The request does not name the agent that makes it."
        if caller.agent_type is not None and agent_type != caller.agent_type:
            return f"The {caller.agent_type} process cannot act as {agent_type}."
        claimed_team = _text(context, "team_id")
        if claimed_team is not None and claimed_team != self.team_id:
            return "The request names another team."
        return None

    def _person_from_verified(
        self, verified: Any, context: Mapping[str, Any]
    ) -> tuple[PersonPrincipal | None, str | None, str]:
        if _text(context, "canonical_user_id") != verified.person_id:
            raise IdentityRejected("The request names a different person than its authority token.")
        schedule_id = (
            job_schedule_id(verified, self.schedule_runs, lead_agent_type=self.access.lead_agent_type)
            if self.access is not None
            else None
        )
        if verified.person_id is None:
            return None, schedule_id, verified.context_id
        return (
            PersonPrincipal(verified.person_id, verified.team_id, verified.person_roles),
            schedule_id,
            verified.context_id,
        )

    def _person(self, context: Mapping[str, Any]) -> tuple[PersonPrincipal | None, str | None, str]:
        """The verified person (None for verified work without one), the scheduled job the task
        is a run of (None outside job runs, ``task_identity.job_schedule_id``), and the request
        it works on (the token's request id, which access for one task is bound to); raises when
        nothing verifies them."""

        verified = resolve_task_identity(
            verifier=self.verifier,
            team_id=self.team_id,
            task_context=context.get("task_context"),
            schedule_run=context.get("schedule_run"),
            schedule_runs=self.schedule_runs,
        )
        return self._person_from_verified(verified, context)

    async def _person_async(self, context: Mapping[str, Any]) -> tuple[PersonPrincipal | None, str | None, str]:
        """Async variant of ``_person`` that fetches missing issuer trust records once before verifying (C12)."""

        verified = await resolve_task_identity_async(
            verifier=self.verifier,
            team_id=self.team_id,
            task_context=context.get("task_context"),
            schedule_run=context.get("schedule_run"),
            schedule_runs=self.schedule_runs,
        )
        return self._person_from_verified(verified, context)

    def verified_person_id(self, caller: BrokerCaller, context: Mapping[str, Any]) -> str | None:
        """The person a model call's task works for, verified like a tool call's; None for work for nobody.

        Used by the model key lookup (``secure_tool_broker.model_keys``) to
        give a person's own key only to their own tasks. Raises
        ``IdentityRejected`` when the caller or the authority token does not check out.
        """

        problem = self._identity_problem(caller, context)
        if problem is not None:
            raise IdentityRejected(problem)
        person, _schedule_id, _context_id = self._person(context)
        return person.person_id if person is not None else None

    async def verified_person_id_async(self, caller: BrokerCaller, context: Mapping[str, Any]) -> str | None:
        """Async variant of ``verified_person_id`` with on-demand issuer certificate fetching (C12)."""

        problem = self._identity_problem(caller, context)
        if problem is not None:
            raise IdentityRejected(problem)
        person, _schedule_id, _context_id = await self._person_async(context)
        return person.person_id if person is not None else None

    def check_broker_action(
        self, caller: BrokerCaller, provider: str, action: str, params: Mapping[str, Any], context: Mapping[str, Any]
    ) -> GateResult:
        return self.check(
            caller,
            self.catalog.resolve_broker_action(provider, action, params),
            context,
            arguments=params,
        )

    async def check_broker_action_async(
        self, caller: BrokerCaller, provider: str, action: str, params: Mapping[str, Any], context: Mapping[str, Any]
    ) -> GateResult:
        return await self.check_async(
            caller,
            self.catalog.resolve_broker_action(provider, action, params),
            context,
            arguments=params,
        )

    def check_mcp(
        self,
        caller: BrokerCaller,
        connection_name: str,
        operation: str,
        context: Mapping[str, Any],
        *,
        arguments: Mapping[str, Any] | None = None,
    ) -> GateResult:
        return self.check(
            caller,
            self.catalog.resolve_mcp(mcp_tool_id(connection_name), operation),
            context,
            arguments=arguments,
        )

    async def check_mcp_async(
        self,
        caller: BrokerCaller,
        connection_name: str,
        operation: str,
        context: Mapping[str, Any],
        *,
        arguments: Mapping[str, Any] | None = None,
    ) -> GateResult:
        return await self.check_async(
            caller,
            self.catalog.resolve_mcp(mcp_tool_id(connection_name), operation),
            context,
            arguments=arguments,
        )

    def _live_custody_token(self, *, agent_id: str, task_id: str | None) -> int | None:
        """Return the live custody_token only when custody_repository confirms STATE_CLAIMED by agent_id (F1, F4)."""

        if not task_id or self.custody_repository is None:
            return None
        row = self.custody_repository.get(self.team_id, task_id)
        if row is None or row.state != STATE_CLAIMED or row.holder_agent_id != agent_id:
            return None
        token = getattr(row, "custody_token", None)
        if isinstance(token, int) and not isinstance(token, bool) and token >= 1:
            return token
        return None

    def _decide_with_verified_person(
        self,
        resolution: OperationResolutionV1,
        context: Mapping[str, Any],
        person: PersonPrincipal | None,
        schedule_id: str | None,
        work_id: str,
        *,
        arguments: Mapping[str, Any] | None = None,
    ) -> GateResult:
        if resolution.tool_id == UNLISTED_WEB_TOOL:
            return self._refuse(
                REASON_UNLISTED_HOST,
                f"No web API tool covers this request ({resolution.operation}).",
                context,
                next_step=(
                    "Ask TeamLead to propose a web API tool for this service, "
                    "or use the web research tools for public pages."
                ),
                resolution=resolution,
            )
        if resolution.command_line_rejected:
            return self._refuse(
                REASON_COMMAND_LINE_REJECTED,
                resolution.detail or "The command line could not be parsed.",
                context,
                resolution=resolution,
            )
        person_id = person.person_id if person else None
        if self.access is not None:
            agent_id = str(_text(context, "agent_id"))
            agent_type = str(_text(context, "named_agent_type"))
            task_id = _text(context, "task_id")
            agent = AgentPrincipal(
                agent_id,
                agent_type,
                self.access.agent_role_of(agent_type),
                self.team_id,
                schedule_id=schedule_id,
                work_id=work_id,
            )
            call_op_id = _broker_call_operation_id(resolution, context)
            allowed_hook_ops = _allowed_hook_operations(resolution) if call_op_id is not None else None
            resolved_args = (
                arguments
                if isinstance(arguments, Mapping)
                else (context.get("action_arguments") if isinstance(context.get("action_arguments"), Mapping) else None)
            )
            canonical_digest = (
                compute_action_digest(
                    tool_id=resolution.tool_id,
                    operation=resolution.operation,
                    level=resolution.level.value,
                    arguments=resolved_args,
                )
                if resolved_args is not None
                else None
            )

            def _before_consume_broker(pending: frozenset[str]) -> AccessDecisionV1 | None:
                if not pending or self.access is None:
                    return None
                live_token: int | None = None
                token_checked = False
                for grant_id in sorted(pending):
                    grant = self.access.store.get(grant_id)
                    if grant is None or grant.lifetime is not GrantLifetime.ONE_TIME:
                        continue
                    if grant.custody_token is not None and not token_checked:
                        token_checked = True
                        live_token = self._live_custody_token(agent_id=agent_id, task_id=task_id)
                    binding_refusal = verify_one_time_grant_binding(
                        grant,
                        expected_action_digest=canonical_digest,
                        live_custody_token=live_token,
                    )
                    if binding_refusal is not None:
                        logger.warning(
                            "Broker refused one-time grant use due to action_digest/custody_token mismatch (F1). "
                            "event=broker_one_time_binding_refused agent_id=%s task_id=%s grant_id=%s "
                            "tool_id=%s operation=%s",
                            agent_id,
                            task_id or "-",
                            grant_id,
                            resolution.tool_id,
                            resolution.operation,
                        )
                        return AccessDecisionV1(
                            allowed=False,
                            tool_id=resolution.tool_id,
                            operation=resolution.operation,
                            level=resolution.level,
                            reason=binding_refusal,
                            next_step=(
                                f"Call request_access(tool_id={resolution.tool_id!r}, "
                                f"level={resolution.level.value!r}, reason=...) for this exact action."
                            ),
                            blocking_policy_ids=(grant_id,),
                        )
                return None

            decision = self.access.decide(
                agent=agent,
                person=person,
                resolution=resolution,
                # The verified token request id, never the task id the caller names.
                task_id=work_id,
                hand_on_for_task=True,
                operation_id=call_op_id,
                claim_broker_use=call_op_id is not None,
                allowed_source_operations=allowed_hook_ops,
                before_consume=_before_consume_broker,
            )
            if not decision.allowed:
                return GateResult(
                    False,
                    REASON_ACCESS_DENIED,
                    decision.reason,
                    decision.next_step,
                    resolution,
                    action_digest=canonical_digest,
                )
        return self._with_account(
            resolution,
            person_id,
            context,
            work_id=work_id,
            person_roles=tuple(person.roles) if person is not None else (),
            schedule_id=schedule_id,
        )

    def decide_folder_for_context(
        self,
        context: Any,
        target_id: str,
        *,
        is_file: bool = True,
        level: AccessLevel = AccessLevel.WRITE,
        consume: bool = True,
        operation_id: str | None = None,
    ) -> AccessDecisionV1 | None:
        """Decide one file or folder use with the same verified agent and person as ``check``.

        Returns ``None`` when authorization is disabled, matching ``custom_tools.file_access``.
        """

        if self.access is None:
            return None
        operation = f"{'file' if is_file else 'folder'}.{level.value}"
        agent_id = str(getattr(context, "agent_id", None) or "").strip()
        agent_type = str(getattr(context, "named_agent_type", None) or "").strip()
        if not agent_id or not agent_type:
            return AccessDecisionV1(
                allowed=False,
                tool_id=FILES_TOOL_ID,
                operation=operation,
                level=level,
                reason="The request does not name the agent that makes it.",
                next_step="Run this action from a verified agent task context.",
            )
        person_id = str(getattr(context, "canonical_user_id", None) or "").strip() or None
        person_roles = tuple(getattr(context, "person_roles", ()) or ())
        person = PersonPrincipal(person_id, self.team_id, person_roles) if person_id is not None else None
        work_id = str(getattr(context, "work_id", None) or "").strip() or None
        schedule_id = str(getattr(context, "schedule_id", None) or "").strip() or None
        agent = AgentPrincipal(
            agent_id,
            agent_type,
            self.access.agent_role_of(agent_type),
            self.team_id,
            schedule_id=schedule_id,
            work_id=work_id,
        )
        return self.access.decide_folder(
            agent=agent,
            person=person,
            target_id=target_id,
            is_file=is_file,
            level=level,
            task_id=work_id,
            consume=consume,
            hand_on_for_task=True,
            operation_id=operation_id,
        )

    def check(
        self,
        caller: BrokerCaller,
        resolution: OperationResolutionV1,
        context: Mapping[str, Any],
        *,
        arguments: Mapping[str, Any] | None = None,
    ) -> GateResult:
        """Check one resolved operation; resolve it from ``self.catalog`` so the
        access service decides against the same catalog."""

        problem = self._identity_problem(caller, context)
        if problem is not None:
            return self._refuse(REASON_IDENTITY_REJECTED, problem, context, resolution=resolution)
        try:
            person, schedule_id, work_id = self._person(context)
        except (IdentityRejected, ValueError) as exc:
            return self._refuse(REASON_IDENTITY_REJECTED, str(exc), context, resolution=resolution)
        return self._decide_with_verified_person(
            resolution, context, person, schedule_id, work_id, arguments=arguments
        )

    async def check_async(
        self,
        caller: BrokerCaller,
        resolution: OperationResolutionV1,
        context: Mapping[str, Any],
        *,
        arguments: Mapping[str, Any] | None = None,
    ) -> GateResult:
        """Async variant of ``check`` that fetches missing issuer trust records once before verifying (C12)."""

        problem = self._identity_problem(caller, context)
        if problem is not None:
            return self._refuse(REASON_IDENTITY_REJECTED, problem, context, resolution=resolution)
        try:
            person, schedule_id, work_id = await self._person_async(context)
        except (IdentityRejected, ValueError) as exc:
            return self._refuse(REASON_IDENTITY_REJECTED, str(exc), context, resolution=resolution)
        return self._decide_with_verified_person(
            resolution, context, person, schedule_id, work_id, arguments=arguments
        )

    def account_sharing(self) -> TeamAccountSharing | None:
        """The team's sharing choices, from the access store the links are in (both authorization modes).

        None when the broker has no access store (``ACCESS_STORE_MISSING_TEXT``).
        """

        if self.links is None:
            return None
        return TeamAccountSharing(self.links, self.team_id)

    def resolve_account_link(
        self, tool_id: str, person_id: str | None, *, now: datetime | None = None
    ) -> tuple[AccountLinkV1 | None, AccountLinkV1 | None]:
        """Return ``(usable_link, expired_link)`` for ``tool_id`` and ``person_id``.

        An expired personal link is treated as absent so the team's shared
        account still applies when the team shares the service; ``expired_link``
        records the expired link when no usable fallback exists so callers can
        refuse with ``REASON_ACCOUNT_LINK_CREDENTIAL_EXPIRED``.
        """

        if self.links is None:
            return None, None
        tool = self.catalog.tools.get(tool_id)
        if tool is None:
            logger.warning(
                "No account link is used for a tool the catalog does not have. "
                "event=broker_account_link_unknown_tool tool_id=%s",
                tool_id,
            )
            return None, None
        owners = TeamAccountSharing(self.links, self.team_id).link_owners(tool)
        expired_own: AccountLinkV1 | None = None
        if person_id and LinkOwnerKind.PERSON in owners:
            own = self.links.active_link(
                self.team_id, tool_id, LinkOwnerKind.PERSON, person_id, purpose=LinkPurpose.ACCOUNT
            )
            if own is not None:
                own_state = linked_credential_state(own, now=now)
                if own_state == "usable":
                    return own, None
                if own_state == "expired":
                    expired_own = own
        if LinkOwnerKind.TEAM not in owners:
            return None, expired_own
        team_link = self.links.active_link(
            self.team_id, tool_id, LinkOwnerKind.TEAM, self.team_id, purpose=LinkPurpose.ACCOUNT
        )
        if team_link is not None:
            team_state = linked_credential_state(team_link, now=now)
            if team_state == "usable":
                return team_link, expired_own
            if team_state == "expired":
                return None, expired_own or team_link
        return None, expired_own

    def account_link_for(self, tool_id: str, person_id: str | None) -> AccountLinkV1 | None:
        """The person's own usable link for a tool, or else the team's: only the owners the tool and sharing allow."""

        link, _expired = self.resolve_account_link(tool_id, person_id)
        return link

    def gate_link_for(self, tool_id: str) -> AccountLinkV1 | None:
        """The team's active gate credential link for a web API tool, regardless of account sharing."""

        if self.links is None:
            return None
        tool = self.catalog.tools.get(tool_id)
        if tool is None or not tool.gate_injections:
            return None
        return self.links.active_link(
            self.team_id, tool_id, LinkOwnerKind.TEAM, self.team_id, purpose=LinkPurpose.GATE
        )

    def _check_gate_link(
        self,
        tool: ToolDefinitionV1,
        resolution: OperationResolutionV1,
        person_id: str | None,
        context: Mapping[str, Any],
    ) -> tuple[AccountLinkV1 | None, GateResult | None]:
        if not tool.gate_injections:
            return None, None
        if self.links is None:
            logger.error(
                "A tool call needs a team gate credential but the broker has no access store. "
                "event=broker_access_store_missing tool_id=%s person_id=%s",
                tool.tool_id,
                person_id,
            )
            return None, self._refuse(
                REASON_GATE_LINK_MISSING,
                ACCESS_STORE_MISSING_TEXT,
                context,
                next_step=ACCESS_STORE_MISSING_NEXT_STEP,
                resolution=resolution,
            )
        gate_link = self.gate_link_for(tool.tool_id)
        if gate_link is None:
            note_gate_link_missing(self.links, self.team_id, person_id, tool.tool_id)
            return None, self._refuse(
                REASON_GATE_LINK_MISSING,
                f"{tool.display_name} requires a team gate credential before requests can be sent, and none is linked.",
                context,
                next_step=gate_link_next_step(tool),
                resolution=resolution,
            )
        gate_state = linked_credential_state(gate_link)
        if gate_state == "expired":
            note_gate_link_missing(self.links, self.team_id, person_id, tool.tool_id)
            return None, self._refuse(
                REASON_ACCOUNT_LINK_CREDENTIAL_EXPIRED,
                f"The temporary team gate credential linked to {tool.display_name} has expired, "
                "so the broker did not send the request.",
                context,
                next_step=expired_link_next_step(tool, gate_link),
                resolution=resolution,
            )
        if gate_state == "missing":
            note_gate_link_missing(self.links, self.team_id, person_id, tool.tool_id)
            return None, self._refuse(
                REASON_GATE_LINK_MISSING,
                f"{tool.display_name} requires a team gate credential before requests can be sent, and none is linked.",
                context,
                next_step=gate_link_next_step(tool),
                resolution=resolution,
            )
        if not injections_match(gate_link.injections, tool.gate_injections):
            note_gate_link_missing(self.links, self.team_id, person_id, tool.tool_id)
            return None, self._refuse(
                REASON_ACCOUNT_LINK_OUTDATED,
                f"The team gate credential link for {tool.display_name} was made for an earlier tool definition, "
                "so the broker did not send the request.",
                context,
                next_step=outdated_link_next_step(tool, gate_link),
                resolution=resolution,
            )
        return gate_link, None

    def _with_account(
        self,
        resolution: OperationResolutionV1,
        person_id: str | None,
        context: Mapping[str, Any],
        *,
        work_id: str | None = None,
        person_roles: tuple[str, ...] = (),
        schedule_id: str | None = None,
    ) -> GateResult:
        tool = self.catalog.tools.get(resolution.tool_id)
        if tool is None:
            return GateResult(
                True,
                resolution=resolution,
                person_id=person_id,
                work_id=work_id,
                person_roles=person_roles,
                schedule_id=schedule_id,
            )
        gate_link, refusal = self._check_gate_link(tool, resolution, person_id, context)
        if refusal is not None:
            return refusal
        if tool.account is not AccountMode.LINKED_CREDENTIAL:
            return GateResult(
                True,
                resolution=resolution,
                person_id=person_id,
                work_id=work_id,
                person_roles=person_roles,
                schedule_id=schedule_id,
                gate_link=gate_link,
            )
        if tool_sign_in(tool.tool_id) is not None:
            # A sign-in tool with a team fallback (X): the executor uses the
            # person's own sign-in first, and this team link (only while the
            # team shares the service) without one; it tells the person how to
            # sign in when neither exists. An outdated or expired team fallback
            # link is skipped rather than refusing callers who have their own sign-in.
            team_link, expired_team = self.resolve_account_link(tool.tool_id, None)
            if team_link is None and expired_team is not None:
                logger.warning(
                    "The team's fallback account link for a sign-in tool has an expired credential and will not be used. "
                    "event=broker_team_link_expired tool_id=%s link_id=%s person_id=%s next_step=%s",
                    tool.tool_id,
                    expired_team.link_id,
                    person_id,
                    expired_link_next_step(tool, expired_team),
                )
            if team_link is not None and not injections_match(team_link.injections, tool.credential_injections):
                logger.warning(
                    "The team's fallback account link for a sign-in tool is outdated and will not be used. "
                    "event=broker_team_link_outdated tool_id=%s link_id=%s person_id=%s next_step=%s",
                    tool.tool_id,
                    team_link.link_id,
                    person_id,
                    outdated_link_next_step(tool, team_link),
                )
                team_link = None
            return GateResult(
                True,
                resolution=resolution,
                person_id=person_id,
                work_id=work_id,
                person_roles=person_roles,
                schedule_id=schedule_id,
                account_link=team_link,
                gate_link=gate_link,
            )
        if self.links is None:
            logger.error(
                "A tool call needs an account but the broker has no access store. "
                "event=broker_access_store_missing tool_id=%s person_id=%s",
                tool.tool_id,
                person_id,
            )
            return self._refuse(
                REASON_ACCOUNT_LINK_MISSING,
                ACCESS_STORE_MISSING_TEXT,
                context,
                next_step=ACCESS_STORE_MISSING_NEXT_STEP,
                resolution=resolution,
            )
        link, expired_link = self.resolve_account_link(tool.tool_id, person_id)
        if link is None:
            note_link_missing(self.links, self.team_id, person_id, tool.tool_id)
            team_used = TeamAccountSharing(self.links, self.team_id).team_account_used(tool)
            if expired_link is not None:
                return self._refuse(
                    REASON_ACCOUNT_LINK_CREDENTIAL_EXPIRED,
                    f"The temporary credential linked to {tool.display_name} has expired, "
                    "so the broker has no usable credential.",
                    context,
                    next_step=expired_link_next_step(tool, expired_link, team_used=team_used),
                    resolution=resolution,
                )
            return self._refuse(
                REASON_ACCOUNT_LINK_MISSING,
                f"No account is linked for {tool.display_name}, so the broker has no credential to use.",
                context,
                next_step=account_link_next_step(tool, team_used=team_used),
                resolution=resolution,
            )
        if not injections_match(link.injections, tool.credential_injections):
            note_link_missing(self.links, self.team_id, person_id, tool.tool_id)
            return self._refuse(
                REASON_ACCOUNT_LINK_OUTDATED,
                f"The linked account for {tool.display_name} was made for an earlier tool definition, "
                "so the broker did not send the request.",
                context,
                next_step=outdated_link_next_step(tool, link),
                resolution=resolution,
            )
        return GateResult(
            True,
            resolution=resolution,
            person_id=person_id,
            work_id=work_id,
            person_roles=person_roles,
            schedule_id=schedule_id,
            account_link=link,
            gate_link=gate_link,
        )


def gate_link_next_step(tool: ToolDefinitionV1, *, outdated: bool = False) -> str:
    """What an administrator does when a web API tool's team gate credential is missing or outdated."""

    command = link_command(tool.tool_id, purpose=LinkPurpose.GATE)
    if outdated:
        return f"A team administrator links the team's gate credential for {tool.display_name} again with {command}."
    return f"A team administrator links the team's gate credential for {tool.display_name} with {command}."


def expired_link_next_step(
    tool: ToolDefinitionV1,
    link: AccountLinkV1,
    *,
    team_used: bool = False,
) -> str:
    """What to do when an active link's temporary credential has expired."""

    if link.purpose is LinkPurpose.GATE:
        command = link_command(tool.tool_id, purpose=LinkPurpose.GATE)
        return f"A team administrator links a new team gate credential for {tool.display_name} with {command}."
    if link.owner_kind is LinkOwnerKind.TEAM:
        team_cmd = link_command(tool.tool_id, LinkOwnerKind.TEAM)
        if LinkOwnerKind.PERSON in tool.link_owners:
            own_cmd = link_command(tool.tool_id)
            return (
                f"A team administrator links a new team account for {tool.display_name} with {team_cmd}, "
                f"or link your own with {own_cmd}."
            )
        return f"A team administrator links a new team account for {tool.display_name} with {team_cmd}."
    own_cmd = link_command(tool.tool_id)
    if team_used:
        team_cmd = link_command(tool.tool_id, LinkOwnerKind.TEAM)
        return (
            f"Link a new account for {tool.display_name} with {own_cmd}, "
            f"or a team administrator can link the team's account with {team_cmd}."
        )
    return f"Link a new account for {tool.display_name} with {own_cmd}."


def outdated_link_next_step(tool: ToolDefinitionV1, link: AccountLinkV1) -> str:
    """What to do when an active link's stored injections no longer match the tool's current definition."""

    if link.purpose is LinkPurpose.GATE:
        return gate_link_next_step(tool, outdated=True)
    command = link_command(tool.tool_id, link.owner_kind)
    if link.owner_kind is LinkOwnerKind.TEAM:
        return f"A team administrator links the team's account for {tool.display_name} again with {command}."
    return f"Link your account for {tool.display_name} again with {command}."


def account_link_next_step(tool: ToolDefinitionV1, *, team_used: bool) -> str:
    """What a person does when a tool has no linked account, with the exact commands.

    ``team_used``: whether the team's account would serve them (the team
    shares the service); for a private service only their own can. A tool
    that is always private says why (it takes only each person's own
    account), never that the team chose it; a tool that takes only the
    team's account names only the team's link.
    """

    tool_id = tool.tool_id
    setup = "TeamLead can also open the account link form for the person with a tool setup request."
    if not team_used and fixed_sharing(tool) is AccountSharing.PRIVATE:
        return f"{fixed_sharing_text(tool)} Each person links their own with {link_command(tool_id)}. {setup}"
    if LinkOwnerKind.PERSON not in tool.link_owners:
        # The team's own server (Crawl4AI): a person has no account of their own to link.
        return (
            f"{fixed_sharing_text(tool)} A team administrator links it with "
            f"{link_command(tool_id, LinkOwnerKind.TEAM)}. {setup}"
        )
    if not team_used:
        return (
            f"The team keeps this service private, so each person links their own account with "
            f"{link_command(tool_id)}. {setup}"
        )
    return (
        f"A team administrator links the team's account with {link_command(tool_id, LinkOwnerKind.TEAM)}, or the person "
        f"links their own with {link_command(tool_id)}. {setup}"
    )


def build_broker_access_gate(
    *,
    instance_root: str | Path | None,
    team_id: str,
    authorization_enabled: bool,
    storage_settings: StorageSettings | None = None,
    cedar_binary: str | None = None,
    trust: TrustProvider = None,
    verifier: AuthorityTokenVerifier | None = None,
    lead_agent_type: str = "TeamArchitect",
    service_urls: Mapping[str, str] | None = None,
) -> BrokerAccessGate:
    """The broker's gate: protocol 1 authority-token identity and catalog always, grants when enabled.

    ``service_urls`` gives the configured address of each service the
    instance runs itself (``access_catalog.catalog.CRAWL4AI_URL_SETTING``),
    so the Crawl4AI web tool matches the server the agents' tools call.
    """

    catalogs = CatalogSource(instance_root, service_urls=service_urls)
    store = AccessRepository(storage_settings) if storage_settings is not None else None
    if verifier is None:
        if trust is None:
            logger.error(
                "No protocol 1 trust source is configured for the broker, so it refuses every agent tool use. "
                "event=broker_trust_source_missing"
            )
        verifier = AuthorityTokenVerifier(trust, people=store)
    access: AccessService | None = None
    if authorization_enabled:
        if store is None:
            raise ValueError("Enabled authorization needs the manager storage for grants.")
        access = AccessService(
            store=store,
            catalog=catalogs.current(),
            cedar=CedarAccessClient(binary=cedar_binary),
            team_id=team_id,
            agent_role_of=agent_role_resolver(lead_agent_type),
            lead_agent_type=lead_agent_type,
            folder_roots=folder_roots_provider(instance_root, store, team_id),
        )
    return BrokerAccessGate(
        catalogs=catalogs,
        verifier=verifier,
        team_id=team_id,
        access=access,
        links=store,
        schedule_runs=ScheduleRunLookup.from_storage(storage_settings) if storage_settings is not None else None,
        custody_repository=TeamCustodyRepository(storage_settings) if storage_settings is not None else None,
    )


__all__ = [
    "REASON_ACCOUNT_LINK_CREDENTIAL_EXPIRED",
    "REASON_ACCOUNT_LINK_MISSING",
    "REASON_ACCOUNT_LINK_OUTDATED",
    "REASON_GATE_LINK_MISSING",
    "account_link_next_step",
    "BrokerAccessGate",
    "build_broker_access_gate",
    "expired_link_next_step",
    "gate_link_next_step",
    "GateResult",
    "outdated_link_next_step",
    "REASON_ACCESS_DENIED",
    "REASON_COMMAND_LINE_REJECTED",
    "REASON_IDENTITY_REJECTED",
    "REASON_UNLISTED_HOST",
]
