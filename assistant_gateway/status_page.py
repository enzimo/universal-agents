"""The Status page: what the framework flags to administrators about itself, now.

Why: many conditions that change how the framework behaves were only in logs
or only visible in one process, for example an environment variable that
silently overrides a saved setting or a saved model key, a provider that
rejected a key, or an MCP server that stopped answering. The Status page
gathers them in one place, as current state: a finding disappears once its
condition is gone.

Sources, each producing ``StatusFindingV1`` items:

- the launcher's list of environment overrides
  (``InstanceLayout.environment_overrides_path``, written by
  ``docker.settings_environment.write_environment_overrides``; names only);
- the broker's model key status (rejections; configured endpoints with no
  key from anywhere), plus the configured endpoints
  (``assistant_gateway.model_key_endpoints``);
- the team, as the gateway's team view reads it from the team's signed records
  (``assistant_gateway.team_view.GatewayTeamView.team_findings``): whether TeamLead is
  running, agents that cannot run their work because the team services gave them no
  session, processes that run another message contract, and whether the gateway can see
  the team at all (its join refused, or the records not read). A gateway without a team
  view (command-line runs) does not judge the team;
- people's model settings in the access store (``access_control.person_settings``):
  active people whose work may not use the team's model keys and who have no
  model of their own yet (a warning: their requests do not run), and the
  people whose work goes to their own model provider (a note: conversations
  leave through an address the team did not configure);
- the gateway's own configuration (authorization off, and checks between a
  person's separate requests off, are deliberate choices, shown as notes);
- storage filling up (``assistant_gateway.storage_capacity``): the disks the
  instance and its databases are on, and the message server's stored
  messages against the account's limit. Nearing the limit is a warning that
  administrators are told about anyway, nearly full a problem; a message
  server that sets no limit is a note. For the bundled message server, its
  room against what its streams set aside: a warning that administrators are
  told about when its next start would leave it refusing new streams, and a
  problem when it refuses them already, read from its monitoring endpoint,
  which the storage check lists as unavailable when it does not answer.
  It also runs four long-term growth and bloat checks
  (``assistant_gateway.storage_growth``): databases crossing 10 GB and doublings
  (with top-10 largest tables), knowledge base crossing 10,000 pages or 1 GB
  (plus a note listing pages with 20+ revisions), ``exports/`` + ``import/``
  combined crossing 5 GB (never auto-deleting), and SQLite databases still in
  ``auto_vacuum=NONE`` (>10 MB, >30% free pages) with compaction instructions;
- the team's protocol 1 work and dead-letter streams that are filling up
  (``assistant_gateway.queue_capacity``), each against its own limit: a problem
  at ``transport.queues.warn_at_percent``. A stream list that fails marks the
  message server unavailable;
- people's and team-owned stored-data totals
  (``assistant_gateway.storage_usage``): warnings when measurements are out of
  date and a note showing the team-owned data breakdown;
- hosted MCP servers set to run whose sidecar the broker could not start
  (``mcp_control.hosting``, the failure the broker keeps beside each server's
  running state), a problem: agents cannot use their tools;
- the agents' own findings (``custom_agents.status_findings``), which the view asks them
  for when the page is checked (``GatewayTeamView.agent_findings``). They come last, after
  every source above, so an agent's finding never hides or stands in for the gateway's own
  with the same id. Add a new source above this one.

A source that cannot be asked is listed in ``unavailable_sources`` and, for
the broker, shown as a problem: silence must not look like health.
``notify_new_problems`` sends administrators one Inbox notice when a check
finds a problem the previous check did not, linking to the page; the page
itself never changes anything. The notice lists every current problem, and its
id is the digest of their ids, so the store never keeps the same notice twice.
A problem that goes away, or stays while another goes away, sends nothing. The
previous check's problems are kept in ``InstanceLayout.status_problems_path``
(``PreviousProblems``), so a restart neither repeats a notice nor forgets one
is due; while a source cannot be asked, the problems it found before are kept
too, so they are not announced again once it answers. Storage
nearing its limit, and the bundled message server's room warning, count as
problems for the notice, although the page shows them as warnings:
administrators must hear while there is still time to act, not when saving
or a new stream fails. Their finding ids name the level and when it was
entered, never the percentage or the free space, so each is announced once per
level entered. A
notice records what administrators were told and is not withdrawn when its
problems go away; the page shows the current state. So the loop's first check
waits for the gateway's start-up work that changes what it would find
(``StatusPage.run``), instead of reporting a condition that start-up is about
to fix.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Literal, Sequence

from pydantic import BaseModel, ConfigDict, ValidationError

from ua_kernel.person_roles import PERSON_ROLE_ADMIN
from access_control.person_settings import PersonSettings
from runtime_settings.instance_config import GatewayInstanceConfig
from assistant_gateway.model_key_endpoints import configured_model_endpoints
from assistant_gateway.queue_capacity import QueueCapacity
from assistant_gateway.storage_capacity import StorageCapacity, tells_administrators
from assistant_gateway.storage_growth import is_lower_db_size_tier_of_previous
from custom_messages.contracts.access_v2 import (
    AccessNoticeKind,
    AccessNoticeV1,
    PersonStanding,
    TeamPersonV1,
)
from custom_messages.contracts.model_keys_v1 import (
    ConnectionPurposeV1,
    KeySource,
    ModelEndpointStatusV1,
    ModelKeyEndpointUseV1,
    ModelKeysStatusV1,
    StoredKeyState,
)
from custom_messages.contracts.person_settings_v1 import PersonSettingsV1
from custom_messages.contracts.status_v1 import (
    EnvironmentOverridesV1,
    OverrideOrigin,
    OverrideSourceV1,
    StatusFindingV1,
    StatusReportV1,
    StatusSeverity,
)
from mcp_control.hosting import MCPHostedServerStore, resolve_mcp_hosting_paths
from custom_messages.contracts.mcp_hosting_v1 import HostedMCPLifecycle
from custom_messages.endpoints import EndpointKind
from model_providers.endpoints import (
    embedding_endpoint,
    openai_compatible_endpoint,
    well_known_endpoint,
)
from custom_messages.endpoints import display_host
from storage.access_repository import AccessRepository

LOGGER = logging.getLogger(__name__)

STATUS_PAGE_PATH = "/webchat?view=status"
# How often the gateway checks for new problems to tell administrators about.
NOTIFY_INTERVAL_SECONDS = 300.0
_SEVERITY_ORDER = {StatusSeverity.PROBLEM: 0, StatusSeverity.WARNING: 1, StatusSeverity.NOTE: 2}
BROKER_SOURCE = "secure tool broker"
ACCESS_STORE_SOURCE = "access store"
LAUNCHER_SOURCE = "launcher"
GATEWAY_SOURCE = "gateway"
MESSAGE_SERVER_SOURCE = "message server"
STORAGE_SOURCE = "storage checks"
QUEUE_SOURCE = "queue stream checks"
PERSON_STORAGE_SOURCE = "stored-data totals"
HOSTED_MCP_SOURCE = "hosted MCP servers"
ROW_RETENTION_SOURCE = "database row retention"
# The longest the page waits for the message server's account information.
MESSAGE_SERVER_TIMEOUT_SECONDS = 10.0


def _count_words(count: int, singular: str, plural: str) -> str:
    """``1 person`` or ``3 people``: a finding's count with its noun, never ``person(s)``."""

    return f"{count} {singular if count == 1 else plural}"


async def _no_message_storage() -> None:
    return None


async def _no_agent_findings() -> Sequence[StatusFindingV1]:
    return ()


async def _no_team_streams() -> None:
    return None


class _PreviousProblemsFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    finding_ids: list[str] = []


class PreviousProblems:
    """The ids of the problems the previous check found, kept in a file so a restart remembers them.

    Bounded by the problems one check can find, except while a source stays unavailable: the
    earlier problems are kept beside the current ones then, so the set grows until every source
    answers at one check. Read and written off the gateway's loop.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._ids: frozenset[str] | None = None

    def load(self) -> frozenset[str]:
        if self._ids is not None:
            return self._ids
        self._ids = frozenset()
        if self._path.is_file():
            try:
                self._ids = frozenset(
                    _PreviousProblemsFile.model_validate_json(self._path.read_text(encoding="utf-8")).finding_ids
                )
            except (OSError, ValidationError) as exc:
                # Starting over announces the current problems once more, unless that very set was announced.
                LOGGER.warning(
                    "The record of the Status page's previous problems is unreadable, so it starts over. "
                    "event=status_problems_unreadable path=%s error=%s",
                    self._path,
                    exc,
                )
        return self._ids

    def save(self, ids: frozenset[str]) -> None:
        from ua_kernel.atomic_io import atomic_write_bytes

        self._ids = ids
        content = _PreviousProblemsFile(finding_ids=sorted(ids)).model_dump_json(indent=2) + "\n"
        try:
            atomic_write_bytes(self._path, content.encode("utf-8"))
        except OSError as exc:
            # Kept in memory meanwhile; after a restart the current problems may be announced once more.
            LOGGER.warning(
                "Could not save the Status page's previous problems. event=status_problems_unsaved path=%s error=%s",
                self._path,
                exc,
            )


class StatusPage:
    """Builds the Status report from every source; reads only, never repairs."""

    def __init__(
        self,
        *,
        config: GatewayInstanceConfig,
        model_key_status: Callable[[], Awaitable[dict[str, Any]]],
        send_notice_once: Callable[[AccessNoticeV1], bool],
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        open_access_store: Callable[[], Any] | None = None,
        stopped_receivers: Callable[[], Sequence[Any]] = lambda: (),
        storage: StorageCapacity | None = None,
        jetstream_usage: Callable[[], Awaitable[Any]] = _no_message_storage,
        queues: QueueCapacity | None = None,
        team_streams: Callable[[], Awaitable[Any]] = _no_team_streams,
        person_storage_totals: Callable[[], StatusFindingV1 | Sequence[StatusFindingV1] | None] = lambda: None,
        team_findings: Callable[[], Sequence[StatusFindingV1]] = lambda: (),
        agent_findings: Callable[[], Awaitable[Sequence[StatusFindingV1]]] = _no_agent_findings,
        admin_notify_no_target_events: Callable[[], Sequence[Any]] = lambda: (),
    ) -> None:
        self._config = config
        # People and their model settings; the gateway's own manager storage unless a test gives one.
        self._open_access_store = open_access_store or (lambda: AccessRepository(config.manager_storage_settings))
        self._model_key_status = model_key_status
        self._send_notice_once = send_notice_once
        self._now = now
        # The gateway's own receive loops that stopped (custom_transport.nats_pull).
        self._stopped_receivers = stopped_receivers
        # Disks, databases and stored messages (assistant_gateway.storage_capacity);
        # the gateway always gives it, a test may leave it out.
        self.storage = storage
        self._jetstream_usage = jetstream_usage
        # The team's queue streams against their own limits (assistant_gateway.queue_capacity), and
        # the stream list it reads (GatewayManagerRuntime.team_streams); the gateway gives both.
        self.queues = queues
        self._team_streams = team_streams
        self._previous_problems = PreviousProblems(config.layout.status_problems_path)
        # Out-of-date totals behind people's storage notices (storage_usage.StorageUsageNotices.stale_finding).
        self._person_storage_totals = person_storage_totals
        # The gateway's own judgement of the team from its records, and the agents' own findings
        # (team_view.GatewayTeamView.team_findings and agent_findings); none without a team view.
        self._team_findings = team_findings
        self._agent_findings = agent_findings
        # Administrator protocol 1 notices acknowledged on a gateway edge with no active admin session (C36, C39).
        self._admin_notify_no_target_events = admin_notify_no_target_events

    async def report(self) -> StatusReportV1:
        # File and database reads run in worker threads: the gateway's loop
        # also runs the chat apps (website_handlers.off_loop).
        findings: list[StatusFindingV1] = []
        unavailable: list[str] = []
        overrides = await asyncio.to_thread(self._environment_overrides)
        findings.extend(_override_findings(overrides))
        findings.extend(await self._model_key_findings(overrides, unavailable))
        findings.extend(self._team_findings())
        findings.extend(self._receiver_findings())
        findings.extend(self._admin_notify_findings())
        findings.extend(await asyncio.to_thread(self._person_findings, unavailable))
        findings.extend(self._configuration_findings())
        findings.extend(await self._storage_findings(unavailable))
        findings.extend(await self._queue_findings(unavailable))
        findings.extend(await asyncio.to_thread(self._person_storage_findings, unavailable))
        findings.extend(await asyncio.to_thread(self._hosted_mcp_findings, unavailable))
        findings.extend(await asyncio.to_thread(self._row_retention_findings))
        # Last: ``_unique`` keeps the first finding per id, so an agent cannot hide the gateway's own (review F17).
        findings.extend(await self._agent_findings())
        return StatusReportV1(
            checked_at=self._now(), findings=tuple(_ordered(_unique(findings))), unavailable_sources=tuple(unavailable)
        )

    async def notify_new_problems(self) -> None:
        """One Inbox notice to administrators when a check finds a problem the previous check did not.

        Administrators must hear about the problems, about storage nearing its limit and
        about the bundled message server's room warning
        (``storage_capacity.tells_administrators``). The notice lists every current one,
        and its id is the digest of their ids, so the store keeps no notice twice: not
        after a restart between storing a notice and saving this check's problems, nor
        when a set announced before comes back. A notice that could not be stored raises
        before this check's problems are saved, so the next check tries again.
        """

        report = await self.report()
        problems = [item for item in report.findings if _tells_administrators(item)]
        current = frozenset(item.finding_id for item in problems)
        previous = await asyncio.to_thread(self._previous_problems.load)
        new = frozenset(
            finding_id
            for finding_id in (current - previous)
            if not is_lower_db_size_tier_of_previous(finding_id, previous)
        )
        if new:
            await self._send_problems_notice(problems, new=new)
        # A source that could not be asked hides its problems for this check only: keep them, so
        # they are not announced again when it answers.
        remembered = current | previous if report.unavailable_sources else current
        if remembered != previous:
            await asyncio.to_thread(self._previous_problems.save, remembered)

    async def _send_problems_notice(self, problems: Sequence[StatusFindingV1], *, new: frozenset[str]) -> None:
        digest = hashlib.sha256("\n".join(sorted(item.finding_id for item in problems)).encode("utf-8")).hexdigest()
        stored = await asyncio.to_thread(
            self._send_notice_once,
            AccessNoticeV1(
                notice_id=f"status_problems:{digest[:32]}",
                team_id=self._config.manager.team_id,
                kind=AccessNoticeKind.STATUS_PROBLEMS,
                recipient_roles=(PERSON_ROLE_ADMIN,),
                title=_notice_title(problems),
                summary="\n".join(f"- {item.title}" for item in problems)
                + f"\n\nOpen the Status page ({STATUS_PAGE_PATH}) for what each one affects and what to do.",
                created_at_utc=self._now(),
            ),
        )
        if stored:
            LOGGER.warning(
                "Told administrators about problems on the Status page. event=status_problems_notice problems=%s "
                "new=%s",
                ",".join(item.finding_id for item in problems),
                ",".join(sorted(new)),
            )

    async def run(self, stop_event: asyncio.Event, *, first_check_after: Sequence[asyncio.Task[Any]] = ()) -> None:
        """Check for new problems every ``NOTIFY_INTERVAL_SECONDS`` until the gateway stops.

        The first check waits for ``first_check_after``: start-up work that
        changes what the check finds. The gateway passes its onboarding key
        hand-over, which saves the model keys typed during onboarding
        (``assistant_gateway.onboarding_account_keys``). Checked alongside it,
        every new instance's first start told administrators "No key is saved"
        for a key saved a moment later, and that notice stayed (module
        docstring). The wait ends however the work ends; a hand-over that fails
        logs its own error, and the check then reports what is still missing.
        It lasts at most the hand-over's wait for the broker, and only on a
        start where onboarding left keys waiting.
        """

        if first_check_after:
            await asyncio.wait(first_check_after)
        while not stop_event.is_set():
            try:
                await self.notify_new_problems()
            except Exception:  # noqa: BLE001 - a failed check is logged; the loop keeps watching
                LOGGER.exception("The Status page check failed. event=status_check_failed")
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=NOTIFY_INTERVAL_SECONDS)
            except asyncio.TimeoutError:
                continue

    # -- Sources ----------------------------------------------------------------------

    def _environment_overrides(self) -> EnvironmentOverridesV1 | None:
        path = self._config.layout.environment_overrides_path
        if not path.is_file():
            return None
        try:
            return EnvironmentOverridesV1.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            LOGGER.warning(
                "The launcher's list of environment overrides is not readable. event=environment_overrides_unreadable "
                "path=%s error=%s",
                path,
                exc,
            )
            return None

    async def _model_key_findings(
        self, overrides: EnvironmentOverridesV1 | None, unavailable: list[str]
    ) -> list[StatusFindingV1]:
        try:
            status = ModelKeysStatusV1.model_validate(await self._model_key_status())
        except (RuntimeError, OSError, ValidationError) as exc:
            unavailable.append(BROKER_SOURCE)
            return [
                StatusFindingV1(
                    finding_id="broker_unreachable",
                    severity=StatusSeverity.PROBLEM,
                    title="The secure tool broker did not answer",
                    summary=(
                        "Agents cannot use tools that need an account, MCP servers, or saved model keys while it "
                        "does not answer."
                    ),
                    action="Check the broker's log; restarting the container starts it again.",
                    source=GATEWAY_SOURCE,
                    since=self._now(),
                    details=str(exc)[:2000],
                )
            ]
        by_address = {endpoint.address: endpoint for endpoint in status.endpoints}
        environment = set(overrides.model_key_variables) if overrides is not None else set()
        uses = configured_model_endpoints(self._config)
        # The saved endpoint, not the gateway's start-up copy: it switches without a restart.
        chat_api_base = next(
            (
                use.base_url
                for use in uses
                if use.kind is EndpointKind.OPENAI_COMPATIBLE and use.purpose is ConnectionPurposeV1.CHAT
            ),
            None,
        )
        findings = [
            finding
            for use in uses
            if (finding := _missing_key(use, by_address.get(use.address), environment, chat_api_base)) is not None
        ]
        findings.extend(_rejection(endpoint) for endpoint in status.endpoints if _rejected_now(endpoint))
        return findings

    def _person_findings(self, unavailable: list[str]) -> list[StatusFindingV1]:
        team_id = self._config.manager.team_id
        try:
            store = self._open_access_store()
            people = store.team_people(team_id)
            settings = PersonSettings(store, team_id).everyone()
        except Exception as exc:  # noqa: BLE001 - listed as unavailable, never shown as healthy
            LOGGER.warning(
                "The Status page could not read people's model settings. event=status_person_settings_unreadable "
                "error=%s",
                exc,
            )
            unavailable.append(ACCESS_STORE_SOURCE)
            return []
        return person_settings_findings(people, settings)

    def _hosted_mcp_findings(self, unavailable: list[str]) -> list[StatusFindingV1]:
        try:
            store = MCPHostedServerStore(resolve_mcp_hosting_paths(self._config))
            failed = [
                (definition, failure)
                for definition in store.list_definitions()
                if definition.lifecycle == HostedMCPLifecycle.RUNNING
                and (failure := store.start_failure(definition.hosted_server_id)) is not None
            ]
        except (OSError, ValidationError) as exc:
            LOGGER.warning(
                "The Status page could not read the hosted MCP servers. event=status_hosted_mcp_unreadable error=%s",
                exc,
            )
            unavailable.append(HOSTED_MCP_SOURCE)
            return []
        # Agents retry it like a server that does not answer (custom_agents.mcp_server_tools), and a
        # start is not a change their loader watches, so those that stopped trying need a restart.
        # The action never says to stop and start it: the broker refuses a try while it is stopped,
        # and an agent stops trying a server that refused it until the agent restarts.
        minutes = self._config.mcp.load_retry_window_minutes
        return [
            StatusFindingV1(
                finding_id=f"hosted_mcp_server_not_started:{definition.hosted_server_id}",
                severity=StatusSeverity.PROBLEM,
                title=f"The hosted MCP server {definition.server_name[:100]} is set to run but could not start",
                summary=(
                    "Agents cannot use its tools until it starts. The broker tries again when it starts and each "
                    f"time an agent tries to load the server's tools; agents keep trying for {minutes} minutes "
                    "(mcp.load_retry_window_minutes), then stop until they restart."
                ),
                action=(
                    "Fix what the details name; for a port already in use, stop the process that holds it. Leave "
                    "the server set to run: agents start it on their next try and load its tools. An agent that "
                    "tries while the server is stopped, or that stopped trying, loads its tools only when it "
                    "restarts, so restart the container if agents still lack them."
                ),
                source=BROKER_SOURCE,
                since=failure.failed_at,
                details=failure.reason[:2000],
            )
            for definition, failure in failed
        ]

    def _row_retention_findings(self) -> list[StatusFindingV1]:
        from storage.retention_rules import DEFAULT_ACTIVITY_EVENTS_DAYS, MONITORED_RETENTION_PROCESSES
        from storage.retention_runner import read_row_retention_run_record

        records: dict[str, dict[str, Any]] = {}
        for process in MONITORED_RETENTION_PROCESSES:
            path = self._config.layout.row_retention_record_path(process.value)
            record = read_row_retention_run_record(path)
            if record:
                records[process.value] = record
        retention_cfg = getattr(self._config, "retention", None)
        activity_days = (
            int(getattr(retention_cfg, "activity_events_days", DEFAULT_ACTIVITY_EVENTS_DAYS))
            if retention_cfg is not None
            else DEFAULT_ACTIVITY_EVENTS_DAYS
        )
        activity_collector_enabled = bool(
            getattr(getattr(self._config, "activity_collector", None), "enabled", True)
        )
        return row_retention_findings_from_records(
            records,
            now=self._now().timestamp(),
            activity_events_days=activity_days,
            activity_collector_enabled=activity_collector_enabled,
        )

    def _receiver_findings(self) -> list[StatusFindingV1]:
        from custom_transport.dead_letters import stopped_receiver_finding

        return [stopped_receiver_finding(receiver, source="Gateway") for receiver in self._stopped_receivers()]

    def _admin_notify_findings(self) -> list[StatusFindingV1]:
        """One Status finding per gateway edge where administrator notices found no admin session (C36, C39)."""

        events = tuple(self._admin_notify_no_target_events())
        if not events:
            return []
        by_edge: dict[str, tuple[Any, int]] = {}
        for event in events:
            edge_id = str(getattr(event, "edge_id", "") or "unknown")
            prev = by_edge.get(edge_id)
            by_edge[edge_id] = (event, 1 if prev is None else prev[1] + 1)
        findings: list[StatusFindingV1] = []
        for edge_id, (latest, count) in sorted(by_edge.items()):
            observed_at = getattr(latest, "observed_at_utc", None) or self._now()
            notice_id = str(getattr(latest, "notice_id", "") or "-")
            reason = str(getattr(latest, "reason", "") or "-")
            findings.append(
                StatusFindingV1(
                    finding_id=f"admin_notify_no_target:{edge_id}",
                    severity=StatusSeverity.PROBLEM,
                    title=f"Notices for administrators could not be shown in chat on '{edge_id}'",
                    summary=(
                        f"{_count_words(count, 'notice', 'notices')} for administrators arrived for the chat app "
                        f"'{edge_id}' while no administrator had an open chat session there, so "
                        f"{'it was' if count == 1 else 'they were'} not shown in chat."
                    ),
                    action=(
                        "Sign in as an administrator in Web Chat or a chat app served by this gateway so "
                        "administrator notices have a session to reach."
                    ),
                    source=GATEWAY_SOURCE,
                    since=observed_at,
                    details=f"edge={edge_id} count={count} latest_notice_id={notice_id} reason={reason}",
                )
            )
        return findings

    async def _storage_findings(self, unavailable: list[str]) -> list[StatusFindingV1]:
        if self.storage is None:
            return []
        try:
            messages = await asyncio.wait_for(self._jetstream_usage(), timeout=MESSAGE_SERVER_TIMEOUT_SECONDS)
        except Exception as exc:  # noqa: BLE001 - listed as unavailable, never shown as healthy
            LOGGER.warning(
                "The message server did not say how much it stores. event=status_message_storage_unreadable error=%s",
                str(exc) or type(exc).__name__,
            )
            unavailable.append(MESSAGE_SERVER_SOURCE)
            messages = None
        try:
            # The check adds the sources it could not ask itself (the bundled server's monitoring endpoint).
            return await asyncio.to_thread(self.storage.findings, messages, unavailable=unavailable)
        except Exception:  # noqa: BLE001 - listed as unavailable; the rest of the page still shows
            LOGGER.exception("The storage checks failed. event=status_storage_check_failed")
            unavailable.append(STORAGE_SOURCE)
            return []

    async def _queue_findings(self, unavailable: list[str]) -> list[StatusFindingV1]:
        if self.queues is None:
            return []
        try:
            listed = await asyncio.wait_for(self._team_streams(), timeout=MESSAGE_SERVER_TIMEOUT_SECONDS)
        except Exception as exc:  # noqa: BLE001 - listed as unavailable, never shown as healthy
            LOGGER.warning(
                "The message server did not list the team's streams. event=status_queue_streams_unreadable team=%s "
                "error=%s",
                self.queues.team,
                str(exc) or type(exc).__name__,
            )
            if MESSAGE_SERVER_SOURCE not in unavailable:
                unavailable.append(MESSAGE_SERVER_SOURCE)
            return []
        if listed is None:  # the gateway uses no JetStream here, as for the stored messages
            return []
        try:
            findings = await asyncio.to_thread(self.queues.findings, listed.streams)
            unmeasured = self.queues.unmeasured(listed.missing)
        except Exception:  # noqa: BLE001 - listed as unavailable; the rest of the page still shows
            LOGGER.exception("The queue stream checks failed. event=status_queue_check_failed team=%s", self.queues.team)
            unavailable.append(QUEUE_SOURCE)
            return []
        if unmeasured:
            # Never shown as fine: with a source unavailable, notify_new_problems also keeps the
            # earlier problems these streams may still have.
            LOGGER.warning(
                "The message server could not measure some of the team's streams. "
                "event=status_queue_streams_missing team=%s count=%d streams=%s",
                self.queues.team,
                len(unmeasured),
                ",".join(unmeasured[:10]) + (",..." if len(unmeasured) > 10 else ""),
            )
            if MESSAGE_SERVER_SOURCE not in unavailable:
                unavailable.append(MESSAGE_SERVER_SOURCE)
        return findings

    def _person_storage_findings(self, unavailable: list[str]) -> list[StatusFindingV1]:
        try:
            result = self._person_storage_totals()
        except Exception as exc:  # noqa: BLE001 - listed as unavailable, never shown as current
            LOGGER.warning(
                "The Status page could not read stored-data totals. event=status_person_storage_unreadable "
                "error=%s",
                exc,
            )
            unavailable.append(PERSON_STORAGE_SOURCE)
            return []
        if result is None:
            return []
        if isinstance(result, StatusFindingV1):
            return [result]
        return list(result)

    def _configuration_findings(self) -> list[StatusFindingV1]:
        findings = [] if self._config.authorization.enabled else [_AUTHORIZATION_OFF]
        if not self._config.agent.request_conflict_checks:
            findings.append(_REQUEST_CONFLICT_CHECKS_OFF)
        return findings


_AUTHORIZATION_OFF = StatusFindingV1(
    finding_id="authorization_off",
    severity=StatusSeverity.NOTE,
    title="Access checks are turned off",
    summary=(
        "Agents use every tool without access requests; the sandbox, the broker and protected folders "
        "still apply. Changes are applied with a person's agreement in chat instead of an Inbox approval."
    ),
    action="Turn them on with authorization.enabled: true in instance_config.yaml, then restart.",
    source=GATEWAY_SOURCE,
)
_REQUEST_CONFLICT_CHECKS_OFF = StatusFindingV1(
    finding_id="request_conflict_checks_off",
    severity=StatusSeverity.NOTE,
    title="Checks between a person's separate requests are turned off",
    summary=(
        "When two of a person's requests change the same record, such as a personal knowledge page, the later "
        "change is saved over the earlier one instead of being refused. Changes made from a record that is out "
        "of date are still refused."
    ),
    action="Turn them on with agent.request_conflict_checks: true in instance_config.yaml, then restart.",
    source=GATEWAY_SOURCE,
)


def person_settings_findings(people: Iterable[TeamPersonV1], settings: Iterable[PersonSettingsV1]) -> list[StatusFindingV1]:
    """People who cannot use agents until they set up their own model, and people whose work uses their own."""

    active = {person.person_id for person in people if person.standing is PersonStanding.ACTIVE}
    records = [record for record in settings if record.person_id in active]
    waiting = sorted(record.person_id for record in records if not record.may_use_team_keys and record.own_model is None)
    own = sorted(
        (record.person_id, f"{record.own_model.model_id} at {display_host(record.own_model.address)}")
        for record in records
        if record.own_model is not None
    )
    findings: list[StatusFindingV1] = []
    if waiting:
        findings.append(
            StatusFindingV1(
                finding_id="people_without_own_model:" + ",".join(waiting)[:150],
                severity=StatusSeverity.WARNING,
                title=(
                    f"{_count_words(len(waiting), 'person', 'people')} cannot use agents until they set up their "
                    "own model"
                ),
                summary=(
                    "Their work may not use the team's model keys, and they have no model of their own yet, so "
                    "their requests do not run: " + ", ".join(waiting) + "."
                ),
                action=(
                    "They set up their model with /auth model me, or an administrator lets them use the team's "
                    "keys with /user team-keys <id> on."
                ),
                source=GATEWAY_SOURCE,
            )
        )
    if own:
        findings.append(
            StatusFindingV1(
                finding_id="people_with_own_model",
                severity=StatusSeverity.NOTE,
                title=(
                    f"{_count_words(len(own), 'person', 'people')} {'uses' if len(own) == 1 else 'use'} their own "
                    "model provider"
                ),
                summary=(
                    f"Agents send all work for {'this person' if len(own) == 1 else 'these people'}, with its "
                    "conversation, to the model they saved: "
                    + "; ".join(f"{person}: {model}" for person, model in own)
                    + "."
                ),
                action="Nothing to do. People change or remove their model with /auth model me.",
                source=GATEWAY_SOURCE,
            )
        )
    return findings


def _override_findings(overrides: EnvironmentOverridesV1 | None) -> list[StatusFindingV1]:
    if overrides is None:
        return []
    findings = [
        StatusFindingV1(
            finding_id=f"environment_overrides_setting:{name}",
            severity=StatusSeverity.WARNING,
            title=f"{name} overrides a saved setting",
            summary=(
                f"{name} is set in {_where(overrides, name)}, with a value that differs from the saved instance "
                "configuration. It wins until the container restarts, also over changes saved since."
            ),
            action=f"{_how_to_remove(overrides, name)} Leave it if the override is intended.",
            source=LAUNCHER_SOURCE,
            since=overrides.written_at,
        )
        for name in overrides.setting_variables
    ]
    findings.extend(
        StatusFindingV1(
            finding_id=f"environment_overrides_model_key:{name}",
            severity=StatusSeverity.WARNING,
            title=f"{name} overrides the model key saved with /auth model",
            summary=(
                f"{name} is set in {_where(overrides, name)}, so agents send it instead of the key saved for that "
                "endpoint, and a key saved with /auth model has no effect."
            ),
            action=f"To use saved keys: {_how_to_remove(overrides, name)}",
            source=LAUNCHER_SOURCE,
            since=overrides.written_at,
        )
        for name in overrides.model_key_variables
    )
    return findings


# A shell opened with docker exec gets the container's environment, never the env file's values.
_ENV_FILE_NOTE = "a shell opened with docker exec does not show its values"


def _where(overrides: EnvironmentOverridesV1, name: str) -> str:
    """The places the launcher found ``name``, in plain words (from an older launcher: both possibilities)."""

    sources = overrides.sources.get(name, ())
    if not sources:
        return "team.env or the container environment"
    return " and ".join(_place(source) for source in sources)


def _place(source: OverrideSourceV1) -> str:
    if source.origin is OverrideOrigin.ENV_FILE:
        return f"the instance's env file {source.path or 'team.env'} (the launcher reads it; {_ENV_FILE_NOTE})"
    if source.origin is OverrideOrigin.SECRET_FILE:
        return f"the secret file {source.path}, named by {source.variable}"
    return "the container's own environment (docker run -e, the compose file's environment, or the image)"


def _how_to_remove(overrides: EnvironmentOverridesV1, name: str) -> str:
    steps = []
    for source in overrides.sources.get(name, ()):
        if source.origin is OverrideOrigin.ENV_FILE:
            steps.append(f"delete the {source.variable} line from {source.path or 'team.env'}")
        elif source.origin is OverrideOrigin.SECRET_FILE:
            steps.append(f"remove {source.variable} from where it is set")
        else:
            steps.append(f"remove {source.variable} from the container's environment")
    if not steps:
        steps.append(f"remove {name} (and {name}_FILE) from team.env or the container environment")
    text = "; ".join(steps)
    return f"{text[0].upper()}{text[1:]}, then restart the container."


def _missing_key(
    use: ModelKeyEndpointUseV1,
    endpoint: ModelEndpointStatusV1 | None,
    environment: set[str],
    chat_api_base: str | None,
) -> StatusFindingV1 | None:
    """A configured endpoint with no stored key and no environment variable that gives one."""

    if endpoint is not None and endpoint.state is not StoredKeyState.MISSING:
        return None
    reported_environment = endpoint is not None and any(
        item.source is KeySource.ENVIRONMENT for item in endpoint.sources
    )
    if use.kind is not EndpointKind.OPENAI_COMPATIBLE:
        model_endpoint = well_known_endpoint(use.kind)
    elif use.purpose is ConnectionPurposeV1.EMBEDDING:
        model_endpoint = embedding_endpoint(use.base_url, chat_api_base=chat_api_base)
    else:
        model_endpoint = openai_compatible_endpoint(use.base_url)
    if reported_environment or environment & set(model_endpoint.env_vars):
        return None
    host = display_host(use.address)
    return StatusFindingV1(
        finding_id=f"model_key_missing:{use.address}",
        severity=StatusSeverity.PROBLEM,
        title=f"No key is saved for {host}",
        summary=(
            f"{use.label or 'This endpoint'} ({use.model_id or 'no model'}) is in the configuration, but agents "
            "have no key for it, so its requests fail."
        ),
        action="An administrator saves its key with /auth model (or ticks “This endpoint needs no key”).",
        source=GATEWAY_SOURCE,
    )


def _rejected_now(endpoint: ModelEndpointStatusV1) -> bool:
    rejection = endpoint.last_rejection
    if rejection is None:
        return False
    return endpoint.saved_at is None or rejection.rejected_at >= endpoint.saved_at


def _rejection(endpoint: ModelEndpointStatusV1) -> StatusFindingV1:
    rejection = endpoint.last_rejection
    assert rejection is not None
    from_environment = rejection.source is KeySource.ENVIRONMENT
    whose = f"the key in {rejection.env_var}" if from_environment else "the saved key"
    return StatusFindingV1(
        finding_id=f"model_key_rejected:{endpoint.address}",
        severity=StatusSeverity.PROBLEM,
        title=f"{display_host(endpoint.address)} rejected {whose}",
        summary=(
            f"Requests to {display_host(endpoint.address)} fail until the key is replaced"
            + (f" (HTTP {rejection.status_code})." if rejection.status_code else ".")
        ),
        action=(
            f"Update {rejection.env_var} in team.env (or its secret file) and restart the container."
            if from_environment
            else "An administrator saves a working key with /auth model; no restart is needed."
        ),
        source=rejection.caller,
        since=rejection.rejected_at,
        details=f"model {rejection.model_id or '-'}, provider {rejection.provider or '-'}",
    )


def row_retention_findings_from_records(
    records: dict[str, dict[str, Any]],
    *,
    now: float,
    activity_events_days: int = 45,
    activity_collector_enabled: bool = True,
) -> list[StatusFindingV1]:
    """Build per-process >2-day staleness warnings and consolidated 3-day grace note."""

    from storage.retention_rules import MONITORED_RETENTION_PROCESSES, RetentionProcess
    from storage.retention_runner import ROW_RETENTION_GRACE_DAYS, row_retention_overdue_since

    process_labels = {
        RetentionProcess.MANAGER.value: ("manager", "the internal-improvement maintenance run"),
        RetentionProcess.GATEWAY.value: ("gateway", "the gateway's 6-hourly cleanup loop"),
        RetentionProcess.ACTIVITY_COLLECTOR.value: (
            "activity collector",
            "the activity collector's 6-hourly cleanup loop",
        ),
    }
    findings: list[StatusFindingV1] = []
    dry_run_parts: list[str] = []
    total_dry_rows = 0
    total_dry_files = 0
    earliest_deletes_at: datetime | None = None
    has_active_pruning = False

    for process in MONITORED_RETENTION_PROCESSES:
        # Skip disabled activity_collector completely (neither overdue nor stale dry_run) (F9).
        if process is RetentionProcess.ACTIVITY_COLLECTOR and not activity_collector_enabled:
            continue
        key = process.value
        record = records.get(key)
        if not record:
            continue
        label, cadence_text = process_labels[key]
        skip_overdue = process is RetentionProcess.ACTIVITY_COLLECTOR and int(activity_events_days) <= 0
        if not skip_overdue:
            since = row_retention_overdue_since(record, now=now)
            if since is not None:
                when = datetime.fromtimestamp(since, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                last = f"last succeeded at {when}" if record.get("last_success_at") else f"has not succeeded since {when}"
                action_text = (
                    (
                        "Check that the manager service and its internal-improvement maintenance schedule "
                        f"are healthy and inspect logs for event=store_retention_failed owner={key}."
                    )
                    if process is RetentionProcess.MANAGER
                    else (
                        f"Check that the {label} service is healthy and inspect logs for "
                        f"event=store_retention_failed owner={key}."
                    )
                )
                findings.append(
                    StatusFindingV1(
                        finding_id=f"row_retention_overdue:{key}",
                        severity=StatusSeverity.WARNING,
                        title=f"Database row retention for {label} has not succeeded for over two days",
                        summary=(
                            f"Automatic database row pruning for {label} runs in {cadence_text}; it {last}."
                        ),
                        action=action_text,
                        source=ROW_RETENTION_SOURCE,
                        since=datetime.fromtimestamp(since, timezone.utc),
                    )
                )
        rules = record.get("rules") or {}
        if any(
            isinstance(entry, dict) and not entry.get("skipped") and not entry.get("dry_run")
            for entry in rules.values()
        ):
            has_active_pruning = True
        if record.get("dry_run"):
            rows_counted = sum(
                int(entry.get("total_rows", entry.get("rows", 0)) or 0)
                for entry in rules.values()
                if isinstance(entry, dict) and entry.get("dry_run") and not entry.get("skipped")
            )
            files_counted = sum(
                int(entry.get("files", 0) or 0)
                for entry in rules.values()
                if isinstance(entry, dict) and entry.get("dry_run") and not entry.get("skipped")
            )
            total_dry_rows += rows_counted
            total_dry_files += files_counted
            piece = f"{label}: {rows_counted} rows"
            if files_counted:
                piece += f", {files_counted} files"
            dry_run_parts.append(piece)
            deletes_raw = record.get("deletes_from")
            if deletes_raw:
                try:
                    parsed = datetime.fromisoformat(str(deletes_raw))
                    if parsed.tzinfo is None:
                        parsed = parsed.replace(tzinfo=timezone.utc)
                    if earliest_deletes_at is None or parsed < earliest_deletes_at:
                        earliest_deletes_at = parsed
                except ValueError:
                    pass

    if dry_run_parts:
        files_text = f" and {total_dry_files} unreferenced execution artifacts" if total_dry_files else ""
        kept_text = (
            "human chat transcripts, conversations, human completed tasks, unread notices, "
            "lasting grants, and knowledge revisions are kept."
        )
        if earliest_deletes_at is None:
            if has_active_pruning:
                title = f"Newly enabled database retention groups are in their {ROW_RETENTION_GRACE_DAYS}-day dry run"
                summary = (
                    f"Newly enabled database retention groups are in their {ROW_RETENTION_GRACE_DAYS}-day "
                    f"count-only dry run while other enabled groups continue pruning normally. "
                    f"Latest dry runs counted {total_dry_rows} database rows{files_text} "
                    f"({'; '.join(dry_run_parts)}). Nothing in the newly enabled groups is deleted until "
                    f"{ROW_RETENTION_GRACE_DAYS} days after the first maintenance pass records the grace window; "
                    f"{kept_text}"
                )
            else:
                title = f"Expired database records are in their {ROW_RETENTION_GRACE_DAYS}-day dry run"
                summary = (
                    f"Database row retention is in its {ROW_RETENTION_GRACE_DAYS}-day count-only dry run. "
                    f"Latest dry runs counted {total_dry_rows} database rows{files_text} "
                    f"({'; '.join(dry_run_parts)}). Nothing is deleted until "
                    f"{ROW_RETENTION_GRACE_DAYS} days after the first maintenance pass records the grace window; "
                    f"{kept_text}"
                )
        else:
            when_text = earliest_deletes_at.strftime("%Y-%m-%d %H:%M UTC")
            if has_active_pruning:
                title = f"Newly enabled database retention groups will prune from {when_text}"
                summary = (
                    f"Newly enabled database retention groups are in their {ROW_RETENTION_GRACE_DAYS}-day "
                    f"count-only dry run until {when_text} while other enabled groups continue pruning normally. "
                    f"Latest dry runs counted {total_dry_rows} database rows{files_text} "
                    f"({'; '.join(dry_run_parts)}). Nothing in the newly enabled groups is deleted until {when_text}; "
                    f"{kept_text}"
                )
            else:
                title = f"Expired database records will be pruned from {when_text}"
                summary = (
                    f"Database row retention is in its {ROW_RETENTION_GRACE_DAYS}-day count-only dry run. "
                    f"Latest dry runs counted {total_dry_rows} database rows{files_text} "
                    f"({'; '.join(dry_run_parts)}). Nothing is deleted until {when_text}; {kept_text}"
                )
        findings.append(
            StatusFindingV1(
                finding_id="row_retention_grace_period",
                severity=StatusSeverity.NOTE,
                title=title,
                summary=summary,
                action=(
                    "Keep the defaults, change the periods in Settings → Team → File Retention, or set any group "
                    "to 0 to keep those records forever."
                ),
                source=ROW_RETENTION_SOURCE,
            )
        )
    return findings


def _tells_administrators(finding: StatusFindingV1) -> bool:
    return finding.severity is StatusSeverity.PROBLEM or tells_administrators(finding)


def _notice_title(findings: Sequence[StatusFindingV1]) -> str:
    """For example "2 problems and 1 warning on the Status page"."""

    counts = []
    for severity, word in ((StatusSeverity.PROBLEM, "problem"), (StatusSeverity.WARNING, "warning")):
        count = sum(1 for item in findings if item.severity is severity)
        if count:
            counts.append(f"{count} {word}{'' if count == 1 else 's'}")
    return " and ".join(counts) + " on the Status page"


def _unique(findings: Iterable[StatusFindingV1]) -> list[StatusFindingV1]:
    """One finding per id (several agents may report the same condition); the first is kept."""

    seen: dict[str, StatusFindingV1] = {}
    for finding in findings:
        seen.setdefault(finding.finding_id, finding)
    return list(seen.values())


def _ordered(findings: list[StatusFindingV1]) -> list[StatusFindingV1]:
    return sorted(findings, key=lambda item: (_SEVERITY_ORDER[item.severity], item.title.casefold()))


__all__ = ["NOTIFY_INTERVAL_SECONDS", "STATUS_PAGE_PATH", "StatusPage"]
