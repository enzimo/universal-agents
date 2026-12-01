"""The manager's share of each person's stored data, measured at start and once a day.

People hear as their stored data grows (``assistant_gateway.storage_usage``).
Their data is split between the gateway and the manager, which do not read
each other's records, so each side measures its own and writes per-person
totals to a shared table in the manager's database
(``storage.person_storage_usage_repository``); the gateway adds both and
sends the notices. The manager measures, for each active person:

- the text of their conversations: turns, summaries and compaction summaries
  (``ConversationStore.stored_text_bytes_by_owner``), and their completed
  tasks (``TaskArchiveRepository.stored_text_bytes_by_owner``), one aggregate
  per table, byte sizes counted by the database (``SqlDialect.text_bytes``);
- the long texts saved as files beside their conversations
  (``dbs/conversation_artifacts/<conversation id>/``, owned through the
  conversation);
- their folder (``workspaces/users/<folder>/``), like the manager's other
  walks of people's folders (scratch and saved output retention), never
  following a link (``access_control.safe_open.folder_bytes``).

Where it runs: in the team lead's process, as its own task, started and kept
alive by the scheduler loop (``keep_storage_usage_measured``, called from
``scheduled_runtime._scheduler_pass``). The scheduler loop runs for the whole
life of the manager process, whatever the maintenance schedules are set to;
the internal-improvement maintenance schedule can be paused or disabled, and
then the totals would go stale without anyone noticing. The measurement runs
in a thread of its own, never on the manager's storage lane or inside the
pass, because reading every stored text can take a while and must not delay
due schedules or stuck-work reports. If the task ever ends, the next pass
starts it again.

If the manager cannot measure (no instance folder layout, no conversation
store, an unreadable folder, a depth limit or a failure), it writes nothing
and preserves the previous snapshot: the gateway then sees the totals age,
sends no notice on partial data, and the Status page says the totals are out
of date (``assistant_gateway.storage_usage``). Silence must not look like
"under the limit".
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Protocol

from access_control import safe_open
from knowledge_base.milestones import reconcile_revision_milestones
from runtime_settings.instance_layout import (
    AGENTS_DIRNAME,
    TEAM_DIRNAME,
    InstanceLayout,
    person_folder_name,
)
from storage.access_repository import AccessRepository
from storage.config import StorageSettings
from storage.knowledge_repository import create_knowledge_repository
from storage.person_storage_usage_repository import (
    AGENTS_WORKSPACE,
    CONVERSATION_FILES,
    FOLDER,
    MEMORY_GRAPH,
    TASKS,
    TEAM_KNOWLEDGE,
    TEAM_WORKSPACE,
    PersonStorageUsageRepository,
    StorageSide,
)
from storage.postgres_connection import connect_postgres
from storage.read_only import read_only_repositories
from storage.sql_dialect import POSTGRES, SQLITE

logger = logging.getLogger(__name__)

USAGE_INTERVAL = timedelta(hours=24)
# Read-only inspection timeout so daily measurement never stalls writers.
_READ_ONLY_SQLITE_TIMEOUT_SECONDS = 5.0
# Text/JSON columns of each memory_* table measured for team-owned memory_graph usage.
_MEMORY_GRAPH_TEXT_COLUMNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "memory_episodes",
        (
            "request_text",
            "clarification_summary_text",
            "turn_summary_text",
            "final_answer_text",
            "execution_history_text",
        ),
    ),
    (
        "memory_entities",
        ("canonical_name", "aliases_json", "summary_text", "embedding", "metadata_json"),
    ),
    (
        "memory_claims",
        ("predicate", "object_literal", "fact_text", "embedding", "metadata_json"),
    ),
    ("memory_claim_links", ("rationale_json",)),
    ("memory_claim_evidence", ("evidence_text", "span_json")),
    ("memory_embedding_profiles", ("model_id", "api_base", "metadata_json")),
    ("memory_graph_vector_records", ("record_kind", "record_id", "subject_id")),
)
# The team lead's measuring task, by agent id (one per process).
_LOOPS: dict[str, asyncio.Task[None]] = {}


class ConversationRecords(Protocol):
    """The manager's conversations (``custom_agents.conversation_store.ConversationStore``)."""

    def stored_text_bytes_by_owner(self) -> dict[str, int]: ...

    def conversation_owners(self) -> dict[str, str]: ...


class TaskRecords(Protocol):
    """The manager's completed tasks (``storage.task_archive_repository``)."""

    def stored_text_bytes_by_owner(self) -> dict[str, int]: ...


def measure_manager_side(
    people: Iterable[str],
    *,
    conversations: ConversationRecords,
    tasks: TaskRecords,
    layout: InstanceLayout,
) -> dict[str, dict[str, int]]:
    """Bytes by kind for each of ``people``; a person with no data gets zeros.

    Every database aggregate runs once for everyone; only these people's
    folders and their conversations' file folders are walked.
    """

    wanted = sorted(set(people))
    conversation_text = conversations.stored_text_bytes_by_owner()
    task_text = tasks.stored_text_bytes_by_owner()
    files = _conversation_file_bytes(layout.conversation_artifacts_dir, conversations.conversation_owners(), set(wanted))
    return {
        person: {
            TASKS: conversation_text.get(person, 0) + task_text.get(person, 0),
            CONVERSATION_FILES: files.get(person, 0),
            FOLDER: _person_folder_bytes(layout, person),
        }
        for person in wanted
    }


def _conversation_file_bytes(artifacts_dir: Path, owners: dict[str, str], people: set[str]) -> dict[str, int]:
    """Bytes of the files saved beside each person's conversations, one folder per conversation."""

    totals: dict[str, int] = {}
    for name, owner in owners.items():
        if owner not in people:
            continue
        try:
            size = safe_open.folder_bytes(artifacts_dir, (name,))
        except safe_open.UnsafePath as exc:
            if exc.reason not in {safe_open.REASON_LINK, safe_open.REASON_NOT_DIRECTORY}:
                raise
            continue  # an entry replaced by a link or file is excluded
        totals[owner] = totals.get(owner, 0) + size
    return totals


def _person_folder_bytes(layout: InstanceLayout, person: str) -> int:
    """The person's folder; one that is a link counts nothing and is logged (it is never followed)."""

    folder = person_folder_name(person)
    try:
        return safe_open.folder_bytes(layout.users_dir, (folder,))
    except safe_open.UnsafePath as exc:
        if exc.reason not in {safe_open.REASON_LINK, safe_open.REASON_NOT_DIRECTORY}:
            raise
        logger.warning(
            "A person's folder could not be measured, so it counts nothing. "
            "event=storage_usage_folder_unmeasured person_folder=%s reason=%s",
            folder,
            exc.reason,
        )
        return 0


def _workspace_folder_bytes(workspaces_dir: Path, folder_name: str) -> int:
    """Measure one shared workspace folder (team/ or agents/) without following symlinks."""

    try:
        return safe_open.folder_bytes(workspaces_dir, (folder_name,))
    except safe_open.UnsafePath as exc:
        if exc.reason not in {safe_open.REASON_LINK, safe_open.REASON_NOT_DIRECTORY}:
            raise
        logger.warning(
            "A shared workspace folder could not be measured, so it counts nothing. "
            "event=team_storage_usage_folder_unmeasured folder=%s reason=%s",
            folder_name,
            exc.reason,
        )
        return 0


def _is_missing_table_error(exc: Exception) -> bool:
    if isinstance(exc, sqlite3.OperationalError) and "no such table" in str(exc).lower():
        return True
    return getattr(exc, "sqlstate", None) == "42P01"


def _team_knowledge_bytes(team_id: str, storage_settings: StorageSettings) -> int:
    """Read team knowledge text bytes without initializing tables (C02)."""

    if not storage_settings.postgres_dsn:
        if not storage_settings.sqlite_path or not Path(storage_settings.sqlite_path).is_file():
            return 0
    with read_only_repositories():
        repo = create_knowledge_repository(storage_settings)
        return repo.team_knowledge_text_bytes(team_id=team_id)


def _memory_graph_text_bytes(storage_settings: StorageSettings) -> int:
    """Sum UTF-8 text bytes across existing memory_* tables using a read-only connection (C02)."""

    dialect = POSTGRES if storage_settings.postgres_dsn else SQLITE
    if storage_settings.postgres_dsn:
        with read_only_repositories():
            conn: Any = connect_postgres(storage_settings.postgres_dsn)
    else:
        if not storage_settings.sqlite_path:
            return 0
        db_file = Path(storage_settings.sqlite_path).expanduser()
        if not db_file.is_file():
            return 0
        uri = f"{db_file.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=_READ_ONLY_SQLITE_TIMEOUT_SECONDS)
        conn.execute("PRAGMA query_only = ON")
        conn.execute(f"PRAGMA busy_timeout = {int(_READ_ONLY_SQLITE_TIMEOUT_SECONDS * 1000)}")
    total = 0
    try:
        for table, columns in _MEMORY_GRAPH_TEXT_COLUMNS:
            expr = " + ".join(dialect.text_bytes(col) for col in columns)
            try:
                row = conn.execute(f"SELECT COALESCE(SUM({expr}), 0) FROM {table}").fetchone()
            except Exception as exc:  # noqa: BLE001 - skip tables that have not been initialized
                if _is_missing_table_error(exc):
                    if storage_settings.postgres_dsn:
                        conn.rollback()
                    continue
                raise
            if row and row[0]:
                total += int(row[0])
    finally:
        conn.close()
    return total


def measure_team_manager_side(
    *,
    team_id: str,
    storage_settings: StorageSettings,
    layout: InstanceLayout,
) -> dict[str, int]:
    """Measure all four team-owned data categories without following symlinks or creating tables."""

    return {
        TEAM_KNOWLEDGE: _team_knowledge_bytes(team_id, storage_settings),
        MEMORY_GRAPH: _memory_graph_text_bytes(storage_settings),
        TEAM_WORKSPACE: _workspace_folder_bytes(layout.workspaces_dir, TEAM_DIRNAME),
        AGENTS_WORKSPACE: _workspace_folder_bytes(layout.workspaces_dir, AGENTS_DIRNAME),
    }


def record_manager_usage(agent: Any, *, now: datetime | None = None) -> int | None:
    """Measure every active person's and the team's manager-side data, and reconcile knowledge milestones."""

    from custom_agents.task_context_runtime import people_directory
    from custom_tools.workspace_scope import current_instance_layout

    stamp = now or datetime.now(timezone.utc)
    layout = current_instance_layout(agent)
    conversations: ConversationRecords | None = getattr(agent, "_conversation_store", None)
    task_manager = getattr(agent, "task_manager", None)
    tasks: TaskRecords | None = getattr(task_manager, "task_archive_repository", None)
    storage_settings = getattr(task_manager, "storage_settings", None)
    team_id = str(getattr(agent, "team_id", "") or "")

    # Knowledge revision milestone reconciliation runs only when the knowledge base is enabled on this agent (C02).
    knowledge_repo = getattr(agent, "_knowledge_repository", None)
    if knowledge_repo is not None and storage_settings is not None and team_id:
        try:
            access_repo = AccessRepository(storage_settings)
            reconcile_revision_milestones(
                knowledge_repo,
                team_id=team_id,
                send_notice_once=access_repo.create_notice_if_absent,
                now=stamp,
            )
        except Exception:  # noqa: BLE001 - logged; storage measurement still runs
            logger.exception(
                "Knowledge revision milestone reconciliation failed; it will retry on the next pass. "
                "event=knowledge_revision_milestone_reconcile_failed agent_id=%s",
                getattr(agent, "id", ""),
            )

    if layout is not None and storage_settings is not None and team_id:
        try:
            team_usage = measure_team_manager_side(
                team_id=team_id,
                storage_settings=storage_settings,
                layout=layout,
            )
            PersonStorageUsageRepository(storage_settings).record_team_usage(
                team_id, team_usage, measured_at=stamp
            )
            logger.info(
                "Measured team-owned stored data in the manager. event=team_storage_usage_manager_measured "
                "agent_id=%s total_bytes=%s",
                getattr(agent, "id", ""),
                sum(team_usage.values()),
            )
        except Exception:  # noqa: BLE001 - logged; per-person measurement still runs and previous team snapshot ages
            logger.exception(
                "Team-owned stored data could not be measured; previous totals are kept and will age. "
                "event=team_storage_usage_failed agent_id=%s",
                getattr(agent, "id", ""),
            )

    if layout is None or conversations is None or tasks is None or storage_settings is None:
        missing = [
            name
            for name, part in (
                ("instance_layout", layout),
                ("conversation_store", conversations),
                ("task_archive", tasks),
                ("storage_settings", storage_settings),
            )
            if part is None
        ]
        logger.warning(
            "People's stored data was not measured, so their totals will age and their storage notices stop. "
            "event=storage_usage_skipped agent_id=%s missing=%s",
            getattr(agent, "id", ""),
            ",".join(missing),
        )
        return None
    people = [person for person, now_known in people_directory(agent).people().items() if now_known.active]
    try:
        usage = measure_manager_side(people, conversations=conversations, tasks=tasks, layout=layout)
    except OSError:
        logger.exception(
            "People's stored data could not be fully measured; previous totals are kept and will age. "
            "event=storage_usage_failed agent_id=%s",
            getattr(agent, "id", ""),
        )
        return None
    PersonStorageUsageRepository(storage_settings).record_side(
        team_id, StorageSide.MANAGER, usage, measured_at=stamp
    )
    logger.info(
        "Measured people's stored data in the manager. event=storage_usage_manager_measured agent_id=%s people=%s",
        getattr(agent, "id", ""),
        len(usage),
    )
    return len(usage)


async def storage_usage_loop(agent: Any, *, interval: timedelta = USAGE_INTERVAL) -> None:
    """Measure now and then every ``interval`` until the agent exits; a failed measurement is logged and retried."""

    stop: asyncio.Event = agent._should_exit
    while not stop.is_set():
        try:
            await asyncio.to_thread(record_manager_usage, agent)
        except Exception:  # noqa: BLE001 - logged; the totals age and the gateway reports that
            logger.exception(
                "Measuring people's stored data in the manager failed; it runs again later. "
                "event=storage_usage_failed agent_id=%s",
                getattr(agent, "id", ""),
            )
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval.total_seconds())
        except TimeoutError:
            continue


def keep_storage_usage_measured(agent: Any) -> None:
    """Start the team lead's measuring task, or start it again if it ended; other agents do nothing.

    Called on every scheduler pass; cheap when the task is running.
    """

    if not getattr(agent, "is_team_lead", False) or not getattr(agent, "team_id", None):
        return
    if not isinstance(getattr(agent, "_should_exit", None), asyncio.Event):
        return  # not a running agent (the loop ends with the agent's exit event)
    key = str(getattr(agent, "id", "") or "")
    running = _LOOPS.get(key)
    if running is not None and not running.done():
        return
    if running is not None:
        logger.warning(
            "The manager's measuring of people's stored data had stopped; starting it again. "
            "event=storage_usage_restarted agent_id=%s",
            key,
        )
    _LOOPS[key] = asyncio.create_task(storage_usage_loop(agent), name=f"storage_usage_{key}")


__all__ = [
    "USAGE_INTERVAL",
    "keep_storage_usage_measured",
    "measure_manager_side",
    "measure_team_manager_side",
    "record_manager_usage",
    "storage_usage_loop",
]
