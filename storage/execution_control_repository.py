"""Durable owner-scoped control plane for deterministic execution workloads."""

from __future__ import annotations

from storage.read_only import repositories_are_read_only

from storage.sql_dialect import SQLITE, POSTGRES, SqlDialect

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import json
import logging
import sqlite3
from typing import Any, cast, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from custom_messages.contracts.execution_v1 import (
    EXECUTION_AUTHORITY_SCHEMA_VERSION,
    ActivationRecordV2,
    AutomationJobV2,
    BuildAttestationV1,
    CodeArtifactV1,
    EnrolledSSHTargetV1,
    ExecutionRevisionV1,
    InteractiveSessionStatus,
    InteractiveSessionV1,
    ManagedServiceV1,
    RunAttemptStatus,
    RunAttemptV1,
    SSHDelegationBoundsV1,
    SSHInteractionRecordV1,
    SSHRevocationStateV1,
    SSHTargetStatus,
    ServiceDesiredState,
    TERMINAL_INTERACTIVE_SESSION_STATUSES,
    TERMINAL_RUN_ATTEMPT_STATUSES,
)
from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.config import StorageSettings
from storage.postgres_connection import (
    PostgresConnection,
    connect_postgres,
    ensure_storage_parent_dir,
    redact_postgres_dsn,
    validate_postgres_connection,
)
from storage.runtime import describe_storage_capabilities, require_repository_backend
from storage.schema_setup import begin_schema_setup
from storage.sqlite_connection import connect_sqlite
from storage.table_columns import ensure_column


_ImmutableModel = CodeArtifactV1 | BuildAttestationV1 | ExecutionRevisionV1 | ActivationRecordV2
_ModelT = TypeVar("_ModelT", bound=_ImmutableModel)
_AuthorityModelT = TypeVar(
    "_AuthorityModelT", AutomationJobV2, ManagedServiceV1, InteractiveSessionV1
)
_CLAIMABLE_STATUSES = (
    RunAttemptStatus.PENDING,
    RunAttemptStatus.CLAIMED,
    RunAttemptStatus.STARTING,
    RunAttemptStatus.RUNNING,
)
# Tables whose records carry execution authority (schema version 2).
_AUTHORITY_TABLES = (
    ("execution_automation_jobs", "job_id"),
    ("execution_managed_services", "service_id"),
    ("execution_interactive_sessions", "session_id"),
)
OLD_EXECUTION_RECORDS_PRESENT = "old_execution_records_present"
RETIRE_OLD_RECORDS_COMMAND = (
    "assistant_cli.py execution-retire-old-records --config <instance_config.yaml>"
)


class ImmutableRecordConflict(RuntimeError):
    """An immutable id already exists with different content."""


class StaleExecutionFence(RuntimeError):
    """A worker attempted to mutate state using an obsolete lease fence."""


class OldExecutionRecordFormat(RuntimeError):
    """A job, service or SSH session was saved before access model 2.

    Its activation names decisions of the removed permission store, which the
    runtime can no longer check, so it is refused rather than guessed at.
    """


@dataclass
class OldExecutionRecords:
    """Records saved before schema version 2, by table: ``(table, record id)``."""

    records: list[tuple[str, str]] = field(default_factory=list)

    @property
    def present(self) -> bool:
        return bool(self.records)

    def message(self) -> str:
        counts: dict[str, int] = {}
        for table, _record_id in self.records:
            counts[table] = counts.get(table, 0) + 1
        found = ", ".join(f"{count} in {table}" for table, count in sorted(counts.items()))
        return (
            "Execution records saved before access model 2 cannot be used "
            f"(reason_code={OLD_EXECUTION_RECORDS_PRESENT}; {found}). Their activations name "
            "decisions of the removed permission store. Retire them with "
            f"`{RETIRE_OLD_RECORDS_COMMAND}` while Universal Agents is stopped: jobs are "
            "disabled, services are set to stopped (the controller then stops their workloads) "
            "and SSH sessions can no longer be opened. Enable jobs again with "
            "set_execution_job_enabled, start services again with "
            "plan_managed_execution_service_state and apply_change, and create new SSH sessions."
        )


def _record_schema_version(raw: Any) -> Any:
    try:
        payload = json.loads(str(raw))
    except ValueError:
        return None
    return payload.get("schema_version") if isinstance(payload, dict) else None


def _authority_record(model_type: type[_AuthorityModelT], raw: Any) -> _AuthorityModelT:
    """Load a job, service or session; an old-format record fails with a clear message."""

    try:
        return model_type.model_validate_json(raw)
    except ValidationError as exc:
        version = _record_schema_version(raw)
        if version != EXECUTION_AUTHORITY_SCHEMA_VERSION:
            record_id = ""
            try:
                payload = json.loads(str(raw))
                record_id = str(
                    payload.get("job_id") or payload.get("service_id") or payload.get("session_id") or ""
                )
            except ValueError:
                pass
            raise OldExecutionRecordFormat(
                f"Execution record {record_id or '(unknown id)'} has schema version {version!r}, "
                f"not {EXECUTION_AUTHORITY_SCHEMA_VERSION} (reason_code={OLD_EXECUTION_RECORDS_PRESENT}). "
                f"Retire old execution records with `{RETIRE_OLD_RECORDS_COMMAND}`."
            ) from exc
        raise


def _retired_record(table: str, payload: dict[str, Any], now: datetime) -> BaseModel:
    """The old record rewritten without authority: nothing can run from it.

    Jobs are disabled, services are set to stopped (the controller stops their
    workloads without needing authority), and live SSH sessions are marked
    lost. Generations advance so nothing stale can be written over them.
    """

    base = {
        **payload,
        "schema_version": EXECUTION_AUTHORITY_SCHEMA_VERSION,
        "updated_at_utc": now.isoformat(),
    }
    if table == "execution_automation_jobs":
        return AutomationJobV2.model_validate(
            {**base, "activation": None, "enabled": False, "generation": int(payload.get("generation") or 1) + 1}
        )
    if table == "execution_managed_services":
        return ManagedServiceV1.model_validate(
            {
                **base,
                "activation": None,
                "desired_state": ServiceDesiredState.STOPPED.value,
                "generation": int(payload.get("generation") or 1) + 1,
                "lease_owner": None,
                "lease_token": None,
                "lease_expires_at_utc": None,
            }
        )
    status = str(payload.get("status") or "")
    live = {InteractiveSessionStatus.CONNECTING.value, InteractiveSessionStatus.OPEN.value}
    session = {key: value for key, value in base.items() if key != "interaction_activation"}
    return InteractiveSessionV1.model_validate(
        {
            **session,
            "connect_activation": None,
            "status": InteractiveSessionStatus.LOST.value if status in live else status,
            "lease_owner": None,
            "lease_token": None,
            "lease_expires_at_utc": None,
        }
    )


class ExecutionControlRepository(Protocol):
    def current_time_utc(self) -> datetime: ...
    def put_code_artifact(self, code: CodeArtifactV1) -> CodeArtifactV1: ...
    def put_build_attestation(
        self, build: BuildAttestationV1
    ) -> BuildAttestationV1: ...
    def put_revision(self, revision: ExecutionRevisionV1) -> ExecutionRevisionV1: ...
    def get_revision(
        self, *, team_id: str, revision_id: str
    ) -> ExecutionRevisionV1 | None: ...
    def create_job(self, job: AutomationJobV2) -> AutomationJobV2: ...
    def get_job(self, *, team_id: str, job_id: str) -> AutomationJobV2 | None: ...
    def list_jobs(
        self, *, team_id: str, limit: int = 10_000
    ) -> tuple[AutomationJobV2, ...]: ...
    def update_job(
        self, job: AutomationJobV2, *, expected_generation: int
    ) -> AutomationJobV2: ...
    def list_due_jobs(
        self, *, team_id: str, now: datetime, limit: int
    ) -> tuple[AutomationJobV2, ...]: ...
    def create_run_attempt(
        self, attempt: RunAttemptV1
    ) -> tuple[RunAttemptV1, bool]: ...
    def list_run_attempts(
        self, *, team_id: str, job_id: str | None = None, limit: int = 100
    ) -> tuple[RunAttemptV1, ...]: ...
    def advance_job_cursor(
        self,
        *,
        job: AutomationJobV2,
        expected_next_run_at_utc: datetime,
        next_run_at_utc: datetime | None,
        enabled: bool,
        updated_at_utc: datetime,
    ) -> bool: ...
    def has_active_run(self, *, team_id: str, job_id: str) -> bool: ...
    def claim_next_run_attempt(
        self,
        *,
        team_id: str,
        runner_id: str,
        lease_token: str,
        lease_ttl_seconds: int,
    ) -> RunAttemptV1 | None: ...
    def renew_run_attempt_lease(
        self,
        *,
        team_id: str,
        run_id: str,
        runner_id: str,
        lease_token: str,
        fence: int,
        lease_ttl_seconds: int,
    ) -> RunAttemptV1: ...
    def update_claimed_run_attempt(
        self,
        attempt: RunAttemptV1,
        *,
        runner_id: str,
        lease_token: str,
        fence: int,
    ) -> RunAttemptV1: ...
    def finish_run_attempt(
        self,
        attempt: RunAttemptV1,
        *,
        runner_id: str,
        lease_token: str,
        fence: int,
    ) -> RunAttemptV1: ...
    def create_managed_service(self, service: ManagedServiceV1) -> ManagedServiceV1: ...
    def update_managed_service(
        self, service: ManagedServiceV1, *, expected_generation: int
    ) -> ManagedServiceV1: ...
    def get_managed_service(
        self, *, team_id: str, service_id: str
    ) -> ManagedServiceV1 | None: ...
    def list_managed_services(
        self, *, team_id: str
    ) -> tuple[ManagedServiceV1, ...]: ...
    def claim_managed_service(
        self,
        *,
        team_id: str,
        reconciler_id: str,
        lease_token: str,
        lease_ttl_seconds: int,
    ) -> ManagedServiceV1 | None: ...
    def finish_managed_service_reconciliation(
        self,
        service: ManagedServiceV1,
        *,
        reconciler_id: str,
        lease_token: str,
        fence: int,
    ) -> ManagedServiceV1: ...
    def create_interactive_session(
        self, session: InteractiveSessionV1
    ) -> InteractiveSessionV1: ...
    def get_interactive_session(
        self, *, team_id: str, session_id: str
    ) -> InteractiveSessionV1 | None: ...
    def claim_interactive_session(
        self,
        *,
        team_id: str,
        session_id: str,
        broker_id: str,
        lease_token: str,
        lease_ttl_seconds: int,
    ) -> InteractiveSessionV1: ...
    def update_claimed_interactive_session(
        self,
        session: InteractiveSessionV1,
        *,
        broker_id: str,
        lease_token: str,
        fence: int,
        release: bool = False,
    ) -> InteractiveSessionV1: ...
    def close_unleased_interactive_session(
        self,
        *,
        team_id: str,
        session_id: str,
        disconnected: bool = False,
        updated_at_utc: datetime | None = None,
    ) -> InteractiveSessionV1 | None: ...
    def list_interactive_sessions(
        self, *, team_id: str
    ) -> tuple[InteractiveSessionV1, ...]: ...
    def mark_interactive_sessions_lost(
        self, *, team_id: str, updated_at_utc: datetime
    ) -> tuple[InteractiveSessionV1, ...]: ...
    def revoke_interactive_session(
        self,
        *,
        team_id: str,
        session_id: str,
        revoked_by: str,
        revoked_at_utc: datetime | None = None,
    ) -> SSHRevocationStateV1 | None: ...
    def get_interactive_session_revocation(
        self, *, team_id: str, session_id: str
    ) -> SSHRevocationStateV1 | None: ...
    def list_interactive_session_revocations(
        self, *, team_id: str
    ) -> dict[str, SSHRevocationStateV1]: ...
    def put_ssh_interaction(
        self,
        activation: ActivationRecordV2,
        *,
        bounds: SSHDelegationBoundsV1 | None = None,
    ) -> SSHInteractionRecordV1: ...
    def get_ssh_interaction(
        self, *, team_id: str, session_id: str
    ) -> SSHInteractionRecordV1 | None: ...
    def list_ssh_interactions(
        self, *, team_id: str
    ) -> tuple[SSHInteractionRecordV1, ...]: ...
    def revoke_ssh_interaction(
        self,
        *,
        team_id: str,
        session_id: str,
        revoked_by: str,
        revoked_at_utc: datetime | None = None,
    ) -> SSHInteractionRecordV1 | None: ...
    def put_ssh_target(self, target: EnrolledSSHTargetV1) -> EnrolledSSHTargetV1: ...
    def get_ssh_target(
        self, *, team_id: str, target_id: str
    ) -> EnrolledSSHTargetV1 | None: ...
    def list_ssh_targets(
        self, *, team_id: str, include_inactive: bool = True
    ) -> tuple[EnrolledSSHTargetV1, ...]: ...
    def revoke_ssh_target(
        self,
        *,
        team_id: str,
        target_id: str,
        revoked_by: str,
        revoked_at_utc: datetime | None = None,
    ) -> EnrolledSSHTargetV1 | None: ...
    def claim_ssh_target_password_bootstrap(
        self, *, team_id: str, target_id: str, session_id: str
    ) -> bool: ...
    def release_ssh_target_password_bootstrap_claim(
        self, *, team_id: str, target_id: str, session_id: str
    ) -> bool: ...
    def mark_ssh_target_password_bootstrap_completed(
        self,
        *,
        team_id: str,
        target_id: str,
        completed_at_utc: datetime | None = None,
    ) -> EnrolledSSHTargetV1 | None: ...
    def old_format_records(self, *, team_id: str) -> OldExecutionRecords: ...
    def retire_old_format_records(self, *, team_id: str) -> OldExecutionRecords: ...


def _json(model: BaseModel) -> str:
    return json.dumps(
        model.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
    )


def _parse_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value or "").strip().replace(" ", "T")
        if text.endswith("Z"):
            text = f"{text[:-1]}+00:00"
        parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        raise ValueError("Persisted execution timestamps must include a timezone.")
    return value.astimezone(timezone.utc).isoformat()


class _RelationalExecutionControlRepository:
    """Shared execution records; concrete adapters own lease transactions."""

    _dialect: SqlDialect
    _db_path: str
    _logger: logging.Logger

    def _connect(self) -> Any:
        raise NotImplementedError

    # Canonical row-lock order for all multi-table SSH transactions:
    #   1. execution_ssh_targets (ascending target_id via SQL ORDER BY)
    #   2. execution_interactive_sessions (ascending session_id via SQL ORDER BY)
    #   3. execution_ssh_interactions (ascending session_id via SQL ORDER BY)
    # Every multi-table SSH write locks or updates tables strictly in this order
    # and iterates rows in the order returned by SQL ORDER BY (never re-sorting
    # in Python, whose code-point order can differ from PostgreSQL collations).

    @staticmethod
    def _begin_claim(connection: Any) -> None:
        raise NotImplementedError

    @staticmethod
    def _row_lock_suffix() -> str:
        raise NotImplementedError

    @staticmethod
    def _row_share_lock_suffix() -> str:
        raise NotImplementedError

    @classmethod
    def _lock_clause(cls) -> str:
        suffix = cls._row_lock_suffix()
        return f" {suffix}" if suffix else ""

    @classmethod
    def _share_lock_clause(cls) -> str:
        suffix = cls._row_share_lock_suffix()
        return f" {suffix}" if suffix else ""

    @staticmethod
    def _is_integrity_error(exc: Exception) -> bool:
        raise NotImplementedError

    def _setup_schema(self, connection: Any) -> None:
        begin_schema_setup(connection, __name__)
        for statement in _SCHEMA_STATEMENTS:
            connection.execute(statement)
        ensure_column(
            connection,
            "execution_ssh_interactions",
            "delegation_json",
            "TEXT",
            logger=self._logger,
        )
        ensure_column(
            connection,
            "execution_ssh_interactions",
            "revoked_at_utc",
            "TEXT",
            logger=self._logger,
        )
        ensure_column(
            connection,
            "execution_ssh_interactions",
            "revoked_by",
            "TEXT",
            logger=self._logger,
        )
        ensure_column(
            connection,
            "execution_interactive_sessions",
            "revoked_at_utc",
            "TEXT",
            logger=self._logger,
        )
        ensure_column(
            connection,
            "execution_interactive_sessions",
            "revoked_by",
            "TEXT",
            logger=self._logger,
        )
        connection.commit()

    def _initialize_schema(self) -> None:
        if repositories_are_read_only():
            return
        ensure_storage_parent_dir(self._db_path)
        with self._connect() as connection:
            self._setup_schema(connection)
        self._logger.info(
            "SQLite execution control repository initialized at %s", self._db_path
        )

    def current_time_utc(self) -> datetime:
        """Return the persistence authority's clock for scheduling and leases."""
        with self._connect() as connection:
            return self._database_now(connection)

    def put_code_artifact(self, code: CodeArtifactV1) -> CodeArtifactV1:
        return self._put_immutable(
            table="execution_code_artifacts",
            id_column="code_artifact_id",
            record_id=code.code_artifact_id,
            model=code,
            model_type=CodeArtifactV1,
        )

    def put_build_attestation(self, build: BuildAttestationV1) -> BuildAttestationV1:
        return self._put_immutable(
            table="execution_build_attestations",
            id_column="build_id",
            record_id=build.build_id,
            model=build,
            model_type=BuildAttestationV1,
        )

    def put_revision(self, revision: ExecutionRevisionV1) -> ExecutionRevisionV1:
        return self._put_immutable(
            table="execution_revisions",
            id_column="revision_id",
            record_id=revision.revision_id,
            model=revision,
            model_type=ExecutionRevisionV1,
        )

    @staticmethod
    def _interaction_from_row(row: Any) -> SSHInteractionRecordV1:
        activation = ActivationRecordV2.model_validate_json(str(row["record_json"]))
        raw_bounds = row["delegation_json"]
        bounds = (
            None
            if raw_bounds is None
            else SSHDelegationBoundsV1.model_validate_json(str(raw_bounds))
        )
        raw_revoked_at = row["revoked_at_utc"]
        revoked_at = None if raw_revoked_at is None else _parse_datetime(raw_revoked_at)
        raw_revoked_by = row["revoked_by"]
        revoked_by = None if raw_revoked_by is None else str(raw_revoked_by)
        return SSHInteractionRecordV1(
            activation=activation,
            bounds=bounds,
            revoked_at_utc=revoked_at,
            revoked_by=revoked_by,
        )

    def put_ssh_interaction(
        self,
        activation: ActivationRecordV2,
        *,
        bounds: SSHDelegationBoundsV1 | None = None,
    ) -> SSHInteractionRecordV1:
        """Record a person's approval (and optional delegation bounds) for one SSH session.

        Kept apart from the session record, which the broker rewrites on every
        lease renewal, so an approval can never be written over.
        """

        payload = _json(activation)
        bounds_payload = _json(bounds) if bounds is not None else None
        with self._connect() as connection:
            connection.execute(
                f"""
                INSERT INTO execution_ssh_interactions (
                    session_id, team_id, owner_scope_kind, owner_id, record_json, delegation_json
                )
                VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                ON CONFLICT(session_id) DO NOTHING
                """,
                (
                    activation.resource_id,
                    activation.owner.team_id,
                    activation.owner.scope_kind.value,
                    activation.owner.owner_id,
                    payload,
                    bounds_payload,
                ),
            )
            row = connection.execute(
                f"""
                SELECT record_json, delegation_json, revoked_at_utc, revoked_by
                  FROM execution_ssh_interactions
                 WHERE session_id = {self._dialect.bind} AND team_id = {self._dialect.bind}
                """,
                (activation.resource_id, activation.owner.team_id),
            ).fetchone()
            connection.commit()
        if row is None:
            raise ImmutableRecordConflict(
                "Immutable execution id is already owned by another team."
            )
        if str(row["record_json"]) != payload or row["delegation_json"] != bounds_payload:
            raise ImmutableRecordConflict(
                f"Immutable execution record {activation.resource_id!r} already has different content."
            )
        return self._interaction_from_row(row)

    def get_ssh_interaction(
        self, *, team_id: str, session_id: str
    ) -> SSHInteractionRecordV1 | None:
        with self._connect() as connection:
            row = connection.execute(
                f"""
                SELECT record_json, delegation_json, revoked_at_utc, revoked_by
                  FROM execution_ssh_interactions
                 WHERE session_id = {self._dialect.bind} AND team_id = {self._dialect.bind}
                """,
                (session_id, team_id),
            ).fetchone()
        return None if row is None else self._interaction_from_row(row)

    def list_ssh_interactions(
        self, *, team_id: str
    ) -> tuple[SSHInteractionRecordV1, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT record_json, delegation_json, revoked_at_utc, revoked_by
                  FROM execution_ssh_interactions
                 WHERE team_id = {self._dialect.bind}
                 ORDER BY session_id
                """,
                (team_id,),
            ).fetchall()
        return tuple(self._interaction_from_row(row) for row in rows)

    def revoke_ssh_interaction(
        self,
        *,
        team_id: str,
        session_id: str,
        revoked_by: str,
        revoked_at_utc: datetime | None = None,
    ) -> SSHInteractionRecordV1 | None:
        """Mark an SSH interaction approval revoked without rewriting its immutable record JSON."""

        with self._connect() as connection:
            effective_time = revoked_at_utc or self._database_now(connection)
            connection.execute(
                f"""
                UPDATE execution_ssh_interactions
                   SET revoked_at_utc = COALESCE(revoked_at_utc, {self._dialect.bind}),
                       revoked_by = COALESCE(revoked_by, {self._dialect.bind})
                 WHERE session_id = {self._dialect.bind} AND team_id = {self._dialect.bind}
                """,
                (_iso(effective_time), revoked_by, session_id, team_id),
            )
            row = connection.execute(
                f"""
                SELECT record_json, delegation_json, revoked_at_utc, revoked_by
                  FROM execution_ssh_interactions
                 WHERE session_id = {self._dialect.bind} AND team_id = {self._dialect.bind}
                """,
                (session_id, team_id),
            ).fetchone()
            connection.commit()
        return None if row is None else self._interaction_from_row(row)

    def put_ssh_target(self, target: EnrolledSSHTargetV1) -> EnrolledSSHTargetV1:
        """Persist an admin-approved enrolled SSH target (idempotent on exact replay)."""

        payload = _json(target)
        with self._connect() as connection:
            connection.execute(
                f"""
                INSERT INTO execution_ssh_targets (
                    target_id, team_id, owner_scope_kind, owner_id, status,
                    host, port, username, platform,
                    host_key_algorithm, host_key_fingerprint,
                    expires_at_utc, revoked_at_utc, revoked_by,
                    password_bootstrap_claimed_by_session_id,
                    password_bootstrap_completed_at_utc,
                    record_json
                )
                VALUES (
                    {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind},
                    {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind},
                    {self._dialect.bind}, {self._dialect.bind},
                    {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind},
                    NULL,
                    {self._dialect.bind},
                    {self._dialect.bind}
                )
                ON CONFLICT(target_id) DO NOTHING
                """,
                (
                    target.target_id,
                    target.owner.team_id,
                    target.owner.scope_kind.value,
                    target.owner.owner_id,
                    target.status.value,
                    target.host,
                    target.port,
                    target.username,
                    target.platform.value,
                    target.host_key_algorithm,
                    target.host_key_fingerprint,
                    _iso(target.expires_at_utc),
                    _iso(target.revoked_at_utc),
                    target.revoked_by,
                    _iso(target.password_bootstrap_completed_at_utc),
                    payload,
                ),
            )
            row = connection.execute(
                f"""
                SELECT record_json FROM execution_ssh_targets
                 WHERE target_id = {self._dialect.bind} AND team_id = {self._dialect.bind}
                """,
                (target.target_id, target.owner.team_id),
            ).fetchone()
            connection.commit()
        if row is None:
            raise ImmutableRecordConflict(
                "Enrolled SSH target id is already owned by another team."
            )
        if str(row["record_json"]) != payload:
            raise ImmutableRecordConflict(
                f"Enrolled SSH target {target.target_id!r} already exists with different content."
            )
        return EnrolledSSHTargetV1.model_validate_json(str(row["record_json"]))

    def get_ssh_target(
        self, *, team_id: str, target_id: str
    ) -> EnrolledSSHTargetV1 | None:
        row = self._get_owned_runtime(
            table="execution_ssh_targets",
            id_column="target_id",
            record_id=target_id,
            team_id=team_id,
        )
        return None if row is None else EnrolledSSHTargetV1.model_validate_json(row)

    def list_ssh_targets(
        self, *, team_id: str, include_inactive: bool = True
    ) -> tuple[EnrolledSSHTargetV1, ...]:
        with self._connect() as connection:
            if include_inactive:
                rows = connection.execute(
                    f"""
                    SELECT record_json FROM execution_ssh_targets
                     WHERE team_id = {self._dialect.bind}
                     ORDER BY target_id
                    """,
                    (team_id,),
                ).fetchall()
                return tuple(
                    EnrolledSSHTargetV1.model_validate_json(str(row["record_json"]))
                    for row in rows
                )
            database_now = self._database_now(connection)
            rows = connection.execute(
                f"""
                SELECT record_json FROM execution_ssh_targets
                 WHERE team_id = {self._dialect.bind}
                   AND status = {self._dialect.bind}
                   AND revoked_at_utc IS NULL
                   AND (expires_at_utc IS NULL OR expires_at_utc > {self._dialect.bind})
                 ORDER BY target_id
                """,
                (team_id, SSHTargetStatus.ACTIVE.value, _iso(database_now)),
            ).fetchall()
        targets = (
            EnrolledSSHTargetV1.model_validate_json(str(row["record_json"]))
            for row in rows
        )
        return tuple(target for target in targets if target.is_usable(now=database_now))

    @staticmethod
    def _extract_target_id_from_session_json(raw: Any) -> str | None:
        """Extract ``target.target_id`` from session JSON without failing on schema v1 rows."""

        try:
            payload = json.loads(str(raw))
        except ValueError:
            return None
        if not isinstance(payload, dict):
            return None
        target = payload.get("target")
        if not isinstance(target, dict):
            return None
        target_id = target.get("target_id")
        return target_id if isinstance(target_id, str) and target_id else None

    def _clear_password_bootstrap_claims_for_sessions(
        self,
        connection: Any,
        *,
        team_id: str,
        session_ids: Sequence[str],
        target_ids: Sequence[str] = (),
    ) -> None:
        """Lock unlatched target rows in SQL ``target_id`` order and clear bootstrap claims.

        Runs before acquiring any row lock on ``execution_interactive_sessions`` so
        every multi-table SSH write follows the canonical lock order
        (``execution_ssh_targets`` -> ``execution_interactive_sessions`` ->
        ``execution_ssh_interactions``). Keeping
        ``password_bootstrap_completed_at_utc IS NULL`` outside the OR avoids
        locking already-latched targets during steady-state session operations
        while still serializing unlatched targets against concurrent bootstrap claims.
        """

        unique_sessions = tuple(dict.fromkeys(session_ids))
        if not unique_sessions:
            return
        unique_targets = tuple(dict.fromkeys(tid for tid in target_ids if tid))
        bind = self._dialect.bind
        session_placeholders = ", ".join(bind for _ in unique_sessions)
        lock_clause = self._lock_clause()
        if unique_targets:
            target_placeholders = ", ".join(bind for _ in unique_targets)
            match_clause = (
                f"(target_id IN ({target_placeholders}) "
                f"OR password_bootstrap_claimed_by_session_id IN ({session_placeholders}))"
            )
            select_params: tuple[Any, ...] = (team_id, *unique_targets, *unique_sessions)
        else:
            match_clause = f"password_bootstrap_claimed_by_session_id IN ({session_placeholders})"
            select_params = (team_id, *unique_sessions)
        rows = connection.execute(
            f"""
            SELECT target_id, password_bootstrap_claimed_by_session_id
              FROM execution_ssh_targets
             WHERE team_id = {bind}
               AND password_bootstrap_completed_at_utc IS NULL
               AND {match_clause}
             ORDER BY target_id{lock_clause}
            """,
            select_params,
        ).fetchall()
        session_set = set(unique_sessions)
        # Preserve the exact row order returned by SQL ORDER BY target_id.
        for row in rows:
            claimed_by = row["password_bootstrap_claimed_by_session_id"]
            if claimed_by is None or str(claimed_by) not in session_set:
                continue
            connection.execute(
                f"""
                UPDATE execution_ssh_targets
                   SET password_bootstrap_claimed_by_session_id = NULL
                 WHERE target_id = {bind}
                   AND team_id = {bind}
                   AND password_bootstrap_claimed_by_session_id IN ({session_placeholders})
                   AND password_bootstrap_completed_at_utc IS NULL
                """,
                (str(row["target_id"]), team_id, *unique_sessions),
            )

    def revoke_ssh_target(
        self,
        *,
        team_id: str,
        target_id: str,
        revoked_by: str,
        revoked_at_utc: datetime | None = None,
    ) -> EnrolledSSHTargetV1 | None:
        """Revoke an enrolled SSH target and mark all sessions targeting it revoked."""

        bind = self._dialect.bind
        lock_clause = self._lock_clause()
        with self._connect() as connection:
            self._begin_claim(connection)
            effective_time = revoked_at_utc or self._database_now(connection)
            # 1. execution_ssh_targets (by target_id)
            row = connection.execute(
                f"""
                SELECT record_json FROM execution_ssh_targets
                 WHERE target_id = {bind} AND team_id = {bind}{lock_clause}
                """,
                (target_id, team_id),
            ).fetchone()
            if row is None:
                connection.rollback()
                return None
            current = EnrolledSSHTargetV1.model_validate_json(str(row["record_json"]))
            final_revoked_at = current.revoked_at_utc or effective_time
            final_revoked_by = current.revoked_by or revoked_by
            updated = current.model_copy(
                update={
                    "status": SSHTargetStatus.REVOKED,
                    "revoked_at_utc": final_revoked_at,
                    "revoked_by": final_revoked_by,
                    "updated_at_utc": effective_time,
                }
            )
            connection.execute(
                f"""
                UPDATE execution_ssh_targets
                   SET status = {bind},
                       revoked_at_utc = {bind},
                       revoked_by = {bind},
                       password_bootstrap_claimed_by_session_id = NULL,
                       record_json = {bind}
                 WHERE target_id = {bind} AND team_id = {bind}
                """,
                (
                    updated.status.value,
                    _iso(final_revoked_at),
                    final_revoked_by,
                    _json(updated),
                    target_id,
                    team_id,
                ),
            )
            session_rows = connection.execute(
                f"""
                SELECT session_id, record_json FROM execution_interactive_sessions
                 WHERE team_id = {bind}
                 ORDER BY session_id
                """,
                (team_id,),
            ).fetchall()
            # Keep matching session ids in the exact SQL ORDER BY session_id order.
            matching_session_ids: list[str] = []
            for sess_row in session_rows:
                try:
                    sess = _authority_record(InteractiveSessionV1, sess_row["record_json"])
                except OldExecutionRecordFormat:
                    continue
                if sess.target.target_id == target_id:
                    matching_session_ids.append(sess.session_id)
            # 2. execution_interactive_sessions (ascending session_id)
            effective_iso = _iso(effective_time)
            for matching_session_id in matching_session_ids:
                connection.execute(
                    f"""
                    UPDATE execution_interactive_sessions
                       SET revoked_at_utc = COALESCE(revoked_at_utc, {bind}),
                           revoked_by = COALESCE(revoked_by, {bind})
                     WHERE session_id = {bind} AND team_id = {bind}
                    """,
                    (effective_iso, revoked_by, matching_session_id, team_id),
                )
            # 3. execution_ssh_interactions (ascending session_id)
            for matching_session_id in matching_session_ids:
                connection.execute(
                    f"""
                    UPDATE execution_ssh_interactions
                       SET revoked_at_utc = COALESCE(revoked_at_utc, {bind}),
                           revoked_by = COALESCE(revoked_by, {bind})
                     WHERE session_id = {bind} AND team_id = {bind}
                    """,
                    (effective_iso, revoked_by, matching_session_id, team_id),
                )
            connection.commit()
        return EnrolledSSHTargetV1.model_validate(updated.model_dump(mode="python"))

    def _live_session_rows(
        self,
        connection: Any,
        *,
        team_id: str,
        session_ids: Sequence[str],
        now: datetime,
    ) -> dict[str, InteractiveSessionV1]:
        """Return parsed live, unrevoked, actively leased sessions keyed by ``session_id``.

        Locks rows in SQL ``ORDER BY session_id`` order (``FOR SHARE`` on PostgreSQL)
        after ``execution_ssh_targets`` is already locked.
        """

        unique_ids = tuple(dict.fromkeys(session_ids))
        if not unique_ids:
            return {}
        bind = self._dialect.bind
        placeholders = ", ".join(bind for _ in unique_ids)
        share_clause = self._share_lock_clause()
        rows = connection.execute(
            f"""
            SELECT session_id, desired_or_status, lease_owner, lease_expires_at_utc, revoked_at_utc, record_json
              FROM execution_interactive_sessions
             WHERE team_id = {bind}
               AND session_id IN ({placeholders})
             ORDER BY session_id{share_clause}
            """,
            (team_id, *unique_ids),
        ).fetchall()
        live_statuses = {
            InteractiveSessionStatus.PENDING.value,
            InteractiveSessionStatus.CONNECTING.value,
            InteractiveSessionStatus.OPEN.value,
        }
        live: dict[str, InteractiveSessionV1] = {}
        for row in rows:
            if row["revoked_at_utc"] is not None:
                continue
            if str(row["desired_or_status"]) not in live_statuses:
                continue
            if row["lease_owner"] is None or row["lease_expires_at_utc"] is None:
                continue
            if _parse_datetime(row["lease_expires_at_utc"]) <= now:
                continue
            try:
                live[str(row["session_id"])] = _authority_record(
                    InteractiveSessionV1, row["record_json"]
                )
            except OldExecutionRecordFormat:
                continue
        return live

    def claim_ssh_target_password_bootstrap(
        self, *, team_id: str, target_id: str, session_id: str
    ) -> bool:
        """Atomically claim one-time password bootstrap for ``target_id`` by a live leased ``session_id``.

        Refuses expired/revoked/latched targets, unknown/revoked/unleased sessions,
        or sessions for another target. Allows takeover if a prior claiming session
        is no longer live (closed, failed, lost, revoked, or lease expired).
        """

        bind = self._dialect.bind
        lock_clause = self._lock_clause()
        with self._connect() as connection:
            self._begin_claim(connection)
            database_now = self._database_now(connection)
            # 1. execution_ssh_targets (by target_id)
            row = connection.execute(
                f"""
                SELECT status, expires_at_utc, revoked_at_utc,
                       password_bootstrap_claimed_by_session_id,
                       password_bootstrap_completed_at_utc
                  FROM execution_ssh_targets
                 WHERE target_id = {bind} AND team_id = {bind}{lock_clause}
                """,
                (target_id, team_id),
            ).fetchone()
            if row is None:
                connection.rollback()
                return False
            if (
                str(row["status"]) != SSHTargetStatus.ACTIVE.value
                or row["revoked_at_utc"] is not None
                or row["password_bootstrap_completed_at_utc"] is not None
            ):
                connection.rollback()
                return False
            if row["expires_at_utc"] is not None and _parse_datetime(row["expires_at_utc"]) <= database_now:
                connection.rollback()
                return False
            holder_session_id = row["password_bootstrap_claimed_by_session_id"]
            # 2. execution_interactive_sessions (ascending session_id, FOR SHARE on PostgreSQL)
            session_ids_to_check = (
                (session_id,)
                if holder_session_id is None or str(holder_session_id) == session_id
                else (session_id, str(holder_session_id))
            )
            live_sessions = self._live_session_rows(
                connection,
                team_id=team_id,
                session_ids=session_ids_to_check,
                now=database_now,
            )
            claiming_session = live_sessions.get(session_id)
            if claiming_session is None or claiming_session.target.target_id != target_id:
                connection.rollback()
                return False
            if (
                holder_session_id is not None
                and str(holder_session_id) != session_id
                and live_sessions.get(str(holder_session_id)) is not None
            ):
                connection.rollback()
                return False
            # Update the exact execution_ssh_targets row already locked FOR UPDATE above.
            cursor = connection.execute(
                f"""
                UPDATE execution_ssh_targets
                   SET password_bootstrap_claimed_by_session_id = {bind}
                 WHERE target_id = {bind}
                   AND team_id = {bind}
                   AND status = {bind}
                   AND revoked_at_utc IS NULL
                   AND password_bootstrap_completed_at_utc IS NULL
                """,
                (session_id, target_id, team_id, SSHTargetStatus.ACTIVE.value),
            )
            connection.commit()
        return bool(cursor.rowcount == 1)

    def release_ssh_target_password_bootstrap_claim(
        self, *, team_id: str, target_id: str, session_id: str
    ) -> bool:
        """Release an incomplete password bootstrap claim if enrollment failed before latch."""

        with self._connect() as connection:
            cursor = connection.execute(
                f"""
                UPDATE execution_ssh_targets
                   SET password_bootstrap_claimed_by_session_id = NULL
                 WHERE target_id = {self._dialect.bind}
                   AND team_id = {self._dialect.bind}
                   AND password_bootstrap_claimed_by_session_id = {self._dialect.bind}
                   AND password_bootstrap_completed_at_utc IS NULL
                """,
                (target_id, team_id, session_id),
            )
            connection.commit()
        return bool(cursor.rowcount == 1)

    def mark_ssh_target_password_bootstrap_completed(
        self,
        *,
        team_id: str,
        target_id: str,
        completed_at_utc: datetime | None = None,
    ) -> EnrolledSSHTargetV1 | None:
        """Permanently latch off password bootstrap for ``target_id``."""

        with self._connect() as connection:
            self._begin_claim(connection)
            effective_time = completed_at_utc or self._database_now(connection)
            row = connection.execute(
                f"""
                SELECT record_json FROM execution_ssh_targets
                 WHERE target_id = {self._dialect.bind} AND team_id = {self._dialect.bind}{self._lock_clause()}
                """,
                (target_id, team_id),
            ).fetchone()
            if row is None:
                connection.rollback()
                return None
            current = EnrolledSSHTargetV1.model_validate_json(str(row["record_json"]))
            latched_at = current.password_bootstrap_completed_at_utc or effective_time
            updated = current.model_copy(
                update={
                    "password_bootstrap_completed_at_utc": latched_at,
                    "updated_at_utc": effective_time,
                }
            )
            connection.execute(
                f"""
                UPDATE execution_ssh_targets
                   SET password_bootstrap_claimed_by_session_id = NULL,
                       password_bootstrap_completed_at_utc = {self._dialect.bind},
                       record_json = {self._dialect.bind}
                 WHERE target_id = {self._dialect.bind} AND team_id = {self._dialect.bind}
                """,
                (_iso(latched_at), _json(updated), target_id, team_id),
            )
            connection.commit()
        return EnrolledSSHTargetV1.model_validate(updated.model_dump(mode="python"))

    def old_format_records(self, *, team_id: str) -> OldExecutionRecords:
        """Jobs, services and SSH sessions saved before schema version 2."""

        found = OldExecutionRecords()
        with self._connect() as connection:
            for table, id_column in _AUTHORITY_TABLES:
                rows = connection.execute(
                    f"SELECT {id_column} AS record_id, record_json FROM {table} WHERE team_id = {self._dialect.bind} ORDER BY {id_column}",
                    (team_id,),
                ).fetchall()
                found.records += [
                    (table, str(row["record_id"]))
                    for row in rows
                    if _record_schema_version(row["record_json"]) != EXECUTION_AUTHORITY_SCHEMA_VERSION
                ]
        return found

    def retire_old_format_records(self, *, team_id: str) -> OldExecutionRecords:
        """Rewrite old-format records without authority (the operator's explicit command).

        Nothing is migrated: an old activation cannot be checked any more, so
        it is dropped and the record can no longer run (``_retired_record``).
        People enable or start it again through the current access rules.
        """

        retired = OldExecutionRecords()
        with self._connect() as connection:
            self._begin_claim(connection)
            now = self._database_now(connection)
            for table, id_column in _AUTHORITY_TABLES:
                rows = connection.execute(
                    f"SELECT {id_column} AS record_id, record_json FROM {table} WHERE team_id = {self._dialect.bind} ORDER BY {id_column}",
                    (team_id,),
                ).fetchall()
                for row in rows:
                    if _record_schema_version(row["record_json"]) == EXECUTION_AUTHORITY_SCHEMA_VERSION:
                        continue
                    record = _retired_record(table, json.loads(str(row["record_json"])), now)
                    self._write_retired(connection, str(row["record_id"]), record)
                    retired.records.append((table, str(row["record_id"])))
            connection.commit()
        if retired.present:
            self._logger.warning(
                "Retired execution records saved before access model 2. "
                "event=execution_old_records_retired team_id=%s records=%s",
                team_id,
                ", ".join(f"{table}:{record_id}" for table, record_id in retired.records),
            )
        return retired

    def _write_retired(self, connection: Any, record_id: str, record: BaseModel) -> None:
        bind = self._dialect.bind
        if isinstance(record, AutomationJobV2):
            connection.execute(
                f"""
                UPDATE execution_automation_jobs
                   SET owner_scope_kind = {bind}, owner_id = {bind}, generation = {bind}, enabled = {bind},
                       next_run_at_utc = {bind}, paused_until_utc = {bind}, expires_at_utc = {bind},
                       activation_expires_at_utc = {bind}, activation_revoked_at_utc = {bind}, record_json = {bind}
                 WHERE job_id = {bind}
                """,
                (*self._job_update_values(record), record_id),
            )
        elif isinstance(record, ManagedServiceV1):
            connection.execute(
                f"""
                UPDATE execution_managed_services
                   SET generation = {bind}, desired_or_status = {bind}, lease_owner = NULL, lease_token = NULL,
                       lease_expires_at_utc = NULL, record_json = {bind}
                 WHERE service_id = {bind}
                """,
                (record.generation, record.desired_state.value, _json(record), record_id),
            )
        else:
            assert isinstance(record, InteractiveSessionV1)
            connection.execute(
                f"""
                UPDATE execution_interactive_sessions
                   SET desired_or_status = {bind}, lease_owner = NULL, lease_token = NULL,
                       lease_expires_at_utc = NULL, record_json = {bind}
                 WHERE session_id = {bind}
                """,
                (record.status.value, _json(record), record_id),
            )

    _IMMUTABLE_TABLES: frozenset[str] = frozenset(
        {
            "execution_code_artifacts",
            "execution_build_attestations",
            "execution_revisions",
        }
    )

    def _put_immutable(
        self,
        *,
        table: str,
        id_column: str,
        record_id: str,
        model: _ModelT,
        model_type: type[_ModelT],
    ) -> _ModelT:
        if table not in self._IMMUTABLE_TABLES:
            raise ValueError(f"Table {table!r} is not an allowed immutable execution table.")
        payload = _json(model)
        with self._connect() as connection:
            connection.execute(
                f"""
                INSERT INTO {table} ({id_column}, team_id, owner_scope_kind, owner_id, record_json)
                VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                ON CONFLICT({id_column}) DO NOTHING
                """,
                (
                    record_id,
                    model.owner.team_id,
                    model.owner.scope_kind.value,
                    model.owner.owner_id,
                    payload,
                ),
            )
            row = connection.execute(
                f"SELECT record_json FROM {table} WHERE {id_column} = {self._dialect.bind} AND team_id = {self._dialect.bind}",
                (record_id, model.owner.team_id),
            ).fetchone()
            connection.commit()
        if row is None:
            raise ImmutableRecordConflict(
                "Immutable execution id is already owned by another team."
            )
        if str(row["record_json"]) != payload:
            raise ImmutableRecordConflict(
                f"Immutable execution record {record_id!r} already has different content."
            )
        return cast(_ModelT, model_type.model_validate_json(str(row["record_json"])))

    def get_revision(
        self, *, team_id: str, revision_id: str
    ) -> ExecutionRevisionV1 | None:
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT record_json FROM execution_revisions WHERE revision_id = {self._dialect.bind} AND team_id = {self._dialect.bind}",
                (revision_id, team_id),
            ).fetchone()
        return (
            None
            if row is None
            else ExecutionRevisionV1.model_validate_json(row["record_json"])
        )

    def create_job(self, job: AutomationJobV2) -> AutomationJobV2:
        with self._connect() as connection:
            try:
                connection.execute(
                    f"""
                    INSERT INTO execution_automation_jobs (
                        job_id, team_id, owner_scope_kind, owner_id, generation, enabled,
                        next_run_at_utc, paused_until_utc, expires_at_utc,
                        activation_expires_at_utc, activation_revoked_at_utc, record_json
                    ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                    """,
                    self._job_values(job),
                )
            except Exception as exc:
                if self._is_integrity_error(exc):
                    raise ImmutableRecordConflict(
                        f"Execution job {job.job_id!r} already exists."
                    ) from exc
                raise
            connection.commit()
        return job

    def get_job(self, *, team_id: str, job_id: str) -> AutomationJobV2 | None:
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT record_json FROM execution_automation_jobs WHERE job_id = {self._dialect.bind} AND team_id = {self._dialect.bind}",
                (job_id, team_id),
            ).fetchone()
        return (
            None
            if row is None
            else _authority_record(AutomationJobV2, row["record_json"])
        )

    def list_jobs(
        self,
        *,
        team_id: str,
        limit: int = 10_000,
    ) -> tuple[AutomationJobV2, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT record_json FROM execution_automation_jobs
                 WHERE team_id = {self._dialect.bind} ORDER BY job_id LIMIT {self._dialect.bind}
                """,
                (team_id, int(limit)),
            ).fetchall()
        return tuple(
            _authority_record(AutomationJobV2, row["record_json"]) for row in rows
        )

    def update_job(
        self, job: AutomationJobV2, *, expected_generation: int
    ) -> AutomationJobV2:
        if job.generation != expected_generation + 1:
            raise ValueError(
                "An execution job update must increment generation exactly once."
            )
        with self._connect() as connection:
            cursor = connection.execute(
                f"""
                UPDATE execution_automation_jobs
                   SET owner_scope_kind = {self._dialect.bind}, owner_id = {self._dialect.bind}, generation = {self._dialect.bind}, enabled = {self._dialect.bind},
                       next_run_at_utc = {self._dialect.bind}, paused_until_utc = {self._dialect.bind}, expires_at_utc = {self._dialect.bind},
                       activation_expires_at_utc = {self._dialect.bind}, activation_revoked_at_utc = {self._dialect.bind}, record_json = {self._dialect.bind}
                 WHERE job_id = {self._dialect.bind} AND team_id = {self._dialect.bind} AND generation = {self._dialect.bind}
                """,
                (
                    *self._job_update_values(job),
                    job.job_id,
                    job.owner.team_id,
                    expected_generation,
                ),
            )
            connection.commit()
        if cursor.rowcount != 1:
            raise StaleExecutionFence("Execution job generation changed before update.")
        return job

    def list_due_jobs(
        self,
        *,
        team_id: str,
        now: datetime,
        limit: int,
    ) -> tuple[AutomationJobV2, ...]:
        now_iso = _iso(now)
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT record_json FROM execution_automation_jobs
                 WHERE team_id = {self._dialect.bind}
                   AND enabled = 1
                   AND next_run_at_utc IS NOT NULL
                   AND next_run_at_utc <= {self._dialect.bind}
                   AND (paused_until_utc IS NULL OR paused_until_utc <= {self._dialect.bind})
                   AND (expires_at_utc IS NULL OR expires_at_utc > {self._dialect.bind})
                 ORDER BY next_run_at_utc, job_id
                 LIMIT {self._dialect.bind}
                """,
                (team_id, now_iso, now_iso, now_iso, int(limit)),
            ).fetchall()
        return tuple(
            _authority_record(AutomationJobV2, row["record_json"]) for row in rows
        )

    def create_run_attempt(self, attempt: RunAttemptV1) -> tuple[RunAttemptV1, bool]:
        payload = _json(attempt)
        with self._connect() as connection:
            cursor = connection.execute(
                f"""
                INSERT INTO execution_run_attempts (
                    run_id, occurrence_id, job_id, team_id, owner_scope_kind, owner_id,
                    status, fence, lease_owner, lease_token, lease_expires_at_utc,
                    scheduled_for_utc, record_json
                ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                ON CONFLICT(occurrence_id) DO NOTHING
                """,
                (
                    attempt.run_id,
                    attempt.occurrence_id,
                    attempt.job_id,
                    attempt.owner.team_id,
                    attempt.owner.scope_kind.value,
                    attempt.owner.owner_id,
                    attempt.status.value,
                    attempt.fence,
                    attempt.lease_owner,
                    attempt.lease_token,
                    _iso(attempt.lease_expires_at_utc),
                    _iso(attempt.scheduled_for_utc),
                    payload,
                ),
            )
            created = cursor.rowcount == 1
            row = connection.execute(
                f"""
                SELECT record_json FROM execution_run_attempts
                 WHERE occurrence_id = {self._dialect.bind} AND team_id = {self._dialect.bind}
                """,
                (attempt.occurrence_id, attempt.owner.team_id),
            ).fetchone()
            connection.commit()
        if row is None:
            raise ImmutableRecordConflict(
                "Run occurrence is already owned by another team."
            )
        return RunAttemptV1.model_validate_json(row["record_json"]), created

    def advance_job_cursor(
        self,
        *,
        job: AutomationJobV2,
        expected_next_run_at_utc: datetime,
        next_run_at_utc: datetime | None,
        enabled: bool,
        updated_at_utc: datetime,
    ) -> bool:
        updated = job.model_copy(
            update={
                "next_run_at_utc": next_run_at_utc,
                "enabled": enabled,
                "updated_at_utc": updated_at_utc,
            }
        )
        with self._connect() as connection:
            cursor = connection.execute(
                f"""
                UPDATE execution_automation_jobs
                   SET enabled = {self._dialect.bind}, next_run_at_utc = {self._dialect.bind}, record_json = {self._dialect.bind}
                 WHERE job_id = {self._dialect.bind} AND team_id = {self._dialect.bind} AND generation = {self._dialect.bind}
                   AND next_run_at_utc = {self._dialect.bind}
                """,
                (
                    1 if enabled else 0,
                    _iso(next_run_at_utc),
                    _json(updated),
                    job.job_id,
                    job.owner.team_id,
                    job.generation,
                    _iso(expected_next_run_at_utc),
                ),
            )
            connection.commit()
        return bool(cursor.rowcount == 1)

    def has_active_run(self, *, team_id: str, job_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                f"""
                SELECT 1 FROM execution_run_attempts
                 WHERE team_id = {self._dialect.bind} AND job_id = {self._dialect.bind} AND status IN ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                 LIMIT 1
                """,
                (
                    team_id,
                    job_id,
                    RunAttemptStatus.CLAIMED.value,
                    RunAttemptStatus.STARTING.value,
                    RunAttemptStatus.RUNNING.value,
                ),
            ).fetchone()
        return row is not None

    def get_run_attempt(self, *, team_id: str, run_id: str) -> RunAttemptV1 | None:
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT record_json FROM execution_run_attempts WHERE run_id = {self._dialect.bind} AND team_id = {self._dialect.bind}",
                (run_id, team_id),
            ).fetchone()
        return (
            None
            if row is None
            else RunAttemptV1.model_validate_json(row["record_json"])
        )

    def list_run_attempts(
        self,
        *,
        team_id: str,
        job_id: str | None = None,
        limit: int = 100,
    ) -> tuple[RunAttemptV1, ...]:
        with self._connect() as connection:
            if job_id is None:
                rows = connection.execute(
                    f"""
                    SELECT record_json FROM execution_run_attempts
                     WHERE team_id = {self._dialect.bind} ORDER BY scheduled_for_utc DESC LIMIT {self._dialect.bind}
                    """,
                    (team_id, int(limit)),
                ).fetchall()
            else:
                rows = connection.execute(
                    f"""
                    SELECT record_json FROM execution_run_attempts
                     WHERE team_id = {self._dialect.bind} AND job_id = {self._dialect.bind}
                     ORDER BY scheduled_for_utc DESC LIMIT {self._dialect.bind}
                    """,
                    (team_id, job_id, int(limit)),
                ).fetchall()
        return tuple(
            RunAttemptV1.model_validate_json(row["record_json"]) for row in rows
        )

    def claim_next_run_attempt(
        self,
        *,
        team_id: str,
        runner_id: str,
        lease_token: str,
        lease_ttl_seconds: int,
    ) -> RunAttemptV1 | None:
        if lease_ttl_seconds < 1:
            raise ValueError("lease_ttl_seconds must be positive")
        with self._connect() as connection:
            self._begin_claim(connection)
            database_now = self._database_now(connection)
            row = connection.execute(
                self._claim_select_sql(),
                (
                    team_id,
                    *(status.value for status in _CLAIMABLE_STATUSES),
                    _iso(database_now),
                ),
            ).fetchone()
            if row is None:
                connection.commit()
                return None
            current = RunAttemptV1.model_validate_json(row["record_json"])
            claimed = current.model_copy(
                update={
                    "status": RunAttemptStatus.CLAIMED,
                    "fence": current.fence + 1,
                    "lease_owner": runner_id,
                    "lease_token": lease_token,
                    "lease_expires_at_utc": database_now
                    + timedelta(seconds=lease_ttl_seconds),
                    "heartbeat_at_utc": database_now,
                    "updated_at_utc": database_now,
                }
            )
            self._write_claimed_attempt(connection, claimed)
            connection.commit()
        return RunAttemptV1.model_validate(claimed.model_dump(mode="python"))

    def renew_run_attempt_lease(
        self,
        *,
        team_id: str,
        run_id: str,
        runner_id: str,
        lease_token: str,
        fence: int,
        lease_ttl_seconds: int,
    ) -> RunAttemptV1:
        with self._connect() as connection:
            self._begin_claim(connection)
            row = connection.execute(
                f"SELECT record_json FROM execution_run_attempts WHERE run_id = {self._dialect.bind} AND team_id = {self._dialect.bind}",
                (run_id, team_id),
            ).fetchone()
            if row is None:
                connection.rollback()
                raise StaleExecutionFence(
                    "Run attempt no longer exists in this owner scope."
                )
            current = RunAttemptV1.model_validate_json(row["record_json"])
            self._require_fence(
                current,
                runner_id=runner_id,
                lease_token=lease_token,
                fence=fence,
            )
            database_now = self._database_now(connection)
            if (
                current.lease_expires_at_utc is None
                or current.lease_expires_at_utc <= database_now
            ):
                raise StaleExecutionFence(
                    "An expired execution lease cannot be renewed."
                )
            renewed = current.model_copy(
                update={
                    "lease_expires_at_utc": database_now
                    + timedelta(seconds=lease_ttl_seconds),
                    "heartbeat_at_utc": database_now,
                    "updated_at_utc": database_now,
                }
            )
            self._write_claimed_attempt(connection, renewed)
            connection.commit()
        return RunAttemptV1.model_validate(renewed.model_dump(mode="python"))

    def update_claimed_run_attempt(
        self,
        attempt: RunAttemptV1,
        *,
        runner_id: str,
        lease_token: str,
        fence: int,
    ) -> RunAttemptV1:
        if attempt.status in TERMINAL_RUN_ATTEMPT_STATUSES:
            raise ValueError("Use finish_run_attempt for terminal state.")
        with self._connect() as connection:
            cursor = connection.execute(
                f"""
                UPDATE execution_run_attempts
                   SET status = {self._dialect.bind}, lease_expires_at_utc = {self._dialect.bind}, record_json = {self._dialect.bind}
                 WHERE run_id = {self._dialect.bind} AND team_id = {self._dialect.bind} AND lease_owner = {self._dialect.bind} AND lease_token = {self._dialect.bind} AND fence = {self._dialect.bind}
                """,
                (
                    attempt.status.value,
                    _iso(attempt.lease_expires_at_utc),
                    _json(attempt),
                    attempt.run_id,
                    attempt.owner.team_id,
                    runner_id,
                    lease_token,
                    fence,
                ),
            )
            connection.commit()
        if cursor.rowcount != 1:
            raise StaleExecutionFence("Run attempt lease changed before state update.")
        return attempt

    def finish_run_attempt(
        self,
        attempt: RunAttemptV1,
        *,
        runner_id: str,
        lease_token: str,
        fence: int,
    ) -> RunAttemptV1:
        if attempt.status not in TERMINAL_RUN_ATTEMPT_STATUSES:
            raise ValueError("finish_run_attempt requires a terminal status.")
        if attempt.finished_at_utc is None:
            raise ValueError("finish_run_attempt requires finished_at_utc.")
        with self._connect() as connection:
            cursor = connection.execute(
                f"""
                UPDATE execution_run_attempts
                   SET status = {self._dialect.bind}, lease_owner = NULL, lease_token = NULL,
                       lease_expires_at_utc = NULL, record_json = {self._dialect.bind}
                 WHERE run_id = {self._dialect.bind} AND team_id = {self._dialect.bind} AND lease_owner = {self._dialect.bind} AND lease_token = {self._dialect.bind} AND fence = {self._dialect.bind}
                """,
                (
                    attempt.status.value,
                    _json(
                        attempt.model_copy(
                            update={
                                "lease_owner": None,
                                "lease_token": None,
                                "lease_expires_at_utc": None,
                            }
                        )
                    ),
                    attempt.run_id,
                    attempt.owner.team_id,
                    runner_id,
                    lease_token,
                    fence,
                ),
            )
            connection.commit()
        if cursor.rowcount != 1:
            raise StaleExecutionFence(
                "Run attempt lease changed before terminal update."
            )
        return attempt.model_copy(
            update={
                "lease_owner": None,
                "lease_token": None,
                "lease_expires_at_utc": None,
            }
        )

    def create_managed_service(self, service: ManagedServiceV1) -> ManagedServiceV1:
        with self._connect() as connection:
            try:
                connection.execute(
                    f"""
                    INSERT INTO execution_managed_services (
                        service_id, team_id, owner_scope_kind, owner_id, generation,
                        observed_generation, desired_or_status, observed_state, active_fence,
                        lease_owner, lease_token, lease_expires_at_utc,
                        last_reconciled_at_utc, record_json
                    ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                    """,
                    self._service_values(service),
                )
            except Exception as exc:
                if self._is_integrity_error(exc):
                    raise ImmutableRecordConflict(
                        f"Managed service {service.service_id!r} already exists."
                    ) from exc
                raise
            connection.commit()
        return service

    def update_managed_service(
        self,
        service: ManagedServiceV1,
        *,
        expected_generation: int,
    ) -> ManagedServiceV1:
        if service.generation != expected_generation + 1:
            raise ValueError(
                "Managed-service updates must increment generation exactly once."
            )
        with self._connect() as connection:
            cursor = connection.execute(
                f"""
                UPDATE execution_managed_services
                   SET generation = {self._dialect.bind}, desired_or_status = {self._dialect.bind}, record_json = {self._dialect.bind}
                 WHERE service_id = {self._dialect.bind} AND team_id = {self._dialect.bind} AND owner_scope_kind = {self._dialect.bind}
                   AND owner_id = {self._dialect.bind} AND generation = {self._dialect.bind}
                """,
                (
                    service.generation,
                    service.desired_state.value,
                    _json(service),
                    service.service_id,
                    service.owner.team_id,
                    service.owner.scope_kind.value,
                    service.owner.owner_id,
                    expected_generation,
                ),
            )
            connection.commit()
        if cursor.rowcount != 1:
            raise StaleExecutionFence(
                "Managed-service generation changed before update."
            )
        return service

    def get_managed_service(
        self, *, team_id: str, service_id: str
    ) -> ManagedServiceV1 | None:
        row = self._get_owned_runtime(
            table="execution_managed_services",
            id_column="service_id",
            record_id=service_id,
            team_id=team_id,
        )
        return None if row is None else _authority_record(ManagedServiceV1, row)

    def list_managed_services(self, *, team_id: str) -> tuple[ManagedServiceV1, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT record_json FROM execution_managed_services
                 WHERE team_id = {self._dialect.bind} ORDER BY service_id
                """,
                (team_id,),
            ).fetchall()
        return tuple(
            _authority_record(ManagedServiceV1, row["record_json"]) for row in rows
        )

    def claim_managed_service(
        self,
        *,
        team_id: str,
        reconciler_id: str,
        lease_token: str,
        lease_ttl_seconds: int,
    ) -> ManagedServiceV1 | None:
        with self._connect() as connection:
            self._begin_claim(connection)
            database_now = self._database_now(connection)
            query = f"""
                SELECT record_json FROM execution_managed_services
                 WHERE team_id = {self._dialect.bind}
                   AND (lease_owner IS NULL OR lease_expires_at_utc IS NULL OR lease_expires_at_utc <= {self._dialect.bind})
                 ORDER BY CASE WHEN generation != observed_generation THEN 0 ELSE 1 END,
                          COALESCE(last_reconciled_at_utc, '0001-01-01T00:00:00+00:00'),
                          service_id
                 LIMIT 1
            """
            if isinstance(self, PostgresExecutionControlRepository):
                query = f"{query.rstrip()} FOR UPDATE SKIP LOCKED"
            row = connection.execute(query, (team_id, _iso(database_now))).fetchone()
            if row is None:
                connection.commit()
                return None
            current = _authority_record(ManagedServiceV1, row["record_json"])
            claimed = current.model_copy(
                update={
                    "active_fence": current.active_fence + 1,
                    "lease_owner": reconciler_id,
                    "lease_token": lease_token,
                    "lease_expires_at_utc": database_now
                    + timedelta(seconds=lease_ttl_seconds),
                    "updated_at_utc": database_now,
                }
            )
            cursor = connection.execute(
                f"""
                UPDATE execution_managed_services
                   SET active_fence = {self._dialect.bind}, lease_owner = {self._dialect.bind}, lease_token = {self._dialect.bind},
                       lease_expires_at_utc = {self._dialect.bind}, record_json = {self._dialect.bind}
                 WHERE service_id = {self._dialect.bind} AND team_id = {self._dialect.bind}
                """,
                (
                    claimed.active_fence,
                    claimed.lease_owner,
                    claimed.lease_token,
                    _iso(claimed.lease_expires_at_utc),
                    _json(claimed),
                    claimed.service_id,
                    claimed.owner.team_id,
                ),
            )
            if cursor.rowcount != 1:
                connection.rollback()
                raise StaleExecutionFence("Managed service disappeared during claim.")
            connection.commit()
        return ManagedServiceV1.model_validate(claimed.model_dump(mode="python"))

    def finish_managed_service_reconciliation(
        self,
        service: ManagedServiceV1,
        *,
        reconciler_id: str,
        lease_token: str,
        fence: int,
    ) -> ManagedServiceV1:
        finished = service.model_copy(
            update={
                "lease_owner": None,
                "lease_token": None,
                "lease_expires_at_utc": None,
            }
        )
        with self._connect() as connection:
            cursor = connection.execute(
                f"""
                UPDATE execution_managed_services
                   SET observed_generation = {self._dialect.bind}, observed_state = {self._dialect.bind},
                       lease_owner = NULL, lease_token = NULL, lease_expires_at_utc = NULL,
                       last_reconciled_at_utc = CURRENT_TIMESTAMP,
                       record_json = {self._dialect.bind}
                 WHERE service_id = {self._dialect.bind} AND team_id = {self._dialect.bind} AND lease_owner = {self._dialect.bind}
                   AND lease_token = {self._dialect.bind} AND active_fence = {self._dialect.bind}
                   AND generation = {self._dialect.bind}
                """,
                (
                    finished.observed_generation,
                    finished.observed_state.value,
                    _json(finished),
                    finished.service_id,
                    finished.owner.team_id,
                    reconciler_id,
                    lease_token,
                    fence,
                    # The desired state may change during a reconcile (the
                    # update does not wait for the lease): never write this
                    # older copy over it; the next pass reconciles the new one.
                    finished.generation,
                ),
            )
            connection.commit()
        if cursor.rowcount != 1:
            raise StaleExecutionFence(
                "Managed-service lease or desired state changed before the observation update."
            )
        return finished

    @staticmethod
    def _service_values(service: ManagedServiceV1) -> tuple[Any, ...]:
        return (
            service.service_id,
            service.owner.team_id,
            service.owner.scope_kind.value,
            service.owner.owner_id,
            service.generation,
            service.observed_generation,
            service.desired_state.value,
            service.observed_state.value,
            service.active_fence,
            service.lease_owner,
            service.lease_token,
            _iso(service.lease_expires_at_utc),
            None,
            _json(service),
        )

    def create_interactive_session(
        self, session: InteractiveSessionV1
    ) -> InteractiveSessionV1:
        with self._connect() as connection:
            try:
                connection.execute(
                    f"""
                    INSERT INTO execution_interactive_sessions (
                        session_id, team_id, owner_scope_kind, owner_id, generation,
                        observed_generation, desired_or_status, lease_owner, lease_token,
                        lease_expires_at_utc, record_json
                    ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, 0, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                    """,
                    (
                        session.session_id,
                        session.owner.team_id,
                        session.owner.scope_kind.value,
                        session.owner.owner_id,
                        session.fence,
                        session.status.value,
                        session.lease_owner,
                        session.lease_token,
                        _iso(session.lease_expires_at_utc),
                        _json(session),
                    ),
                )
            except Exception as exc:
                if self._is_integrity_error(exc):
                    raise ImmutableRecordConflict(
                        f"Interactive session {session.session_id!r} already exists."
                    ) from exc
                raise
            connection.commit()
        return session

    def claim_interactive_session(
        self,
        *,
        team_id: str,
        session_id: str,
        broker_id: str,
        lease_token: str,
        lease_ttl_seconds: int,
    ) -> InteractiveSessionV1:
        pending_status = InteractiveSessionStatus.PENDING.value
        lock_clause = self._lock_clause()
        with self._connect() as connection:
            self._begin_claim(connection)
            database_now = self._database_now(connection)
            row = connection.execute(
                f"""
                SELECT record_json FROM execution_interactive_sessions
                 WHERE session_id = {self._dialect.bind} AND team_id = {self._dialect.bind}
                   AND desired_or_status = {self._dialect.bind}
                   AND revoked_at_utc IS NULL
                   AND (lease_owner IS NULL OR lease_expires_at_utc IS NULL OR lease_expires_at_utc <= {self._dialect.bind}){lock_clause}
                """,
                (session_id, team_id, pending_status, _iso(database_now)),
            ).fetchone()
            if row is None:
                connection.rollback()
                raise StaleExecutionFence(
                    "Interactive session is already leased, revoked, closed, or unavailable."
                )
            current = _authority_record(InteractiveSessionV1, row["record_json"])
            if current.status is not InteractiveSessionStatus.PENDING:
                connection.rollback()
                raise StaleExecutionFence(
                    f"Interactive session is {current.status.value} and cannot be claimed."
                )
            claimed = current.model_copy(
                update={
                    "fence": current.fence + 1,
                    "lease_owner": broker_id,
                    "lease_token": lease_token,
                    "lease_expires_at_utc": database_now
                    + timedelta(seconds=lease_ttl_seconds),
                    "updated_at_utc": database_now,
                }
            )
            cursor = connection.execute(
                f"""
                UPDATE execution_interactive_sessions
                   SET generation = {self._dialect.bind}, lease_owner = {self._dialect.bind}, lease_token = {self._dialect.bind}, lease_expires_at_utc = {self._dialect.bind},
                       record_json = {self._dialect.bind}
                 WHERE session_id = {self._dialect.bind} AND team_id = {self._dialect.bind}
                   AND desired_or_status = {self._dialect.bind}
                   AND generation = {self._dialect.bind}
                   AND revoked_at_utc IS NULL
                """,
                (
                    claimed.fence,
                    claimed.lease_owner,
                    claimed.lease_token,
                    _iso(claimed.lease_expires_at_utc),
                    _json(claimed),
                    session_id,
                    team_id,
                    pending_status,
                    current.fence,
                ),
            )
            if cursor.rowcount != 1:
                connection.rollback()
                raise StaleExecutionFence(
                    "Interactive session changed or disappeared during claim."
                )
            connection.commit()
        return InteractiveSessionV1.model_validate(claimed.model_dump(mode="python"))

    @staticmethod
    def _has_active_lease(session: InteractiveSessionV1, *, now: datetime) -> bool:
        return (
            session.lease_owner is not None
            and session.lease_expires_at_utc is not None
            and session.lease_expires_at_utc > now
        )

    def close_unleased_interactive_session(
        self,
        *,
        team_id: str,
        session_id: str,
        disconnected: bool = False,
        updated_at_utc: datetime | None = None,
    ) -> InteractiveSessionV1 | None:
        """Atomically persist ``CLOSED``/``DISCONNECTED`` for a non-terminal unleased session."""

        bind = self._dialect.bind
        lock_clause = self._lock_clause()
        with self._connect() as connection:
            self._begin_claim(connection)
            database_now = self._database_now(connection)
            # Unlocked snapshot peek to exit early and learn target_id before taking locks.
            peek_row = connection.execute(
                f"""
                SELECT record_json FROM execution_interactive_sessions
                 WHERE session_id = {bind} AND team_id = {bind}
                """,
                (session_id, team_id),
            ).fetchone()
            if peek_row is None:
                connection.rollback()
                return None
            peeked = _authority_record(InteractiveSessionV1, peek_row["record_json"])
            if peeked.status in TERMINAL_INTERACTIVE_SESSION_STATUSES:
                connection.rollback()
                return peeked
            if self._has_active_lease(peeked, now=database_now):
                connection.rollback()
                raise StaleExecutionFence(
                    "Interactive session is currently leased by another operation or broker."
                )
            # 1. execution_ssh_targets (by target_id)
            target_ids = (peeked.target.target_id,) if peeked.target.target_id else ()
            self._clear_password_bootstrap_claims_for_sessions(
                connection,
                team_id=team_id,
                session_ids=(session_id,),
                target_ids=target_ids,
            )
            # 2. execution_interactive_sessions (by session_id)
            row = connection.execute(
                f"""
                SELECT record_json FROM execution_interactive_sessions
                 WHERE session_id = {bind} AND team_id = {bind}{lock_clause}
                """,
                (session_id, team_id),
            ).fetchone()
            if row is None:
                connection.rollback()
                return None
            current = _authority_record(InteractiveSessionV1, row["record_json"])
            if current.status in TERMINAL_INTERACTIVE_SESSION_STATUSES:
                connection.rollback()
                return current
            if self._has_active_lease(current, now=database_now):
                connection.rollback()
                raise StaleExecutionFence(
                    "Interactive session is currently leased by another operation or broker."
                )
            target_status = (
                InteractiveSessionStatus.DISCONNECTED
                if disconnected
                else InteractiveSessionStatus.CLOSED
            )
            closed = current.model_copy(
                update={
                    "status": target_status,
                    "lease_owner": None,
                    "lease_token": None,
                    "lease_expires_at_utc": None,
                    "updated_at_utc": updated_at_utc or database_now,
                }
            )
            cursor = connection.execute(
                f"""
                UPDATE execution_interactive_sessions
                   SET desired_or_status = {bind}, lease_owner = NULL, lease_token = NULL,
                       lease_expires_at_utc = NULL, record_json = {bind}
                 WHERE session_id = {bind} AND team_id = {bind}
                   AND generation = {bind}
                """,
                (
                    closed.status.value,
                    _json(closed),
                    session_id,
                    team_id,
                    current.fence,
                ),
            )
            if cursor.rowcount != 1:
                connection.rollback()
                raise StaleExecutionFence(
                    "Interactive session changed during close."
                )
            connection.commit()
        return InteractiveSessionV1.model_validate(closed.model_dump(mode="python"))

    def update_claimed_interactive_session(
        self,
        session: InteractiveSessionV1,
        *,
        broker_id: str,
        lease_token: str,
        fence: int,
        release: bool = False,
    ) -> InteractiveSessionV1:
        updated = (
            session.model_copy(
                update={
                    "lease_owner": None,
                    "lease_token": None,
                    "lease_expires_at_utc": None,
                }
            )
            if release
            else session
        )
        bind = self._dialect.bind
        revocation_guard = "" if release else " AND revoked_at_utc IS NULL"
        with self._connect() as connection:
            if release:
                self._begin_claim(connection)
                # 1. execution_ssh_targets (by target_id); rolled back if the fenced update below fails.
                target_ids = (updated.target.target_id,) if updated.target.target_id else ()
                self._clear_password_bootstrap_claims_for_sessions(
                    connection,
                    team_id=updated.owner.team_id,
                    session_ids=(updated.session_id,),
                    target_ids=target_ids,
                )
            # 2. execution_interactive_sessions (by session_id)
            cursor = connection.execute(
                f"""
                UPDATE execution_interactive_sessions
                   SET desired_or_status = {bind}, lease_owner = {bind}, lease_token = {bind},
                       lease_expires_at_utc = {bind}, record_json = {bind}
                 WHERE session_id = {bind} AND team_id = {bind} AND generation = {bind}
                   AND lease_owner = {bind} AND lease_token = {bind}{revocation_guard}
                """,
                (
                    updated.status.value,
                    updated.lease_owner,
                    updated.lease_token,
                    _iso(updated.lease_expires_at_utc),
                    _json(updated),
                    updated.session_id,
                    updated.owner.team_id,
                    fence,
                    broker_id,
                    lease_token,
                ),
            )
            if cursor.rowcount != 1:
                connection.rollback()
                raise StaleExecutionFence(
                    "Interactive-session lease changed or session was revoked before update."
                )
            connection.commit()
        return updated

    def revoke_interactive_session(
        self,
        *,
        team_id: str,
        session_id: str,
        revoked_by: str,
        revoked_at_utc: datetime | None = None,
    ) -> SSHRevocationStateV1 | None:
        """Mark an interactive SSH session (and any interaction approval) revoked in dedicated columns.

        Stored outside ``record_json`` so concurrent broker lease renewals can
        never overwrite a revocation and immediately see ``StaleExecutionFence``.
        """

        bind = self._dialect.bind
        with self._connect() as connection:
            self._begin_claim(connection)
            effective_time = revoked_at_utc or self._database_now(connection)
            # Unlocked snapshot peek to discover target_id without locking sessions first.
            peek_row = connection.execute(
                f"""
                SELECT record_json FROM execution_interactive_sessions
                 WHERE session_id = {bind} AND team_id = {bind}
                """,
                (session_id, team_id),
            ).fetchone()
            target_id = (
                self._extract_target_id_from_session_json(peek_row["record_json"])
                if peek_row is not None
                else None
            )
            # 1. execution_ssh_targets (by target_id)
            self._clear_password_bootstrap_claims_for_sessions(
                connection,
                team_id=team_id,
                session_ids=(session_id,),
                target_ids=(target_id,) if target_id else (),
            )
            effective_iso = _iso(effective_time)
            # 2. execution_interactive_sessions (by session_id)
            connection.execute(
                f"""
                UPDATE execution_interactive_sessions
                   SET revoked_at_utc = COALESCE(revoked_at_utc, {bind}),
                       revoked_by = COALESCE(revoked_by, {bind})
                 WHERE session_id = {bind} AND team_id = {bind}
                """,
                (effective_iso, revoked_by, session_id, team_id),
            )
            # 3. execution_ssh_interactions (by session_id)
            connection.execute(
                f"""
                UPDATE execution_ssh_interactions
                   SET revoked_at_utc = COALESCE(revoked_at_utc, {bind}),
                       revoked_by = COALESCE(revoked_by, {bind})
                 WHERE session_id = {bind} AND team_id = {bind}
                """,
                (effective_iso, revoked_by, session_id, team_id),
            )
            row = connection.execute(
                f"""
                SELECT revoked_at_utc, revoked_by
                  FROM execution_interactive_sessions
                 WHERE session_id = {bind} AND team_id = {bind}
                """,
                (session_id, team_id),
            ).fetchone()
            connection.commit()
        if row is None or row["revoked_at_utc"] is None:
            return None
        return SSHRevocationStateV1(
            revoked_at_utc=_parse_datetime(row["revoked_at_utc"]),
            revoked_by=None if row["revoked_by"] is None else str(row["revoked_by"]),
        )

    def get_interactive_session_revocation(
        self, *, team_id: str, session_id: str
    ) -> SSHRevocationStateV1 | None:
        with self._connect() as connection:
            row = connection.execute(
                f"""
                SELECT revoked_at_utc, revoked_by
                  FROM execution_interactive_sessions
                 WHERE session_id = {self._dialect.bind} AND team_id = {self._dialect.bind}
                """,
                (session_id, team_id),
            ).fetchone()
        if row is None or row["revoked_at_utc"] is None:
            return None
        return SSHRevocationStateV1(
            revoked_at_utc=_parse_datetime(row["revoked_at_utc"]),
            revoked_by=None if row["revoked_by"] is None else str(row["revoked_by"]),
        )

    def list_interactive_session_revocations(
        self, *, team_id: str
    ) -> dict[str, SSHRevocationStateV1]:
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT session_id, revoked_at_utc, revoked_by
                  FROM execution_interactive_sessions
                 WHERE team_id = {self._dialect.bind}
                   AND revoked_at_utc IS NOT NULL
                """,
                (team_id,),
            ).fetchall()
        return {
            str(row["session_id"]): SSHRevocationStateV1(
                revoked_at_utc=_parse_datetime(row["revoked_at_utc"]),
                revoked_by=None if row["revoked_by"] is None else str(row["revoked_by"]),
            )
            for row in rows
        }

    def get_interactive_session(
        self, *, team_id: str, session_id: str
    ) -> InteractiveSessionV1 | None:
        row = self._get_owned_runtime(
            table="execution_interactive_sessions",
            id_column="session_id",
            record_id=session_id,
            team_id=team_id,
        )
        return None if row is None else _authority_record(InteractiveSessionV1, row)

    def list_interactive_sessions(
        self,
        *,
        team_id: str,
    ) -> tuple[InteractiveSessionV1, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT record_json FROM execution_interactive_sessions
                 WHERE team_id = {self._dialect.bind} ORDER BY session_id
                """,
                (team_id,),
            ).fetchall()
        return tuple(
            _authority_record(InteractiveSessionV1, row["record_json"]) for row in rows
        )

    @staticmethod
    def _needs_restart_recovery(session: InteractiveSessionV1) -> bool:
        if session.status in {
            InteractiveSessionStatus.CONNECTING,
            InteractiveSessionStatus.OPEN,
        }:
            return True
        return session.status is InteractiveSessionStatus.PENDING and (
            session.lease_owner is not None
            or session.lease_token is not None
            or session.lease_expires_at_utc is not None
        )

    def mark_interactive_sessions_lost(
        self,
        *,
        team_id: str,
        updated_at_utc: datetime,
    ) -> tuple[InteractiveSessionV1, ...]:
        bind = self._dialect.bind
        lock_clause = self._lock_clause()
        recovered: list[InteractiveSessionV1] = []
        with self._connect() as connection:
            self._begin_claim(connection)
            # Unlocked snapshot scan in SQL ORDER BY session_id to discover recovery candidates.
            peek_rows = connection.execute(
                f"""
                SELECT session_id, record_json FROM execution_interactive_sessions
                 WHERE team_id = {bind}
                 ORDER BY session_id
                """,
                (team_id,),
            ).fetchall()
            candidate_session_ids: list[str] = []
            candidate_target_ids: list[str] = []
            for row in peek_rows:
                current = _authority_record(InteractiveSessionV1, row["record_json"])
                if not self._needs_restart_recovery(current):
                    continue
                candidate_session_ids.append(current.session_id)
                if current.target.target_id:
                    candidate_target_ids.append(current.target.target_id)
            if not candidate_session_ids:
                connection.commit()
                return ()
            # 1. execution_ssh_targets (ascending target_id)
            self._clear_password_bootstrap_claims_for_sessions(
                connection,
                team_id=team_id,
                session_ids=candidate_session_ids,
                target_ids=candidate_target_ids,
            )
            # 2. execution_interactive_sessions (ascending session_id)
            placeholders = ", ".join(bind for _ in candidate_session_ids)
            locked_rows = connection.execute(
                f"""
                SELECT session_id, record_json FROM execution_interactive_sessions
                 WHERE team_id = {bind}
                   AND session_id IN ({placeholders})
                 ORDER BY session_id{lock_clause}
                """,
                (team_id, *candidate_session_ids),
            ).fetchall()
            # Iterate in the exact order returned by SQL ORDER BY session_id.
            for row in locked_rows:
                current = _authority_record(InteractiveSessionV1, row["record_json"])
                if current.status in {
                    InteractiveSessionStatus.CONNECTING,
                    InteractiveSessionStatus.OPEN,
                }:
                    lost = current.model_copy(
                        update={
                            "status": InteractiveSessionStatus.LOST,
                            "lease_owner": None,
                            "lease_token": None,
                            "lease_expires_at_utc": None,
                            "updated_at_utc": updated_at_utc,
                        }
                    )
                    connection.execute(
                        f"""
                        UPDATE execution_interactive_sessions
                           SET desired_or_status = {bind}, lease_owner = NULL, lease_token = NULL,
                               lease_expires_at_utc = NULL, record_json = {bind}
                         WHERE session_id = {bind} AND team_id = {bind}
                        """,
                        (lost.status.value, _json(lost), lost.session_id, team_id),
                    )
                    recovered.append(lost)
                    continue
                if self._needs_restart_recovery(current):
                    released = current.model_copy(
                        update={
                            "lease_owner": None,
                            "lease_token": None,
                            "lease_expires_at_utc": None,
                            "updated_at_utc": updated_at_utc,
                        }
                    )
                    connection.execute(
                        f"""
                        UPDATE execution_interactive_sessions
                           SET lease_owner = NULL, lease_token = NULL,
                               lease_expires_at_utc = NULL, record_json = {bind}
                         WHERE session_id = {bind} AND team_id = {bind}
                        """,
                        (_json(released), released.session_id, team_id),
                    )
            connection.commit()
        return tuple(recovered)

    def _get_owned_runtime(
        self,
        *,
        table: str,
        id_column: str,
        record_id: str,
        team_id: str,
    ) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT record_json FROM {table} WHERE {id_column} = {self._dialect.bind} AND team_id = {self._dialect.bind}",
                (record_id, team_id),
            ).fetchone()
        return None if row is None else str(row["record_json"])

    @staticmethod
    def _job_values(job: AutomationJobV2) -> tuple[Any, ...]:
        activation = job.activation
        return (
            job.job_id,
            job.owner.team_id,
            job.owner.scope_kind.value,
            job.owner.owner_id,
            job.generation,
            1 if job.enabled else 0,
            _iso(job.next_run_at_utc),
            _iso(job.paused_until_utc),
            _iso(job.expires_at_utc),
            _iso(activation.expires_at_utc) if activation else None,
            _iso(activation.revoked_at_utc) if activation else None,
            _json(job),
        )

    @classmethod
    def _job_update_values(cls, job: AutomationJobV2) -> tuple[Any, ...]:
        return cls._job_values(job)[2:]

    @staticmethod
    def _database_now(connection: Any) -> datetime:
        row = connection.execute("SELECT CURRENT_TIMESTAMP AS database_now").fetchone()
        return _parse_datetime(row["database_now"])

    @classmethod
    def _claim_select_sql(cls) -> str:
        return f"""
            SELECT record_json FROM execution_run_attempts
             WHERE team_id = {cls._dialect.bind}
               AND status IN ({cls._dialect.bind}, {cls._dialect.bind}, {cls._dialect.bind}, {cls._dialect.bind})
               AND (lease_owner IS NULL OR lease_expires_at_utc IS NULL OR lease_expires_at_utc <= {cls._dialect.bind})
             ORDER BY scheduled_for_utc, run_id
             LIMIT 1
        """

    @staticmethod
    def _write_claimed_attempt(connection: Any, attempt: RunAttemptV1) -> None:
        cursor = connection.execute(
            f"""
            UPDATE execution_run_attempts
               SET status = {connection.dialect.bind}, fence = {connection.dialect.bind}, lease_owner = {connection.dialect.bind}, lease_token = {connection.dialect.bind},
                   lease_expires_at_utc = {connection.dialect.bind}, record_json = {connection.dialect.bind}
             WHERE run_id = {connection.dialect.bind} AND team_id = {connection.dialect.bind}
            """,
            (
                attempt.status.value,
                attempt.fence,
                attempt.lease_owner,
                attempt.lease_token,
                _iso(attempt.lease_expires_at_utc),
                _json(attempt),
                attempt.run_id,
                attempt.owner.team_id,
            ),
        )
        if cursor.rowcount != 1:
            raise StaleExecutionFence("Run attempt disappeared during lease update.")

    @staticmethod
    def _require_fence(
        attempt: RunAttemptV1,
        *,
        runner_id: str,
        lease_token: str,
        fence: int,
    ) -> None:
        if (
            attempt.lease_owner != runner_id
            or attempt.lease_token != lease_token
            or attempt.fence != fence
        ):
            raise StaleExecutionFence("Run attempt lease or fence is stale.")


class SqliteExecutionControlRepository(_RelationalExecutionControlRepository):
    """SQLite lifecycle and database-specific operations."""

    _dialect = SQLITE

    def __init__(self, db_path: str, logger: logging.Logger | None = None):
        self._db_path = db_path
        self._logger = logger or logging.getLogger(__name__)
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection | PostgresConnection:
        return connect_sqlite(
            self._db_path, logger=self._logger, row_factory=sqlite3.Row
        )

    @staticmethod
    def _begin_claim(connection: Any) -> None:
        connection.execute("BEGIN IMMEDIATE")

    @staticmethod
    def _row_lock_suffix() -> str:
        return ""

    @staticmethod
    def _row_share_lock_suffix() -> str:
        return ""

    @staticmethod
    def _is_integrity_error(exc: Exception) -> bool:
        return isinstance(exc, sqlite3.IntegrityError)


class PostgresExecutionControlRepository(_RelationalExecutionControlRepository):
    """Postgres implementation for horizontally scaled execution controllers."""

    _dialect = POSTGRES

    def __init__(self, dsn: str, logger: logging.Logger | None = None):
        self._dsn = dsn
        self._db_path = ""
        self._logger = logger or logging.getLogger(__name__)
        if repositories_are_read_only():
            return
        validate_postgres_connection(dsn)
        with self._connect() as connection:
            self._setup_schema(connection)
        self._logger.info(
            "Postgres execution control repository initialized at %s",
            redact_postgres_dsn(dsn),
        )

    def _connect(self) -> PostgresConnection:
        return connect_postgres(self._dsn)

    @staticmethod
    def _begin_claim(connection: Any) -> None:
        del connection

    @staticmethod
    def _row_lock_suffix() -> str:
        return "FOR UPDATE"

    @staticmethod
    def _row_share_lock_suffix() -> str:
        return "FOR SHARE"

    @classmethod
    def _claim_select_sql(cls) -> str:
        return f"{super()._claim_select_sql().rstrip()} FOR UPDATE SKIP LOCKED"

    @staticmethod
    def _is_integrity_error(exc: Exception) -> bool:
        return exc.__class__.__name__ in {"IntegrityError", "UniqueViolation"}


def create_execution_control_repository(
    storage_settings: StorageSettings,
    *,
    logger: logging.Logger | None = None,
) -> ExecutionControlRepository:
    capabilities = describe_storage_capabilities(storage_settings)
    require_repository_backend(
        storage_settings,
        repository_name="ExecutionControlRepository",
        capability_supported=capabilities.supports_runtime_repositories,
    )
    if (
        storage_settings.backend == STORAGE_BACKEND_SQLITE
        and storage_settings.sqlite_path
    ):
        return SqliteExecutionControlRepository(
            storage_settings.sqlite_path, logger=logger
        )
    if (
        storage_settings.backend == STORAGE_BACKEND_POSTGRES
        and storage_settings.postgres_dsn
    ):
        return PostgresExecutionControlRepository(
            storage_settings.postgres_dsn, logger=logger
        )
    raise NotImplementedError(
        f"ExecutionControlRepository has no implementation for backend {storage_settings.backend!r}."
    )


_OWNED_IMMUTABLE_TABLES = (
    ("execution_code_artifacts", "code_artifact_id"),
    ("execution_build_attestations", "build_id"),
    ("execution_revisions", "revision_id"),
)
_SCHEMA_STATEMENTS = tuple(
    f"""
    CREATE TABLE IF NOT EXISTS {table} (
        {id_column} TEXT PRIMARY KEY,
        team_id TEXT NOT NULL,
        owner_scope_kind TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        record_json TEXT NOT NULL
    )
    """
    for table, id_column in _OWNED_IMMUTABLE_TABLES
) + (
    """
    CREATE TABLE IF NOT EXISTS execution_ssh_interactions (
        session_id TEXT PRIMARY KEY,
        team_id TEXT NOT NULL,
        owner_scope_kind TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        record_json TEXT NOT NULL,
        delegation_json TEXT,
        revoked_at_utc TEXT,
        revoked_by TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS execution_automation_jobs (
        job_id TEXT PRIMARY KEY,
        team_id TEXT NOT NULL,
        owner_scope_kind TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        generation INTEGER NOT NULL,
        enabled INTEGER NOT NULL,
        next_run_at_utc TEXT,
        paused_until_utc TEXT,
        expires_at_utc TEXT,
        activation_expires_at_utc TEXT,
        activation_revoked_at_utc TEXT,
        record_json TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_execution_jobs_due
    ON execution_automation_jobs(team_id, enabled, next_run_at_utc)
    """,
    """
    CREATE TABLE IF NOT EXISTS execution_run_attempts (
        run_id TEXT PRIMARY KEY,
        occurrence_id TEXT NOT NULL UNIQUE,
        job_id TEXT NOT NULL,
        team_id TEXT NOT NULL,
        owner_scope_kind TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        status TEXT NOT NULL,
        fence INTEGER NOT NULL,
        lease_owner TEXT,
        lease_token TEXT,
        lease_expires_at_utc TEXT,
        scheduled_for_utc TEXT NOT NULL,
        record_json TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_execution_attempts_claim
    ON execution_run_attempts(team_id, status, lease_expires_at_utc, scheduled_for_utc)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_execution_attempts_status_scheduled
    ON execution_run_attempts(status, scheduled_for_utc)
    """,
    """
    CREATE TABLE IF NOT EXISTS execution_managed_services (
        service_id TEXT PRIMARY KEY,
        team_id TEXT NOT NULL,
        owner_scope_kind TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        generation INTEGER NOT NULL,
        observed_generation INTEGER NOT NULL,
        desired_or_status TEXT NOT NULL,
        observed_state TEXT NOT NULL,
        active_fence INTEGER NOT NULL,
        lease_owner TEXT,
        lease_token TEXT,
        lease_expires_at_utc TEXT,
        last_reconciled_at_utc TEXT,
        record_json TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_execution_services_owner
    ON execution_managed_services(team_id, owner_scope_kind, owner_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS execution_interactive_sessions (
        session_id TEXT PRIMARY KEY,
        team_id TEXT NOT NULL,
        owner_scope_kind TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        generation INTEGER NOT NULL,
        observed_generation INTEGER NOT NULL,
        desired_or_status TEXT NOT NULL,
        lease_owner TEXT,
        lease_token TEXT,
        lease_expires_at_utc TEXT,
        revoked_at_utc TEXT,
        revoked_by TEXT,
        record_json TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_execution_sessions_owner
    ON execution_interactive_sessions(team_id, owner_scope_kind, owner_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS execution_ssh_targets (
        target_id TEXT PRIMARY KEY,
        team_id TEXT NOT NULL,
        owner_scope_kind TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        status TEXT NOT NULL,
        host TEXT NOT NULL,
        port INTEGER NOT NULL,
        username TEXT NOT NULL,
        platform TEXT NOT NULL,
        host_key_algorithm TEXT NOT NULL,
        host_key_fingerprint TEXT NOT NULL,
        expires_at_utc TEXT,
        revoked_at_utc TEXT,
        revoked_by TEXT,
        password_bootstrap_claimed_by_session_id TEXT,
        password_bootstrap_completed_at_utc TEXT,
        record_json TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_execution_ssh_targets_owner
    ON execution_ssh_targets(team_id, owner_scope_kind, owner_id, status)
    """,
)


__all__ = [
    "OLD_EXECUTION_RECORDS_PRESENT",
    "ExecutionControlRepository",
    "ImmutableRecordConflict",
    "OldExecutionRecordFormat",
    "OldExecutionRecords",
    "PostgresExecutionControlRepository",
    "SqliteExecutionControlRepository",
    "StaleExecutionFence",
    "create_execution_control_repository",
    "delete_run_attempts_in_tx",
]


def delete_run_attempts_in_tx(
    conn: Any,
    dialect: SqlDialect,
    run_ids: Sequence[str],
    *,
    chunk_size: int = 200,
) -> int:
    """Delete terminal ``execution_run_attempts`` rows by ``run_id`` inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers run inside an open transaction without committing here
    and acquire no extra advisory lock.
    """

    ids = [str(run_id) for run_id in run_ids if run_id]
    if not ids:
        return 0
    total = 0
    step = max(1, int(chunk_size))
    for i in range(0, len(ids), step):
        chunk = ids[i : i + step]
        placeholders = ", ".join(dialect.bind for _ in chunk)
        cur = conn.execute(
            f"DELETE FROM execution_run_attempts WHERE run_id IN ({placeholders})",
            tuple(chunk),
        )
        total += int(cur.rowcount or 0)
    return total
