"""The ``settings`` section: the instance configuration choices a team made.

What it carries, and why:

- Only settings that differ from a freshly created configuration
  (``GatewayInstanceConfig.create`` with the same instance name, root and team,
  every other argument at its default). The saved file is a full dump with
  every default spelled out; carrying it whole would freeze the old version's
  defaults into the new one. Carrying only the choices lets the new version's
  defaults apply to everything the team never changed.
- One record per changed setting (a dotted path and its value), so the import
  can accept or refuse each setting on its own: a setting the new version
  removed is refused and listed, the rest still apply.
- Paths under the old instance root are stored relative to the root
  (``${INSTANCE_ROOT}/...``) and land under the new root. Other absolute paths
  (for example an SSH key) are carried as they are; the import flags any that
  do not exist on the new host.
- The configuration file holds no secrets (``_strip_persisted_instance_config_secrets``);
  database connection strings come from the new instance's environment.

The import builds the new configuration from this version's defaults plus the
carried choices, validates it with this version's loader, then runs the same
steps as onboarding (``bootstrap_instance`` and the internal credentials in
``team.env``), so an imported instance starts like an onboarded one.
"""

from __future__ import annotations

import copy
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Final, Iterator

from pydantic import BaseModel, Field, JsonValue, ValidationError

from runtime_settings.common import (
    RETIRED_THREAD_WINDOW_SETTINGS,
    is_retired_thread_window_setting_path,
)
from runtime_settings.interactive_apps import RETIRED_UA_ATTACHMENTS_SETTINGS
from runtime_settings.mcp import RETIRED_LEGACY_SSE_SETTINGS
from runtime_settings.retired_concurrency import RETIRED_CONCURRENCY_SETTING
from runtime_settings.transport import (
    CREDENTIAL_LIFETIME_SETTING,
    PARTITION_COUNT_SETTING,
    REPLICAS_SETTING,
    RETIRED_NATS_AUTH_SETTINGS,
    RETIRED_PRESENCE_SETTING,
    TLS_SETTING_PATHS,
    upgraded_replicas,
)
from ua_kernel.transfer.format import TransferModel
from team_transfer.sections import (
    SECTION_UPGRADES,
    TEAM_ID_RENAMES,
    ExportSource,
    ImportContext,
    PlannedRecord,
    RecordOutcome,
    SectionExport,
    SectionFiles,
    SectionRecords,
    read_section_records,
)
from ua_kernel.team_ids import TeamIds

if TYPE_CHECKING:
    from runtime_settings.instance_config import GatewayInstanceConfig

logger = logging.getLogger(__name__)

INSTANCE_ROOT_TOKEN: Final = "${INSTANCE_ROOT}"
# Describe which instance this is; the import sets them itself.
_DERIVED_SETTINGS: Final = frozenset(
    {
        ("schema_version",),
        ("instance_root",),
        ("instance_name",),
        ("gateway", "team_id"),
    }
)
# Carried settings whose value the runtime builds from the team id: under a new team id (owner's
# decision 103) a value that is the export's id, or starts with it and one of these separators, gets
# the new id in its place. The transport routes gateway replies by the ``<team>_`` prefix, and an
# operator's subject prefix names the team in external NATS permissions.
_TEAM_NAMED_SETTINGS: Final[dict[tuple[str, ...], tuple[str, ...]]] = {
    ("transport", "subject_prefix"): (".", "_"),
    ("gateway", "response_queue_name"): ("_",),
}
# Installation-scoped transport settings that never travel with a single team
# (runtime_settings.transport): the destination installation keeps its own values.
_INSTALLATION_SETTINGS: Final[dict[tuple[str, ...], str]] = {
    PARTITION_COUNT_SETTING: (
        "the partition count is fixed when an instance is created; this instance keeps its own"
    ),
    CREDENTIAL_LIFETIME_SETTING: (
        "NATS credential lifetime is an installation-wide transport setting; this instance keeps its own"
    ),
    **{
        path: "NATS TLS certificate settings belong to each host's local deployment; this instance keeps its own"
        for path in TLS_SETTING_PATHS
    },
}
_CONFIG_KEY: Final = "settings.config"
_MAX_VALIDATION_ROUNDS: Final = 50
_POSTGRES_BACKEND: Final = "postgres"
_STORAGE_SECTIONS: Final = (
    ("state", "storage"),
    ("gateway", "storage"),
    ("activity_collector", "storage"),
)


class SettingV1(TransferModel):
    """One setting the team changed from the default."""

    path: tuple[str, ...] = Field(min_length=1, max_length=32)
    value: JsonValue = None

    @property
    def dotted(self) -> str:
        return ".".join(self.path)


class SettingsSection:
    name: ClassVar[str] = "settings"
    # 3: gateway.users.new_people_use_team_model_keys left the configuration.
    # 4: agent.knowledge (the knowledge base's limits and blocked patterns) joined it.
    # 5: agent.max_concurrent_top_level_tasks was removed; values above 1 never had an effect.
    # 6: agent.request_conflict_checks (checks between a person's separate requests) joined it.
    # 7: tool_policy.output_retention_days (how long saved tool outputs are kept) joined it.
    # 8: gateway.storage_warnings (when people and administrators hear that stored data grew) joined it.
    # 9: optional skill semantic-review settings joined workspace.skill_installation (0.9 releases, from main).
    # 10: transport.presence_max_age_seconds left it (the presence stream was removed, message contract step 7d).
    # 11: agent.max_concurrent_top_level_tasks left it (earlier loaders kept the ignored key in saved files).
    # 12: transport.queues (protocol 1 stream sizes, the size warning's level, the per-subject cap and the
    #     partition count) joined it; the partition count is not carried (_INSTALLATION_SETTINGS).
    # 13: security_layer.api_request_user_agent (default User-Agent for brokered web API requests) joined it.
    # 14: execution_control.ssh network guardrails (allowed_cidrs, allowed_domains, denied_cidrs),
    #     max_delegation_ttl_seconds and allow_password_bootstrap joined it.
    # 15: transport.nats.credential_lifetime_seconds joined it; not carried (_INSTALLATION_SETTINGS).
    # 16: agent.blob_retention_days and transport.queues.max_bytes.blobs joined it.
    # 17: agent.max_wait_minutes_without_approval and agent.max_wait_minutes_with_approval joined it, and
    # agent.schedule_workers.lease_loss_wait_timeout_seconds's description names timed waits and the contract drain.
    # 18: security_layer.credential_catalog.notify_on_agent_capture joined it.
    # 19: agent.tool_presentation (how tools are shown to the model) joined it.
    # 20: retired ua_attachments settings (nats_object_bucket, nats_object_ttl_seconds,
    #     nats_object_max_bytes, remote_copy_enabled) left it (replaced by UA1_BLOBS).
    # 21: agent.schedule_workers.retention_days default changed from 30 to 14 and its description was added.
    # 22: retention.* grouped database row retention settings joined (quiet_scheduled_runs_days=14,
    #     audit_history_days=90, activity_events_days=45, execution_records_days=60) and
    #     agent.schedule_workers.retention_days now allows 0..3650 (0 keeps forever).
    # 23: gateway.storage_warnings.team_step_gb (default 5 GB, 0 turns off) joined it.
    # 24: agent.memory.review.fact_summary_min_chars (default 400) and
    #     agent.memory.review.fact_summary_max_chars (default 240) joined it.
    # 25: retired NATS auth settings (transport.nats_user, transport.nats_password,
    #     transport.credentials_file) left it.
    # 26: agent.allowed_topologies (default ['hub_and_spoke'], team topology policy mirrored to
    #     UA1_TEAM_VIEW_<team>) joined it.
    # 27: agent.steering_account_wait_seconds (default 15), agent.steering_hold_seconds (default 300),
    #     and agent.steering_hold_margin_seconds (default 30) joined it.
    # 28: agent.unreachable_overdue_seconds (default 86400, max 604800),
    #     agent.checkpoint_interval_seconds (default 300, max 300), and
    #     agent.cutoff_deadline_action (default 'partial_result') joined it.
    # 29: agent.knowledge.limits.new_pages_per_work default rose from 10 to 20.
    # 30: agent.worker_pools.start_failure_backoff_seconds and start_failure_max_backoff_seconds joined it (main #236, 0.9.15).
    # 31: transport.tls (ca_cert_path, client_cert_path, client_key_path, check_hostname) joined it; not carried (_INSTALLATION_SETTINGS).
    # 32: activity_collector.preview_max_chars (default 512), debug_preview_enabled (default False),
    #     debug_preview_max_chars (default 4096), and otlp_ingest_enabled (default True) joined it.
    # 33: retired mcp.legacy_sse settings left it (legacy MCP SSE transport was removed).
    # 34: gateway.inbox_muted_notice_kinds (default [], muted operational Inbox notice kinds) joined it.
    # 35: llm.prompt_caching (enabled, strategy, ttl, upkeep_reasoning_effort) joined it.
    # 36: retired thread_window full/summary keys dropped; watermark batch compaction options and
    #     llm_summarizing default joined agent.conversation_compactor.
    # 37: agent.knowledge.catalog (enabled, token_budget, max_expanded_pages, max_summary_chars) joined it.
    schema_version: ClassVar[int] = 37
    encrypted: ClassVar[bool] = False
    after_start: ClassVar[bool] = False
    record_model: ClassVar[type[BaseModel]] = SettingV1

    # -- export ----------------------------------------------------------------

    def export(self, source: ExportSource, files: SectionFiles) -> SectionExport:
        from runtime_settings.instance_config import GatewayInstanceConfig, read_upgraded_instance_config

        # As this version reads the file: one the launcher has not rewritten since the
        # code was upgraded still holds settings this version removed.
        saved = read_upgraded_instance_config(source.layout.instance_config_path)
        baseline = GatewayInstanceConfig.create(
            instance_name=source.instance_name,
            instance_root=str(source.layout.root),
            team_id=source.team_id,
            timezone="UTC",
        ).to_yaml_dict()
        root = str(source.layout.root)
        records = [
            SettingV1(path=path, value=_relative_to_root(value, root)).model_dump(
                mode="json"
            )
            for path, value in changed_settings(saved, baseline)
            if path not in _DERIVED_SETTINGS and path not in _INSTALLATION_SETTINGS
        ]
        return SectionExport(records=records)

    # -- import ----------------------------------------------------------------

    def plan(
        self, records: SectionRecords, context: ImportContext
    ) -> list[PlannedRecord]:
        from runtime_settings.instance_config import GatewayInstanceConfig

        manifest = context.reader.manifest
        settings = [SettingV1.model_validate(record) for record in records]
        root = str(context.layout.root)
        base = (
            context.scratch[_CONFIG_KEY].to_yaml_dict()
            if context.existing
            else GatewayInstanceConfig.create(
                instance_name=manifest.instance_name,
                instance_root=root,
                team_id=context.team_id,
                timezone="UTC",
            ).to_yaml_dict()
        )
        refused: dict[str, str] = {}
        destination = _destination_settings(context)
        candidate = _valid_candidate(base, settings, destination, refused, context)
        config = _validated(candidate, context.layout.instance_config_path)
        dropped, changed = _kept_by_loader(
            config,
            [setting for setting in settings if setting.path not in destination],
            refused,
            root,
        )
        refused.update(dropped)
        context.scratch["settings.postgres_dsn"] = _require_storage_connection(
            config, context.layout
        )
        context.scratch[_CONFIG_KEY] = config
        replaced = _replaced_by_destination(settings, destination, root)
        named = _naming_the_old_team_id(settings, context.team_ids, _exported_values(context))
        notes = {
            dotted: "; ".join(note for note in (named.get(dotted), changed.get(dotted)) if note)
            for dotted in {*named, *changed}
        }
        # A setting the destination replaced is not imported, so its own note is the only one.
        return [
            self._outcome(setting, refused, {**notes, **replaced})
            for setting in settings
        ]

    def _outcome(
        self,
        setting: SettingV1,
        refused: dict[str, str],
        changed: dict[str, str],
    ) -> PlannedRecord:
        if setting.dotted in refused:
            return PlannedRecord(
                self.name,
                setting.dotted,
                RecordOutcome.REFUSED,
                refused[setting.dotted],
            )
        if setting.dotted in changed:
            return PlannedRecord(
                self.name,
                setting.dotted,
                RecordOutcome.ATTENTION,
                changed[setting.dotted],
            )
        # Paths under the instance root are created by the import; only paths
        # outside it must already exist on this host.
        missing = [
            path for path in _absolute_paths(setting.value) if not os.path.exists(path)
        ]
        if missing:
            return PlannedRecord(
                self.name,
                setting.dotted,
                RecordOutcome.ATTENTION,
                "points outside the instance to a path this host does not have: "
                + ", ".join(missing),
            )
        return PlannedRecord(self.name, setting.dotted, RecordOutcome.IMPORT)

    def apply(
        self, records: SectionRecords, plan: list[PlannedRecord], context: ImportContext
    ) -> None:
        from assistant_gateway.bootstrap import bootstrap_instance
        from runtime_settings.instance_secrets import ensure_internal_credential_env_file
        from secure_tool_broker.sealbox_runtime import ensure_instance_sealbox_material

        config: GatewayInstanceConfig = context.scratch[_CONFIG_KEY]
        if context.existing:
            # Planning validates a new model; preserve the destination revision
            # from which its unchanged fields came, rather than treating it as new.
            config.save(
                context.layout.instance_config_path,
                expected_revision=context.scratch["settings.original_config"].source_revision,
            )
            _refresh_unchanged_model_defaults(context, config)
        else:
            bootstrap_instance(config)
        if not config.launch.secrets_from_environment:
            ensure_internal_credential_env_file(
                config,
                existing_postgres_dsn=context.scratch.get("settings.postgres_dsn"),
            )
        ensure_instance_sealbox_material(config)
        logger.info(
            "Team settings imported. event=team_transfer_settings_imported root=%s settings=%s refused=%s",
            context.layout.root,
            len(plan),
            sum(1 for record in plan if record.outcome is RecordOutcome.REFUSED),
        )



# -- comparing and setting values ----------------------------------------------------


def _destination_settings(context: ImportContext) -> dict[tuple[str, ...], Any]:
    """Settings the person importing chose for the new instance (``DestinationChoices``).

    They win over the carried settings at the same paths. A first import
    only: a later batch cannot change where internal keys are kept.
    """

    chosen = context.destination.secrets_source
    if context.existing or not chosen:
        return {}
    from ua_kernel.secrets_source import (
        SECRETS_SOURCE_ENVIRONMENT,
        normalize_secrets_source,
    )

    source = normalize_secrets_source(chosen)
    values: dict[tuple[str, ...], Any] = {("launch", "secrets_source"): source}
    if source == SECRETS_SOURCE_ENVIRONMENT:
        # Secrets then come only from the environment (LaunchSettings refuses both).
        values[("launch", "env_file_path")] = None
    return values


def _naming_the_old_team_id(
    settings: list[SettingV1], team_ids: TeamIds, exported: dict[str, Any]
) -> dict[str, str]:
    """Carried settings that still name the export's team id under a new one, with the note shown for each.

    Only the settings the runtime builds from the team id are renamed (``_TEAM_NAMED_SETTINGS``);
    any other value naming the old id may be a name the operator chose, so it is imported with
    the old id in it and the person importing checks it, never changed silently. A setting the
    rename changed is not listed, even when its new value contains the old id (an old id
    ``_team`` and a new id ``x_team``): the note would say the opposite of what happened.
    ``exported`` holds each setting's value as exported (``_exported_values``).
    """

    if not team_ids.renamed:
        return {}
    return {
        setting.dotted: (
            f"it names the export's team id {team_ids.exported!r}, and this instance's team id is "
            f"{team_ids.imported!r}; the import leaves the old id in it, so check it"
        )
        for setting in settings
        if not _renamed_by_the_import(setting, team_ids, exported) and _names(setting.value, team_ids.exported)
    }


def _exported_values(context: ImportContext) -> dict[str, Any]:
    """Each carried setting's value as exported, before the team-id rename; empty when the team keeps its id."""

    if not context.team_ids.renamed:
        return {}
    records = read_section_records(
        context.reader,
        SettingsSection.name,
        SettingsSection.schema_version,
        team_ids=TeamIds.unchanged(context.team_ids.exported),
    )
    return {SettingV1.model_validate(record).dotted: record.get("value") for record in records}


def _renamed_by_the_import(setting: SettingV1, team_ids: TeamIds, exported: dict[str, Any]) -> bool:
    """Whether the team-id rename made this setting's value from the exported one.

    A value the person importing replaced in the review counts only when it is still exactly
    what the rename made of the exported value.
    """

    separators = _TEAM_NAMED_SETTINGS.get(setting.path)
    if separators is None or setting.dotted not in exported:
        return False
    before = exported[setting.dotted]
    return bool(before != setting.value and team_ids.rename(before, *separators) == setting.value)


def _names(value: Any, text: str) -> bool:
    """Whether ``text`` appears in any string of a setting's value, keys included."""

    if isinstance(value, str):
        return text in value
    if isinstance(value, dict):
        return any(_names(key, text) or _names(item, text) for key, item in value.items())
    if isinstance(value, list):
        return any(_names(item, text) for item in value)
    return False


def _renamed_team_settings(records: SectionRecords, team_ids: TeamIds) -> SectionRecords:
    """The settings records under a new team id: the values built from the team id follow it."""

    renamed = []
    for record in records:
        path = record.get("path")
        separators = _TEAM_NAMED_SETTINGS.get(tuple(path)) if isinstance(path, list) else None
        if separators is not None and "value" in record:
            record = {**record, "value": team_ids.rename(record["value"], *separators)}
        renamed.append(record)
    return renamed


def _valid_candidate(
    base: dict[str, Any],
    settings: list[SettingV1],
    destination: dict[tuple[str, ...], Any],
    refused: dict[str, str],
    context: ImportContext,
) -> dict[str, Any]:
    """This version's configuration with the carried settings it accepts; ``refused`` gains the rest.

    Each round applies every setting not yet refused and validates with this
    version's loader; the settings an error names are refused, with its
    reason, and the rest are tried again. The destination's own choices win
    over carried settings at the same paths.
    """

    candidate = base
    for _round in range(_MAX_VALIDATION_ROUNDS):
        candidate = _applied(base, settings, destination, refused, context)
        failure = _validation_failure(candidate, context.layout.instance_config_path)
        if failure is None:
            break
        blamed = _blame(failure, settings, refused)
        if not blamed:
            from ua_kernel.transfer.errors import TransferError

            raise TransferError(
                "The carried settings cannot form a valid configuration for this version, and the problem is "
                f"not in one setting: {failure}"
            )
        refused.update(blamed)
    return candidate


def _applied(
    base: dict[str, Any],
    settings: list[SettingV1],
    destination: dict[tuple[str, ...], Any],
    refused: dict[str, str],
    context: ImportContext,
) -> dict[str, Any]:
    """``base`` with the destination's choices and every carried setting not refused."""

    root = str(context.layout.root)
    candidate = copy.deepcopy(base)
    for path, value in destination.items():
        _set_path(candidate, path, value)
    for setting in settings:
        if setting.dotted in refused or setting.path in destination:
            continue
        if setting.path in {RETIRED_CONCURRENCY_SETTING, RETIRED_PRESENCE_SETTING}:
            refused[setting.dotted] = "this version no longer has this setting"
            continue
        if setting.path in _INSTALLATION_SETTINGS:
            refused[setting.dotted] = _INSTALLATION_SETTINGS[setting.path]
            continue
        problem = _later_storage_problem(setting, base, context) or _set_path(
            candidate, setting.path, _under_root(setting.value, root)
        )
        if problem:
            refused[setting.dotted] = problem
    return candidate


def _replaced_by_destination(
    settings: list[SettingV1], destination: dict[tuple[str, ...], Any], root: str
) -> dict[str, str]:
    """Carried settings the destination's choices replaced, with the reason shown for each."""

    return {
        setting.dotted: "replaced by the secret source chosen for this instance: "
        + str(destination[("launch", "secrets_source")])
        for setting in settings
        if setting.path in destination
        and _under_root(setting.value, root) != destination[setting.path]
    }


def _later_storage_problem(setting, base, context) -> str:
    if not context.existing:
        return ""
    protected = setting.path[:2] in {
        ("state", "storage"),
        ("gateway", "storage"),
    } or setting.path in {
        ("launch", "env_file_path"),
        ("launch", "secrets_source"),
        ("gateway", "named_agent_type"),
    }
    found, current = _lookup(base, setting.path)
    if (
        protected
        and found
        and current != _under_root(setting.value, str(context.layout.root))
    ):
        return "choose database locations and the secret source in the first batch; a later batch cannot change where existing records or internal keys are stored"
    return ""


def _refresh_unchanged_model_defaults(context, config):
    """A later model setting must not lose to unchanged bootstrap overrides."""
    from assistant_gateway.bootstrap import render_bootstrap_control_file
    from ua_kernel.instance_layout import LLM_OVERRIDES_FILENAME

    path = context.layout.llm_overrides_path
    original = context.scratch["settings.original_config"]
    old = render_bootstrap_control_file(original, LLM_OVERRIDES_FILENAME)
    if path.is_file() and path.read_text(encoding="utf-8") == old:
        path.write_text(
            render_bootstrap_control_file(config, LLM_OVERRIDES_FILENAME),
            encoding="utf-8",
        )


def changed_settings(
    saved: dict[str, Any], baseline: dict[str, Any], prefix: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], Any]]:
    """Leaves of ``saved`` that differ from ``baseline``; lists count as one value."""

    for key, value in saved.items():
        path = (*prefix, str(key))
        if key not in baseline:
            yield path, value
        elif isinstance(value, dict) and isinstance(baseline[key], dict):
            yield from changed_settings(value, baseline[key], path)
        elif value != baseline[key]:
            yield path, value


def _set_path(document: dict[str, Any], path: tuple[str, ...], value: Any) -> str:
    """Set ``value`` at ``path``; a problem message when the path is not a setting group here."""

    node: Any = document
    for index, key in enumerate(path[:-1]):
        child = node.get(key) if isinstance(node, dict) else None
        if child is None:
            child = {}
            node[key] = child
        if not isinstance(child, dict):
            return f"this version has no setting group {'.'.join(path[: index + 1])}"
        node = child
    node[path[-1]] = value
    return ""


def _relative_to_root(value: Any, root: str) -> Any:
    if isinstance(value, str) and (
        value == root or value.startswith(root.rstrip("/") + "/")
    ):
        return INSTANCE_ROOT_TOKEN + value[len(root.rstrip("/")) :]
    if isinstance(value, list):
        return [_relative_to_root(item, root) for item in value]
    if isinstance(value, dict):
        return {key: _relative_to_root(item, root) for key, item in value.items()}
    return value


def _under_root(value: Any, root: str) -> Any:
    if isinstance(value, str) and value.startswith(INSTANCE_ROOT_TOKEN):
        return root.rstrip("/") + value[len(INSTANCE_ROOT_TOKEN) :]
    if isinstance(value, list):
        return [_under_root(item, root) for item in value]
    if isinstance(value, dict):
        return {key: _under_root(item, root) for key, item in value.items()}
    return value


def _absolute_paths(value: Any) -> Iterator[str]:
    if isinstance(value, str) and value.startswith("/"):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _absolute_paths(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _absolute_paths(item)


# -- validating with this version's loader ---------------------------------------------


def _validated(document: dict[str, Any], config_path: Path) -> "GatewayInstanceConfig":
    from runtime_settings.instance_config import (
        GatewayInstanceConfig,
        _migrate_instance_config_dict,
    )

    migrated, _steps = _migrate_instance_config_dict(
        copy.deepcopy(document), source_path=config_path
    )
    config = GatewayInstanceConfig.model_validate(migrated)
    config._config_path = config_path
    return config


def _validation_failure(
    document: dict[str, Any], config_path: Path
) -> ValidationError | ValueError | None:
    try:
        _validated(document, config_path)
    except (ValidationError, ValueError) as exc:
        return exc
    return None


def _blame(
    failure: Exception, settings: list[SettingV1], refused: dict[str, str]
) -> dict[str, str]:
    """The carried settings an error names, with the reason, so they can be left out and the rest retried."""

    candidates = [setting for setting in settings if setting.dotted not in refused]
    if isinstance(failure, ValidationError):
        return _blame_locations(failure, candidates)
    message = str(failure)
    return {
        setting.dotted: f"this version does not accept it: {message}"
        for setting in candidates
        if setting.dotted in message
    }


def _blame_locations(
    failure: ValidationError, candidates: list[SettingV1]
) -> dict[str, str]:
    blamed: dict[str, str] = {}
    for error in failure.errors():
        location = tuple(str(part) for part in error.get("loc", ()))
        reason = f"this version does not accept it: {error.get('msg', 'invalid')}"
        blamed.update(
            {
                setting.dotted: reason
                for setting in candidates
                if _overlaps(setting.path, location)
            }
        )
    return blamed


def _kept_by_loader(
    config: "GatewayInstanceConfig",
    settings: list[SettingV1],
    refused: dict[str, str],
    root: str,
) -> tuple[dict[str, str], dict[str, str]]:
    """Settings the loader did not keep, and settings it kept with a different value.

    Parts of the configuration ignore unknown keys, so without this check a
    setting would be reported as imported while it silently disappeared.
    """

    saved = config.to_yaml_dict()
    dropped: dict[str, str] = {}
    changed: dict[str, str] = {}
    for setting in settings:
        if setting.dotted in refused:
            continue
        found, value = _lookup(saved, setting.path)
        if not found:
            dropped[setting.dotted] = "this version has no such setting"
        elif value != _under_root(setting.value, root):
            changed[setting.dotted] = f"this version stored it as {value!r}"
    return dropped, changed


def _lookup(document: dict[str, Any], path: tuple[str, ...]) -> tuple[bool, Any]:
    node: Any = document
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return False, None
        node = node[key]
    return True, node


def _overlaps(path: tuple[str, ...], location: tuple[str, ...]) -> bool:
    shorter = min(len(path), len(location))
    return shorter > 0 and path[:shorter] == location[:shorter]


def _require_storage_connection(
    config: "GatewayInstanceConfig", layout: Any
) -> str | None:
    """A PostgreSQL instance needs its new, empty database's connection string before the import."""

    from internal_credentials import parse_env_file
    from env_secrets import get_env_with_file_fallback
    from ua_kernel.transfer.errors import TransferError

    backends = {
        str(
            getattr(getattr(getattr(config, section, None), part, None), "backend", "")
            or ""
        )
        for section, part in _STORAGE_SECTIONS
    }
    if _POSTGRES_BACKEND not in backends:
        return None
    path = Path(config.launch.env_file_path or layout.team_env_path)
    env = (
        {}
        if config.launch.secrets_from_environment
        else parse_env_file(path)
        if path.is_file()
        else {}
    )
    env.update(
        {
            name: os.environ[name]
            for name in ("POSTGRES_DSN", "POSTGRES_DSN_FILE")
            if os.environ.get(name)
        }
    )
    dsn = get_env_with_file_fallback("POSTGRES_DSN", env=env)
    if dsn:
        return dsn
    raise TransferError(
        "This team used PostgreSQL. Create a new, empty database, put its connection string in POSTGRES_DSN "
        f"(in {layout.team_env_path} or the environment), and import again."
    )


@contextmanager
def storage_environment(context: ImportContext):
    """All section writers use the exact new database that the plan checked.

    Repository factories resolve storage from the process environment. The
    operator command temporarily supplies the planned DSN and restores both
    forms afterwards; bootstrap also saves this DSN for the next launch.
    """
    dsn = context.scratch.get("settings.postgres_dsn")
    if not dsn:
        yield
        return
    previous = {
        name: os.environ.get(name) for name in ("POSTGRES_DSN", "POSTGRES_DSN_FILE")
    }
    os.environ["POSTGRES_DSN"] = dsn
    os.environ.pop("POSTGRES_DSN_FILE", None)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def require_empty_postgres(context: ImportContext) -> None:
    """A fresh root must not point at a database holding another instance."""
    if context.existing or not context.scratch.get("settings.postgres_dsn"):
        return
    config = planned_config(context)
    # Resolve under the writer's environment, including the bundle's address.
    # Activity storage may use a separate server; inspect each distinct target.
    with storage_environment(context):
        stores = (
            config.manager_storage_settings,
            config.state_storage_settings,
            config.resolve_activity_collector_storage_settings(env=os.environ),
        )
        for dsn in dict.fromkeys(store.postgres_dsn for store in stores if store.postgres_dsn):
            _require_empty_postgres_database(dsn)


def _require_empty_postgres_database(dsn: str) -> None:
    from storage.postgres_connection import connect_postgres
    from storage.read_only import read_only_repositories
    from ua_kernel.transfer.errors import TransferError

    try:
        with read_only_repositories(), connect_postgres(dsn) as connection:
            present = connection.execute(
                "SELECT EXISTS (SELECT 1 FROM pg_catalog.pg_tables "
                "WHERE schemaname NOT IN ('pg_catalog', 'information_schema') "
                "AND schemaname NOT LIKE 'pg_toast%')"
            ).fetchone()[0]
    except Exception as exc:
        logger.error(
            "Cannot inspect destination database. event=team_transfer_database_check_failed error_type=%s",
            type(exc).__name__,
        )
        raise TransferError(
            f"The destination PostgreSQL database could not be checked ({type(exc).__name__}). Check its connection settings before importing."
        ) from exc
    if present:
        raise TransferError(
            "The destination PostgreSQL database already holds tables. Create an empty database for the first import; no records were written."
        )


def planned_config(context: ImportContext) -> "GatewayInstanceConfig":
    """The new instance's configuration as this section planned it.

    Later sections read storage locations and settings from it while planning,
    before ``apply`` has written ``instance_config.yaml``, and while applying.
    """

    from runtime_settings.instance_config import GatewayInstanceConfig

    config = context.scratch.get(_CONFIG_KEY)
    if not isinstance(config, GatewayInstanceConfig):
        from ua_kernel.transfer.errors import TransferError

        raise TransferError(
            "The settings section must be part of the import and come before this one."
        )
    return config


__all__ = [
    "INSTANCE_ROOT_TOKEN",
    "SettingV1",
    "SettingsSection",
    "changed_settings",
    "planned_config",
]


# V6 added agent.request_conflict_checks, V7 tool_policy.output_retention_days,
# V8 gateway.storage_warnings and V9 workspace.skill_installation.semantic_review
# (an older export leaves the review off). Their records keep the same shape and carry
# only values that differ from defaults, so old choices pass on unchanged and
# settings absent from an older export use the current defaults. V10 removed
# transport.presence_max_age_seconds (RETIRED_PRESENCE_SETTING): an older
# export's value for it is dropped. Version 9 is main's (0.9 releases, which
# still carry the presence setting, and from 0.9.14/0.9.15 may also carry
# agent.max_wait_minutes_without_approval, agent.max_wait_minutes_with_approval,
# agent.worker_pools.start_failure_backoff_seconds, and
# agent.worker_pools.start_failure_max_backoff_seconds); this branch's own
# pre-release version 9 had neither the presence setting nor the semantic-review
# settings, so the same step reads it. V11 removed agent.max_concurrent_top_level_tasks
# (RETIRED_CONCURRENCY_SETTING), which loaders before it ignored but left in saved
# files, so any earlier export may carry it: the same step drops it. V12 added
# transport.queues; an older export has none, so the new instance takes their defaults
# and the same step reads version 11. Version 12 also takes only a whole number from 1 to 5
# for transport.replicas, so the same step writes what earlier versions read as their count
# (0, which they read as one copy, "3", 1.0, true; runtime_settings.transport.upgraded_replicas).
# V13 added security_layer.api_request_user_agent; an older export omits it, so the new instance
# takes the browser-like default and the same step reads version 12.
# V14 added execution_control.ssh network guardrails, max_delegation_ttl_seconds and
# allow_password_bootstrap; an older export has none, so the new instance takes their
# defaults and the same step reads version 13.
# V15 added transport.nats.credential_lifetime_seconds (excluded via _INSTALLATION_SETTINGS);
# an older export has none, so the new instance keeps its own default and the same step reads version 14.
# V16 added agent.blob_retention_days and transport.queues.max_bytes.blobs; an older export has
# neither, so the new instance takes their defaults and the same step reads version 15.
# V17 added agent.max_wait_minutes_without_approval and agent.max_wait_minutes_with_approval;
# pre-0.9.14 exports omit both and take their defaults, while a 0.9.15 settings/9 export
# may already carry them and they travel unchanged. Because their ordering rule is a model validator on ``agent``, an invalid pair
# (or a conflict with the destination's existing limit on an existing-instance import) blames
# location ``("agent",)`` and refuses every carried ``agent.*`` setting together.
# V18 added security_layer.credential_catalog.notify_on_agent_capture; an older export has none,
# so the new instance takes its default (true) and the same step reads version 17.
# V19 added agent.tool_presentation; an older export has none, so the new instance takes the
# current default and the same step reads version 18.
# V20 removed the retired ua_attachments settings (RETIRED_UA_ATTACHMENTS_SETTINGS), replaced by
# protocol 1 UA1_BLOBS; an older export's values for them are dropped.
# V21 lowered agent.schedule_workers.retention_days default from 30 to 14 (and added its field
# description); an older export without an override takes the new 14-day default, while an explicit
# value travels unchanged.
# V22 added retention.* grouped database row retention periods (quiet_scheduled_runs_days=14,
# audit_history_days=90, activity_events_days=45, execution_records_days=60) and widened
# agent.schedule_workers.retention_days to allow 0..3650 (0 keeps forever); older exports take the
# new defaults while explicit choices travel unchanged.
# V23 added gateway.storage_warnings.team_step_gb (default 5 GB, 0 off); older exports omit it and
# take the 5 GB default while explicit choices travel unchanged.
# V24 added agent.memory.review.fact_summary_min_chars (default 400) and
# agent.memory.review.fact_summary_max_chars (default 240); older exports omit them and take their
# defaults while explicit choices travel unchanged.
# V25 removed retired NATS auth settings (RETIRED_NATS_AUTH_SETTINGS: transport.nats_user,
# transport.nats_password, transport.credentials_file), replaced by NATS operator mode; an older
# export's values for them are dropped.
# V26 added agent.allowed_topologies (default ['hub_and_spoke']); older exports omit it and take
# the default while explicit choices travel unchanged.
# V27 added agent.steering_account_wait_seconds (default 15), agent.steering_hold_seconds (default 300),
# and agent.steering_hold_margin_seconds (default 30); older exports omit them and take their defaults
# while explicit choices travel unchanged.
# V28 added agent.unreachable_overdue_seconds (default 86400, max 604800),
# agent.checkpoint_interval_seconds (default 300, max 300), and
# agent.cutoff_deadline_action (default 'partial_result'); older exports omit them and take their
# defaults while explicit choices travel unchanged.
# V29 raised the default of agent.knowledge.limits.new_pages_per_work from 10 to 20 (owner's decision
# 2026-12-08, so a request can write more team pages); an older export that omits it takes 20, and an
# explicit choice travels unchanged.
# V30 added agent.worker_pools.start_failure_backoff_seconds (default 10) and
# agent.worker_pools.start_failure_max_backoff_seconds (default 600, max 3600); older exports omit
# them and take their defaults, while a 0.9.15 settings/9 export may already carry them and they
# travel unchanged.
# V31 added transport.tls (ca_cert_path, client_cert_path, client_key_path, check_hostname) for
# external tls:// NATS connections; not carried (_INSTALLATION_SETTINGS), so older exports omit it
# and the destination installation keeps its own TLS paths.
# V32 added activity_collector.preview_max_chars (default 512), debug_preview_enabled (default
# False), debug_preview_max_chars (default 4096), and otlp_ingest_enabled (default True); older
# exports omit them and take their defaults while explicit choices travel unchanged.
# V33 removed retired mcp.legacy_sse settings (legacy MCP SSE transport was retired); older
# exports drop those keys on import.
# V34 added gateway.inbox_muted_notice_kinds (default []); older exports omit it and take []
# while explicit choices travel unchanged.
# V35 added llm.prompt_caching (enabled=True, strategy='auto', ttl='auto',
# upkeep_reasoning_effort='low') and per-agent-type llm.prompt_caching overrides; older exports
# omit it and take the current defaults while explicit choices travel unchanged.
# V36 retired agent.context_engine.thread_window.{recent_full_turns,per_turn_summary_max_tokens},
# changed conversation compaction defaults to llm_summarizing + watermark batching
# (max_recent_turns=None, workload_profile='chat', warm_compaction_enabled=True,
# compaction_timeout_seconds=45.0, optional token/turn bounds), and changed
# thread_window.max_turns_to_load default to None; older exports drop the retired keys on import
# and take the new defaults for omitted settings while explicit choices travel unchanged.


# V37 added agent.knowledge.catalog (enabled=True, token_budget=4000, max_expanded_pages=120,
# max_summary_chars=140); older exports omit it and take the defaults while explicit choices travel unchanged.


def _upgraded_settings(records: SectionRecords) -> SectionRecords:
    """An older export's records as version 37 reads them: retired settings dropped, a replica count as a whole number."""

    retired = {
        RETIRED_PRESENCE_SETTING,
        RETIRED_CONCURRENCY_SETTING,
        *RETIRED_UA_ATTACHMENTS_SETTINGS,
        *RETIRED_NATS_AUTH_SETTINGS,
        *RETIRED_LEGACY_SSE_SETTINGS,
        *RETIRED_THREAD_WINDOW_SETTINGS,
    }
    upgraded: SectionRecords = []
    for record in records:
        path = tuple(record.get("path", ()))
        if path in retired or is_retired_thread_window_setting_path(path):
            continue
        if path == REPLICAS_SETTING and (count := upgraded_replicas(record.get("value"))) is not None:
            record = {**record, "value": count}
        upgraded.append(record)
    return upgraded


for _source in (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36):
    SECTION_UPGRADES[(SettingsSection.name, _source, SettingsSection.schema_version)] = _upgraded_settings
TEAM_ID_RENAMES[SettingsSection.name] = _renamed_team_settings
