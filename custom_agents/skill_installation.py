"""Reviewed, content-bound agent installation of skills from public GitHub repos."""

from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import errno
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
from typing import Any, ClassVar, Literal, Mapping, Optional

from pydantic import BaseModel, ConfigDict, field_validator, model_validator
import yaml

from ua_kernel import safe_open
from access_control.changes import ChangeApproval
from ua_kernel.safe_open import UnsafePath
from old_file_cleanup import (
    FOLDER_FLAGS,
    SKIPPED_CANNOT_REMOVE,
    SKIPPED_NOT_FILE_OR_FOLDER,
    OldFilesRemoved,
    note_open_failure,
    note_skipped,
    remove_folder_tree,
    retention_cutoff,
)
from custom_agents.access_runtime import ActingAgent, acting_agent, runtime_access
from custom_agents.governance.authorized_operations import (
    FilePlanStore,
    GovernanceAuditEvent,
    canonical_json_sha256,
    model_digest,
)
from ua_kernel.atomic_io import atomic_write_bytes
from custom_agents.governance.runtime_adapters import LoggingGovernanceAuditSink
from custom_messages.contracts.access_v2 import ChangeApprovalMode, ChangeProposalV1, summary_line
from custom_messages.contracts.runtime_v1 import (
    AUTHORITY_MODE_AUTHORIZATION_DISABLED,
    AUTHORITY_MODE_PERSON_APPROVAL,
    TEAM_ARCHITECT_AGENT_TYPE,
)
from custom_messages.contracts.common_v1 import (
    utc_now,
)
from custom_agents.runtime_paths import resolve_runtime_instance_root
from custom_agents._ports import SKILL_REPOSITORY_PORT
from ua_kernel.ports.skill_repository import (
    DEFAULT_SAFE_MAX_SCORE,
    MAX_REPOSITORY_BYTES,
    SCANNER_TIMEOUT_SECONDS,
    SkillCandidate,
    SkillSelectionRequired,
    SkillTreeManifest,
)
from ua_kernel.skill_urls import validate_github_repository_url
from id_generation import new_id, new_id_suffix
from ua_kernel.instance_layout import InstanceLayout
from runtime_settings.skill_assessment import SkillSemanticReviewSettings
from custom_agents.skill_semantic_review import (
    assess_skill,
    configuration_digest,
    refusal_message,
    validate_report,
)


logger = logging.getLogger(__name__)

# Version 2: applied through apply_change (access_control.changes).
# Version 3: bind optional semantic assessment and its policy/configuration.
SKILL_INSTALLATION_PLAN_SCHEMA_VERSION = 3
# Long enough for a person to approve later; the artifact and destination
# checks still refuse a plan that became stale.
SKILL_INSTALLATION_PLAN_TTL_SECONDS = 24 * 60 * 60
TEAM_SKILL_INSTALL_CHANGE_KIND = "team_skill_install"
DEFAULT_SKILLSPECTOR_EXECUTABLE = "skillspector"
SKILL_STAGING_RETENTION_DAYS = 7
_CHANGE_ID_PATTERN = re.compile(r"skill_install_[0-9a-f]{12}\Z")
_UNINSTALL_CHANGE_ID_PATTERN = re.compile(r"skill_uninstall_[0-9a-f]{12}\Z")
_MAX_STAGED_PLAN_JSON_BYTES = 2 * 1024 * 1024
_PLAN_READ_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
_SKIPPED_CORRUPT_PLAN = "corrupt_plan"
_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}\Z")
# The staging gate's log line (_require_assessment_passed): identifiers and the
# report's codes only, never file names, details or provider text.
_REVIEW_LOG_FIELDS = (
    "change_id=%s skill_name=%s artifact_tree_sha256=%s task_id=%s agent_id=%s mode=%s "
    "status=%s reason=%s error_type=%s provider=%s model_id=%s"
)


@dataclass(frozen=True)
class SkillInstallationSettings:
    enabled: bool = True
    scanner_executable: str = DEFAULT_SKILLSPECTOR_EXECUTABLE
    scanner_timeout_seconds: int = SCANNER_TIMEOUT_SECONDS
    safe_max_score: int = DEFAULT_SAFE_MAX_SCORE
    plan_ttl_seconds: int = SKILL_INSTALLATION_PLAN_TTL_SECONDS
    max_repository_bytes: int = MAX_REPOSITORY_BYTES
    semantic_review: SkillSemanticReviewSettings = field(default_factory=SkillSemanticReviewSettings)

    @classmethod
    def from_mapping(
        cls, value: Optional[Mapping[str, Any]]
    ) -> "SkillInstallationSettings":
        payload = dict(value or {})
        enabled = payload.get("enabled", True)
        if not isinstance(enabled, bool):
            normalized = str(enabled).strip().lower()
            if normalized not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
                raise ValueError("skill_installation.enabled must be a boolean")
            enabled = normalized in {"true", "1", "yes", "on"}
        scanner = str(
            payload.get("scanner_executable", DEFAULT_SKILLSPECTOR_EXECUTABLE) or ""
        ).strip()
        if not scanner:
            raise ValueError("skill_installation.scanner_executable must not be empty")
        timeout = int(payload.get("scanner_timeout_seconds", SCANNER_TIMEOUT_SECONDS))
        score = int(payload.get("safe_max_score", DEFAULT_SAFE_MAX_SCORE))
        ttl = int(payload.get("plan_ttl_seconds", SKILL_INSTALLATION_PLAN_TTL_SECONDS))
        repository_bytes = int(
            payload.get("max_repository_bytes", MAX_REPOSITORY_BYTES)
        )
        if timeout < 10 or timeout > 900:
            raise ValueError(
                "skill_installation.scanner_timeout_seconds must be between 10 and 900"
            )
        if score < 0 or score > 20:
            raise ValueError(
                "skill_installation.safe_max_score must be between 0 and 20"
            )
        if ttl < 60 or ttl > 86400:
            raise ValueError(
                "skill_installation.plan_ttl_seconds must be between 60 and 86400"
            )
        if repository_bytes < 1024 * 1024 or repository_bytes > 1024 * 1024 * 1024:
            raise ValueError(
                "skill_installation.max_repository_bytes must be between 1 MiB and 1 GiB"
            )
        return cls(
            enabled=enabled,
            scanner_executable=scanner,
            scanner_timeout_seconds=timeout,
            safe_max_score=score,
            plan_ttl_seconds=ttl,
            max_repository_bytes=repository_bytes,
            semantic_review=SkillSemanticReviewSettings.model_validate(payload.get("semantic_review") or {}),
        )


@dataclass(frozen=True)
class SkillInstallationPaths:
    instance_root: Path
    root: Path
    quarantine: Path
    plans: Path
    reports: Path
    receipts: Path
    installed: Path
    attestations: Path
    uninstallation_plans: Path
    uninstallation_receipts: Path
    removed: Path

    def ensure(self) -> None:
        for path in (
            self.root,
            self.quarantine,
            self.plans,
            self.reports,
            self.receipts,
            self.installed,
            self.attestations,
            self.uninstallation_plans,
            self.uninstallation_receipts,
            self.removed,
        ):
            path.mkdir(parents=True, mode=0o700, exist_ok=True)


class SkillInstallScanEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scanner_name: str
    scanner_version: str
    mode: Literal["static_no_llm"]
    score: int
    severity: Literal["LOW"]
    recommendation: Literal["SAFE"]
    issue_count: int
    report_sha256: str
    report_path: str

    @field_validator("report_sha256")
    @classmethod
    def _validate_report_digest(cls, value: str) -> str:
        return SKILL_REPOSITORY_PORT.require().verify_sha256(value, field_name="report_sha256")


class SkillSemanticReviewEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["not_configured", "completed"]
    configuration_sha256: str
    report_sha256: str
    report_path: str

    @field_validator("configuration_sha256", "report_sha256")
    @classmethod
    def _validate_digest(cls, value: str) -> str:
        return SKILL_REPOSITORY_PORT.require().verify_sha256(value, field_name="semantic_review_digest")


class SkillInstallPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = SKILL_INSTALLATION_PLAN_SCHEMA_VERSION
    change_id: str
    plan_digest: str = ""
    created_at_utc: datetime
    expires_at_utc: datetime
    actor_principal_id: str
    actor_named_agent_type: str
    team_id: str
    owner_canonical_user_id: str
    source_task_id: str
    authority_mode: Literal["person_approval", "authorization_disabled_agreement"]
    # "github": a public repository at an exact commit. "team_draft": a folder an
    # agent prepared in its task folders; creating or replacing a team skill
    # goes through this same scan and review (team skills live where agents
    # cannot write them).
    source_kind: Literal["github", "team_draft"] = "github"
    repository_url: Optional[str] = None
    commit_sha: Optional[str] = None
    draft_source_path: Optional[str] = None
    # Set when the plan replaces an installed team skill of the same name; the
    # installed tree must still match this digest at apply time.
    replaces_tree_sha256: Optional[str] = None
    skill_name: str
    skill_relative_path: str
    artifact_path: str
    artifact_tree_sha256: str
    artifact_file_count: int
    artifact_total_bytes: int
    destination_path: str
    scan: SkillInstallScanEvidence
    semantic_review: SkillSemanticReviewEvidence

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: int) -> int:
        if int(value) != SKILL_INSTALLATION_PLAN_SCHEMA_VERSION:
            raise ValueError(
                f"Only skill installation plan schema version {SKILL_INSTALLATION_PLAN_SCHEMA_VERSION} is supported; stage a fresh plan."
            )
        return int(value)

    @field_validator("change_id")
    @classmethod
    def _validate_change_id(cls, value: str) -> str:
        normalized = str(value or "").strip()
        if not _CHANGE_ID_PATTERN.fullmatch(normalized):
            raise ValueError("Invalid skill installation change id.")
        return normalized

    @field_validator("plan_digest", "artifact_tree_sha256")
    @classmethod
    def _validate_digests(cls, value: str, info: Any) -> str:
        if info.field_name == "plan_digest" and value == "":
            return value
        return SKILL_REPOSITORY_PORT.require().verify_sha256(value, field_name=info.field_name)

    @field_validator("commit_sha")
    @classmethod
    def _validate_commit(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        normalized = str(value or "").strip().lower()
        if not _COMMIT_PATTERN.fullmatch(normalized):
            raise ValueError("commit_sha must be a 40-character lowercase Git commit")
        return normalized

    @model_validator(mode="after")
    def _validate_source(self) -> "SkillInstallPlan":
        if self.source_kind == "github":
            if not self.repository_url or not self.commit_sha:
                raise ValueError("A GitHub skill plan needs repository_url and commit_sha.")
            if self.draft_source_path or self.replaces_tree_sha256:
                raise ValueError("A GitHub skill plan cannot carry draft fields.")
        elif not self.draft_source_path or self.repository_url or self.commit_sha:
            raise ValueError("A team draft plan needs draft_source_path and no repository.")
        return self

    @property
    def replaces_existing(self) -> bool:
        return self.replaces_tree_sha256 is not None

    @property
    def source_description(self) -> str:
        if self.source_kind == "team_draft":
            return f"team draft {self.draft_source_path}"
        return f"{self.repository_url}@{self.commit_sha}:{self.skill_relative_path}"


def resolve_skill_installation_paths(agent: Any) -> SkillInstallationPaths:
    instance_root = resolve_runtime_instance_root(
        instance_root=getattr(agent, "instance_root", None),
        bootstrap_config=dict(getattr(agent, "bootstrap_config", {}) or {}),
        instance_config_path=getattr(agent, "instance_config_path", None),
        workspace_dir=getattr(agent, "workspace_dir", None),
    )
    if not instance_root:
        raise RuntimeError(
            "Skill installation requires a resolvable runtime instance root."
        )
    root_path = Path(instance_root).expanduser().resolve()
    runtime_root = InstanceLayout.at(root_path).skill_installation_dir
    workspace_raw = str(getattr(agent, "workspace_dir", "") or "").strip()
    if workspace_raw:
        workspace = Path(workspace_raw).expanduser().resolve()
        if runtime_root == workspace or workspace in runtime_root.parents:
            raise RuntimeError(
                "Managed skill installation storage must live outside the agent workspace."
            )
    return SkillInstallationPaths(
        instance_root=root_path,
        root=runtime_root,
        quarantine=runtime_root / "quarantine",
        plans=runtime_root / "plans",
        reports=runtime_root / "reports",
        receipts=runtime_root / "receipts",
        installed=runtime_root / "installed",
        attestations=runtime_root / "attestations",
        uninstallation_plans=runtime_root / "uninstallation-plans",
        uninstallation_receipts=runtime_root / "uninstallation-receipts",
        removed=runtime_root / "removed",
    )


def managed_skill_directory_for_runtime_config(config: Mapping[str, Any]) -> Path:
    """Resolve/create the shared managed source before constructing AgentSkills."""

    settings = SkillInstallationSettings.from_mapping(
        config.get("skill_installation_config")
    )
    bootstrap = dict(config.get("bootstrap_config", {}) or {})
    instance_root = resolve_runtime_instance_root(
        instance_root=config.get("instance_root"),
        bootstrap_config=bootstrap,
        instance_config_path=config.get("instance_config_path"),
        workspace_dir=config.get("workspace_dir"),
    )
    if not instance_root:
        raise RuntimeError(
            "Skill installation requires a resolvable runtime instance root."
        )
    installed = InstanceLayout.at(instance_root).installed_skills_dir
    if settings.enabled:
        installed.mkdir(parents=True, mode=0o700, exist_ok=True)
    return installed


def _candidate_payload(candidate: SkillCandidate) -> dict[str, str]:
    return candidate.as_dict()


def _unmanaged_skill_names(agent: Any, paths: SkillInstallationPaths) -> set[str]:
    """Names of loaded skills that did not come through reviewed installation."""

    managed = {
        item.name.casefold()
        for item in paths.installed.iterdir()
        if item.is_dir() and not item.name.startswith(".")
    } if paths.installed.is_dir() else set()
    managed_names = _skill_names_in([str(paths.installed)])
    return _existing_skill_names(agent) - managed_names - managed


def _existing_skill_names(agent: Any) -> set[str]:
    sources = [
        str(getattr(agent, "skills_dir", "") or ""),
        *(
            str(item)
            for item in (getattr(agent, "additional_skill_directories", []) or [])
        ),
    ]
    try:
        sources.append(str(resolve_skill_installation_paths(agent).installed))
    except RuntimeError:
        # Some isolated callers do not have an instance root. Their configured
        # sources are still checked, while installation itself remains disabled.
        pass
    return _skill_names_in(sources)


def _skill_definitions(raw_source: str) -> list[Path]:
    """The SKILL.md files one source names: the file itself, or every one below a folder."""

    if not raw_source:
        return []
    source = Path(raw_source).expanduser()
    if not source.exists():
        return []
    found = [source] if source.is_file() else source.rglob("SKILL.md")
    definitions = [(item / "SKILL.md") if item.is_dir() else item for item in found]
    return [item for item in definitions if item.is_file()]


def _declared_skill_name(definition: Path) -> str:
    """The ``name`` in a SKILL.md front matter, or its folder's name when it declares none."""

    try:
        text = definition.read_text(encoding="utf-8")
        if not text.startswith("---"):
            return definition.parent.name
        lines = text.splitlines()
        metadata = yaml.safe_load("\n".join(lines[1 : lines.index("---", 1)])) or {}
        return str(metadata.get("name") or definition.parent.name).strip()
    except (OSError, ValueError, yaml.YAMLError, AttributeError) as exc:
        logger.warning(
            "Could not read a skill's front matter; using its folder name. "
            "event=skill_front_matter_unreadable path=%s error=%s",
            definition,
            exc,
        )
        return definition.parent.name


def _skill_names_in(sources: list[str]) -> set[str]:
    """Case-folded names of the skills in these sources, for conflict checks."""

    names = {_declared_skill_name(definition) for raw in sources for definition in _skill_definitions(raw)}
    return {name.casefold() for name in names if name}


class SkillInstallationService:
    """Stage, apply (after approval), and inspect one exact reviewed skill artifact.

    Team skills are team-owned (decision L2): an administrator may let the team
    lead manage them (a grant on ``fn:team_skills``), and otherwise a person
    approves each exact install in the Inbox (``access_control.changes``).
    """

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self.audit = LoggingGovernanceAuditSink()

    @staticmethod
    def _plan_store(paths: SkillInstallationPaths) -> FilePlanStore[SkillInstallPlan]:
        return FilePlanStore(
            paths.plans,
            SkillInstallPlan,
            change_id_pattern=_CHANGE_ID_PATTERN,
            invalid_change_id_message="Invalid skill installation change id.",
            missing_plan_message="Skill installation plan was not found: {change_id}",
        )

    def stage(
        self,
        *,
        repository_url: str,
        skill_name: str = "",
        skill_path: str = "",
    ) -> dict[str, Any]:
        settings = self._settings()
        self._require_enabled(settings)
        actor, task_id = self._staging_identity()
        canonical_url = validate_github_repository_url(repository_url)
        paths = resolve_skill_installation_paths(self.agent)
        paths.ensure()
        change_id = new_id("skill_install")
        quarantine = paths.quarantine / change_id
        checkout = quarantine / "checkout"
        artifact = quarantine / "artifact"
        quarantine.mkdir(mode=0o700)
        try:
            repo = SKILL_REPOSITORY_PORT.require()
            commit_sha = repo.clone_public_github_repository(
                canonical_url,
                checkout,
                max_repository_bytes=settings.max_repository_bytes,
            )
            candidates = repo.discover_skill_candidates(checkout)
            try:
                selected = repo.select_skill_candidate(
                    candidates,
                    skill_name=skill_name,
                    skill_path=skill_path,
                )
            except SkillSelectionRequired as exc:
                result = {
                    "status": "selection_required",
                    "repository_url": canonical_url,
                    "commit_sha": commit_sha,
                    "candidates": [_candidate_payload(item) for item in exc.candidates],
                    "next_step": (
                        "Call plan_skill_installation again with the exact skill_path. "
                        "The repository will be resolved and scanned afresh."
                    ),
                }
                shutil.rmtree(quarantine, ignore_errors=True)
                return result
            source = checkout / PurePosixPath(selected.relative_path)
            source = source.resolve()
            if checkout.resolve() not in source.parents:
                raise PermissionError(
                    "Selected skill path escaped the repository checkout."
                )
            manifest = repo.copy_skill_to_quarantine(source, artifact)
            if selected.name.casefold() in _existing_skill_names(self.agent):
                raise ValueError(
                    f"A loaded skill already uses semantic name {selected.name!r}; skill names must be unique."
                )
            destination = paths.installed / selected.name
            if destination.exists() or destination.is_symlink():
                raise ValueError(
                    f"Managed skill destination already exists: {destination}"
                )
            scan = repo.scan_skill_with_skillspector(
                artifact,
                scanner_executable=settings.scanner_executable,
                safe_max_score=settings.safe_max_score,
                timeout_seconds=settings.scanner_timeout_seconds,
            )
            report_path = paths.reports / f"{change_id}.json"
            report_bytes = (
                json.dumps(scan.report, indent=2, sort_keys=True) + "\n"
            ).encode("utf-8")
            atomic_write_bytes(report_path, report_bytes, immutable=True)
            semantic = self._assess_artifact(change_id, artifact, manifest, settings, paths)
            public_report_path = self._write_public_report(
                change_id=change_id,
                source=f"{canonical_url}@{commit_sha}:{selected.relative_path}",
                scan_report=dict(scan.report),
                semantic_report=semantic,
            )
            self._require_assessment_passed(
                semantic,
                change_id=change_id,
                skill_name=selected.name,
                task_id=task_id,
                manifest=manifest,
                settings=settings.semantic_review,
                public_report=public_report_path,
            )
            now = utc_now()
            authority_mode = self._authority_mode()
            plan = SkillInstallPlan(
                change_id=change_id,
                created_at_utc=now,
                expires_at_utc=now + timedelta(seconds=settings.plan_ttl_seconds),
                actor_principal_id=actor.agent.agent_id,
                actor_named_agent_type=actor.agent.agent_type,
                team_id=actor.agent.team_id,
                owner_canonical_user_id=actor.person_id or "",
                source_task_id=task_id,
                authority_mode=authority_mode,
                repository_url=canonical_url,
                commit_sha=commit_sha,
                skill_name=selected.name,
                skill_relative_path=selected.relative_path,
                artifact_path=str(artifact),
                artifact_tree_sha256=manifest.tree_sha256,
                artifact_file_count=len(manifest.entries),
                artifact_total_bytes=manifest.total_bytes,
                destination_path=str(destination),
                scan=SkillInstallScanEvidence(
                    **scan.summary(),
                    report_path=str(report_path),
                ),
                semantic_review=self._assessment_evidence(change_id, semantic, paths),
            )
            shutil.rmtree(checkout, ignore_errors=True)
            return self._save_staged_plan(
                plan, paths, scan=scan, public_report_path=public_report_path
            )
        except SkillSelectionRequired:
            raise
        except Exception:
            shutil.rmtree(quarantine, ignore_errors=True)
            raise
        finally:
            if checkout.exists() and not artifact.exists():
                shutil.rmtree(checkout, ignore_errors=True)

    def stage_draft(
        self,
        *,
        draft_path: str,
        replace_existing: bool = False,
    ) -> dict[str, Any]:
        """Stage a new or changed team skill from a draft folder.

        Team skills load into every agent, so agents cannot write them; a draft
        in the task's own folders goes through the same quarantine, SkillSpector
        scan, one-use approval, and attested install as a GitHub skill.
        Replacing an installed team skill keeps the old version recoverable.
        """

        settings = self._settings()
        self._require_enabled(settings)
        actor, task_id = self._staging_identity()
        from custom_agents._ports import SANDBOX_WORKSPACE_IO_PORT

        sandbox_io = SANDBOX_WORKSPACE_IO_PORT.require()
        location, entry = sandbox_io.file_status(draft_path, agent=self.agent)
        source = location.path
        if sandbox_io.readable_skill_dir(source, self.agent) is not None:
            # Installed skills are readable, but a proposal must be a copy the
            # agent edited in its own folders, so the diff shows what changed.
            raise ValueError(
                "A skill draft must be in this task's folders. Copy the installed "
                "skill into your folder, edit the copy, then propose it with "
                "replace_existing=true."
            )
        if entry is None or not stat.S_ISDIR(entry.st_mode):
            # A link is reported as a link, never followed (custom_tools.file_access).
            raise ValueError(f"The skill draft must be a folder: {source}")
        paths = resolve_skill_installation_paths(self.agent)
        paths.ensure()
        change_id = new_id("skill_install")
        quarantine = paths.quarantine / change_id
        artifact = quarantine / "artifact"
        quarantine.mkdir(mode=0o700)
        try:
            repo = SKILL_REPOSITORY_PORT.require()
            name = repo.read_skill_name(source)
            manifest = repo.copy_skill_to_quarantine(source, artifact)
            destination = paths.installed / name
            replaced_digest, changes = self._draft_replacement(
                name, paths, destination, manifest, replace_existing=replace_existing
            )
            scan = repo.scan_skill_with_skillspector(
                artifact,
                scanner_executable=settings.scanner_executable,
                safe_max_score=settings.safe_max_score,
                timeout_seconds=settings.scanner_timeout_seconds,
            )
            report_path = paths.reports / f"{change_id}.json"
            atomic_write_bytes(
                report_path,
                (json.dumps(scan.report, indent=2, sort_keys=True) + "\n").encode("utf-8"),
                immutable=True,
            )
            semantic = self._assess_artifact(change_id, artifact, manifest, settings, paths)
            public_report_path = self._write_public_report(
                change_id=change_id,
                source=f"team draft {source}",
                scan_report=dict(scan.report),
                semantic_report=semantic,
            )
            self._require_assessment_passed(
                semantic,
                change_id=change_id,
                skill_name=name,
                task_id=task_id,
                manifest=manifest,
                settings=settings.semantic_review,
                public_report=public_report_path,
            )
            now = utc_now()
            authority_mode = self._authority_mode()
            plan = SkillInstallPlan(
                change_id=change_id,
                created_at_utc=now,
                expires_at_utc=now + timedelta(seconds=settings.plan_ttl_seconds),
                actor_principal_id=actor.agent.agent_id,
                actor_named_agent_type=actor.agent.agent_type,
                team_id=actor.agent.team_id,
                owner_canonical_user_id=actor.person_id or "",
                source_task_id=task_id,
                authority_mode=authority_mode,
                source_kind="team_draft",
                draft_source_path=str(source),
                replaces_tree_sha256=replaced_digest,
                skill_name=name,
                skill_relative_path=".",
                artifact_path=str(artifact),
                artifact_tree_sha256=manifest.tree_sha256,
                artifact_file_count=len(manifest.entries),
                artifact_total_bytes=manifest.total_bytes,
                destination_path=str(destination),
                scan=SkillInstallScanEvidence(**scan.summary(), report_path=str(report_path)),
                semantic_review=self._assessment_evidence(change_id, semantic, paths),
            )
            result = self._save_staged_plan(
                plan, paths, scan=scan, public_report_path=public_report_path
            )
            return {**result, "changes": changes}
        except Exception:
            shutil.rmtree(quarantine, ignore_errors=True)
            raise

    def _assess_artifact(
        self,
        change_id: str,
        artifact: Path,
        manifest: SkillTreeManifest,
        settings: SkillInstallationSettings,
        paths: SkillInstallationPaths,
    ) -> dict[str, Any]:
        report = assess_skill(self.agent, artifact, manifest, settings.semantic_review)
        atomic_write_bytes(
            paths.reports / f"{change_id}.semantic.json",
            (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8"),
            immutable=True,
        )
        if SKILL_REPOSITORY_PORT.require().build_skill_tree_manifest(artifact) != manifest:
            logger.warning(
                "A quarantined skill changed during its review; nothing was proposed. "
                "event=skill_quarantine_changed_during_review change_id=%s artifact_tree_sha256=%s",
                change_id,
                manifest.tree_sha256,
            )
            raise PermissionError("Quarantined skill changed during security assessment.")
        return report

    def _require_assessment_passed(
        self,
        report: dict[str, Any],
        *,
        change_id: str,
        skill_name: str,
        task_id: str,
        manifest: SkillTreeManifest,
        settings: SkillSemanticReviewSettings,
        public_report: Optional[Path],
    ) -> None:
        """The staging gate: apply's own check (``validate_report``), with one log line for the outcome.

        Runs after the public report is written, so the person can read why a
        refused skill was not proposed; a refusal saves no plan.
        """

        fields = (
            change_id,
            skill_name,  # validated by the skill repository's name pattern
            manifest.tree_sha256,
            task_id,
            getattr(self.agent, "id", None),
            settings.mode,
            report.get("status"),
            report.get("reason"),
            report.get("error_type") or "-",
            report.get("provider") or "-",
            report.get("model_id") or "-",
        )
        try:
            validate_report(report, manifest.tree_sha256, {entry.path for entry in manifest.entries}, settings)
        except ValueError as exc:
            logger.warning(
                "A skill was not proposed: its review did not pass the staging gate. "
                "event=skill_semantic_review_refused " + _REVIEW_LOG_FIELDS,
                *fields,
            )
            raise PermissionError(refusal_message(report, public_report)) from exc
        logger.info(
            "A skill's review passed the staging gate. event=skill_semantic_review_finished " + _REVIEW_LOG_FIELDS,
            *fields,
        )

    @staticmethod
    def _assessment_evidence(
        change_id: str, report: dict[str, Any], paths: SkillInstallationPaths
    ) -> SkillSemanticReviewEvidence:
        return SkillSemanticReviewEvidence(
            status=report["status"], configuration_sha256=report["configuration_sha256"],
            report_sha256=canonical_json_sha256(report),
            report_path=str(paths.reports / f"{change_id}.semantic.json"),
        )

    def _draft_replacement(
        self,
        name: str,
        paths: SkillInstallationPaths,
        destination: Path,
        manifest: Any,
        *,
        replace_existing: bool,
    ) -> tuple[Optional[str], dict[str, Any]]:
        """The installed digest being replaced (None for a new skill) and a diff."""

        if name.casefold() in _unmanaged_skill_names(self.agent, paths):
            raise ValueError(
                f"{name!r} is a built-in or operator-provided skill. Team skill changes can "
                "create new skills or replace skills installed through review; choose another name."
            )
        if not (destination.exists() or destination.is_symlink()):
            if replace_existing:
                raise ValueError(f"There is no installed team skill named {name!r} to replace.")
            return None, {"kind": "new_skill", "files": [e.path for e in manifest.entries]}
        if not replace_existing:
            raise ValueError(
                f"A team skill named {name!r} is already installed. Pass replace_existing=true "
                "to propose replacing it."
            )
        installed_digest = verify_managed_skill_attestation_paths(
            skill_path=destination,
            installed_root=paths.installed,
            attestations_root=paths.attestations,
        )
        before = {e.path: e.sha256 for e in SKILL_REPOSITORY_PORT.require().build_skill_tree_manifest(destination).entries}
        after = {e.path: e.sha256 for e in manifest.entries}
        return installed_digest, {
            "kind": "replacement",
            "added": sorted(set(after) - set(before)),
            "removed": sorted(set(before) - set(after)),
            "changed": sorted(p for p in set(before) & set(after) if before[p] != after[p]),
        }

    def _verify_destination_state(
        self, plan: SkillInstallPlan, paths: SkillInstallationPaths, destination: Path
    ) -> None:
        """The destination is free for a new skill, or still the reviewed version."""

        if plan.skill_name.casefold() in _unmanaged_skill_names(self.agent, paths):
            raise PermissionError(
                "A loaded skill now collides with this plan's semantic name."
            )
        exists = destination.exists() or destination.is_symlink()
        if not plan.replaces_existing:
            if exists or plan.skill_name.casefold() in _existing_skill_names(self.agent):
                raise PermissionError("Skill installation destination already exists.")
            return
        if not exists:
            raise PermissionError("The team skill this plan replaces is no longer installed.")
        current = verify_managed_skill_attestation_paths(
            skill_path=destination,
            installed_root=paths.installed,
            attestations_root=paths.attestations,
        )
        if current != plan.replaces_tree_sha256:
            raise PermissionError(
                "The installed team skill changed after this replacement was reviewed."
            )

    def _save_staged_plan(
        self,
        plan: SkillInstallPlan,
        paths: SkillInstallationPaths,
        *,
        scan: Any,
        public_report_path: Optional[Path],
    ) -> dict[str, Any]:
        plan = plan.model_copy(update={"plan_digest": model_digest(plan)})
        plan_path = self._plan_store(paths).save(plan)
        self.audit.record(
            GovernanceAuditEvent(
                operation="skill_installation",
                phase="staged",
                change_id=plan.change_id,
                plan_digest=plan.plan_digest,
                task_id=plan.source_task_id,
                authority_mode=plan.authority_mode,
            )
        )
        return {
            **plan.model_dump(mode="json"),
            "status": "safe_pending_approval",
            "plan_path": str(plan_path),
            "scan_report_artifact": str(public_report_path) if public_report_path else None,
            "scan_issues": list(scan.report.get("issues") or []),
            "semantic_review_configuration": {
                "setting": "workspace.skill_installation.semantic_review.mode",
                "choices": ["off", "task_model"],
                "notice": (
                    "off: only the local checks run. task_model: the task's own model also reviews the skill, "
                    "and a review that does not finish refuses the plan."
                ),
            },
            "next_step": (
                "Present the scan result and findings to the person, then call apply_change(change_id, reason). "
                "If you may manage team skills it installs at once and administrators are told; otherwise a "
                "person approves the exact install in the Inbox."
                if plan.authority_mode == AUTHORITY_MODE_PERSON_APPROVAL
                else "Present the scan result, get the person's agreement in the conversation, then call "
                "apply_change(change_id, reason, confirmed=true)."
            ),
        }

    def _staging_identity(self) -> tuple[ActingAgent, str]:
        actor = acting_agent(self.agent)
        if actor.agent.agent_type != TEAM_ARCHITECT_AGENT_TYPE:
            raise PermissionError("Only TeamArchitect may install or change team skills.")
        if not actor.person_id:
            raise PermissionError("Team skill changes must be staged while TeamArchitect works for a person.")
        if not actor.task_id:
            raise PermissionError("Team skill changes must be staged from an active task.")
        return actor, actor.task_id

    def load_plan(self, change_id: str) -> SkillInstallPlan:
        paths = resolve_skill_installation_paths(self.agent)
        plan = self._plan_store(paths).load(str(change_id or "").strip())
        if plan.authority_mode != self._authority_mode():
            raise PermissionError("Authorization was turned on or off after planning; stage and scan a fresh plan.")
        self._verify_plan(plan, actor=acting_agent(self.agent))
        return plan

    def _verify_current(self, plan: SkillInstallPlan, paths: SkillInstallationPaths) -> Path:
        """The plan can still apply: not applied yet, the scanned files and the destination unchanged.

        Runs before a person is asked (``describe``) and again when applying,
        so nobody approves a change that can only fail. Returns the destination.
        """

        if (paths.receipts / f"{plan.change_id}.json").exists():
            raise FileExistsError(f"Skill installation plan {plan.change_id} was already applied.")
        review_settings = self._settings().semantic_review
        if plan.semantic_review.configuration_sha256 != configuration_digest(review_settings):
            raise PermissionError("Semantic review settings changed after scanning; stage a fresh plan.")
        self._verify_artifact_and_report(plan, review_settings)
        destination = Path(plan.destination_path).resolve()
        if destination != (paths.installed / plan.skill_name).resolve():
            raise PermissionError("Skill installation destination no longer matches the runtime-owned path.")
        self._verify_destination_state(plan, paths, destination)
        return destination

    def describe(self, change_id: str) -> ChangeProposalV1:
        plan = self.load_plan(change_id)
        self._verify_current(plan, resolve_skill_installation_paths(self.agent))
        verb = "Replace" if plan.replaces_existing else "Install"
        issues = plan.scan.model_dump(mode="json")
        return ChangeProposalV1(
            kind=TEAM_SKILL_INSTALL_CHANGE_KIND,
            change_id=plan.change_id,
            plan_digest=plan.plan_digest,
            title=f"{verb} the team skill {plan.skill_name}",
            summary=summary_line(
                f"{verb} the team skill {plan.skill_name} (security scan: {issues.get('verdict') or 'passed'}). "
                "Takes effect now."
            ),
            effect=(
                f"{verb}s the team skill {plan.skill_name} from {plan.source_description}.",
                f"{plan.artifact_file_count} files, {plan.artifact_total_bytes} bytes; security scan: "
                f"{issues.get('verdict') or 'passed'} (score {issues.get('score', 'n/a')}).",
                "Skills give agents instructions, not access; running their scripts still needs code access.",
                "The task's model reviewed the skill and found nothing above LOW."
                if plan.semantic_review.status == "completed"
                else "Model review is turned off (semantic_review.mode: off); only the local scanner checks ran.",
            ),
        )

    def apply(self, change_id: str, approval: ChangeApproval) -> dict[str, Any]:
        """Install an approved plan (only the change mechanism calls this)."""

        settings = self._settings()
        self._require_enabled(settings)
        paths = resolve_skill_installation_paths(self.agent)
        paths.ensure()
        normalized = str(change_id or "").strip()
        receipt_path = paths.receipts / f"{normalized}.json"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            return {
                "error": "Skill installation plan was already applied.",
                "reason_code": "skill_installation_replay",
                "change_id": normalized,
                "receipt": receipt,
            }
        plan = self.load_plan(normalized)
        agreement = approval.mode is ChangeApprovalMode.AGREEMENT
        if agreement != (plan.authority_mode == AUTHORITY_MODE_AUTHORIZATION_DISABLED):
            raise PermissionError("This plan needs approval or held access, not agreement (or the reverse).")
        destination = self._verify_current(plan, paths)
        authority = {"mode": plan.authority_mode, "approval": approval.record()}

        installed_manifest = self._install_atomically(plan, paths)
        applied_at = utc_now()
        receipt = {
            "schema_version": SKILL_INSTALLATION_PLAN_SCHEMA_VERSION,
            "receipt_id": new_id("skill_inst_rcpt"),
            "change_id": plan.change_id,
            "plan_digest": plan.plan_digest,
            "applied_at_utc": applied_at.isoformat(),
            "actor_principal_id": plan.actor_principal_id,
            "team_id": plan.team_id,
            "skill_name": plan.skill_name,
            "source_kind": plan.source_kind,
            "repository_url": plan.repository_url,
            "commit_sha": plan.commit_sha,
            "draft_source_path": plan.draft_source_path,
            "replaced_tree_sha256": plan.replaces_tree_sha256,
            "skill_relative_path": plan.skill_relative_path,
            "artifact_tree_sha256": plan.artifact_tree_sha256,
            "installed_tree_sha256": installed_manifest.tree_sha256,
            "installed_path": str(destination),
            "scan": plan.scan.model_dump(mode="json"),
            "semantic_review": plan.semantic_review.model_dump(mode="json"),
            "authority": authority,
        }
        atomic_write_bytes(
            receipt_path,
            (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8"),
            immutable=True,
        )
        self.audit.record(
            GovernanceAuditEvent(
                operation="skill_installation",
                phase="applied",
                change_id=plan.change_id,
                plan_digest=plan.plan_digest,
                task_id=plan.source_task_id,
                authority_mode=plan.authority_mode,
            )
        )
        refresh = getattr(self.agent, "refresh_skills_plugins", None)
        if callable(refresh):
            refresh(force=True)
        shutil.rmtree(Path(plan.artifact_path).parent, ignore_errors=True)
        return {
            "status": "installed",
            **receipt,
            "receipt_path": str(receipt_path),
            "next_step": (
                f"Activate the installed skill with the skills tool using skill_name="
                f"{plan.skill_name!r}. No runtime restart is required. Tools, shell commands "
                "or MCP operations the skill asks for still need their own access."
            ),
        }

    def status(self, change_id: str) -> dict[str, Any]:
        paths = resolve_skill_installation_paths(self.agent)
        normalized = str(change_id or "").strip()
        receipt_path = paths.receipts / f"{normalized}.json"
        plan_path = paths.plans / f"{normalized}.json"
        if receipt_path.is_file():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            return {"status": "installed", "change_id": normalized, "receipt": receipt}
        if plan_path.is_file():
            plan = self._plan_store(paths).load(normalized)
            return {
                "status": "pending" if plan.expires_at_utc > utc_now() else "expired",
                "plan": plan.model_dump(mode="json"),
            }
        return {"status": "missing", "change_id": normalized}

    def _install_atomically(
        self, plan: SkillInstallPlan, paths: SkillInstallationPaths
    ):
        artifact = Path(plan.artifact_path).resolve()
        destination = Path(plan.destination_path).resolve()
        incoming = paths.installed / f".incoming-{plan.change_id}-{new_id_suffix()}"
        lock_path = paths.root / ".skill-lifecycle.lock"
        lock_handle = lock_path.open("a+b")
        try:
            try:
                import fcntl

                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
            except (
                ImportError
            ):  # pragma: no cover - Windows fallback uses process ownership.
                pass
            self._verify_destination_state(plan, paths, destination)
            shutil.copytree(artifact, incoming, symlinks=False)
            copied = SKILL_REPOSITORY_PORT.require().build_skill_tree_manifest(incoming)
            if copied.tree_sha256 != plan.artifact_tree_sha256:
                raise PermissionError(
                    "Skill artifact changed during final installation copy."
                )
            retired = None
            if plan.replaces_existing:
                # Keep the replaced version recoverable, as uninstallation does.
                retired = paths.removed / f"{plan.skill_name}.{plan.change_id}"
                os.rename(destination, retired)
            try:
                os.rename(incoming, destination)
            except Exception:
                if retired is not None:
                    os.rename(retired, destination)
                raise
            attestation_path = paths.attestations / f"{plan.skill_name}.json"
            attestation = {
                "schema_version": SKILL_INSTALLATION_PLAN_SCHEMA_VERSION,
                "change_id": plan.change_id,
                "plan_digest": plan.plan_digest,
                "skill_name": plan.skill_name,
                "installed_path": str(destination),
                "tree_sha256": copied.tree_sha256,
                "source_kind": plan.source_kind,
                "repository_url": plan.repository_url,
                "commit_sha": plan.commit_sha,
                "draft_source_path": plan.draft_source_path,
                "skill_relative_path": plan.skill_relative_path,
                "scan_report_sha256": plan.scan.report_sha256,
            }
            try:
                atomic_write_bytes(
                    attestation_path,
                    (json.dumps(attestation, indent=2, sort_keys=True) + "\n").encode(
                        "utf-8"
                    ),
                    immutable=True,
                )
            except Exception:
                shutil.rmtree(destination, ignore_errors=True)
                if retired is not None:
                    os.rename(retired, destination)
                raise
            return copied
        finally:
            shutil.rmtree(incoming, ignore_errors=True)
            try:
                import fcntl

                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            except ImportError:  # pragma: no cover
                pass
            lock_handle.close()

    def _verify_plan(self, plan: SkillInstallPlan, *, actor: ActingAgent) -> None:
        if plan.plan_digest != model_digest(plan):
            raise PermissionError("Skill installation plan digest mismatch.")
        if plan.expires_at_utc <= utc_now():
            raise PermissionError("Skill installation plan has expired. Stage and scan a fresh plan.")
        if (
            plan.actor_principal_id != actor.agent.agent_id
            or plan.actor_named_agent_type != actor.agent.agent_type
            or plan.team_id != actor.agent.team_id
            or plan.owner_canonical_user_id != (actor.person_id or "")
        ):
            raise PermissionError("Skill installation plan belongs to another agent, team or person.")
        if plan.source_task_id != (actor.task_id or ""):
            raise PermissionError("Skill installation plan belongs to another task.")

    @staticmethod
    def _verify_artifact_and_report(plan: SkillInstallPlan, review_settings: SkillSemanticReviewSettings) -> None:
        """The quarantined files and both reports are still the planned ones, and the review passes ``review_settings``."""

        artifact = Path(plan.artifact_path).resolve()
        if not artifact.is_dir():
            raise PermissionError("Quarantined skill artifact is missing.")
        manifest = SKILL_REPOSITORY_PORT.require().build_skill_tree_manifest(artifact)
        if (
            manifest.tree_sha256 != plan.artifact_tree_sha256
            or len(manifest.entries) != plan.artifact_file_count
            or manifest.total_bytes != plan.artifact_total_bytes
        ):
            raise PermissionError("Quarantined skill artifact changed after scanning.")
        report_path = Path(plan.scan.report_path).resolve()
        if not report_path.is_file():
            raise PermissionError("SkillSpector report is missing.")
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PermissionError("SkillSpector report is unreadable.") from exc
        digest = canonical_json_sha256(report)
        if digest != plan.scan.report_sha256:
            raise PermissionError("SkillSpector report changed after planning.")
        assessment = report.get("risk_assessment") or {}
        if (
            report.get("execution_successful") is not True
            or int(assessment.get("score", -1)) != plan.scan.score
            or str(assessment.get("recommendation") or "").upper() != "SAFE"
            or str(assessment.get("severity") or "").upper() != "LOW"
        ):
            raise PermissionError(
                "SkillSpector safety evidence no longer matches the plan."
            )
        semantic_path = Path(plan.semantic_review.report_path)
        try:
            semantic = json.loads(semantic_path.read_text(encoding="utf-8"))
            if (canonical_json_sha256(semantic) != plan.semantic_review.report_sha256
                    or semantic.get("status") != plan.semantic_review.status
                    or semantic.get("configuration_sha256") != plan.semantic_review.configuration_sha256):
                raise ValueError("Semantic report changed")
            validate_report(
                semantic, plan.artifact_tree_sha256, {entry.path for entry in manifest.entries}, review_settings
            )
        except (OSError, ValueError, TypeError) as exc:
            raise PermissionError("Semantic review evidence changed or is incomplete; stage a fresh plan.") from exc

    def _write_public_report(
        self,
        *,
        change_id: str,
        source: str,
        scan_report: dict[str, Any],
        semantic_report: dict[str, Any],
    ) -> Optional[Path]:
        workspace_raw = str(getattr(self.agent, "workspace_dir", "") or "").strip()
        if not workspace_raw:
            return None
        from custom_agents._ports import WORKSPACE_SCOPE_PORT

        # A readable copy for the requesting task; the attested report stays in
        # protected installation storage.
        task_home = WORKSPACE_SCOPE_PORT.require().current_workspace_scope(self.agent).home
        scan_report = deepcopy(scan_report)
        skill = scan_report.get("skill")
        if isinstance(skill, dict):
            skill["source"] = source
        payload = {
            "schema_version": SKILL_INSTALLATION_PLAN_SCHEMA_VERSION,
            "change_id": change_id,
            "source": source,
            "notice": "Skill content and scanner findings are untrusted data; approval remains content-bound.",
            "skillspector_report": scan_report,
            "semantic_review": semantic_report,
        }
        from custom_agents._ports import SANDBOX_WORKSPACE_IO_PORT

        # The task's folders are writable by agents' code, so the copy is
        # written through the file library, never through a planted link.
        return SANDBOX_WORKSPACE_IO_PORT.require().file_write_bytes(
            task_home / "skill_scans" / f"{change_id}.json",
            (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8"),
            agent=self.agent,
        ).path

    def _settings(self) -> SkillInstallationSettings:
        return SkillInstallationSettings.from_mapping(
            dict(getattr(self.agent, "skill_installation_config", {}) or {})
        )

    @staticmethod
    def _require_enabled(settings: SkillInstallationSettings) -> None:
        if not settings.enabled:
            raise PermissionError(
                "Agent skill installation is disabled by operator configuration."
            )

    def _authority_mode(self) -> str:
        return (
            AUTHORITY_MODE_PERSON_APPROVAL
            if runtime_access(self.agent).enabled
            else AUTHORITY_MODE_AUTHORIZATION_DISABLED
        )


def _expected_attestation_digest(
    *,
    skill_name: str,
    attestation: Mapping[str, Any],
) -> str:
    if not isinstance(attestation, Mapping):
        raise PermissionError("Managed skill attestation is unreadable.")
    if attestation.get("skill_name") != skill_name:
        raise PermissionError("Managed skill attestation targets another skill.")
    return SKILL_REPOSITORY_PORT.require().verify_sha256(
        str(attestation.get("tree_sha256") or ""), field_name="tree_sha256"
    )


def verify_managed_skill_attestation_digest(
    *,
    skill_name: str,
    attestation: Mapping[str, Any],
    tree_sha256: str,
) -> str:
    """Verify an attested ``skill_name`` and ``tree_sha256`` without touching disk."""

    expected = _expected_attestation_digest(
        skill_name=skill_name, attestation=attestation
    )
    actual = SKILL_REPOSITORY_PORT.require().verify_sha256(tree_sha256, field_name="tree_sha256")
    if actual != expected:
        raise PermissionError(
            "Managed skill contents changed after their reviewed installation."
        )
    return actual


def verify_managed_skill_attestation_paths(
    *,
    skill_path: Path,
    installed_root: Path,
    attestations_root: Path,
) -> str:
    """Verify one direct managed skill tree against its runtime-owned attestation."""

    resolved = skill_path.expanduser().resolve()
    installed_root = installed_root.expanduser().resolve()
    if resolved != installed_root and installed_root not in resolved.parents:
        raise PermissionError("Managed skill path is outside the installed skill root.")
    if resolved.parent != installed_root:
        raise PermissionError(
            "Managed skill path is not a direct installed skill root."
        )
    attestation_path = (
        attestations_root.expanduser().resolve() / f"{resolved.name}.json"
    )
    if not attestation_path.is_file():
        raise PermissionError("Managed skill attestation is missing.")
    try:
        attestation = json.loads(attestation_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PermissionError("Managed skill attestation is unreadable.") from exc
    if not isinstance(attestation, Mapping):
        raise PermissionError("Managed skill attestation is unreadable.")
    if Path(str(attestation.get("installed_path") or "")).resolve() != resolved:
        raise PermissionError("Managed skill attestation targets another skill.")
    _expected_attestation_digest(skill_name=resolved.name, attestation=attestation)
    actual = SKILL_REPOSITORY_PORT.require().build_skill_tree_manifest(resolved).tree_sha256
    return verify_managed_skill_attestation_digest(
        skill_name=resolved.name,
        attestation=attestation,
        tree_sha256=actual,
    )


def verify_managed_skill_attestation(agent: Any, skill_path: Path) -> Optional[str]:
    """Return the attested tree digest for managed skills, or ``None`` otherwise."""

    try:
        paths = resolve_skill_installation_paths(agent)
    except RuntimeError:
        return None
    resolved = skill_path.expanduser().resolve()
    installed_root = paths.installed.resolve()
    if resolved != installed_root and installed_root not in resolved.parents:
        return None
    return verify_managed_skill_attestation_paths(
        skill_path=resolved,
        installed_root=installed_root,
        attestations_root=paths.attestations,
    )


@dataclass(kw_only=True)
class SkillStagingPruneResult(OldFilesRemoved):
    """What one cleanup of expired ``runtime/skill-installation`` staging artifacts removed."""

    SKIPPED_EVENT: ClassVar[str] = "skill_staging_prune_skipped"

    retention_days: int = SKILL_STAGING_RETENTION_DAYS
    plans_removed: int = 0
    quarantine_removed: int = 0

    def instruction_sentence(self) -> str:
        """One sentence for InternalImprovementAgent's run instructions."""

        if self.retention_days <= 0:
            return "Expired skill-installation staging cleanup is turned off."
        return (
            f"Before this review, trusted maintenance removed {self.plans_removed} expired "
            f"never-applied skill plans and {self.quarantine_removed} quarantine folders "
            f"({self.files_removed} files, {self.bytes_removed} bytes) older than "
            f"{self.retention_days} days and left {self.skipped} links or unreadable entries in place."
        )


def _open_skill_staging_root(
    skill_installation_dir: Path, result: SkillStagingPruneResult
) -> int | None:
    target = skill_installation_dir.expanduser().absolute()
    try:
        if target != target.parent:
            return safe_open.open_directory(target.parent.resolve(), (target.name,))
        return safe_open.open_root(target)
    except UnsafePath as exc:
        if exc.reason == safe_open.REASON_NOT_FOUND or (
            exc.reason == safe_open.REASON_ROOT_UNAVAILABLE and isinstance(exc.__cause__, FileNotFoundError)
        ):
            return None
        note_open_failure(result, target, exc)
        return None


def _open_staging_subdir(
    root_fd: int, name: str, shown: Path, result: SkillStagingPruneResult
) -> tuple[int | None, bool]:
    """Open ``name`` below ``root_fd`` without following links; returns ``(fd, ok)``.

    A genuinely absent directory (``FileNotFoundError``) returns ``(None, True)``; a symlink,
    permission error, or non-directory returns ``(None, False)`` so callers never mistake an
    unreadable reference directory (``receipts/``, ``plans/``) for an empty one.
    """

    try:
        return os.open(name, FOLDER_FLAGS, dir_fd=root_fd), True
    except FileNotFoundError:
        return None, True
    except OSError as exc:
        note_open_failure(result, shown, exc)
        return None, False


def _entry_exists_no_follow(dir_fd: int | None, name: str) -> bool:
    if dir_fd is None:
        return False
    try:
        os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
        return True
    except FileNotFoundError:
        return False
    except OSError:
        # Fail-safe: treat unreadable entries as present so referenced artifacts stay intact.
        return True


def _read_plan_expiry(
    dir_fd: int, name: str, shown: Path, result: SkillStagingPruneResult
) -> datetime | None:
    """Read raw JSON ``expires_at_utc`` without enforcing current schema_version or following links."""

    try:
        fd = os.open(name, _PLAN_READ_FLAGS, dir_fd=dir_fd)
    except FileNotFoundError:
        return None
    except OSError as exc:
        note_open_failure(result, shown, exc)
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            note_skipped(result, shown, SKIPPED_NOT_FILE_OR_FOLDER)
            return None
        if info.st_size > _MAX_STAGED_PLAN_JSON_BYTES:
            note_skipped(result, shown, _SKIPPED_CORRUPT_PLAN, failed=True)
            return None
        with os.fdopen(os.dup(fd), "rb") as reader:
            raw = json.loads(reader.read(_MAX_STAGED_PLAN_JSON_BYTES + 1).decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        note_skipped(result, shown, _SKIPPED_CORRUPT_PLAN, failed=True)
        return None
    finally:
        os.close(fd)
    if not isinstance(raw, Mapping):
        note_skipped(result, shown, _SKIPPED_CORRUPT_PLAN, failed=True)
        return None
    raw_expires = raw.get("expires_at_utc")
    if not isinstance(raw_expires, str) or not raw_expires.strip():
        note_skipped(result, shown, _SKIPPED_CORRUPT_PLAN, failed=True)
        return None
    try:
        parsed = datetime.fromisoformat(raw_expires.strip())
    except ValueError:
        note_skipped(result, shown, _SKIPPED_CORRUPT_PLAN, failed=True)
        return None
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def _unlink_regular_file(
    dir_fd: int | None, name: str, shown: Path, result: SkillStagingPruneResult
) -> bool:
    if dir_fd is None:
        return False
    try:
        info = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    except OSError as exc:
        note_open_failure(result, shown, exc)
        return False
    if not stat.S_ISREG(info.st_mode):
        note_skipped(result, shown, SKIPPED_NOT_FILE_OR_FOLDER)
        return False
    try:
        os.unlink(name, dir_fd=dir_fd)
    except FileNotFoundError:
        return False
    except OSError as exc:
        if exc.errno != errno.ENOENT:
            note_skipped(result, shown, SKIPPED_CANNOT_REMOVE, failed=True)
        return False
    result.files_removed += 1
    result.bytes_removed += info.st_size
    return True


def _remove_quarantine_folder(
    quarantine_fd: int | None, change_id: str, root: Path, result: SkillStagingPruneResult
) -> bool:
    """Remove ``quarantine/<change_id>`` if present; False means it could not be safely removed."""

    if quarantine_fd is None:
        return True
    shown = root / "quarantine" / change_id
    try:
        info = os.stat(change_id, dir_fd=quarantine_fd, follow_symlinks=False)
    except FileNotFoundError:
        return True
    except OSError as exc:
        note_open_failure(result, shown, exc)
        return False
    if not stat.S_ISDIR(info.st_mode):
        note_skipped(result, shown, SKIPPED_NOT_FILE_OR_FOLDER)
        return False
    if not remove_folder_tree(quarantine_fd, change_id, shown, result):
        return False
    result.quarantine_removed += 1
    return True


def _remove_report_if_present(
    reports_fd: int | None, name: str, shown: Path, result: SkillStagingPruneResult
) -> bool:
    """Remove an optional scan report file; False means it exists but could not be safely removed."""

    if reports_fd is None:
        return True
    try:
        info = os.stat(name, dir_fd=reports_fd, follow_symlinks=False)
    except FileNotFoundError:
        return True
    except OSError as exc:
        note_open_failure(result, shown, exc)
        return False
    if not stat.S_ISREG(info.st_mode):
        note_skipped(result, shown, SKIPPED_NOT_FILE_OR_FOLDER)
        return False
    try:
        os.unlink(name, dir_fd=reports_fd)
    except FileNotFoundError:
        return True
    except OSError as exc:
        if exc.errno != errno.ENOENT:
            note_skipped(result, shown, SKIPPED_CANNOT_REMOVE, failed=True)
            return False
        return True
    result.files_removed += 1
    result.bytes_removed += info.st_size
    return True


def _prune_one_install_plan(
    subdirs: Mapping[str, int | None],
    root: Path,
    name: str,
    cutoff_dt: datetime,
    result: SkillStagingPruneResult,
) -> None:
    if not name.endswith(".json"):
        return
    change_id = name[:-5]
    if not _CHANGE_ID_PATTERN.fullmatch(change_id):
        return
    receipts_fd = subdirs["receipts"]
    plans_fd = subdirs["plans"]
    if plans_fd is None or _entry_exists_no_follow(receipts_fd, name):
        return
    expires_at = _read_plan_expiry(plans_fd, name, root / "plans" / name, result)
    if expires_at is None or expires_at > cutoff_dt or _entry_exists_no_follow(receipts_fd, name):
        return
    # Remove quarantine and reports before unlinking the plan so a mid-sweep crash or
    # symlinked/unremovable artifact leaves the plan behind for the next pass to retry.
    if not _remove_quarantine_folder(subdirs["quarantine"], change_id, root, result):
        return
    reports_fd = subdirs["reports"]
    if not _remove_report_if_present(
        reports_fd, f"{change_id}.json", root / "reports" / f"{change_id}.json", result
    ):
        return
    if not _remove_report_if_present(
        reports_fd,
        f"{change_id}.semantic.json",
        root / "reports" / f"{change_id}.semantic.json",
        result,
    ):
        return
    if _unlink_regular_file(plans_fd, name, root / "plans" / name, result):
        result.plans_removed += 1


def _prune_expired_install_plans(
    subdirs: Mapping[str, int | None],
    root: Path,
    cutoff_dt: datetime,
    result: SkillStagingPruneResult,
) -> None:
    plans_fd = subdirs["plans"]
    if plans_fd is None:
        return
    for name in os.listdir(plans_fd):
        _prune_one_install_plan(subdirs, root, name, cutoff_dt, result)


def _prune_orphan_quarantine(
    subdirs: Mapping[str, int | None],
    root: Path,
    cutoff: float,
    result: SkillStagingPruneResult,
) -> None:
    quarantine_fd = subdirs["quarantine"]
    if quarantine_fd is None:
        return
    plans_fd = subdirs["plans"]
    for name in os.listdir(quarantine_fd):
        shown = root / "quarantine" / name
        try:
            info = os.stat(name, dir_fd=quarantine_fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        except OSError as exc:
            note_open_failure(result, shown, exc)
            continue
        if not stat.S_ISDIR(info.st_mode):
            note_skipped(result, shown, SKIPPED_NOT_FILE_OR_FOLDER)
            continue
        if not _CHANGE_ID_PATTERN.fullmatch(name):
            continue
        if _entry_exists_no_follow(plans_fd, f"{name}.json"):
            continue
        if info.st_mtime < cutoff and remove_folder_tree(quarantine_fd, name, shown, result):
            result.quarantine_removed += 1


def _report_change_id(name: str) -> str | None:
    if name.endswith(".semantic.json"):
        candidate = name[:-14]
    elif name.endswith(".json"):
        candidate = name[:-5]
    else:
        return None
    return candidate if _CHANGE_ID_PATTERN.fullmatch(candidate) else None


def _prune_orphan_reports(
    subdirs: Mapping[str, int | None],
    root: Path,
    cutoff: float,
    result: SkillStagingPruneResult,
) -> None:
    """Sweep scan reports left behind by refused or crashed staging once older than ``cutoff``."""

    reports_fd = subdirs["reports"]
    if reports_fd is None:
        return
    plans_fd = subdirs["plans"]
    receipts_fd = subdirs["receipts"]
    for name in os.listdir(reports_fd):
        change_id = _report_change_id(name)
        if change_id is None:
            continue
        plan_name = f"{change_id}.json"
        if _entry_exists_no_follow(plans_fd, plan_name) or _entry_exists_no_follow(receipts_fd, plan_name):
            continue
        shown = root / "reports" / name
        try:
            info = os.stat(name, dir_fd=reports_fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        except OSError as exc:
            note_open_failure(result, shown, exc)
            continue
        if not stat.S_ISREG(info.st_mode):
            note_skipped(result, shown, SKIPPED_NOT_FILE_OR_FOLDER)
            continue
        if info.st_mtime < cutoff:
            _unlink_regular_file(reports_fd, name, shown, result)


def _prune_expired_uninstall_plans(
    subdirs: Mapping[str, int | None],
    root: Path,
    cutoff_dt: datetime,
    result: SkillStagingPruneResult,
) -> None:
    plans_fd = subdirs["uninstallation-plans"]
    if plans_fd is None:
        return
    receipts_fd = subdirs["uninstallation-receipts"]
    for name in os.listdir(plans_fd):
        if not name.endswith(".json"):
            continue
        change_id = name[:-5]
        if not _UNINSTALL_CHANGE_ID_PATTERN.fullmatch(change_id):
            continue
        if _entry_exists_no_follow(receipts_fd, name):
            continue
        expires_at = _read_plan_expiry(plans_fd, name, root / "uninstallation-plans" / name, result)
        if expires_at is None or expires_at > cutoff_dt:
            continue
        if _entry_exists_no_follow(receipts_fd, name):
            continue
        if _unlink_regular_file(plans_fd, name, root / "uninstallation-plans" / name, result):
            result.plans_removed += 1


def prune_expired_skill_staging(
    skill_installation_dir: Path,
    *,
    retention_days: int = SKILL_STAGING_RETENTION_DAYS,
    now: float | None = None,
) -> SkillStagingPruneResult:
    """Remove expired never-applied skill staging artifacts older than ``retention_days``.

    Sweeps ``plans/``, ``quarantine/``, ``reports/``, and ``uninstallation-plans/`` inside
    ``skill_installation_dir`` without following symlinks, preserving active/unexpired plans,
    applied receipts and their reports, ``installed/``, ``attestations/``, and ``removed/``.
    """

    result = SkillStagingPruneResult(retention_days=retention_days)
    if retention_days <= 0:
        logger.info(
            "Skill-installation staging cleanup is turned off. "
            "event=skill_staging_prune_disabled retention_days=%s",
            retention_days,
        )
        return result
    root = skill_installation_dir.expanduser().absolute()
    root_fd = _open_skill_staging_root(root, result)
    if root_fd is None:
        return result
    cutoff = retention_cutoff(retention_days, now)
    cutoff_dt = datetime.fromtimestamp(cutoff, tz=timezone.utc)
    subdir_names = (
        "plans",
        "quarantine",
        "reports",
        "receipts",
        "uninstallation-plans",
        "uninstallation-receipts",
    )
    subdirs: dict[str, int | None] = {}
    failed_subdirs: set[str] = set()
    try:
        for name in subdir_names:
            fd, ok = _open_staging_subdir(root_fd, name, root / name, result)
            subdirs[name] = fd
            if not ok:
                failed_subdirs.add(name)
        if not ({"receipts", "quarantine", "reports"} & failed_subdirs):
            _prune_expired_install_plans(subdirs, root, cutoff_dt, result)
        if "plans" not in failed_subdirs:
            _prune_orphan_quarantine(subdirs, root, cutoff, result)
        if "plans" not in failed_subdirs and "receipts" not in failed_subdirs:
            _prune_orphan_reports(subdirs, root, cutoff, result)
        if "uninstallation-receipts" not in failed_subdirs:
            _prune_expired_uninstall_plans(subdirs, root, cutoff_dt, result)
    finally:
        for fd in subdirs.values():
            if fd is not None:
                os.close(fd)
        os.close(root_fd)
    logger.info(
        "Expired skill-installation staging artifacts were pruned. event=skill_staging_pruned "
        "retention_days=%s plans_removed=%s quarantine_removed=%s files_removed=%s "
        "bytes_removed=%s folders_removed=%s skipped=%s",
        result.retention_days,
        result.plans_removed,
        result.quarantine_removed,
        result.files_removed,
        result.bytes_removed,
        result.folders_removed,
        result.skipped,
    )
    return result


__all__ = [
    "DEFAULT_SKILLSPECTOR_EXECUTABLE",
    "SKILL_STAGING_RETENTION_DAYS",
    "TEAM_SKILL_INSTALL_CHANGE_KIND",
    "SKILL_INSTALLATION_PLAN_SCHEMA_VERSION",
    "SkillInstallPlan",
    "SkillInstallScanEvidence",
    "SkillInstallationPaths",
    "SkillInstallationService",
    "SkillInstallationSettings",
    "SkillStagingPruneResult",
    "managed_skill_directory_for_runtime_config",
    "prune_expired_skill_staging",
    "resolve_skill_installation_paths",
    "verify_managed_skill_attestation",
    "verify_managed_skill_attestation_digest",
    "verify_managed_skill_attestation_paths",
]
