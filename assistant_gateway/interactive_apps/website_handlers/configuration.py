from __future__ import annotations
import asyncio
import json
import logging
import os
import stat
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import yaml
from aiohttp import web
from config_backup_retention import prune_config_backups
from config_file_updates import ConfigFileConflict, config_revision, replace_config_file
from runtime_settings.instance_config import GatewayInstanceConfig
from ua_kernel.instance_layout import InstanceLayout
from ua_kernel.yaml_loading import load_yaml
from assistant_gateway.interactive_apps.host_ports import (
    InternalWebsiteHostEnvironment,
)
from custom_messages.contracts.runtime_v1 import (
    RESTART_SCOPE_ALL,
    AUTHORITY_MODE_AUTHENTICATED_GATEWAY_OPERATOR,
    RUNTIME_RESTART_REQUEST_SCHEMA_VERSION,
)
from id_generation import new_id
from assistant_gateway.interactive_apps.website_support import (
    LOGGER,
    enforce_same_origin_if_present,
)
from .operations import WebsiteConfigurationHandlersOperations


class WebsiteConfigurationHandlers:
    """Own configuration HTTP behavior with explicit state and bound operations."""

    def __init__(
        self,
        *,
        environment: InternalWebsiteHostEnvironment,
        logger: logging.Logger | None,
    ) -> None:
        self.operations: WebsiteConfigurationHandlersOperations
        self._logger = logger or LOGGER
        self.environment = environment

    @staticmethod
    def _no_store_json_response(payload: dict[str, Any], *, status: int = 200) -> web.Response:
        response = web.json_response(payload, status=status)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Pragma"] = "no-cache"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    async def _handle_config_editor_get_config(
        self, request: web.Request
    ) -> web.Response:
        self.operations._require_bootstrap_web_chat_session(request)
        config_path = self._instance_config_path()
        if not config_path.is_file():
            raise web.HTTPNotFound(text="instance_config.yaml is unavailable.")
        try:
            content = config_path.read_bytes()
            decoded = content.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise web.HTTPBadRequest(text="instance_config.yaml could not be read as UTF-8 text.") from exc
        return self._no_store_json_response(
            {
                "status": "ok",
                "path": str(config_path),
                "content": decoded,
                "revision": config_revision(content),
                "backups": self._list_instance_config_backups(),
            }
        )

    async def _handle_config_editor_save_config(
        self, request: web.Request
    ) -> web.Response:
        enforce_same_origin_if_present(
            request,
            self.environment,
            error_text="Cross-origin configuration changes are not allowed.",
        )
        self.operations._require_bootstrap_web_chat_session(request)
        payload = await self.operations._json_payload(request)
        raw_content = payload.get("content")
        if raw_content is not None and not isinstance(raw_content, str):
            raise web.HTTPBadRequest(text="instance_config.yaml content must be a string.")
        content = str(raw_content or "")
        self._validate_instance_config_text(content)
        config_path = self._instance_config_path()
        if not config_path.is_file():
            raise web.HTTPNotFound(text="instance_config.yaml is unavailable.")
        backup_path = self._instance_config_backup_path(config_path)
        revision = await self._replace_config(
            config_path, content, self._expected_revision(payload), backup_path
        )
        prune_config_backups(
            config_path,
            event_logger=self._logger,
            preserve_paths=(backup_path,),
        )
        return self._no_store_json_response(
            {
                "status": "ok",
                "path": str(config_path),
                "revision": revision,
                "backup": self._config_backup_payload(backup_path),
                "backups": self._list_instance_config_backups(),
            }
        )

    async def _handle_config_editor_download_config(
        self, request: web.Request
    ) -> web.FileResponse:
        self.operations._require_bootstrap_web_chat_session(request)
        config_path = self._instance_config_path()
        if not config_path.is_file():
            raise web.HTTPNotFound(text="instance_config.yaml is unavailable.")
        return web.FileResponse(
            config_path,
            headers={
                "Content-Disposition": 'attachment; filename="instance_config.yaml"',
                "Cache-Control": "no-store",
                "Pragma": "no-cache",
                "X-Content-Type-Options": "nosniff",
            },
        )

    async def _handle_config_editor_restore_backup(
        self, request: web.Request
    ) -> web.Response:
        enforce_same_origin_if_present(
            request,
            self.environment,
            error_text="Cross-origin configuration changes are not allowed.",
        )
        self.operations._require_bootstrap_web_chat_session(request)
        payload = await self.operations._json_payload(request)
        expected_revision = self._expected_revision(payload)
        config_path = self._instance_config_path()
        backup_path = self._resolve_instance_config_backup(
            request.match_info.get("backup_name")
        )
        open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(backup_path, open_flags)
        except FileNotFoundError as exc:
            raise web.HTTPNotFound(text="Backup not found.") from exc
        except OSError as exc:
            raise web.HTTPBadRequest(text="Invalid backup path.") from exc
        try:
            backup_stat = os.fstat(fd)
            if not stat.S_ISREG(backup_stat.st_mode):
                raise web.HTTPBadRequest(text="Invalid backup path.")
            with os.fdopen(fd, "rb") as handle:
                fd = -1
                backup_content = handle.read().decode("utf-8")
        except web.HTTPException:
            raise
        except (OSError, UnicodeDecodeError) as exc:
            raise web.HTTPBadRequest(text="Backup file could not be read as UTF-8 text.") from exc
        finally:
            if fd >= 0:
                os.close(fd)
        self._validate_instance_config_text(backup_content)
        current_backup_path = self._instance_config_backup_path(config_path)
        revision = await self._replace_config(
            config_path, backup_content, expected_revision, current_backup_path
        )
        prune_config_backups(
            config_path,
            event_logger=self._logger,
            preserve_paths=(current_backup_path,),
        )
        return self._no_store_json_response(
            {
                "status": "ok",
                "restored_from": backup_path.name,
                "revision": revision,
                "backup": self._config_backup_payload(current_backup_path),
                "backups": self._list_instance_config_backups(),
            }
        )

    async def _handle_config_editor_restart(self, request: web.Request) -> web.Response:
        enforce_same_origin_if_present(
            request,
            self.environment,
            error_text="Cross-origin restart requests are not allowed.",
        )
        session = self.operations._require_bootstrap_web_chat_session(request)
        restart_path = self._write_config_editor_restart_request(
            canonical_user_id=session.canonical_user_id,
        )
        return self._no_store_json_response(
            {
                "status": "ok",
                "scope": RESTART_SCOPE_ALL,
                "restart_request_path": str(restart_path),
                "message": "Supervised runtime restart requested.",
            }
        )

    def _instance_config_path(self) -> Path:
        # The one saved settings file (GatewayInstanceConfig.load_saved), even
        # when this process was started from another path.
        saved_path = InstanceLayout.at(self.environment.instance_root_path).instance_config_path
        if saved_path.is_file():
            return saved_path
        return self.environment.config_path.resolve()

    def _validate_instance_config_text(self, content: str) -> None:
        if not content.strip():
            raise web.HTTPBadRequest(text="instance_config.yaml content is required.")
        try:
            parsed = load_yaml(content)
        except yaml.YAMLError as exc:
            raise web.HTTPBadRequest(text=f"Invalid YAML: {exc}") from exc
        if not isinstance(parsed, dict):
            raise web.HTTPBadRequest(
                text="instance_config.yaml must be a YAML mapping."
            )
        try:
            GatewayInstanceConfig.model_validate(parsed)
        except Exception as exc:
            raise web.HTTPBadRequest(
                text=f"Invalid instance_config.yaml: {exc}"
            ) from exc

    def _instance_config_backup_path(self, config_path: Path) -> Path:
        if not config_path.is_file():
            raise web.HTTPNotFound(text="instance_config.yaml is unavailable.")
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        backup_path = config_path.with_name(f"{config_path.name}.bak.{timestamp}")
        return backup_path

    @staticmethod
    def _expected_revision(payload: dict[str, Any]) -> str:
        revision = payload.get("revision")
        if not isinstance(revision, str) or len(revision) != 64 or any(
            character not in "0123456789abcdef" for character in revision
        ):
            raise web.HTTPConflict(text="Reload the configuration editor before saving or restoring settings.")
        return revision

    @staticmethod
    async def _replace_config(path: Path, content: str, expected_revision: str, backup: Path) -> str | None:
        try:
            return await asyncio.to_thread(
                replace_config_file,
                path,
                content.encode("utf-8"),
                expected_revision=expected_revision,
                backup_path=backup,
            )
        except ConfigFileConflict as exc:
            raise web.HTTPConflict(text=str(exc)) from exc

    def _list_instance_config_backups(self) -> list[dict[str, Any]]:
        config_path = self._instance_config_path()
        backup_prefix = f"{config_path.name}.bak."
        backups: list[dict[str, Any]] = []
        for backup_path in config_path.parent.glob(f"{backup_prefix}*"):
            try:
                backup_stat = backup_path.lstat()
            except OSError:
                self._logger.warning(
                    "Could not inspect config backup %s", backup_path, exc_info=True
                )
                continue
            if not stat.S_ISREG(backup_stat.st_mode):
                continue
            backups.append(self._config_backup_payload(backup_path, backup_stat=backup_stat))
        return sorted(backups, key=lambda item: str(item["created_at"]), reverse=True)

    def _config_backup_payload(
        self, backup_path: Path, *, backup_stat: os.stat_result | None = None
    ) -> dict[str, Any]:
        entry_stat = backup_stat if backup_stat is not None else backup_path.lstat()
        return {
            "name": backup_path.name,
            "path": str(backup_path),
            "created_at": datetime.fromtimestamp(
                entry_stat.st_mtime, timezone.utc
            ).isoformat(),
            "size_bytes": entry_stat.st_size,
        }

    def _resolve_instance_config_backup(self, backup_name: Any) -> Path:
        config_path = self._instance_config_path()
        rendered = str(backup_name or "").strip()
        backup_prefix = f"{config_path.name}.bak."
        if (
            not rendered
            or "\\" in rendered
            or "/" in rendered
            or "\x00" in rendered
            or Path(rendered).name != rendered
            or not rendered.startswith(backup_prefix)
        ):
            raise web.HTTPBadRequest(text="Invalid backup name.")
        candidate = config_path.parent / rendered
        try:
            candidate_stat = candidate.lstat()
        except FileNotFoundError:
            candidate_stat = None
        except OSError as exc:
            raise web.HTTPBadRequest(text="Invalid backup path.") from exc
        if candidate_stat is not None and (
            stat.S_ISLNK(candidate_stat.st_mode) or not stat.S_ISREG(candidate_stat.st_mode)
        ):
            raise web.HTTPBadRequest(text="Invalid backup path.")
        backup_path = candidate.resolve()
        config_dir = config_path.parent.resolve()
        try:
            backup_path.relative_to(config_dir)
        except ValueError as exc:
            raise web.HTTPBadRequest(text="Invalid backup path.") from exc
        return candidate

    def _write_config_editor_restart_request(
        self,
        *,
        canonical_user_id: str | None,
    ) -> Path:
        request_dir = (
            self.environment.instance_root_path / "runtime" / "restart_requests"
        )
        request_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        payload = {
            "schema_version": RUNTIME_RESTART_REQUEST_SCHEMA_VERSION,
            "request_id": new_id("restart"),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "scope": RESTART_SCOPE_ALL,
            "reason": "Config editor requested restart after instance_config.yaml changes.",
            "requested_by": "gateway_config_editor",
            "authority": {
                "mode": AUTHORITY_MODE_AUTHENTICATED_GATEWAY_OPERATOR,
                "source": "bootstrap_config_editor_session",
                "canonical_user_id": str(canonical_user_id or "").strip() or None,
            },
        }
        path = request_dir / f"{payload['request_id']}.json"
        tmp_path = request_dir / f".{payload['request_id']}.{uuid.uuid4().hex[:12]}.tmp"
        encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
        open_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(tmp_path, open_flags, 0o600)
            try:
                view = memoryview(encoded)
                while view:
                    written = os.write(fd, view)
                    view = view[written:]
                os.fsync(fd)
            finally:
                os.close(fd)
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)
        return path
