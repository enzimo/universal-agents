"""Targeted regression tests for ua_kernel, activity_collector, and runtime_settings."""

from __future__ import annotations

import concurrent.futures
import os
import stat
import struct
import zipfile
from pathlib import Path

import pytest
from pydantic import ValidationError

from activity_collector.binary import UA_TELEMETRY_BINARY_NAME, resolve_telemetry_binary
from runtime_settings.common import validate_conversation_compactor_config
from runtime_settings.execution import ExecutionControlRunnerSettings
from runtime_settings.instance_config import _resolve_env_postgres_dsn
from runtime_settings.interactive_apps import SignalAppSettings
from runtime_settings.network import reject_removed_public_url_env_vars
from runtime_settings.services import Crawl4AIServiceSettings, SearXNGServiceSettings
from runtime_settings.telemetry import ActivityCollectorSettings
from runtime_settings.values import _normalize_positive_float
from ua_kernel import safe_open
from ua_kernel.nats_service_config import resolve_nats_service_root
from ua_kernel.skill_urls import validate_github_repository_url
from ua_kernel.transfer.container import TransferFileError, TransferReader
from ua_kernel.transfer.private_files import write_private_json


class TestSkillUrlsValidation:
    @pytest.mark.parametrize(
        "raw_url",
        [
            "https://github.com/owner/..git",
            "https://github.com/owner/...git",
            "https://@github.com/owner/repo",
            "https://:@github.com/owner/repo",
            "https://github.com:/owner/repo",
            "https://github.com:443/owner/repo",
            "https://github.com:abc/owner/repo",
        ],
    )
    def test_rejects_dot_git_traversal_and_empty_userinfo_or_ports(self, raw_url: str) -> None:
        with pytest.raises(ValueError):
            validate_github_repository_url(raw_url)

    def test_accepts_canonical_github_urls_case_insensitively(self) -> None:
        assert (
            validate_github_repository_url("https://GitHub.COM/owner/repo")
            == "https://github.com/owner/repo.git"
        )
        assert (
            validate_github_repository_url("https://github.com/owner/repo.git")
            == "https://github.com/owner/repo.git"
        )


class TestPrivateFilesAndSafeOpen:
    def test_write_private_json_cleans_up_temp_on_serialization_error(self, tmp_path: Path) -> None:
        target = tmp_path / "receipt.json"
        write_private_json(target, {"ok": True})

        with pytest.raises(TypeError):
            write_private_json(target, {"bad": object()})

        assert target.read_text(encoding="utf-8") == '{\n  "ok": true\n}\n'
        assert sorted(p.name for p in tmp_path.iterdir()) == ["receipt.json"]

    def test_write_private_json_ignores_pid_named_symlink_and_handles_threads(
        self, tmp_path: Path
    ) -> None:
        outside = tmp_path / "outside.txt"
        outside.write_text("untouched", encoding="utf-8")
        folder = tmp_path / "private"
        folder.mkdir()
        target = folder / "state.json"
        legacy_temp = folder / f".{target.name}.{os.getpid()}.tmp"
        legacy_temp.symlink_to(outside)

        def _worker(index: int) -> None:
            for step in range(10):
                write_private_json(target, {"worker": index, "step": step})

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(_worker, idx) for idx in range(4)]
            for future in futures:
                future.result()

        assert outside.read_text(encoding="utf-8") == "untouched"
        assert stat.S_IMODE(target.stat().st_mode) == 0o600
        remaining_tmps = [p for p in folder.iterdir() if p.name.endswith(".tmp") and p != legacy_temp]
        assert remaining_tmps == []

    def test_copy_file_removes_partial_destination_when_source_grows_past_max_bytes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = tmp_path / "root"
        root.mkdir()
        source = root / "growing.bin"
        source.write_bytes(b"12345678")
        destination = tmp_path / "copied.bin"

        # Simulate a source whose initial fstat reports 4 bytes (within max_bytes=6)
        # while reading delivers 8 bytes across two chunks.
        monkeypatch.setattr(safe_open, "_COPY_CHUNK", 4)
        real_fstat = safe_open.os.fstat

        def _smaller_initial_stat(fd: int):
            info = real_fstat(fd)
            return os.stat_result(
                (
                    info.st_mode,
                    info.st_ino,
                    info.st_dev,
                    info.st_nlink,
                    info.st_uid,
                    info.st_gid,
                    4,
                    info.st_atime,
                    info.st_mtime,
                    info.st_ctime,
                )
            )

        monkeypatch.setattr(safe_open.os, "fstat", _smaller_initial_stat)

        with pytest.raises(safe_open.UnsafePath) as exc:
            safe_open.copy_file(root, ("growing.bin",), destination, max_bytes=6)
        assert exc.value.reason == safe_open.REASON_TOO_LARGE
        assert not destination.exists()

    def test_copy_file_preserves_existing_destination_on_file_exists_error(self, tmp_path: Path) -> None:
        root = tmp_path / "root"
        root.mkdir()
        (root / "source.txt").write_bytes(b"new")
        destination = tmp_path / "existing.txt"
        destination.write_bytes(b"original")

        with pytest.raises(FileExistsError):
            safe_open.copy_file(root, ("source.txt",), destination)
        assert destination.read_bytes() == b"original"


class TestTransferContainerHardening:
    def test_encrypted_zip_entry_raises_transfer_file_error(self, tmp_path: Path) -> None:
        archive_path = tmp_path / "encrypted.uatransfer"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("manifest.json", b"{}")
        # Flip bit 0 (ZIP general purpose encryption flag) in both local and central headers.
        raw = bytearray(archive_path.read_bytes())
        local_pos = raw.index(b"PK\x03\x04")
        central_pos = raw.index(b"PK\x01\x02")
        local_flags = struct.unpack_from("<H", raw, local_pos + 6)[0]
        central_flags = struct.unpack_from("<H", raw, central_pos + 8)[0]
        struct.pack_into("<H", raw, local_pos + 6, local_flags | 0x1)
        struct.pack_into("<H", raw, central_pos + 8, central_flags | 0x1)
        archive_path.write_bytes(bytes(raw))

        with pytest.raises(TransferFileError, match="encryption"):
            TransferReader.open(archive_path, "correct horse battery staple")

    def test_corrupt_crc_manifest_raises_transfer_file_error(self, tmp_path: Path) -> None:
        archive_path = tmp_path / "corrupt-crc.uatransfer"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("manifest.json", b'{"format":"universal-agents-team-transfer"}')
        raw = bytearray(archive_path.read_bytes())
        payload_idx = raw.index(b'{"format":')
        raw[payload_idx] ^= 0xFF
        archive_path.write_bytes(bytes(raw))

        with pytest.raises(TransferFileError, match="could not be read"):
            TransferReader.open(archive_path, "correct horse battery staple")


class TestExplicitEmptyEnvIsolation:
    def test_resolve_telemetry_binary_does_not_leak_ambient_path_for_empty_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_bin_dir = tmp_path / "ambient_bin"
        fake_bin_dir.mkdir()
        fake_exe = fake_bin_dir / UA_TELEMETRY_BINARY_NAME
        fake_exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_exe.chmod(0o755)
        monkeypatch.setenv("PATH", str(fake_bin_dir))
        monkeypatch.delenv("UA_TELEMETRY_BIN", raising=False)

        assert resolve_telemetry_binary(env={"PATH": str(fake_bin_dir)}) == fake_exe.resolve()

        # Passing env={} omits PATH; it must not search ambient os.environ["PATH"].
        # Patch fallback system/repo paths out so only PATH lookup could succeed.
        monkeypatch.setattr("activity_collector.binary._is_executable_file", lambda _p: False)
        with pytest.raises(FileNotFoundError):
            resolve_telemetry_binary(env={}, allow_path_lookup=True)

    def test_reject_removed_public_url_env_vars_respects_empty_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("USER_DOCS_BASE_URL", "http://example.invalid")
        reject_removed_public_url_env_vars(env={})

        with pytest.raises(ValueError, match="USER_DOCS_BASE_URL"):
            reject_removed_public_url_env_vars(env={"USER_DOCS_BASE_URL": "http://example.invalid"})

    def test_resolve_env_postgres_dsn_respects_empty_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("POSTGRES_DSN", "postgresql://user:pass@localhost/db")
        assert (
            _resolve_env_postgres_dsn(
                configured_dsn=None,
                env={},
                setting_label="state.storage.postgres.dsn",
            )
            is None
        )

    def test_resolve_nats_service_root_respects_empty_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TEAM_NATS_SERVICE_ROOT", str(tmp_path / "ambient-nats"))
        assert resolve_nats_service_root(env={}) == Path("/data/services/nats").resolve()


class TestFinitePositiveFloatValidation:
    @pytest.mark.parametrize(
        "bad_value",
        [float("nan"), float("inf"), float("-inf"), "nan", "inf", "-inf", True, False, 0, -1.5],
    )
    def test_normalize_positive_float_rejects_non_finite_and_bools(self, bad_value: object) -> None:
        with pytest.raises(ValueError):
            _normalize_positive_float(bad_value, field_name="test.timeout")

    @pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), "nan", "inf"])
    def test_compactor_validation_rejects_non_finite_floats(self, bad_value: object) -> None:
        with pytest.raises(ValueError, match="finite"):
            validate_conversation_compactor_config({"options": {"trigger_ratio": bad_value}})
        expected = "finite" if isinstance(bad_value, float) else "must be a number"
        with pytest.raises(ValueError, match=expected):
            validate_conversation_compactor_config({"options": {"compaction_timeout_seconds": bad_value}})

    @pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), "nan", "inf", True])
    def test_runtime_settings_models_reject_non_finite_and_bool_timeouts(
        self, bad_value: object
    ) -> None:
        with pytest.raises(ValidationError):
            ActivityCollectorSettings(connect_timeout_seconds=bad_value)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            ExecutionControlRunnerSettings(tick_interval_seconds=bad_value)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            Crawl4AIServiceSettings(timeout_seconds=bad_value)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            SearXNGServiceSettings(timeout_seconds=bad_value)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            SignalAppSettings(request_timeout_seconds=bad_value)  # type: ignore[arg-type]
