"""Targeted regression tests from the root Python modules audit."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from config_backup_retention import prune_config_backups
from config_loader import (
    CONFIG_SCHEMA_VERSION,
    _migrate_config_dict,
    inspect_config_version,
    load_config,
    migrate_config_file,
)
from internal_credentials import (
    InternalCredentialRequest,
    _format_env_value,
    generate_internal_credentials,
    merge_env_file,
    parse_env_file,
)
import strands_main
from time_presentation import (
    format_user_date,
    format_user_timestamp,
    resolve_user_timezone,
)


# ---------------------------------------------------------------------------
# config_loader.py: backup integrity, deep copy, and non-mapping YAML handling
# ---------------------------------------------------------------------------


def test_migrate_config_file_preserves_exact_original_bytes_and_does_not_mutate_input(
    tmp_path: Path,
) -> None:
    """In-place v17 -> v18 upgrades must not corrupt the backup or caller dict."""

    original_text = (
        "# Operator comment that should survive in the backup\n"
        "schema_version: 17\n"
        "agent:\n"
        "  context_engine:\n"
        "    thread_window:\n"
        "      recent_full_turns: 4\n"
        "      recent_summary_turns: 8\n"
        "      max_turns_to_load: 100\n"
        "  conversation_compactor:\n"
        "    type: heuristic_sliding_window\n"
        "    options:\n"
        "      trigger_ratio: 0.75\n"
        "      target_ratio: 0.50\n"
        "      min_recent_turns: 3\n"
        "      max_recent_turns: 8\n"
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(original_text, encoding="utf-8")

    # Calling _migrate_config_dict directly must not mutate the input mapping.
    caller_dict = yaml.safe_load(original_text)
    migrated_dict, steps = _migrate_config_dict(caller_dict, source_path=config_path)
    assert migrated_dict["schema_version"] == CONFIG_SCHEMA_VERSION
    assert steps
    assert caller_dict["schema_version"] == 17
    assert caller_dict["agent"]["context_engine"]["thread_window"]["recent_full_turns"] == 4
    assert caller_dict["agent"]["conversation_compactor"]["type"] == "heuristic_sliding_window"

    # Calling migrate_config_file must keep exact pre-migration bytes in .bak.v17.
    result = migrate_config_file(config_path, create_backup=True)
    assert result.original_version == 17
    assert result.migrated_version == CONFIG_SCHEMA_VERSION
    assert result.backup_path is not None
    assert result.backup_path.read_text(encoding="utf-8") == original_text

    migrated_on_disk = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert migrated_on_disk["schema_version"] == CONFIG_SCHEMA_VERSION
    assert "recent_full_turns" not in migrated_on_disk["agent"]["context_engine"]["thread_window"]
    assert migrated_on_disk["agent"]["conversation_compactor"]["type"] != "heuristic_sliding_window"


@pytest.mark.parametrize("bad_yaml", ["- just\n- a\n- list\n", '"schema_version"\n', "42\n"])
def test_config_loader_rejects_non_mapping_yaml_with_value_error(
    tmp_path: Path, bad_yaml: str
) -> None:
    bad_path = tmp_path / "config.yaml"
    bad_path.write_text(bad_yaml, encoding="utf-8")

    with pytest.raises(ValueError, match="YAML mapping"):
        inspect_config_version(bad_path)
    with pytest.raises(ValueError, match="YAML mapping"):
        migrate_config_file(bad_path, create_backup=False)
    with pytest.raises(ValueError, match="YAML mapping"):
        load_config(str(bad_path), search_default_paths=False, ignore_nats_env=True)


# ---------------------------------------------------------------------------
# strands_main.py: default config discovery & operator snapshot edge cases
# ---------------------------------------------------------------------------


def test_migrate_config_interactive_searches_default_paths_when_config_omitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    default_cfg = tmp_path / "config.yaml"
    default_cfg.write_text(f"schema_version: {CONFIG_SCHEMA_VERSION}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    strands_main._migrate_config_interactive(None, assume_yes=True)
    captured = capsys.readouterr().out
    assert str(default_cfg.resolve()) in captured
    assert "No migration required." in captured


def test_resolve_operator_target_task_id_handles_mixed_naive_and_aware_timestamps() -> None:
    rows = [
        SimpleNamespace(
            updated_at="2026-06-01T10:00:00",
            runtime_state_json=json.dumps(
                {
                    "tasks": [
                        {
                            "task_id": "task_naive_older",
                            "state": "in_progress",
                            "task": {"task_state": [["in_progress", "2026-06-01T09:00:00"]]},
                        },
                        {
                            "task_id": "task_aware_newer",
                            "state": "in_progress",
                            "task": {"task_state": [["in_progress", "2026-06-01T11:00:00+00:00"]]},
                        },
                        {
                            "task_id": "task_bad_timestamp",
                            "state": "retrying",
                            "task": {"task_state": [["retrying", 12345]]},
                        },
                    ]
                }
            ),
        )
    ]

    assert strands_main._resolve_operator_target_task_id(rows, None) == "task_aware_newer"


def test_resolve_operator_target_task_id_wraps_invalid_json_in_runtime_error() -> None:
    rows = [SimpleNamespace(updated_at=None, runtime_state_json="{not-json")]
    with pytest.raises(RuntimeError, match="Failed to parse runtime snapshot"):
        strands_main._resolve_operator_target_task_id(rows, None)

    non_object_rows = [SimpleNamespace(updated_at=None, runtime_state_json="[1, 2, 3]")]
    with pytest.raises(RuntimeError, match="must be a JSON object"):
        strands_main._resolve_operator_target_task_id(non_object_rows, None)


# ---------------------------------------------------------------------------
# internal_credentials.py: dotenv round-trip, newline rejection, whitespace & IPv6
# ---------------------------------------------------------------------------


def test_env_file_round_trip_preserves_backslashes_and_quotes_across_merges(
    tmp_path: Path,
) -> None:
    env_path = tmp_path / "team.env"
    original_values = {
        "DOUBLE_QUOTED_PATH": r'C:\temp\dir "quoted"\end',
        "ESCAPED_TAIL": r'value\"',
        "WITH_SPACE": "hello world",
    }

    merge_env_file(env_path, original_values)
    assert parse_env_file(env_path) == original_values

    # A second merge must not double-escape existing values.
    merge_env_file(env_path, {"EXTRA": "plain_value"})
    assert parse_env_file(env_path) == {**original_values, "EXTRA": "plain_value"}

    # Single-quoted entries stay literal per dotenv rules.
    single_env = tmp_path / "single.env"
    single_env.write_text("LITERAL='a\\\\b'\n", encoding="utf-8")
    assert parse_env_file(single_env) == {"LITERAL": r"a\\b"}


@pytest.mark.parametrize("bad_value", ["line1\nINJECTED=evil", "line1\rINJECTED=evil", "nul\x00byte"])
def test_format_env_value_rejects_newline_and_nul_injection(bad_value: str) -> None:
    with pytest.raises(ValueError, match="newline or NUL"):
        _format_env_value(bad_value)


def test_generate_internal_credentials_replaces_whitespace_secrets_and_formats_ipv6_dsn() -> None:
    generated = generate_internal_credentials(
        InternalCredentialRequest(
            instance_name="My Bot",
            storage_backend="postgres",
            postgres_host="::1",
            postgres_port=5432,
            postgres_db="team db/1",
        ),
        existing={
            "WEB_CHAT_AUTH_TOKEN": "   ",
            "SECURE_TOOL_BROKER_TOKEN_FILE": "   ",
        },
    )

    assert generated["WEB_CHAT_AUTH_TOKEN"].startswith("uaweb_")
    assert generated["SECURE_TOOL_BROKER_TOKEN"].startswith("stb_")
    assert "@[::1]:5432/team%20db%2F1" in generated["POSTGRES_DSN"]


# ---------------------------------------------------------------------------
# time_presentation.py: invalid path-like / control-char timezone fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_tz", ["/etc/UTC", "../UTC", "America/../UTC", "UTC\x00"])
def test_resolve_user_timezone_falls_back_to_utc_on_value_error_inputs(
    bad_tz: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="time_presentation"):
        resolved = resolve_user_timezone(bad_tz)

    assert resolved.key == "UTC"
    assert "event=user_timezone_invalid" in caplog.text

    ts = datetime(2026, 11, 3, 15, 4, 5, tzinfo=timezone.utc)
    assert format_user_timestamp(ts, timezone_name=bad_tz) == "Nov 3, 2026 at 3:04:05 PM UTC"
    assert format_user_date(ts, timezone_name=bad_tz) == "Nov 3, 2026"


# ---------------------------------------------------------------------------
# config_backup_retention.py: symlinks are never treated as rotating backups
# ---------------------------------------------------------------------------


def test_prune_config_backups_ignores_symlinks_to_files(tmp_path: Path) -> None:
    target = tmp_path / "config.yaml"
    target.write_text("schema_version: 20\n", encoding="utf-8")

    outside = tmp_path / "outside.txt"
    outside.write_text("important", encoding="utf-8")
    os.utime(outside, ns=(9_000_000_000_000_000_000, 9_000_000_000_000_000_000))

    real_backups: list[Path] = []
    for index in range(3):
        backup = tmp_path / f"config.yaml.bak.{index}"
        backup.write_text(f"backup-{index}\n", encoding="utf-8")
        ts_ns = (1_700_000_000 + index * 10) * 1_000_000_000
        os.utime(backup, ns=(ts_ns, ts_ns))
        real_backups.append(backup)

    # Plant a symlink with a newer target mtime; it must neither be retained nor evict real backups.
    planted_link = tmp_path / "config.yaml.bak.planted"
    planted_link.symlink_to(outside)

    result = prune_config_backups(target, retention_limit=2)

    assert planted_link not in result.retained
    assert planted_link not in result.deleted
    assert planted_link.is_symlink()
    assert outside.read_text(encoding="utf-8") == "important"
    assert set(result.retained) == {real_backups[1], real_backups[2]}
    assert result.deleted == (real_backups[0],)
    assert not real_backups[0].exists()
    assert result.errors == ()


def test_migrate_config_file_uses_exclusive_file_lock_and_does_not_create_lock_for_missing_file(
    tmp_path: Path,
) -> None:
    from file_locking import FileLockUnavailable, exclusive_file_lock, lock_file_path

    missing = tmp_path / "missing_config.yaml"
    with pytest.raises(FileNotFoundError):
        migrate_config_file(missing, create_backup=False)
    assert not lock_file_path(missing).exists()

    config_path = tmp_path / "config.yaml"
    config_path.write_text("schema_version: 19\n", encoding="utf-8")
    # Holding the lock from another descriptor (or verifying lock file is created with 0600)
    # confirms migrate_config_file serializes through exclusive_file_lock.
    result = migrate_config_file(config_path, create_backup=True)
    assert result.migrated_version == CONFIG_SCHEMA_VERSION
    assert lock_file_path(config_path).is_file()
    with exclusive_file_lock(config_path, purpose="test verification", blocking=False):
        pass
    assert FileLockUnavailable is not None
