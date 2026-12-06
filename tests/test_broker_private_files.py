"""Interrupted credential files never become completed import identities."""

from __future__ import annotations

import base64
import os
from contextlib import contextmanager
from pathlib import Path

import pytest

from access_control import safe_open
from secure_tool_broker import credential_transfer, private_files
from secure_tool_broker.credential_state import write_private_broker_file


def _record(kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "credentials"
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIALS_DIR", str(root))
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_STATE_BACKEND_MODE", "files")
    overrides = tmp_path / "credential_template_overrides.yaml"
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_TEMPLATE_OVERRIDES_PATH", str(overrides))
    owner = credential_transfer.CredentialOwnerV1(kind="person", owner_id="usr_review")
    folder = credential_transfer._owner_folder(owner)
    if kind == "owner_file":
        content = b"complete harmless session"
        return dict(kind=kind, owner=owner.model_dump(), path="bitwarden/session",
                    content_b64=base64.b64encode(content).decode()), folder / "bitwarden/session", content
    if kind == "stored_value":
        content = "complete harmless sign-in"
        return dict(kind=kind, owner=owner.model_dump(), name="github.sign_in", value=content), folder / "gh/token", (content + "\n").encode()
    content = "schema_version: 1\ntemplates: {}\n"
    return dict(kind=kind, owner=dict(kind="team", owner_id="team_review"), content=content), overrides, content.encode()


def _interrupt_first_write(monkeypatch: pytest.MonkeyPatch) -> None:
    original = os.fdopen
    interrupted = False

    @contextmanager
    def fdopen(descriptor, *args, **kwargs):
        nonlocal interrupted
        with original(descriptor, *args, **kwargs) as handle:
            if interrupted:
                yield handle
                return
            interrupted = True

            class PartialWriter:
                def write(self, content):
                    handle.write(content[:3])
                    handle.flush()
                    raise OSError("injected interrupted credential write")

            yield PartialWriter()

    monkeypatch.setattr(private_files.os, "fdopen", fdopen)


@pytest.mark.parametrize("kind", ["owner_file", "template_overrides", "stored_value"])
def test_interrupted_import_has_no_destination_and_retries_the_complete_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    raw, target, expected = _record(kind, tmp_path, monkeypatch)
    _interrupt_first_write(monkeypatch)

    [failed] = credential_transfer.import_credentials([raw], team_id="team_review")
    assert not failed.imported and failed.retryable
    assert not target.exists()
    assert not list(tmp_path.rglob(".credential-write-*"))

    [retried] = credential_transfer.import_credentials([raw], team_id="team_review")
    assert retried.imported
    assert target.read_bytes() == expected
    assert target.stat().st_mode & 0o777 == 0o600
    assert not list(tmp_path.rglob(".credential-write-*"))


def test_normal_broker_save_retains_the_complete_old_value_until_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "session"
    write_private_broker_file(target, "complete old session")
    _interrupt_first_write(monkeypatch)

    with pytest.raises(OSError, match="interrupted credential write"):
        write_private_broker_file(target, "complete new session")
    assert target.read_bytes() == b"complete old session\n"
    assert not list(tmp_path.rglob(".credential-write-*"))

    write_private_broker_file(target, "complete new session")
    assert target.read_bytes() == b"complete new session\n"
    assert target.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("exclusive", [False, True])
@pytest.mark.parametrize("linked_folder", [False, True])
def test_private_writer_refuses_file_and_folder_links(
    tmp_path: Path, exclusive: bool, linked_folder: bool
) -> None:
    root = tmp_path / "credentials"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "session"
    sentinel.write_bytes(b"kept outside value")
    if linked_folder:
        (root / "bitwarden").symlink_to(outside, target_is_directory=True)
        parts = ("bitwarden", "session")
    else:
        (root / "session").symlink_to(sentinel)
        parts = ("session",)

    with pytest.raises(safe_open.UnsafePath) as refused:
        private_files.write_private_file(root, parts, b"replacement", exclusive=exclusive)
    assert refused.value.reason == safe_open.REASON_LINK
    assert sentinel.read_bytes() == b"kept outside value"
    assert not list(tmp_path.rglob(".credential-write-*"))
