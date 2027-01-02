"""Regression tests for defects found auditing the ``ua_kernel`` primitives.

The tests of a defect failed before its fix; the others pin behavior the fixes must keep.
The defects:

- ``safe_open``: an exclusive write hard-linked the target of a link planted at its
  temporary name into the agent's folder, and leaked two descriptors per attempt when a
  folder was planted there instead.
- ``redaction``: the secret pattern took quadratic time on a long run containing ``-``;
  GitHub sign-in and app tokens, GitLab and Slack tokens, short-header JWTs and
  acronym-prefixed key names were not redacted; deeply nested output raised.
- ``atomic_io``: a file was renamed into place before its content was flushed to disk.
- ``nats_endpoints``: two addresses in one string were judged by the first host only.

Token-shaped test values are assembled at run time so no secret scanner reads this file
as holding a credential.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import stat
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from ua_kernel import atomic_io, redaction, safe_open
from ua_kernel.nats_endpoints import (
    is_local_nats_endpoint,
    nats_endpoint_host,
    validate_nats_endpoints_tls_policy,
)
from ua_kernel.redaction import parse_and_redact_stdout, redact_json, redact_text
from ua_kernel.safe_open import UnsafePath

REDACTED = "[REDACTED]"
# Seconds one redaction below may take. The fixed pattern needs a few hundredths of a second
# for each input; the quadratic one needed 17 seconds for 80,000 characters of "a-".
LINEAR_TIME_LIMIT_SECONDS = 2.0


def _open_descriptors() -> int:
    return len(os.listdir("/proc/self/fd"))


def _temporary_names(folder: Path) -> list[str]:
    """The temporary files of writes in progress (entries planted by earlier attempts are not files)."""

    return [
        name
        for name in os.listdir(folder)
        if name.endswith(".tmp") and stat.S_ISREG(os.lstat(folder / name).st_mode)
    ]


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    folder = tmp_path / "workspaces" / "users" / "usr_a"
    folder.mkdir(parents=True)
    return folder


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    """A control file outside the agent's folder, on the same file system."""

    path = tmp_path / "control" / "SOUL.md"
    path.parent.mkdir()
    path.write_text("control file", encoding="utf-8")
    return path


def _swap_temporary_name(workspace: Path, make_entry: Callable[[Path], None]) -> None:
    """Put another entry at the temporary name of the write in progress.

    Stands in for agents' code running in the same folder while trusted code writes there.
    """

    (temporary,) = _temporary_names(workspace)
    planted = workspace / "planted"
    make_entry(planted)
    os.unlink(workspace / temporary)  # a folder cannot be renamed over a file
    os.rename(planted, workspace / temporary)


def _swap_before_commit(
    workspace: Path, make_entry: Callable[[Path], None]
) -> Callable[[Callable[[], None]], None]:
    """An ``around_rename`` that swaps the temporary name, then lets the write commit."""

    def around_rename(commit: Callable[[], None]) -> None:
        _swap_temporary_name(workspace, make_entry)
        commit()

    return around_rename


def _commit(commit: Callable[[], None]) -> None:
    commit()


def _no_hard_links(*_args: object, **_kwargs: object) -> None:
    raise OSError(errno.EOPNOTSUPP, "Operation not supported")


# --- safe_open: exclusive writes through a swapped temporary name --------------------------


def test_exclusive_write_never_hard_links_the_target_of_a_planted_link(workspace: Path, outside: Path) -> None:
    """A link swapped in at the temporary name must not bring the file it points at into the folder.

    Before the fix the link was followed: the control file got a second name inside the
    agent's folder, where sandboxed code may read and write everything.
    """

    around_rename = _swap_before_commit(workspace, lambda planted: os.symlink(outside, planted))

    try:
        with safe_open.writable_file(
            workspace, ("moved.txt",), exclusive=True, around_rename=around_rename
        ) as writer:
            writer.write(b"agent data")
    except UnsafePath:
        pass  # a file system that refuses to hard-link a link reports the write as failed

    # The control file still has its one name: nothing in the agent's folder is that file.
    assert outside.stat().st_nlink == 1
    assert outside.read_text(encoding="utf-8") == "control file"
    assert _temporary_names(workspace) == []
    moved = workspace / "moved.txt"
    if os.path.lexists(moved):
        # What got the new name is the planted link itself, which trusted code never follows.
        assert stat.S_ISLNK(os.lstat(moved).st_mode)
        with pytest.raises(UnsafePath) as refused:
            safe_open.read_bytes(workspace, ("moved.txt",))
        assert refused.value.reason == safe_open.REASON_LINK


def test_exclusive_write_with_an_untouched_temporary_file_still_creates_the_file(workspace: Path) -> None:
    with safe_open.writable_file(
        workspace, ("moved.txt",), exclusive=True, around_rename=_commit
    ) as writer:
        writer.write(b"agent data")

    assert (workspace / "moved.txt").read_bytes() == b"agent data"
    assert (workspace / "moved.txt").stat().st_nlink == 1
    assert os.listdir(workspace) == ["moved.txt"]

    with pytest.raises(UnsafePath, match="Already exists"):
        with safe_open.writable_file(
            workspace, ("moved.txt",), exclusive=True, around_rename=_commit
        ) as writer:
            writer.write(b"must not overwrite")
    assert (workspace / "moved.txt").read_bytes() == b"agent data"


@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc to count open descriptors")
def test_exclusive_copy_fallback_closes_its_descriptors_when_a_folder_is_planted(workspace: Path) -> None:
    """A folder at the temporary name sends the write to its copy fallback, which must not leak.

    Linking a folder fails with the error a file system without hard links gives, so the
    write copies instead. Opening the folder succeeds; before the fix both descriptors of
    the copy then stayed open in the trusted process, two per attempt, and the write failed
    with an error callers do not expect.
    """

    attempts = 5
    before = _open_descriptors()
    for attempt in range(attempts):
        around_rename = _swap_before_commit(workspace, lambda planted: planted.mkdir())
        with pytest.raises(UnsafePath) as refused:
            with safe_open.writable_file(
                workspace, (f"moved-{attempt}.txt",), exclusive=True, around_rename=around_rename
            ) as writer:
                writer.write(b"agent data")
        assert refused.value.reason == safe_open.REASON_NOT_REGULAR_FILE
        assert not (workspace / f"moved-{attempt}.txt").exists()

    assert _open_descriptors() == before


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_exclusive_copy_fallback_copies_only_a_regular_file(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without hard links, a pipe swapped in at the temporary name is refused, not copied as empty."""

    monkeypatch.setattr(safe_open.os, "link", _no_hard_links)
    around_rename = _swap_before_commit(workspace, lambda planted: os.mkfifo(planted))

    with pytest.raises(UnsafePath) as refused:
        with safe_open.writable_file(
            workspace, ("moved.txt",), exclusive=True, around_rename=around_rename
        ) as writer:
            writer.write(b"agent data")

    assert refused.value.reason == safe_open.REASON_NOT_REGULAR_FILE
    assert os.listdir(workspace) == []


def test_exclusive_copy_fallback_still_copies_the_written_file(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(safe_open.os, "link", _no_hard_links)
    content = b"agent data " * 20_000  # several read chunks

    with safe_open.writable_file(
        workspace, ("moved.txt",), exclusive=True, around_rename=_commit
    ) as writer:
        writer.write(content)

    assert (workspace / "moved.txt").read_bytes() == content
    assert os.listdir(workspace) == ["moved.txt"]


# --- redaction: time on hostile input ----------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        # Sizes keep a quadratic pattern to seconds, not minutes, so a regression fails fast.
        pytest.param("a-" * 40_000, id="hyphenated-run"),
        pytest.param("Zm9v-YmFy_" * 16_000, id="base64url-like"),
        pytest.param("eyJ-" * 20_000, id="jwt-prefix-run"),
        pytest.param(("eyJ" + "a" * 12 + ".") * 5_000, id="jwt-prefix-dotted"),
        pytest.param("xoxb-" * 16_000 + "\u00e9", id="slack-prefix-run"),
        pytest.param("-ghp_" * 8_000 + "b" * 40_000 + "\u00e9", id="github-prefixes-then-tail"),
    ],
)
def test_redaction_time_is_linear_in_the_text_length(text: str) -> None:
    """Text from a web page, a command or a chat message must not stall whoever redacts it."""

    started = time.perf_counter()
    redact_text(text)
    assert time.perf_counter() - started < LINEAR_TIME_LIMIT_SECONDS


def test_long_text_without_a_secret_is_returned_unchanged() -> None:
    text = "a-" * 20_000
    assert redact_text(text) == text


# --- redaction: token shapes -------------------------------------------------------------

_BODY = "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"
_JWT_PAYLOAD = "eyJzdWIiOiIxMjM0NTY3ODkwIiwiYWRtaW4iOnRydWV9"
_JWT_SIGNATURE = "dBjftJeZ4CVPmB92K27uhbUJU1p1r_wW1gFWFOEjXk"
# {"alg":"HS256"}: the 20-character header of tokens issued without a "typ".
_JWT_SHORT_HEADER = "eyJhbGciOiJIUzI1NiJ9"


@pytest.mark.parametrize(
    "token",
    [
        pytest.param("gh" + "o_" + _BODY, id="github-browser-sign-in"),
        pytest.param("gh" + "u_" + _BODY, id="github-app-user"),
        pytest.param("gh" + "s_" + _BODY, id="github-app-installation"),
        pytest.param("gh" + "r_" + _BODY, id="github-refresh"),
        pytest.param("glp" + "at-" + _BODY[:20], id="gitlab-personal"),
        pytest.param("xo" + "xb-" + "123456789012-1234567890123-" + _BODY[:24], id="slack-bot"),
        pytest.param("xo" + "xp-" + "123456789012-1234567890123-" + _BODY[:24], id="slack-user"),
        pytest.param(".".join((_JWT_SHORT_HEADER, _JWT_PAYLOAD, _JWT_SIGNATURE)), id="jwt-short-header"),
    ],
)
def test_token_shapes_that_used_to_pass_are_redacted(token: str) -> None:
    for text in (token, f"token: {token}", f'{{"note": "use {token} here"}}', f"TOKEN={token}\n"):
        redacted = redact_text(text)
        assert token not in redacted
        assert REDACTED in redacted
    assert redact_json({"note": f"see {token}"}) == {"note": f"see {REDACTED}"}


@pytest.mark.parametrize(
    "token",
    [
        pytest.param("gh" + "p_" + _BODY, id="github-personal"),
        pytest.param("github" + "_pat_" + _BODY, id="github-fine-grained"),
        pytest.param("glp" + "at_" + _BODY[:20], id="gitlab-underscore"),
        pytest.param("xo" + "xb_" + _BODY[:24], id="slack-underscore"),
        pytest.param("st" + "b_" + _BODY[:24], id="broker"),
        pytest.param("s" + "k-" + _BODY[:24], id="model-key"),
        pytest.param("x" + "ai-" + _BODY[:24], id="xai-key"),
        pytest.param("AI" + "za" + _BODY[:32], id="google-key"),
        pytest.param(
            ".".join(("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9", _JWT_PAYLOAD, _JWT_SIGNATURE)),
            id="jwt",
        ),
        pytest.param(
            "prefix-" + ".".join(("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9", _JWT_PAYLOAD, _JWT_SIGNATURE)),
            id="jwt-after-a-hyphenated-prefix",
        ),
    ],
)
def test_token_shapes_redacted_before_are_still_redacted(token: str) -> None:
    redacted = redact_text(f"value {token} end")
    assert REDACTED in redacted
    assert token not in redacted


@pytest.mark.parametrize(
    "text",
    [
        "version 1.2.3 of release-notes.md",
        "see docs.example.com/guide and the gho stage",
        "glpat is the prefix GitLab uses",
        "eyJ is how a JSON object starts in base64",
        "3f9a1b2c-4d5e-6f70-8192-a3b4c5d6e7f8",
        # GHS (hazard classification) and GHO (health observatory) are ordinary abbreviations.
        "columns: ghs_classification_and_labelling, ghs_signal_word, gho_indicator_code_list",
        "GHS_HAZARD_STATEMENTS_TABLE and GHO_INDICATOR_DIMENSIONS",
    ],
)
def test_ordinary_text_is_left_alone(text: str) -> None:
    assert redact_text(text) == text


# --- redaction: key names ----------------------------------------------------------------


@pytest.mark.parametrize(
    "key",
    ["APIKey", "APIToken", "DBPassword", "IDToken", "SSHKey", "HTTPPassword", "AWSSecretAccessKey"],
)
def test_key_names_that_start_with_an_acronym_are_secret(key: str) -> None:
    assert redact_json({key: "plain-value", "name": "repo"}) == {key: REDACTED, "name": "repo"}
    assert redact_json({"items": [{key: "plain-value"}]}) == {"items": [{key: REDACTED}]}


def test_paging_bookmarks_and_listed_names_stay_readable() -> None:
    value = {
        "nextPageToken": "page-2",
        "NextPageToken": "page-3",
        "next_token": "page-4",
        "clientSecretPresent": True,
        "fieldValueByName": {"Status": "Done"},
        "HTMLURL": "https://example.com/x",
        "IDs": [1, 2],
    }
    assert redact_json(value) == value


# --- redaction: deeply nested output -----------------------------------------------------


@pytest.mark.parametrize("depth", [1_500, 50_000])
def test_deeply_nested_output_is_redacted_as_text_instead_of_raising(
    depth: int, caplog: pytest.LogCaptureFixture
) -> None:
    token = "gh" + "p_" + _BODY
    stdout = "[" * depth + json.dumps(token) + "]" * depth

    with caplog.at_level(logging.WARNING, logger="ua_kernel.redaction"):
        parsed, text = parse_and_redact_stdout(stdout)

    assert parsed is None
    assert token not in text
    assert REDACTED in text
    assert "event=redaction_json_too_deep" in caplog.text


def test_ordinary_json_output_is_still_parsed() -> None:
    parsed, text = parse_and_redact_stdout('{"name": "repo", "password": "hunter2"}\n')
    assert parsed == {"name": "repo", "password": REDACTED}
    assert text == ""


# --- atomic_io: content on disk before the name points at it ------------------------------


def test_atomic_write_flushes_the_content_to_disk_before_the_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "instance_config.yaml"
    target.write_bytes(b"old settings")
    content = b"new settings\n" * 1000
    events: list[tuple[str, object]] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def record_fsync(descriptor: int) -> None:
        # What the disk is asked to keep must be the whole new content, not a partial write.
        events.append(("fsync", os.fstat(descriptor).st_size))
        real_fsync(descriptor)

    def record_replace(source: object, destination: object) -> None:
        events.append(("replace", Path(str(destination)).name))
        real_replace(source, destination)  # type: ignore[arg-type]

    monkeypatch.setattr(atomic_io.os, "fsync", record_fsync)
    monkeypatch.setattr(atomic_io.os, "replace", record_replace)

    atomic_io.atomic_write_bytes(target, content)

    assert events == [("fsync", len(content)), ("replace", target.name)]
    assert target.read_bytes() == content
    assert os.listdir(tmp_path) == [target.name]


def test_atomic_write_that_cannot_flush_keeps_the_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "instance_config.yaml"
    target.write_bytes(b"old settings")

    def failing_fsync(_descriptor: int) -> None:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(atomic_io.os, "fsync", failing_fsync)

    with pytest.raises(OSError):
        atomic_io.atomic_write_bytes(target, b"new settings")

    assert target.read_bytes() == b"old settings"
    assert os.listdir(tmp_path) == [target.name]


# --- nats_endpoints: one address per entry -----------------------------------------------


@pytest.mark.parametrize(
    "address",
    [
        "nats://localhost:4222,nats://hub.example.com:4222",
        "nats://127.0.0.1:4222,hub.example.com:4222",
        "nats://u1:pw9@localhost:4222,nats://hub.example.com:4222",
        "localhost:4222,hub.example.com:4222",
        "nats://localhost:not-a-port",
        "nats://127.0.0.1:99999",
    ],
)
def test_an_address_with_an_unreadable_port_is_not_loopback(address: str) -> None:
    """Two addresses in one entry parse as the first host with a port that is no number."""

    assert nats_endpoint_host(address) == "<invalid>"
    assert not is_local_nats_endpoint(address)
    with pytest.raises(ValueError) as refused:
        validate_nats_endpoints_tls_policy([address], setting_name="NATS_URL")
    message = str(refused.value)
    assert "Unreadable NATS address in NATS_URL" in message
    # The address may carry a password, so it is never echoed.
    assert "pw9" not in message
    assert "hub.example.com" not in message


@pytest.mark.parametrize(
    ("address", "host"),
    [
        ("nats://localhost:4222", "localhost"),
        ("nats://localhost", "localhost"),
        ("nats://localhost:", "localhost"),
        ("localhost:4222", "localhost"),
        ("127.0.0.1", "127.0.0.1"),
        ("nats://[::1]:4222", "::1"),
        ("nats://user:pw@127.0.0.1:4222", "127.0.0.1"),
        ("NATS://LOCALHOST:4222", "localhost"),
    ],
)
def test_loopback_addresses_are_still_accepted_in_plaintext(address: str, host: str) -> None:
    assert nats_endpoint_host(address).lower() == host
    assert is_local_nats_endpoint(address)
    assert validate_nats_endpoints_tls_policy([address]) == (address,)


def test_remote_addresses_keep_their_rules() -> None:
    assert validate_nats_endpoints_tls_policy(["tls://hub.example.com:4222", "tls://hub2.example.com"]) == (
        "tls://hub.example.com:4222",
        "tls://hub2.example.com",
    )
    with pytest.raises(ValueError, match="Plaintext NATS endpoint"):
        validate_nats_endpoints_tls_policy(["nats://hub.example.com:4222"])
    with pytest.raises(ValueError, match="Mixed plaintext"):
        validate_nats_endpoints_tls_policy(["nats://localhost:4222", "tls://hub.example.com:4222"])


def test_secret_pattern_is_shared_with_the_knowledge_content_check() -> None:
    """The knowledge base refuses credentials with this same pattern, so it widens with it."""

    from ua_kernel.knowledge import sensitive_content

    assert sensitive_content.SECRET_VALUE_RE is redaction.SECRET_VALUE_RE
