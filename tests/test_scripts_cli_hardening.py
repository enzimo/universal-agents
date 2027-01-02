"""Targeted CLI and shell hardening regression tests for scripts/ utilities."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_export_xurl_credential_runs_directly_as_script_and_writes_0600_file(
    tmp_path: Path,
) -> None:
    """scripts/export_xurl_credential.py must bootstrap sys.path for direct CLI execution."""
    source = tmp_path / "auth.yml"
    source.write_text(
        "apps:\n"
        "  my-app:\n"
        "    client_id: test-client-id\n"
        "    client_secret: test-client-secret\n"
        "    oauth2_tokens:\n"
        "      alice:\n"
        "        oauth2:\n"
        "          access_token: test-access-token\n"
        "          refresh_token: test-refresh-token\n"
        "          expiration_time: 1893456000\n",
        encoding="utf-8",
    )
    output = tmp_path / "exported.json"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

    result = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "export_xurl_credential.py"),
            "--source",
            str(source),
            "--app",
            "my-app",
            "--username",
            "alice",
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr or result.stdout
    assert output.is_file()
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["client_id"] == "test-client-id"
    assert payload["client_secret"] == "test-client-secret"
    assert payload["username"] == "alice"
    assert payload["access_token"] == "test-access-token"
    assert payload["refresh_token"] == "test-refresh-token"
    assert "test-client-secret" not in result.stdout
    assert "test-client-secret" not in result.stderr
    assert "test-access-token" not in result.stderr

    # Must refuse to overwrite an existing output file (O_EXCL).
    second = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "export_xurl_credential.py"),
            "--source",
            str(source),
            "--app",
            "my-app",
            "--username",
            "alice",
            "--output",
            str(output),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert second.returncode == 1
    assert "FileExistsError" in second.stderr


def test_migrate_bundled_postgres_script_safely_passes_paths_and_secret_files(
    tmp_path: Path,
) -> None:
    """migrate_bundled_postgres_15_to_18.sh must not splice paths into sh -c or eval secret contents."""
    script_path = REPO_ROOT / "scripts" / "migrate_bundled_postgres_15_to_18.sh"

    # Syntax check the shell script itself first.
    syntax = subprocess.run(
        ["bash", "-n", str(script_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax.returncode == 0, syntax.stderr

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    dump_dir = data_dir / "it's a dir"
    dump_dir.mkdir()
    dump_file = dump_dir / "pg15'dump.sql"

    # Stub docker that records the exact argv passed to `docker run`.
    capture_file = tmp_path / "docker_argv.json"
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    docker_stub = stub_bin / "docker"
    docker_stub.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        f"with open({str(capture_file)!r}, 'w', encoding='utf-8') as f:\n"
        "    json.dump(sys.argv[1:], f)\n",
        encoding="utf-8",
    )
    docker_stub.chmod(0o755)

    result = subprocess.run(
        [
            "bash",
            str(script_path),
            "export",
            "--data-dir",
            str(data_dir),
            "--old-image",
            "ua:old",
            "--dump-file",
            str(dump_file),
        ],
        env={**os.environ, "PATH": f"{stub_bin}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr or result.stdout

    argv = json.loads(capture_file.read_text(encoding="utf-8"))
    # The container path with single quotes is passed as positional arg $1, not spliced into the script.
    assert argv[-2:] == ["_", "/data/it's a dir/pg15'dump.sql"]
    inline_script = argv[-3]
    assert 'dump="$1"' in inline_script
    assert "it's a dir" not in inline_script

    # Exercise the exact apply_pg_credentials helper from the inline script in POSIX /bin/sh
    # with a password file containing spaces, quotes, and shell metacharacters.
    secret_file = tmp_path / "pg pass file"
    tricky_secret = "p@ss word \"quoted\" 'single' $HOME; touch /tmp/should-not-run"
    secret_file.write_text(tricky_secret + "\n", encoding="utf-8")

    # Extract apply_pg_credentials() body from the inline script and run it in /bin/sh.
    start = inline_script.index("apply_pg_credentials()")
    end = inline_script.index("\n      data=", start)
    helper_def = inline_script[start:end]

    probe = subprocess.run(
        [
            "/bin/sh",
            "-ceu",
            f"{helper_def}\napply_pg_credentials\nprintf '%s' \"$PGPASSWORD\"\n",
        ],
        env={
            "PATH": os.environ["PATH"],
            "PGPASSWORD_FILE": str(secret_file),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout == tricky_secret

    # Missing *_FILE fails closed with a clear error message.
    missing_probe = subprocess.run(
        [
            "/bin/sh",
            "-ceu",
            f"{helper_def}\napply_pg_credentials\n",
        ],
        env={
            "PATH": os.environ["PATH"],
            "PGPASSWORD_FILE": str(tmp_path / "does-not-exist"),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert missing_probe.returncode == 1
    assert "PGPASSWORD_FILE points to a missing file" in missing_probe.stderr
