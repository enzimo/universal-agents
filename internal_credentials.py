"""Generate and maintain env-owned internal service credentials."""

from __future__ import annotations

import argparse
import errno
import logging
import os
import re
import secrets
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence
from urllib.parse import quote

LOGGER = logging.getLogger(__name__)


INTERNAL_ENV_KEYS = {
    "POSTGRES_DSN",
    "ACTIVITY_COLLECTOR_USER_TOKEN",
    "ACTIVITY_COLLECTOR_ADMIN_TOKEN",
    "ACTIVITY_COLLECTOR_INGEST_TOKEN",
    "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN",
    "WEB_CHAT_AUTH_TOKEN",
    "SECURE_TOOL_BROKER_TOKEN",
    "GOG_KEYRING_PASSWORD",
}


@dataclass(frozen=True)
class InternalCredentialRequest:
    instance_name: str
    storage_backend: str = "sqlite"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str | None = None
    username: str = "generated"
    include_web_chat_token: bool = True
    existing_postgres_dsn: str | None = None
    rotate: bool = False


def slugify_instance_name(instance_name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", str(instance_name or "").strip().lower()).strip("_")
    return slug or "assistant"


def generated_username(instance_name: str) -> str:
    return f"team_{slugify_instance_name(instance_name)}"


def _random_secret(prefix: str = "") -> str:
    value = secrets.token_urlsafe(32)
    return f"{prefix}{value}" if prefix else value


def _resolve_username(request: InternalCredentialRequest) -> str:
    raw = str(request.username or "generated").strip()
    if raw in {"", "generated"}:
        return generated_username(request.instance_name)
    return raw


def _postgres_dsn(*, username: str, password: str, host: str, port: int, database: str) -> str:
    formatted_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return (
        "postgresql://"
        f"{quote(username, safe='')}:{quote(password, safe='')}"
        f"@{formatted_host}:{int(port)}/{quote(database, safe='')}"
    )


def generate_internal_credentials(
    request: InternalCredentialRequest,
    *,
    existing: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Return env values for internal services, preserving existing values unless rotating."""
    existing_values = {
        str(k): str(v)
        for k, v in dict(existing or {}).items()
        if v is not None and str(v).strip() != ""
    }

    def pick(key: str, generated: str, *, unsafe_values: Iterable[str] = ()) -> str | None:
        if existing_values.get(f"{key}_FILE"):
            return None
        existing_value = existing_values.get(key)
        unsafe = {str(value).strip() for value in unsafe_values}
        if not request.rotate and existing_value and existing_value.strip() not in unsafe:
            return existing_value
        return generated

    values: dict[str, str] = {}

    activity_user_token = pick("ACTIVITY_COLLECTOR_USER_TOKEN", _random_secret("acu_"))
    if activity_user_token is not None:
        values["ACTIVITY_COLLECTOR_USER_TOKEN"] = activity_user_token
    activity_admin_token = pick("ACTIVITY_COLLECTOR_ADMIN_TOKEN", _random_secret("aca_"))
    if activity_admin_token is not None:
        values["ACTIVITY_COLLECTOR_ADMIN_TOKEN"] = activity_admin_token
    activity_ingest_token = pick("ACTIVITY_COLLECTOR_INGEST_TOKEN", _random_secret("aci_"))
    if activity_ingest_token is not None:
        values["ACTIVITY_COLLECTOR_INGEST_TOKEN"] = activity_ingest_token
    activity_agent_query_token = pick(
        "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN", _random_secret("acq_")
    )
    if activity_agent_query_token is not None:
        values["ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN"] = activity_agent_query_token
    if request.include_web_chat_token:
        web_chat_auth_token = pick("WEB_CHAT_AUTH_TOKEN", _random_secret("uaweb_"))
        if web_chat_auth_token is not None:
            values["WEB_CHAT_AUTH_TOKEN"] = web_chat_auth_token

    storage_backend = str(request.storage_backend or "sqlite").strip().lower()
    if storage_backend == "postgresql":
        storage_backend = "postgres"
    if storage_backend == "postgres":
        if existing_values.get("POSTGRES_DSN_FILE"):
            postgres_dsn = None
        elif request.existing_postgres_dsn and not request.rotate and not existing_values.get("POSTGRES_DSN"):
            postgres_dsn = request.existing_postgres_dsn
        else:
            postgres_username = _resolve_username(request)
            postgres_password = _random_secret()
            database = (request.postgres_db or "").strip() or f"{slugify_instance_name(request.instance_name)}_runtime"
            postgres_dsn = pick(
                "POSTGRES_DSN",
                _postgres_dsn(
                    username=postgres_username,
                    password=postgres_password,
                    host=request.postgres_host,
                    port=request.postgres_port,
                    database=database,
                ),
            )
        if postgres_dsn is not None:
            values["POSTGRES_DSN"] = postgres_dsn

    # The secure tool broker always runs: its token, and the keyring password
    # of the Google Workspace CLI it runs, are always generated.
    broker_token = pick("SECURE_TOOL_BROKER_TOKEN", _random_secret("stb_"))
    if broker_token is not None:
        values["SECURE_TOOL_BROKER_TOKEN"] = broker_token
    gog_keyring_password = pick("GOG_KEYRING_PASSWORD", _random_secret("gog_"))
    if gog_keyring_password is not None:
        values["GOG_KEYRING_PASSWORD"] = gog_keyring_password

    return values


def internal_credential_names(request: InternalCredentialRequest) -> tuple[str, ...]:
    """The names ``generate_internal_credentials`` creates for ``request``.

    Installs whose secrets come from the environment (launch.secrets_source:
    environment) generate nothing, so onboarding uses this list to say which
    values the environment must hold. Keep it in step with
    ``generate_internal_credentials``; tests compare the two.
    """

    names = [
        "ACTIVITY_COLLECTOR_USER_TOKEN",
        "ACTIVITY_COLLECTOR_ADMIN_TOKEN",
        "ACTIVITY_COLLECTOR_INGEST_TOKEN",
        "ACTIVITY_COLLECTOR_AGENT_QUERY_TOKEN",
    ]
    if request.include_web_chat_token:
        names.append("WEB_CHAT_AUTH_TOKEN")
    if str(request.storage_backend or "sqlite").strip().lower() in {"postgres", "postgresql"}:
        names.append("POSTGRES_DSN")
    names += ["SECURE_TOOL_BROKER_TOKEN", "GOG_KEYRING_PASSWORD"]
    return tuple(names)


def _env_line_key(raw_line: str) -> str | None:
    """Return the variable name on an assignment line (handling optional ``export ``), or None."""

    stripped = raw_line.strip()
    if not stripped or stripped.startswith("#") or "=" not in raw_line:
        return None
    raw_key = raw_line.split("=", 1)[0].strip()
    key = re.sub(r"^export\s+", "", raw_key).strip()
    return key or None


def _unescape_double_quoted_env_value(value: str) -> str:
    return re.sub(r'\\([\\"])', r"\1", value)


def parse_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        key = _env_line_key(raw_line)
        if key is None:
            continue
        _left, value = raw_line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            quote_char = value[0]
            value = value[1:-1]
            if quote_char == '"':
                value = _unescape_double_quoted_env_value(value)
        values[key] = value
    return values


_VALID_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")


def is_valid_env_key(key: str) -> bool:
    """Return True when ``key`` is a valid single-token POSIX environment variable name."""

    return isinstance(key, str) and bool(_VALID_ENV_KEY.fullmatch(key))


def _validate_env_key(key: str) -> str:
    if not is_valid_env_key(key):
        raise ValueError(
            "Environment variable names must match ^[A-Za-z_][A-Za-z0-9_]*$ "
            "and must not contain '=', whitespace, newline, or NUL characters."
        )
    return key


def _format_env_value(value: str) -> str:
    if any(ch in value for ch in ("\n", "\r", "\x00")):
        raise ValueError("Environment variable values must not contain newline or NUL characters.")
    if re.fullmatch(r"[A-Za-z0-9_./:@%+=,-]+", value):
        return value
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def render_env(values: Mapping[str, str]) -> str:
    return (
        "\n".join(
            f"{_validate_env_key(str(key))}={_format_env_value(str(values[key]))}"
            for key in sorted(values)
        )
        + "\n"
    )


def _write_env_file_preserving_metadata(path: Path, text: str) -> None:
    """Write ``path`` atomically (except on single-file bind mounts / unwritable dirs) preserving mode and owner.

    Symlinks are resolved to their real target so the link itself stays intact and the operator's
    real secrets file is updated. Existing files keep their permission bits (e.g. ``0600`` or
    ``0640``) and, when running as root, their original uid/gid so host-owned bind-mounted env
    files stay readable/editable. When creating a sibling temp file is not permitted
    (``EACCES``/``EPERM``/``EROFS``), when running non-root against a file owned by another uid,
    or when ``os.replace`` hits a single-file bind mount (``EBUSY``/``EXDEV``), falls back to
    writing the target file in place. Newly created files use mode ``0600``.
    """

    target_path = Path(os.path.realpath(path)) if path.is_symlink() else path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    orig_mode: int | None = None
    orig_uid: int | None = None
    orig_gid: int | None = None
    try:
        st = target_path.stat()
    except FileNotFoundError:
        pass
    else:
        orig_mode = stat.S_IMODE(st.st_mode)
        orig_uid = st.st_uid
        orig_gid = st.st_gid

    target_mode = orig_mode if orig_mode is not None else 0o600
    euid = os.geteuid() if hasattr(os, "geteuid") else None
    if orig_uid is not None and euid is not None and euid != 0 and orig_uid != euid:
        LOGGER.debug(
            "Writing %s in place to preserve file owner uid=%s under non-root euid=%s.",
            target_path,
            orig_uid,
            euid,
        )
        target_path.write_text(text, encoding="utf-8")
        return

    payload = text.encode("utf-8")
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}.{secrets.token_hex(6)}")
    try:
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, target_mode)
    except OSError as exc:
        if orig_mode is not None and exc.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
            LOGGER.debug(
                "Writing %s in place because temporary file creation in %s failed (%s).",
                target_path,
                target_path.parent,
                exc,
            )
            target_path.write_text(text, encoding="utf-8")
            return
        raise
    try:
        try:
            os.fchmod(fd, target_mode)
            if orig_uid is not None and orig_gid is not None and euid == 0:
                try:
                    os.fchown(fd, orig_uid, orig_gid)
                except OSError as exc:
                    LOGGER.warning(
                        "Could not preserve owner (%s:%s) while rewriting %s: %s. event=env_file_chown_failed",
                        orig_uid,
                        orig_gid,
                        target_path,
                        exc,
                    )
            view = memoryview(payload)
            written = 0
            while written < len(view):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.replace(tmp_path, target_path)
        except OSError as exc:
            if exc.errno not in (errno.EBUSY, errno.EXDEV):
                raise
            # Single-file bind mounts cannot be replaced via rename; fall back to in-place write
            # while ensuring newly created files are never briefly world-readable before chmod.
            tmp_path.unlink(missing_ok=True)
            fallback_fd = os.open(
                target_path,
                os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                target_mode,
            )
            try:
                if orig_mode is None:
                    os.fchmod(fallback_fd, target_mode)
                view = memoryview(payload)
                written = 0
                while written < len(view):
                    written += os.write(fallback_fd, view[written:])
                os.fsync(fallback_fd)
            finally:
                os.close(fallback_fd)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def merge_env_file(
    path: Path,
    generated_values: Mapping[str, str],
    *,
    rotate: bool = False,
    remove_keys: Iterable[str] = (),
) -> dict[str, str]:
    """Merge generated internal values into a dotenv file while preserving other lines, mode, and owner."""
    for key in generated_values:
        _validate_env_key(str(key))
    existing = parse_env_file(path)
    merged = dict(existing)
    stale_keys = {str(key) for key in remove_keys if key not in generated_values}
    for key in stale_keys:
        merged.pop(key, None)
    for key, value in generated_values.items():
        if rotate or not merged.get(key):
            merged[key] = str(value)

    existing_lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    seen: set[str] = set()
    output: list[str] = []
    for raw_line in existing_lines:
        key = _env_line_key(raw_line)
        if key is None:
            output.append(raw_line)
            continue
        if key in stale_keys:
            seen.add(key)
            continue
        if key in generated_values:
            output.append(f"{key}={_format_env_value(merged[key])}")
            seen.add(key)
        else:
            output.append(raw_line)
            seen.add(key)

    missing_keys = [key for key in generated_values if key not in seen]
    if missing_keys:
        if output and output[-1].strip():
            output.append("")
        output.append("# Generated internal service credentials. Keep this file outside the workspace.")
        for key in sorted(missing_keys):
            output.append(f"{key}={_format_env_value(merged[key])}")

    _write_env_file_preserving_metadata(path, "\n".join(output).rstrip() + "\n")
    return merged


def remove_env_file_keys(
    env_path: Path | None,
    names: Sequence[str],
    *,
    description: str,
    log_context: str,
    event: str,
    logger: logging.Logger,
) -> list[str]:
    """Strip assignment lines for ``names`` from ``env_path`` in place and log variable names only.

    Preserves all other keys, comments, owner, symlinks, and file permissions via
    ``merge_env_file``. Returns the removed variable names in ``names`` order, or ``[]`` without
    rewriting when ``env_path`` is missing, not a regular file, or contains none of ``names``.
    Converts ``OSError`` on read or write into ``ValueError`` with names-only remediation guidance.
    """

    if env_path is None or not env_path.is_file():
        return []
    removed_names = tuple(names)
    removed_set = frozenset(removed_names)
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(
            f"Could not read {env_path} to automatically remove {description}: {exc}. "
            "Remove those variables manually from that file and restart."
        ) from exc
    seen: set[str] = set()
    for raw_line in lines:
        key = _env_line_key(raw_line)
        if key in removed_set:
            seen.add(key)
    if not seen:
        return []
    ordered_found = [name for name in removed_names if name in seen]
    try:
        merge_env_file(env_path, {}, remove_keys=removed_names)
    except OSError as exc:
        names_text = ", ".join(ordered_found)
        raise ValueError(
            f"Could not automatically remove {description} ({names_text}) "
            f"from {env_path}: {exc}. Remove them manually from that file and restart."
        ) from exc
    logger.info(
        "Removed %s from %s %s (%s). event=%s path=%s names=%s",
        description,
        env_path,
        log_context,
        ", ".join(ordered_found),
        event,
        env_path,
        ",".join(ordered_found),
    )
    return ordered_found


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate internal service credentials for NATS-backed Team Agents.")
    parser.add_argument("--instance-name", required=True)
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--storage-backend", choices=["sqlite", "postgres"], default="sqlite")
    parser.add_argument("--postgres-host", default="localhost")
    parser.add_argument("--postgres-port", type=int, default=5432)
    parser.add_argument("--postgres-db", default=None)
    parser.add_argument("--username", default="generated")
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--print", action="store_true", dest="print_values")
    parser.add_argument("--write", action="store_true")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    env_path = Path(args.env_file).expanduser().resolve() if args.env_file else None
    existing = parse_env_file(env_path) if env_path else {}
    request = InternalCredentialRequest(
        instance_name=args.instance_name,
        storage_backend=args.storage_backend,
        postgres_host=args.postgres_host,
        postgres_port=args.postgres_port,
        postgres_db=args.postgres_db,
        username=args.username,
        rotate=args.rotate,
    )
    generated = generate_internal_credentials(request, existing=existing)
    if args.write:
        if env_path is None:
            raise SystemExit("--write requires --env-file")
        merged = merge_env_file(env_path, generated, rotate=args.rotate)
        if args.print_values:
            print(render_env({key: merged[key] for key in generated if key in merged}), end="")
        return
    print(render_env(generated), end="")


if __name__ == "__main__":
    main()
