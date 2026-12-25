"""Pure-Python, zero-subprocess Git workspace metadata reader for coding briefs.

Reads ``.git/HEAD``, loose refs, ``packed-refs``, and v2/v3 ``.git/index``
files strictly within a verified ``WorkspaceScope`` without spawning any
subprocesses. Every file read is bounded in size, symlink targets are verified
to remain within ``allowed_roots`` before opening or ``lstat``ing, SHA-256
object-format indexes are skipped safely, multi-stage conflict entries are
deduplicated, and corrupt or truncated indexes fail gracefully with a
structured log event.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
from pathlib import Path
import re
import struct
from typing import Optional

from ua_kernel.instance_layout import WorkspaceScope

MAX_CHANGED_FILES = 12
MAX_INDEX_ENTRIES = 2000
MAX_INDEX_BYTES = 8 * 1024 * 1024
MAX_PACKED_REFS_BYTES = 256 * 1024
MAX_HEAD_BYTES = 4096
MAX_CONFIG_BYTES = 64 * 1024

_SHA256_OBJECT_FORMAT_RE = re.compile(r"(?im)^\s*objectformat\s*=\s*sha256\b")


def is_within_roots(candidate: Path, roots: Sequence[Path]) -> bool:
    """Return True when ``candidate`` resolves inside at least one root in ``roots``."""
    try:
        resolved = candidate.expanduser().resolve()
    except OSError:
        return False
    for root in roots:
        try:
            resolved.relative_to(root.expanduser().resolve())
            return True
        except ValueError:
            continue
    return False


def _read_bounded_bytes(path: Path, max_bytes: int) -> bytes:
    """Read at most ``max_bytes`` bytes from ``path`` using a bounded file read."""
    with path.open("rb") as fh:
        return fh.read(max_bytes)


def _is_sha256_repo(
    *,
    git_dir: Path,
    common_dir: Path,
    allowed_roots: Sequence[Path],
    logger: logging.Logger,
) -> bool:
    """Detect ``extensions.objectformat = sha256`` in repository config."""
    seen: set[Path] = set()
    for base in (common_dir, git_dir):
        cfg = (base / "config").resolve()
        if cfg in seen or not is_within_roots(cfg, allowed_roots) or not cfg.is_file():
            continue
        seen.add(cfg)
        try:
            text = _read_bounded_bytes(cfg, MAX_CONFIG_BYTES).decode("utf-8", errors="replace")
        except OSError as exc:
            logger.debug("Could not read git config %s while checking objectformat: %s", cfg, exc)
            continue
        if _SHA256_OBJECT_FORMAT_RE.search(text):
            return True
    return False


def resolve_git_dirs(
    repo_root: Path,
    *,
    allowed_roots: Sequence[Path],
    logger: logging.Logger,
) -> tuple[Optional[Path], Optional[Path], Optional[str]]:
    """Resolve ``(git_dir, common_dir, skipped_reason)`` strictly inside ``allowed_roots``."""
    dot_git = repo_root / ".git"
    if not dot_git.exists():
        return None, None, None
    if not is_within_roots(dot_git, allowed_roots):
        logger.warning(
            "Skipping git state in coding working brief because .git escapes workspace scope. "
            "event=coding_brief_gitdir_outside_scope path=%s",
            dot_git,
        )
        return None, None, "gitdir_outside_scope"
    resolved_dot_git = dot_git.resolve()
    if resolved_dot_git.is_dir():
        return resolved_dot_git, resolved_dot_git, None

    if resolved_dot_git.is_file():
        try:
            raw = _read_bounded_bytes(resolved_dot_git, MAX_HEAD_BYTES).decode("utf-8", errors="replace").strip()
        except OSError as exc:
            logger.warning(
                "Failed to read .git pointer file while building coding brief. "
                "event=coding_brief_git_pointer_read_failed path=%s error=%s",
                resolved_dot_git,
                exc,
            )
            return None, None, "git_pointer_unreadable"
        if not raw.lower().startswith("gitdir:"):
            return None, None, "git_pointer_invalid"
        raw_target = raw.split(":", 1)[1].strip()
        if not raw_target or "\x00" in raw_target:
            return None, None, "git_pointer_invalid"
        target_path = Path(raw_target)
        try:
            git_dir = (target_path if target_path.is_absolute() else (repo_root / target_path)).resolve()
        except OSError:
            return None, None, "git_pointer_invalid"
        if not is_within_roots(git_dir, allowed_roots) or not git_dir.is_dir():
            logger.warning(
                "Skipping git state in coding working brief because worktree gitdir is outside workspace scope. "
                "event=coding_brief_gitdir_outside_scope gitdir=%s",
                git_dir,
            )
            return None, None, "gitdir_outside_scope"
        common_dir = git_dir
        commondir_file = git_dir / "commondir"
        if commondir_file.exists():
            if not is_within_roots(commondir_file, allowed_roots):
                logger.warning(
                    "Skipping git state in coding working brief because commondir file escapes workspace scope. "
                    "event=coding_brief_gitdir_outside_scope path=%s",
                    commondir_file,
                )
                return None, None, "gitdir_outside_scope"
            resolved_commondir_file = commondir_file.resolve()
            if resolved_commondir_file.is_file():
                try:
                    raw_common = (
                        _read_bounded_bytes(resolved_commondir_file, MAX_HEAD_BYTES)
                        .decode("utf-8", errors="replace")
                        .strip()
                    )
                    if raw_common:
                        if "\x00" in raw_common:
                            return None, None, "git_pointer_invalid"
                        cpath = Path(raw_common)
                        resolved_common = (
                            cpath if cpath.is_absolute() else (git_dir / cpath)
                        ).resolve()
                        if not is_within_roots(resolved_common, allowed_roots):
                            logger.warning(
                                "Skipping git state in coding working brief because worktree commondir is outside workspace scope. "
                                "event=coding_brief_gitdir_outside_scope commondir=%s",
                                resolved_common,
                            )
                            return None, None, "gitdir_outside_scope"
                        common_dir = resolved_common
                except OSError as exc:
                    logger.warning(
                        "Failed to read git commondir while building coding brief. "
                        "event=coding_brief_commondir_read_failed path=%s error=%s",
                        resolved_commondir_file,
                        exc,
                    )
        return git_dir, common_dir, None

    return None, None, None


def _resolve_ref_sha(
    ref_name: str,
    *,
    git_dir: Path,
    common_dir: Path,
    allowed_roots: Sequence[Path],
    logger: logging.Logger,
) -> Optional[str]:
    clean_ref = ref_name.strip().lstrip("/")
    if not clean_ref or "\x00" in clean_ref or ".." in Path(clean_ref).parts:
        return None
    for base in (git_dir, common_dir):
        try:
            ref_file = (base / clean_ref).resolve()
        except OSError:
            continue
        if is_within_roots(ref_file, allowed_roots) and ref_file.is_file():
            try:
                val = _read_bounded_bytes(ref_file, MAX_HEAD_BYTES).decode("utf-8", errors="replace").strip()
                if re.fullmatch(r"[0-9a-fA-F]{7,64}", val):
                    return val[:12].lower()
            except OSError as exc:
                logger.warning(
                    "Failed to read git ref file while building coding brief. "
                    "event=coding_brief_ref_read_failed path=%s error=%s",
                    ref_file,
                    exc,
                )
    try:
        packed_refs = (common_dir / "packed-refs").resolve()
    except OSError:
        return None
    if is_within_roots(packed_refs, allowed_roots) and packed_refs.is_file():
        try:
            raw_packed = _read_bounded_bytes(packed_refs, MAX_PACKED_REFS_BYTES).decode("utf-8", errors="replace")
            for line in raw_packed.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith(("#", "^")):
                    continue
                parts = stripped.split(None, 1)
                if len(parts) == 2 and parts[1].strip() == clean_ref:
                    sha = parts[0].strip()
                    if re.fullmatch(r"[0-9a-fA-F]{7,64}", sha):
                        return sha[:12].lower()
        except OSError as exc:
            logger.warning(
                "Failed to read git packed-refs while building coding brief. "
                "event=coding_brief_packed_refs_read_failed path=%s error=%s",
                packed_refs,
                exc,
            )
    return None


def read_git_head(
    *,
    git_dir: Path,
    common_dir: Path,
    allowed_roots: Sequence[Path],
    logger: logging.Logger,
) -> tuple[Optional[str], Optional[str]]:
    """Read branch name (or ``'detached'``) and short HEAD SHA without spawning git."""
    try:
        head_file = (git_dir / "HEAD").resolve()
    except OSError:
        return None, None
    if not is_within_roots(head_file, allowed_roots) or not head_file.is_file():
        return None, None
    try:
        raw_head = _read_bounded_bytes(head_file, MAX_HEAD_BYTES).decode("utf-8", errors="replace").strip()
    except OSError as exc:
        logger.warning(
            "Failed to read git HEAD while building coding brief. "
            "event=coding_brief_head_read_failed path=%s error=%s",
            head_file,
            exc,
        )
        return None, None
    if not raw_head or "\x00" in raw_head:
        return None, None
    if raw_head.startswith("ref:"):
        ref_name = raw_head[4:].strip()
        branch = ref_name[len("refs/heads/") :] if ref_name.startswith("refs/heads/") else ref_name
        sha = _resolve_ref_sha(
            ref_name,
            git_dir=git_dir,
            common_dir=common_dir,
            allowed_roots=allowed_roots,
            logger=logger,
        )
        return branch or None, sha
    if re.fullmatch(r"[0-9a-fA-F]{7,64}", raw_head):
        return "detached", raw_head[:12].lower()
    return None, None


def _read_bounded_index_bytes(index_path: Path, *, logger: logging.Logger) -> Optional[bytes]:
    try:
        size = index_path.stat().st_size
        if size < 12 or size > MAX_INDEX_BYTES:
            logger.info(
                "Skipping git index scan in coding brief because index size is outside bounds. "
                "event=coding_brief_git_index_size_skipped size_bytes=%s",
                size,
            )
            return None
        data = _read_bounded_bytes(index_path, MAX_INDEX_BYTES + 1)
    except OSError as exc:
        logger.warning(
            "Failed to read git index while building coding brief. "
            "event=coding_brief_git_index_read_failed path=%s error=%s",
            index_path,
            exc,
        )
        return None
    if len(data) < 12 or len(data) > MAX_INDEX_BYTES:
        logger.info(
            "Skipping git index scan in coding brief because read byte length is outside bounds. "
            "event=coding_brief_git_index_size_skipped size_bytes=%s",
            len(data),
        )
        return None
    return data


def _is_safe_index_rel_path(raw_rel: str) -> bool:
    if not raw_rel or "\x00" in raw_rel or "\\" in raw_rel or raw_rel.startswith("/"):
        return False
    p = Path(raw_rel)
    if p.is_absolute() or ".." in p.parts:
        return False
    return True


def read_index_modified_files(
    *,
    repo_root: Path,
    git_dir: Path,
    common_dir: Optional[Path] = None,
    allowed_roots: Sequence[Path],
    logger: logging.Logger,
) -> tuple[tuple[str, ...], int, int, int]:
    """Compare v2/v3 ``.git/index`` entries against working-tree stat metadata (bounded).

    Returns ``(modified_paths, overflow_count, scanned_entries, total_entries)``.
    Skips SHA-256 object-format repos, submodule gitlinks (mode 160000), v3
    skip-worktree/intent-to-add entries, symlink-escaped parents, and absolute
    or parent-escaping paths. Deduplicates multi-stage conflict entries.
    """
    if _is_sha256_repo(
        git_dir=git_dir,
        common_dir=common_dir or git_dir,
        allowed_roots=allowed_roots,
        logger=logger,
    ):
        logger.info(
            "Skipping git index scan in coding brief for SHA-256 object-format repository. "
            "event=coding_brief_git_index_sha256_skipped git_dir=%s",
            git_dir,
        )
        return (), 0, 0, 0

    try:
        index_path = (git_dir / "index").resolve()
    except OSError:
        return (), 0, 0, 0
    if not is_within_roots(index_path, allowed_roots) or not index_path.is_file():
        return (), 0, 0, 0
    data = _read_bounded_index_bytes(index_path, logger=logger)
    if data is None:
        return (), 0, 0, 0

    try:
        sig, version, entry_count = struct.unpack(">4sII", data[:12])
    except struct.error as exc:
        logger.warning(
            "Skipping corrupt git index header in coding brief. "
            "event=coding_brief_git_index_corrupt path=%s error=%s",
            index_path,
            exc,
        )
        return (), 0, 0, 0
    if sig != b"DIRC":
        logger.warning(
            "Skipping unrecognized git index signature in coding brief. "
            "event=coding_brief_git_index_invalid_signature path=%s",
            index_path,
        )
        return (), 0, 0, 0
    if version not in (2, 3):
        logger.info(
            "Skipping git index scan in coding brief for unsupported index version. "
            "event=coding_brief_git_index_unsupported_version version=%s path=%s",
            version,
            index_path,
        )
        return (), 0, 0, 0

    offset = 12
    modified: list[str] = []
    seen_modified: set[str] = set()
    overflow = 0
    scan_limit = min(entry_count, MAX_INDEX_ENTRIES)
    scanned = 0
    data_len = len(data)
    resolved_repo_root = repo_root.expanduser().resolve()
    try:
        for _ in range(scan_limit):
            if offset + 62 > data_len:
                break
            _cs, _cn, mtime_sec, _mn, _dev, _ino, mode, _uid, _gid, file_size = struct.unpack(
                ">10I", data[offset : offset + 40]
            )
            flags = struct.unpack(">H", data[offset + 60 : offset + 62])[0]
            entry_start = offset
            offset += 62
            ext_flags = 0
            if version == 3 and (flags & 0x4000):
                if offset + 2 > data_len:
                    break
                ext_flags = struct.unpack(">H", data[offset : offset + 2])[0]
                offset += 2
            nul = data.find(b"\x00", offset)
            if nul == -1:
                break
            raw_rel = data[offset:nul].decode("utf-8", errors="replace")
            entry_len = (nul - entry_start) + 1
            pad = (8 - (entry_len % 8)) % 8
            offset = nul + 1 + pad
            scanned += 1

            if (mode & 0o170000) == 0o160000:
                continue
            if ext_flags & (0x4000 | 0x2000):
                continue
            if not _is_safe_index_rel_path(raw_rel) or raw_rel in seen_modified:
                continue
            full_path = resolved_repo_root / raw_rel
            if not is_within_roots(full_path.parent, allowed_roots):
                continue
            try:
                st = full_path.lstat()
            except FileNotFoundError:
                is_changed = True
            except (OSError, ValueError):
                continue
            else:
                is_changed = (int(st.st_size) != int(file_size)) or (int(st.st_mtime) != int(mtime_sec))
            if is_changed:
                seen_modified.add(raw_rel)
                if len(modified) < MAX_CHANGED_FILES:
                    modified.append(raw_rel)
                else:
                    overflow += 1
    except (OSError, ValueError, struct.error) as exc:
        logger.warning(
            "Stopped git index scan in coding brief due to malformed index entry. "
            "event=coding_brief_git_index_corrupt path=%s error=%s",
            index_path,
            exc,
        )
    return tuple(modified), overflow, scanned, entry_count


def discover_repo_root(
    *,
    scope: WorkspaceScope,
    candidate_hints: Sequence[str],
    max_walk_depth: int = 8,
) -> Path:
    """Walk upward from the most recent in-scope task work_dir/path to find the nearest ``.git``, falling back to ``scope.home``."""
    resolved_home = scope.home.expanduser().resolve()
    seen_starts: set[Path] = set()
    for raw in reversed(candidate_hints):
        cleaned = str(raw or "").strip()
        if not cleaned or "\x00" in cleaned:
            continue
        raw_path = Path(cleaned)
        try:
            if not raw_path.is_absolute():
                if ".." in raw_path.parts:
                    continue
                candidate = (resolved_home / raw_path).resolve()
            else:
                candidate = raw_path.expanduser().resolve()
            if not is_within_roots(candidate, scope.roots):
                continue
            start_dir = candidate if candidate.is_dir() else candidate.parent
        except (OSError, ValueError):
            continue
        if start_dir in seen_starts:
            continue
        seen_starts.add(start_dir)
        current = start_dir
        for _ in range(max_walk_depth + 1):
            if not is_within_roots(current, scope.roots):
                break
            try:
                if (current / ".git").exists():
                    return current
            except (OSError, ValueError):
                break
            if current == resolved_home or current.parent == current:
                break
            current = current.parent
    return resolved_home


__all__ = [
    "MAX_CHANGED_FILES",
    "MAX_HEAD_BYTES",
    "MAX_INDEX_BYTES",
    "MAX_INDEX_ENTRIES",
    "MAX_PACKED_REFS_BYTES",
    "discover_repo_root",
    "is_within_roots",
    "read_git_head",
    "read_index_modified_files",
    "resolve_git_dirs",
]
