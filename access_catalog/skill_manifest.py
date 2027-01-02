"""Pure skill-tree manifest, validation, and quarantine rules.

This module deliberately has no Strands, authorization, or subprocess
dependencies. It holds the pure untrusted-input validation rules, dataclasses,
exceptions, and deterministic tree-manifest builders shared by the skill
installer, semantic reviewer, restart verifier, and team transfer.
OS-process acquisition and scanning (``git clone`` and SkillSpector) remain in
``custom_agents.skill_repository``.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dataclass_field
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
from typing import Any, Iterable, Iterator, Mapping, Sequence

import yaml
from ua_kernel.yaml_loading import load_yaml


DEFAULT_SAFE_MAX_SCORE = 20
MAX_REPOSITORY_BYTES = 100 * 1024 * 1024
SCANNER_TIMEOUT_SECONDS = 180
GIT_CLONE_TIMEOUT_SECONDS = 90
MAX_SKILL_FILES = 500
MAX_SKILL_BYTES = 20 * 1024 * 1024
MAX_SINGLE_FILE_BYTES = 5 * 1024 * 1024
MAX_SCANNER_OUTPUT_BYTES = 10 * 1024 * 1024
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
_SKILL_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1\n"


class SkillRepositoryError(RuntimeError):
    """Raised when an untrusted repository or skill cannot be accepted safely."""


class SkillSelectionRequired(SkillRepositoryError):
    """Raised when an exact candidate path is needed to disambiguate a request."""

    def __init__(self, message: str, candidates: Sequence["SkillCandidate"]) -> None:
        super().__init__(message)
        self.candidates = tuple(candidates)


class SkillScanRejected(SkillRepositoryError):
    """Raised when SkillSpector did not produce a complete SAFE result."""


@dataclass(frozen=True)
class SkillCandidate:
    name: str
    relative_path: str

    def as_dict(self) -> dict[str, str]:
        return {"name": self.name, "relative_path": self.relative_path}


@dataclass(frozen=True)
class SkillTreeEntry:
    path: str
    size_bytes: int
    sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class SkillTreeManifest:
    entries: tuple[SkillTreeEntry, ...]
    total_bytes: int
    tree_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "entries": [entry.as_dict() for entry in self.entries],
            "file_count": len(self.entries),
            "total_bytes": self.total_bytes,
            "tree_sha256": self.tree_sha256,
        }


@dataclass(frozen=True)
class SkillScanResult:
    scanner_name: str
    scanner_version: str
    mode: str
    score: int
    severity: str
    recommendation: str
    issue_count: int
    report_sha256: str
    report: Mapping[str, Any]

    def summary(self) -> dict[str, Any]:
        return {
            "scanner_name": self.scanner_name,
            "scanner_version": self.scanner_version,
            "mode": self.mode,
            "score": self.score,
            "severity": self.severity,
            "recommendation": self.recommendation,
            "issue_count": self.issue_count,
            "report_sha256": self.report_sha256,
        }


def canonical_skill_json(value: Any) -> str:
    """Deterministic JSON encoding used for skill manifest and report digests."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_regular_file_bounded(path: Path, *, max_bytes: int, error_label: str) -> bytes:
    """Read a regular non-symlink file without buffering more than ``max_bytes``."""

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if path.is_symlink():
            raise SkillRepositoryError(f"Skill contains a symbolic link: {error_label}") from exc
        raise SkillRepositoryError(f"Could not read {error_label}: {exc}") from exc
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise SkillRepositoryError(f"Skill contains a non-regular file: {error_label}")
        if info.st_size > max_bytes:
            raise SkillRepositoryError(
                f"Skill file exceeds the {max_bytes}-byte limit: {error_label}"
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, min(65536, max_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise SkillRepositoryError(
                    f"Skill file exceeds the {max_bytes}-byte limit: {error_label}"
                )
            chunks.append(chunk)
        return b"".join(chunks)
    except OSError as exc:
        raise SkillRepositoryError(f"Could not read {error_label}: {exc}") from exc
    finally:
        os.close(fd)


def _frontmatter_name(skill_file: Path) -> str:
    raw = _read_regular_file_bounded(
        skill_file, max_bytes=MAX_SINGLE_FILE_BYTES, error_label=str(skill_file)
    )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SkillRepositoryError(f"Skill definition must be UTF-8: {skill_file}") from exc
    if not text.startswith("---"):
        raise SkillRepositoryError(f"Skill definition requires YAML frontmatter: {skill_file}")
    lines = text.splitlines()
    try:
        closing = lines.index("---", 1)
    except ValueError as exc:
        raise SkillRepositoryError(f"Skill frontmatter is not closed: {skill_file}") from exc
    try:
        metadata = load_yaml("\n".join(lines[1:closing])) or {}
    except yaml.YAMLError as exc:
        raise SkillRepositoryError(f"Skill frontmatter is invalid YAML: {skill_file}") from exc
    if not isinstance(metadata, Mapping):
        raise SkillRepositoryError(f"Skill frontmatter must be a mapping: {skill_file}")
    name = str(metadata.get("name") or "").strip()
    if not is_valid_skill_name(name):
        raise SkillRepositoryError(
            f"Skill name must match {_SKILL_NAME_PATTERN.pattern!r}: {skill_file}"
        )
    return name


def is_valid_skill_name(name: str) -> bool:
    """Whether ``name`` matches the canonical managed skill name pattern."""

    return isinstance(name, str) and bool(_SKILL_NAME_PATTERN.fullmatch(name))


def _is_below_skills_directory(relative: PurePosixPath) -> bool:
    parent_parts = relative.parent.parts
    return any(part.casefold() == "skills" for part in parent_parts[:-1])


def discover_skill_candidates(checkout: Path) -> tuple[SkillCandidate, ...]:
    """Discover skill roots beneath any directory named ``skills``."""

    candidates: list[SkillCandidate] = []
    seen_paths: set[str] = set()
    for current_root, directories, files in os.walk(checkout, followlinks=False):
        current = Path(current_root)
        directories[:] = [name for name in directories if name != ".git"]
        matching = sorted(name for name in files if name.casefold() == "skill.md")
        if not matching:
            continue
        if len(matching) != 1:
            raise SkillRepositoryError(f"Skill directory contains case-colliding definitions: {current}")
        definition = current / matching[0]
        relative_definition = PurePosixPath(definition.relative_to(checkout).as_posix())
        if not _is_below_skills_directory(relative_definition):
            continue
        relative_root = relative_definition.parent.as_posix()
        key = relative_root.casefold()
        if key in seen_paths:
            raise SkillRepositoryError(
                f"Repository contains case-colliding skill paths: {relative_root}"
            )
        seen_paths.add(key)
        candidates.append(
            SkillCandidate(
                name=_frontmatter_name(definition),
                relative_path=relative_root,
            )
        )
    candidates.sort(key=lambda item: (item.name.casefold(), item.relative_path.casefold()))
    if not candidates:
        raise SkillRepositoryError(
            "Repository contains no SKILL.md beneath a directory named 'skills'."
        )
    return tuple(candidates)


def select_skill_candidate(
    candidates: Sequence[SkillCandidate],
    *,
    skill_name: str = "",
    skill_path: str = "",
) -> SkillCandidate:
    normalized_path = str(skill_path or "").strip().strip("/")
    normalized_name = str(skill_name or "").strip().casefold()
    if normalized_path:
        pure = PurePosixPath(normalized_path)
        if pure.is_absolute() or ".." in pure.parts or "." in pure.parts:
            raise ValueError("skill_path must be a normalized repository-relative path.")
        matches = [item for item in candidates if item.relative_path == pure.as_posix()]
        if normalized_name:
            matches = [item for item in matches if item.name.casefold() == normalized_name]
    elif normalized_name:
        matches = [
            item
            for item in candidates
            if item.name.casefold() == normalized_name
            or PurePosixPath(item.relative_path).name.casefold() == normalized_name
        ]
    else:
        matches = list(candidates)
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise SkillSelectionRequired(
            "No discovered skill matches the requested name/path.", candidates
        )
    raise SkillSelectionRequired(
        "Multiple skills match; provide the exact repository-relative skill_path.", matches
    )


def _check_skill_tree_control_characters(relative: str) -> None:
    if any(ord(character) < 32 for character in relative):
        raise SkillRepositoryError("Skill paths must not contain control characters.")


def _validate_skill_tree_path(relative: str) -> str:
    _check_skill_tree_control_characters(relative)
    pure = PurePosixPath(relative)
    if (
        not relative
        or relative.endswith("/")
        or pure.is_absolute()
        or "\\" in relative
        or any(part in {"", ".", ".."} for part in relative.split("/"))
        or str(pure) != relative
    ):
        raise SkillRepositoryError(
            f"Skill path must be a normalized relative POSIX path: {relative!r}"
        )
    return relative


def _parent_directory_paths(relative: str) -> Iterator[str]:
    parts = relative.split("/")
    for index in range(1, len(parts)):
        yield "/".join(parts[:index])


@dataclass
class _SkillTreePaths:
    """Paths seen so far in one skill tree, for its collision rules."""

    casefolded: set[str] = dataclass_field(default_factory=set)
    files: set[str] = dataclass_field(default_factory=set)
    directories: set[str] = dataclass_field(default_factory=set)


def _register_skill_tree_path(
    relative: str,
    seen: _SkillTreePaths,
    *,
    check_parent_collisions: bool,
) -> None:
    """Apply the tree's collision rules to one more file path.

    Both builders refuse two file paths that differ only in case. Only the
    in-memory builder needs the file/folder check: a folder can never share its
    exact path with a file on disk. That check compares exact names, so a tree
    holding ``Docs`` and ``docs/a.md`` passes here as it does on a case-sensitive
    disk, and a reviewed skill the installer accepted still transfers.
    """

    _check_skill_tree_control_characters(relative)
    casefolded = relative.casefold()
    if casefolded in seen.casefolded:
        raise SkillRepositoryError(f"Skill contains case-colliding paths: {relative}")
    if check_parent_collisions:
        if relative in seen.directories:
            raise SkillRepositoryError(
                f"Skill contains colliding file and folder paths: {relative}"
            )
        for parent in _parent_directory_paths(relative):
            if parent in seen.files:
                raise SkillRepositoryError(
                    f"Skill contains colliding file and folder paths: {relative}"
                )
            seen.directories.add(parent)
        seen.files.add(relative)
    seen.casefolded.add(casefolded)


def _build_skill_tree_manifest_core(
    files: Iterable[tuple[str, bytes]],
    *,
    max_files: int = MAX_SKILL_FILES,
    max_total_bytes: int = MAX_SKILL_BYTES,
    max_single_file_bytes: int = MAX_SINGLE_FILE_BYTES,
    check_parent_collisions: bool = False,
) -> SkillTreeManifest:
    entries: list[SkillTreeEntry] = []
    seen = _SkillTreePaths()
    total_bytes = 0
    for relative, data in files:
        _register_skill_tree_path(
            relative,
            seen,
            check_parent_collisions=check_parent_collisions,
        )
        if data.startswith(_LFS_POINTER_PREFIX):
            raise SkillRepositoryError(f"Git LFS pointer was not materialized: {relative}")
        if len(data) > max_single_file_bytes:
            raise SkillRepositoryError(
                f"Skill file exceeds the {max_single_file_bytes}-byte limit: {relative}"
            )
        total_bytes += len(data)
        if total_bytes > max_total_bytes:
            raise SkillRepositoryError(
                f"Skill exceeds the {max_total_bytes}-byte aggregate limit."
            )
        entries.append(
            SkillTreeEntry(path=relative, size_bytes=len(data), sha256=_sha256_bytes(data))
        )
        if len(entries) > max_files:
            raise SkillRepositoryError(f"Skill exceeds the {max_files}-file limit.")
    entries.sort(key=lambda item: item.path)
    if not any(entry.path.casefold() == "skill.md" for entry in entries):
        raise SkillRepositoryError("Selected skill tree does not contain SKILL.md.")
    manifest_payload = [entry.as_dict() for entry in entries]
    return SkillTreeManifest(
        entries=tuple(entries),
        total_bytes=total_bytes,
        tree_sha256=_sha256_bytes(canonical_skill_json(manifest_payload).encode("utf-8")),
    )


def build_skill_tree_manifest_from_files(
    files: Iterable[tuple[str, bytes]],
    *,
    max_files: int = MAX_SKILL_FILES,
    max_total_bytes: int = MAX_SKILL_BYTES,
    max_single_file_bytes: int = MAX_SINGLE_FILE_BYTES,
) -> SkillTreeManifest:
    """Validate and digest one skill tree from ``(relative_posix_path, bytes)`` pairs."""

    validated = ((_validate_skill_tree_path(relative), data) for relative, data in files)
    return _build_skill_tree_manifest_core(
        validated,
        max_files=max_files,
        max_total_bytes=max_total_bytes,
        max_single_file_bytes=max_single_file_bytes,
        check_parent_collisions=True,
    )


def _validate_walk_directories(
    skill_root: Path, current: Path, directories: Sequence[str]
) -> None:
    for name in directories:
        path = current / name
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            raise SkillRepositoryError(
                f"Skill contains a symbolic link: {path.relative_to(skill_root)}"
            )
        if not stat.S_ISDIR(mode):
            raise SkillRepositoryError(
                f"Skill contains a non-directory tree entry: {path.relative_to(skill_root)}"
            )


def _iter_skill_tree_files(
    skill_root: Path,
    *,
    max_single_file_bytes: int = MAX_SINGLE_FILE_BYTES,
) -> Iterator[tuple[str, bytes]]:
    if skill_root.is_symlink() or not skill_root.is_dir():
        raise SkillRepositoryError("Selected skill root must be a regular directory.")
    for current_root, directories, files in os.walk(skill_root, followlinks=False):
        current = Path(current_root)
        _validate_walk_directories(skill_root, current, list(directories))
        for name in files:
            path = current / name
            mode = path.lstat().st_mode
            relative = path.relative_to(skill_root).as_posix()
            if stat.S_ISLNK(mode):
                raise SkillRepositoryError(f"Skill contains a symbolic link: {relative}")
            if not stat.S_ISREG(mode):
                raise SkillRepositoryError(f"Skill contains a non-regular file: {relative}")
            _check_skill_tree_control_characters(relative)
            yield relative, _read_regular_file_bounded(
                path, max_bytes=max_single_file_bytes, error_label=relative
            )


def build_skill_tree_manifest(
    skill_root: Path,
    *,
    max_files: int = MAX_SKILL_FILES,
    max_total_bytes: int = MAX_SKILL_BYTES,
    max_single_file_bytes: int = MAX_SINGLE_FILE_BYTES,
) -> SkillTreeManifest:
    """Validate and digest every regular file in one selected skill tree."""

    return _build_skill_tree_manifest_core(
        _iter_skill_tree_files(skill_root, max_single_file_bytes=max_single_file_bytes),
        max_files=max_files,
        max_total_bytes=max_total_bytes,
        max_single_file_bytes=max_single_file_bytes,
        check_parent_collisions=False,
    )


def copy_skill_to_quarantine(source: Path, destination: Path) -> SkillTreeManifest:
    """Copy an already selected tree and return the digest of the copy."""

    source_manifest = build_skill_tree_manifest(source)
    if destination.exists() or destination.is_symlink():
        raise SkillRepositoryError(f"Quarantined artifact already exists: {destination}")
    shutil.copytree(source, destination, symlinks=False)
    copied_manifest = build_skill_tree_manifest(destination)
    if copied_manifest != source_manifest:
        raise SkillRepositoryError("Skill changed while it was copied into quarantine.")
    return copied_manifest


def verify_sha256(value: str, *, field_name: str) -> str:
    """Validate and normalize a lowercase 64-character hex SHA-256 digest."""

    normalized = str(value or "").strip().lower()
    if not _SHA256_PATTERN.fullmatch(normalized):
        raise ValueError(f"{field_name} must be a lowercase SHA-256 digest.")
    return normalized


def read_skill_name(skill_root: Path) -> str:
    """The validated frontmatter name of the SKILL.md directly inside ``skill_root``."""

    definitions = [
        item
        for item in skill_root.iterdir()
        if item.is_file() and not item.is_symlink() and item.name.casefold() == "skill.md"
    ]
    if len(definitions) != 1:
        raise SkillRepositoryError(
            "A skill draft folder must contain exactly one SKILL.md at its top level."
        )
    return _frontmatter_name(definitions[0])


__all__ = [
    "DEFAULT_SAFE_MAX_SCORE",
    "GIT_CLONE_TIMEOUT_SECONDS",
    "MAX_REPOSITORY_BYTES",
    "MAX_SCANNER_OUTPUT_BYTES",
    "MAX_SINGLE_FILE_BYTES",
    "MAX_SKILL_BYTES",
    "MAX_SKILL_FILES",
    "SCANNER_TIMEOUT_SECONDS",
    "SkillCandidate",
    "SkillRepositoryError",
    "SkillScanRejected",
    "SkillScanResult",
    "SkillSelectionRequired",
    "SkillTreeEntry",
    "SkillTreeManifest",
    "build_skill_tree_manifest",
    "build_skill_tree_manifest_from_files",
    "canonical_skill_json",
    "copy_skill_to_quarantine",
    "discover_skill_candidates",
    "is_valid_skill_name",
    "read_skill_name",
    "select_skill_candidate",
    "verify_sha256",
]
