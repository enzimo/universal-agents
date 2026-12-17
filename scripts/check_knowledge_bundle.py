#!/usr/bin/env python3
"""Verify the freshness manifest for the committed `/knowledge` bundle (C12, C103, C107).

Ensures that the compiled static files under
``assistant_gateway/onboarding_web/assets/knowledge_app/``, the build inputs
under ``knowledge_ui/``, and every repository source file recorded in
``knowledge_ui/bundle-manifest.json`` by the Vite build match their current
SHA-256 digests.

Only ``npm --prefix knowledge_ui run build`` (via Vite's build plugin) writes
the manifest; this script is strictly read-only so the check cannot be bypassed
without rebuilding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_TOP_FILES = (
    "index.html",
    "package-lock.json",
    "package.json",
    "vite.config.mjs",
)
SOURCE_DIRS = ("scripts", "src")
SHARED_REPO_SOURCE_FILES = (
    "visual_language/registry.json",
    "visual_language/visual_language.css",
)
SHARED_REPO_SOURCE_DIRS = ("visual_language/fonts",)
REQUIRED_BUNDLE_FILES = ("index.html", "THIRD_PARTY_LICENSES.txt")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _collect_tree(root: Path, base: Path) -> list[str]:
    if not root.is_dir():
        return []
    found: list[str] = []
    for entry in root.rglob("*"):
        if entry.is_file():
            found.append(entry.relative_to(base).as_posix())
    return found


def _is_safe_repo_rel(rel: str) -> bool:
    if not rel or rel.startswith("/") or "\\" in rel:
        return False
    parts = rel.split("/")
    return not any(part in ("", ".", "..") for part in parts)


def compute_knowledge_bundle_manifest(repo_root: Path = REPO_ROOT) -> dict[str, object]:
    """Compute SHA-256 digests for base `knowledge_ui/` sources and committed bundle files."""

    ui_dir = repo_root / "knowledge_ui"
    bundle_dir = (
        repo_root
        / "assistant_gateway"
        / "onboarding_web"
        / "assets"
        / "knowledge_app"
    )
    source_paths: set[str] = set()
    for rel in SOURCE_TOP_FILES:
        candidate = ui_dir / rel
        if candidate.is_file():
            source_paths.add(candidate.relative_to(repo_root).as_posix())
    for dir_name in SOURCE_DIRS:
        source_paths.update(_collect_tree(ui_dir / dir_name, repo_root))
    for rel in SHARED_REPO_SOURCE_FILES:
        candidate = repo_root / rel
        if candidate.is_file():
            source_paths.add(candidate.relative_to(repo_root).as_posix())
    for dir_rel in SHARED_REPO_SOURCE_DIRS:
        source_paths.update(_collect_tree(repo_root / dir_rel, repo_root))

    source_files = {
        rel: _sha256_file(repo_root / rel) for rel in sorted(source_paths)
    }
    bundle_paths = sorted(_collect_tree(bundle_dir, bundle_dir))
    bundle_files = {
        rel: _sha256_file(bundle_dir / rel) for rel in bundle_paths
    }
    return {
        "bundle_files": bundle_files,
        "schema_version": 1,
        "source_files": source_files,
    }


def _diff_hash_maps(
    label: str, expected: dict[str, str], actual: dict[str, str]
) -> list[str]:
    problems: list[str] = []
    for rel in sorted(set(expected) | set(actual)):
        if rel not in actual:
            problems.append(f"{label} missing file recorded in manifest: {rel}")
        elif rel not in expected:
            problems.append(f"{label} unexpected file not in manifest: {rel}")
        elif expected[rel] != actual[rel]:
            problems.append(f"{label} hash mismatch for {rel}")
    return problems


def verify_knowledge_bundle(repo_root: Path = REPO_ROOT) -> list[str]:
    """Return a list of freshness problems (empty when bundle and manifest match)."""

    manifest_path = repo_root / "knowledge_ui" / "bundle-manifest.json"
    bundle_dir = (
        repo_root
        / "assistant_gateway"
        / "onboarding_web"
        / "assets"
        / "knowledge_app"
    )
    problems: list[str] = []
    for required in REQUIRED_BUNDLE_FILES:
        if not (bundle_dir / required).is_file():
            problems.append(
                f"Committed bundle is missing required file: knowledge_app/{required}"
            )
    if not manifest_path.is_file():
        problems.append("Missing freshness manifest: knowledge_ui/bundle-manifest.json")
        return problems
    try:
        recorded = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        problems.append(f"Could not read knowledge_ui/bundle-manifest.json: {exc}")
        return problems
    if not isinstance(recorded, dict) or recorded.get("schema_version") != 1:
        problems.append("Unsupported or malformed knowledge_ui/bundle-manifest.json schema_version")
        return problems

    recorded_sources = recorded.get("source_files")
    recorded_bundle = recorded.get("bundle_files")
    if not isinstance(recorded_sources, dict) or not isinstance(recorded_bundle, dict):
        problems.append("Manifest must contain object maps for source_files and bundle_files")
        return problems

    recorded_source_map = {str(k): str(v) for k, v in recorded_sources.items()}
    actual = compute_knowledge_bundle_manifest(repo_root)
    actual_source_map: dict[str, str] = dict(actual["source_files"])  # type: ignore[arg-type]

    # Trust the Vite build's recorded source list for any repo file outside the base
    # `knowledge_ui/{src,scripts,top}` set (including shared classic-view modules and
    # any sibling modules under `knowledge_ui/`), while enforcing repo path safety (C107).
    repo_resolved = repo_root.resolve()
    for rel in sorted(recorded_source_map):
        if not _is_safe_repo_rel(rel):
            problems.append(f"knowledge_ui source invalid manifest path: {rel}")
            continue
        if rel in actual_source_map:
            continue
        try:
            candidate = (repo_resolved / rel).resolve()
            candidate.relative_to(repo_resolved)
        except (OSError, ValueError):
            problems.append(f"knowledge_ui source path escapes repository: {rel}")
            continue
        if candidate.is_file():
            actual_source_map[rel] = _sha256_file(candidate)

    problems.extend(
        _diff_hash_maps(
            "knowledge_ui source",
            recorded_source_map,
            actual_source_map,
        )
    )
    problems.extend(
        _diff_hash_maps(
            "knowledge_app bundle",
            {str(k): str(v) for k, v in recorded_bundle.items()},
            dict(actual["bundle_files"]),  # type: ignore[arg-type]
        )
    )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify the Knowledge UI bundle freshness manifest."
    )
    parser.parse_args(argv)

    problems = verify_knowledge_bundle(REPO_ROOT)
    if problems:
        for item in problems:
            print(f"ERROR: {item}", file=sys.stderr)
        print(
            "Rebuild the committed Knowledge UI bundle with: npm --prefix knowledge_ui run build",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
