#!/usr/bin/env python3
"""Verify (or update) the freshness manifest for the committed `/knowledge` bundle (C12).

Ensures that the compiled static files under
``assistant_gateway/onboarding_web/assets/knowledge_app/`` and the build inputs
under ``knowledge_ui/`` match ``knowledge_ui/bundle-manifest.json``.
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


def compute_knowledge_bundle_manifest(repo_root: Path = REPO_ROOT) -> dict[str, object]:
    """Compute the deterministic source and bundle SHA-256 manifest."""

    ui_dir = repo_root / "knowledge_ui"
    bundle_dir = (
        repo_root
        / "assistant_gateway"
        / "onboarding_web"
        / "assets"
        / "knowledge_app"
    )
    source_paths: list[str] = [
        rel for rel in SOURCE_TOP_FILES if (ui_dir / rel).is_file()
    ]
    for dir_name in SOURCE_DIRS:
        source_paths.extend(_collect_tree(ui_dir / dir_name, ui_dir))
    source_files = {
        rel: _sha256_file(ui_dir / rel) for rel in sorted(source_paths)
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

    actual = compute_knowledge_bundle_manifest(repo_root)
    recorded_sources = recorded.get("source_files")
    recorded_bundle = recorded.get("bundle_files")
    if not isinstance(recorded_sources, dict) or not isinstance(recorded_bundle, dict):
        problems.append("Manifest must contain object maps for source_files and bundle_files")
        return problems

    problems.extend(
        _diff_hash_maps(
            "knowledge_ui source",
            {str(k): str(v) for k, v in recorded_sources.items()},
            dict(actual["source_files"]),  # type: ignore[arg-type]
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
        description="Verify or write the Knowledge UI bundle freshness manifest."
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help="Recompute and write knowledge_ui/bundle-manifest.json from current files.",
    )
    args = parser.parse_args(argv)
    if args.write:
        manifest = compute_knowledge_bundle_manifest(REPO_ROOT)
        manifest_path = REPO_ROOT / "knowledge_ui" / "bundle-manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return 0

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
