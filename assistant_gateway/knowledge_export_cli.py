"""Command-line interface for offline Knowledge Base exports.

Shared by ``assistant_cli knowledge export`` and ``scripts/export_knowledge.py``.
It lives in the gateway package because it reads ``instance_config.yaml`` with
the gateway's configuration loader; ``knowledge_base`` receives only the
resolved storage settings and team, so it never imports the gateway.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

from knowledge_base.export_offline import ExportResult, export_knowledge_offline
from storage.config import StorageSettings
from knowledge_base.exporter import (
    ExportFormat,
    ExportOptions,
    ExportSpace,
    KnowledgeExportError,
)


def load_knowledge_export_source(config_path: str | Path, team_id: str | None = None) -> tuple[StorageSettings, str]:
    """Read ``instance_config.yaml`` and return the manager storage settings and the team to export."""

    from runtime_settings.instance_config import GatewayInstanceConfig, inspect_instance_config_version
    from runtime_settings.upgrade_policy import (
        MIN_UPGRADEABLE_INSTANCE_CONFIG_SCHEMA_VERSION,
        UnsupportedUpgradeVersionError,
    )

    resolved = Path(config_path).expanduser()
    if not resolved.is_file():
        raise KnowledgeExportError(f"Instance configuration file not found: {resolved}")
    try:
        version_status = inspect_instance_config_version(resolved)
    except ValueError as exc:
        raise KnowledgeExportError(f"Cannot read instance configuration {resolved}: {exc}") from exc
    if version_status.requires_intermediate_upgrade:
        upgrade_error = UnsupportedUpgradeVersionError(
            config_kind="instance_config.yaml",
            detected_version=version_status.detected_version,
            min_supported_version=MIN_UPGRADEABLE_INSTANCE_CONFIG_SCHEMA_VERSION,
            latest_version=version_status.latest_version,
            path=version_status.path,
        )
        raise KnowledgeExportError(str(upgrade_error))
    if version_status.needs_migration:
        raise KnowledgeExportError(
            f"Instance configuration {resolved} uses older schema version {version_status.detected_version} "
            f"(current version is {version_status.latest_version}). "
            "Start the instance once or run 'assistant_cli migrate-config' before exporting."
        )
    try:
        config = GatewayInstanceConfig.load_for_process(resolved)
    except Exception as exc:
        raise KnowledgeExportError(f"Failed to load instance configuration {resolved}: {exc}") from exc
    return config.manager_storage_settings, (team_id or "").strip() or config.gateway.team_id


def _parse_max_size_mb(raw_value: str) -> int:
    try:
        parsed = int(raw_value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--max-size-mb must be a positive integer.") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("--max-size-mb must be at least 1 MiB.")
    return parsed


def _path_matches(candidate: str, reference: str) -> bool:
    if not candidate or not reference:
        return False
    if candidate == reference:
        return True
    try:
        return Path(candidate).expanduser() == Path(reference).expanduser()
    except OSError:
        return False


def _path_under_output(candidate: str, output_path: str) -> bool:
    if not candidate or not output_path:
        return False
    try:
        cand = Path(candidate).expanduser()
        out = Path(output_path).expanduser()
        return (
            cand == out
            or cand == out.parent
            or out in cand.parents
            or (cand.parent == out.parent and cand.name.startswith(f".{out.name}."))
        )
    except OSError:
        return False


def _format_os_error(
    exc: OSError,
    fallback_path: str,
    *,
    read_paths: tuple[str, ...] = (),
    write_path: str = "",
) -> str:
    path = str(exc.filename or fallback_path)
    reason = exc.strerror or str(exc)
    if not path:
        return f"Cannot access export path: {reason}"
    if any(_path_matches(path, item) for item in read_paths):
        return f"Cannot read {path}: {reason}"
    if _path_under_output(path, write_path):
        return f"Cannot write export at {path}: {reason}"
    return f"Cannot access {path}: {reason}"


def add_export_arguments(parser: argparse.ArgumentParser) -> None:
    """Register CLI flags shared by ``assistant_cli knowledge export`` and ``scripts/export_knowledge.py``."""

    parser.add_argument(
        "--config",
        required=True,
        help="Path to instance_config.yaml (database location is read from this configuration)",
    )
    parser.add_argument(
        "--env",
        default=None,
        help="Optional .env file to load before reading instance configuration",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Destination folder (or .zip file path when --zip is set)",
    )
    parser.add_argument(
        "--format",
        choices=(ExportFormat.MARKDOWN.value, ExportFormat.HTML.value),
        default=ExportFormat.MARKDOWN.value,
        help="Export format: Obsidian/Quiet Markdown vault (default) or self-contained offline HTML",
    )
    parser.add_argument(
        "--space",
        choices=(ExportSpace.TEAM.value, ExportSpace.PERSONAL.value, ExportSpace.ALL.value),
        default=ExportSpace.TEAM.value,
        help="Knowledge space to export: team (default), personal, or all",
    )
    parser.add_argument(
        "--person-id",
        default="",
        help="Person ID whose personal pages to export (required for --space personal or all; run '/user list' in chat to find IDs)",
    )
    parser.add_argument(
        "--team-id",
        default=None,
        help="Optional team ID override (defaults to the configured gateway.team_id)",
    )
    parser.add_argument(
        "--include-archived",
        action="store_true",
        help="Include archived pages alongside active pages",
    )
    parser.add_argument(
        "--no-notes",
        action="store_true",
        help="Exclude open notes from exported pages",
    )
    parser.add_argument(
        "--include-history",
        action="store_true",
        help="Include full page revision history",
    )
    parser.add_argument(
        "--max-size-mb",
        type=_parse_max_size_mb,
        default=None,
        help="Optional maximum uncompressed export size in MiB (unlimited by default for offline CLI exports)",
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        help="Write a single .zip archive instead of an output folder",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Replace an existing knowledge export folder (writes exported pages fresh so local edits to them "
            "are replaced; keeps .obsidian settings, ignores OS metadata files like .DS_Store, and refuses if "
            "you added other files) or replace an existing ZIP file"
        ),
    )


def add_knowledge_parsers(subparsers: Any) -> None:
    """Register ``assistant_cli knowledge ...`` subcommands."""

    knowledge = subparsers.add_parser(
        "knowledge",
        help="Export knowledge base pages to open formats (Markdown vault or offline HTML)",
    )
    commands = knowledge.add_subparsers(dest="knowledge_command", required=True)
    export_cmd = commands.add_parser(
        "export",
        help="Export knowledge pages offline to an Obsidian/Quiet Markdown vault or static HTML wiki",
    )
    add_export_arguments(export_cmd)


def run_export_cli_args(args: argparse.Namespace) -> ExportResult:
    """Execute ``knowledge export`` from parsed argparse arguments."""

    max_size_mb = getattr(args, "max_size_mb", None)
    max_bytes = max_size_mb * 1024 * 1024 if max_size_mb is not None else None
    options = ExportOptions(
        format=ExportFormat(args.format),
        space=ExportSpace(args.space),
        include_archived=bool(args.include_archived),
        include_notes=not bool(args.no_notes),
        include_history=bool(args.include_history),
        max_uncompressed_bytes=max_bytes,
    )
    try:
        storage_settings, team_id = load_knowledge_export_source(args.config, args.team_id)
        result = export_knowledge_offline(
            storage_settings=storage_settings,
            team_id=team_id,
            output_path=args.output,
            options=options,
            person_id=str(args.person_id or ""),
            as_zip=bool(args.zip),
            overwrite=bool(args.overwrite),
        )
    except KnowledgeExportError as exc:
        raise SystemExit(str(exc)) from exc
    except OSError as exc:
        read_paths = tuple(p for p in (str(args.config or ""), str(getattr(args, "env", "") or "")) if p)
        raise SystemExit(
            _format_os_error(exc, str(args.output), read_paths=read_paths, write_path=str(args.output))
        ) from exc
    if options.space is ExportSpace.ALL:
        if result.personal_page_count == 0:
            person_label = str(args.person_id or "").strip()
            print(
                f"Warning: no personal pages matched person_id={person_label!r}. "
                "Run '/user list' in chat to check the person ID (ignore this if the person has no personal pages).",
                file=sys.stderr,
            )
        count_summary = f"{result.team_page_count} team and {result.personal_page_count} personal page(s)"
    else:
        count_summary = f"{result.page_count} {options.space.value} page(s)"
    print(
        f"Exported {count_summary} ({result.file_count} file(s), "
        f"format={result.format.value}) to {result.output_path}"
    )
    return result


def run_knowledge_command(args: argparse.Namespace) -> None:
    """Dispatch ``assistant_cli knowledge <subcommand>``."""

    if args.knowledge_command == "export":
        run_export_cli_args(args)
        return
    raise SystemExit(f"Unhandled knowledge command: {args.knowledge_command}")


def run_export_cli(argv: list[str] | None = None) -> int:
    """Standalone CLI entrypoint for ``scripts/export_knowledge.py``."""

    parser = argparse.ArgumentParser(
        prog="export_knowledge",
        description=(
            "Export Universal Agents knowledge pages offline (safe when UA is stopped or running) "
            "to an Obsidian/Quiet Markdown vault or self-contained static HTML wiki."
        ),
    )
    add_export_arguments(parser)
    args = parser.parse_args(argv)
    if args.env:
        try:
            from dotenv import load_dotenv
        except ImportError:
            load_dotenv = None
        if load_dotenv is not None:
            try:
                load_dotenv(args.env, override=False)
            except OSError as exc:
                print(_format_os_error(exc, str(args.env), read_paths=(str(args.env),)), file=sys.stderr)
                return 1
    try:
        run_export_cli_args(args)
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        print(str(exc), file=sys.stderr)
        return 1
    return 0
