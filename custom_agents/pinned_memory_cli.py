"""Lightweight argparse definitions for ``assistant_cli memory`` (no heavy runtime imports)."""

from __future__ import annotations

from typing import Any


def add_memory_parsers(subparsers: Any) -> None:
    """The ``memory export`` and ``memory import`` subcommands of ``assistant_cli``."""

    memory = subparsers.add_parser(
        "memory",
        help=(
            "Export or import pinned memories (the team's and people's facts) to move them to a new "
            "instance; the learned memory graph is not included"
        ),
    )
    commands = memory.add_subparsers(dest="memory_command", required=True)
    export = commands.add_parser(
        "export",
        help="Write the old instance's pinned memories to a new JSON file (reads only; safe while it runs)",
        description=(
            "Read the old instance's pinned memories without changing anything and write them to a new JSON file. "
            "Name the old database with --sqlite or --postgres-dsn-file, or let --config find it. The old instance "
            "may run an earlier version: --config is only used to find its database (where that version kept it, "
            "including the old workspace/dbs/ folder) and its instance name; settings this version removed are "
            "ignored. If the old files are mounted somewhere else, for example read-only at /old in a container, "
            "paths under the recorded instance_root are read under the folder that holds --config. The team id "
            "comes from the stored team memory."
        ),
        epilog=(
            "With none of --team, --person or --all-people, the team's and every person's memory is exported. "
            "An instance name or team id the export cannot tell is recorded as null in the file."
        ),
    )
    export.add_argument(
        "--config",
        default=None,
        help="The old instance's instance_config.yaml or config.yaml, used only to find its database and name",
    )
    export.add_argument("--env", default=None, help="Optional .env file to load before connecting")
    database = export.add_mutually_exclusive_group()
    database.add_argument(
        "--sqlite", default=None, metavar="PATH", help="The old instance's manager database (task_history.db) to read"
    )
    database.add_argument(
        "--postgres-dsn-file",
        default=None,
        metavar="PATH",
        help="File holding the old instance's PostgreSQL connection string (for example a Docker secret)",
    )
    export.add_argument(
        "--team-id",
        default=None,
        help="The team whose team memory to export; needed only when the database holds several teams' team memory",
    )
    export.add_argument(
        "--instance-name",
        default=None,
        help="Name to record for the old instance (default: instance_name from --config, else none)",
    )
    export.add_argument("--out", required=True, help="New JSON file to write (never overwritten)")
    export.add_argument("--team", action="store_true", help="Include the team's memory (coremem)")
    people = export.add_mutually_exclusive_group()
    people.add_argument(
        "--person", action="append", default=[], metavar="PERSON_ID", help="Include this person's memory (repeatable)"
    )
    people.add_argument("--all-people", action="store_true", help="Include every person's memory")
    load = commands.add_parser(
        "import", help="Add the pinned memories from an export file to the new instance, skipping ones already there"
    )
    load.add_argument("--config", required=True, help="The new instance's instance_config.yaml or config.yaml")
    load.add_argument("--env", default=None, help="Optional .env file to load before connecting")
    load.add_argument("--in", dest="input_path", required=True, help="The export file")
    load.add_argument(
        "--map-person",
        action="append",
        default=[],
        metavar="OLD=NEW",
        help="Import OLD person's memory for NEW person (repeatable); unmapped people keep their id "
        "only if the new instance knows them",
    )
    load.add_argument("--team-id", default=None, help="Team to receive the team memory (default: the new instance's team)")
    load.add_argument("--dry-run", action="store_true", help="Show what would be imported without changing anything")
