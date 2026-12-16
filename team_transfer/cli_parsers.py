"""Lightweight argparse definitions for ``assistant_cli team`` (no heavy runtime imports)."""

from __future__ import annotations

import argparse
from typing import Any


def add_team_parsers(subparsers: Any) -> None:
    team = subparsers.add_parser(
        "team",
        help="Export a team, or review and import selected records",
        description=(
            "Move a team to a fresh instance of a newer version: export from the running old instance, stop it, "
            "then review and import into an empty instance root of the new version. Import more selected records "
            "from the same backup in later batches. Every record the new version cannot "
            "accept is listed with the reason."
        ),
    )
    commands = team.add_subparsers(dest="team_command", required=True)

    export = commands.add_parser(
        "export", help="Write the team's configuration to a new transfer file"
    )
    export.add_argument(
        "--config", required=True, help="The running instance's instance_config.yaml"
    )
    export.add_argument(
        "--owner",
        required=True,
        metavar="PERSON_ID",
        help="An active owner of the team, recorded as the exporter",
    )
    export.add_argument(
        "--out", required=True, help="New transfer file to write (never overwritten)"
    )
    export.add_argument(
        "--skip-credentials",
        action="store_true",
        help="Leave the broker's stored credentials out (when the broker cannot run); people sign in again",
    )
    _passphrase_argument(export)
    export.add_argument("--env", default=None, help="Optional .env file to load first")

    inspect = commands.add_parser(
        "inspect", help="Check a transfer file and show what it holds"
    )
    inspect.add_argument(
        "--in", dest="input_path", required=True, help="The transfer file"
    )
    _passphrase_argument(inspect)

    review = commands.add_parser(
        "review", help="Open the browser to select and edit records before importing"
    )
    review.add_argument(
        "--in", dest="input_path", required=True, help="The transfer file"
    )
    review.add_argument(
        "--instance-root",
        required=True,
        help="Fresh target or a target that already imported from this backup",
    )
    review.add_argument(
        "--review-dir",
        required=True,
        help="Private folder for selections and editable schedule Markdown",
    )
    review.add_argument(
        "--env", default=None, help="Optional .env file with the new database settings"
    )
    _new_team_id_argument(review)
    _passphrase_argument(review)

    load = commands.add_parser(
        "import",
        help="Import a reviewed batch into a fresh or previously imported instance",
    )
    load.add_argument(
        "--in", dest="input_path", required=True, help="The transfer file"
    )
    load.add_argument(
        "--instance-root",
        required=True,
        help="Fresh target or a target that already imported from this backup",
    )
    load.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be imported without writing anything",
    )
    load.add_argument(
        "--review",
        default=None,
        help="Folder saved by team review; required when writing",
    )
    load.add_argument(
        "--env", default=None, help="Optional .env file with the new database settings"
    )
    _new_team_id_argument(load)
    _passphrase_argument(load)

    credentials = commands.add_parser(
        "import-credentials",
        help="After the new instance's first start, store the file's credentials through its broker",
    )
    credentials.add_argument(
        "--in", dest="input_path", required=True, help="The transfer file"
    )
    credentials.add_argument(
        "--config", required=True, help="The new instance's instance_config.yaml"
    )
    credentials.add_argument(
        "--review",
        required=True,
        help="Folder saved by team review with selected credentials",
    )
    _passphrase_argument(credentials)

    finish = commands.add_parser(
        "finish-import",
        help="Store the credentials onboarding's Import left for the first start (the launcher runs this)",
    )
    finish.add_argument(
        "--config", required=True, help="The new instance's instance_config.yaml"
    )

    requested = commands.add_parser(
        "export-requested",
        help="Run an export an owner asked for with /upgrade (started by the supervisor)",
        description=(
            "The supervisor runs this for one /upgrade request. The passphrase comes from the broker's export "
            "page, never from the command line; the archive goes into the instance's exports/ folder."
        ),
    )
    requested.add_argument("--config", required=True, help="The running instance's instance_config.yaml")
    requested.add_argument("--export-id", required=True, help="The request's export id")
    requested.add_argument("--owner", required=True, metavar="PERSON_ID", help="The owner who asked for it")


def _new_team_id_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--new-team-id",
        default=None,
        metavar="ID",
        help=(
            "A new team id for a team whose id this version cannot carry (at most 24 letters, digits, '-' and '_'), "
            "for the first import into a fresh root. Later steps take it from the review folder or the import receipt."
        ),
    )


def _passphrase_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--passphrase-file",
        default=None,
        metavar="PATH",
        help="File holding the transfer passphrase (default: ask at a prompt)",
    )
