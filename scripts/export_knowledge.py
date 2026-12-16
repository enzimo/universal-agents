#!/usr/bin/env python3
"""Offline open-format Knowledge Base exporter (Markdown vault or static HTML)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from assistant_gateway.knowledge_export_cli import run_export_cli

    return run_export_cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
