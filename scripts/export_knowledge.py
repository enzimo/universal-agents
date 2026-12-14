#!/usr/bin/env python3
"""Offline open-format Knowledge Base exporter (Markdown vault or static HTML)."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from knowledge_base.exporter import run_export_cli


if __name__ == "__main__":
    raise SystemExit(run_export_cli())
