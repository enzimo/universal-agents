#!/usr/bin/env python3
"""Report unused code with Vulture, leaving out the parameters of interface methods.

A ``Protocol`` method has no body, so nothing in it can use its parameters, and
Vulture reports each one whose name is used nowhere else in the checked files.
Listing those names in ``vulture_whitelist.py`` would hide real findings with the
same name, and excluding the files would hide everything else in them, so only
these parameters are left out. Methods with a real body are still checked, in a
``Protocol`` too.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path
import sys

from vulture import Vulture


def _is_protocol(node: ast.ClassDef) -> bool:
    for base in node.bases:
        target = base.value if isinstance(base, ast.Subscript) else base
        name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", None)
        if name == "Protocol":
            return True
    return False


def _has_no_body(method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether the method holds only a docstring, ``...`` or ``pass``."""

    return all(
        isinstance(statement, ast.Pass)
        or (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant))
        for statement in method.body
    )


def interface_parameters(source: str) -> set[tuple[int, str]]:
    """Line and name of every parameter of a ``Protocol`` method without a body."""

    found: set[tuple[int, str]] = set()
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.ClassDef) and _is_protocol(node)):
            continue
        for method in node.body:
            if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and _has_no_body(method):
                found.update(
                    (argument.lineno, argument.arg)
                    for argument in ast.walk(method.args)
                    if isinstance(argument, ast.arg)
                )
    return found


def unused_code(paths: list[str], min_confidence: int) -> list[str]:
    vulture = Vulture()
    vulture.scavenge(paths)
    if vulture.exit_code:  # A file that cannot be read or parsed was not checked.
        raise SystemExit(int(vulture.exit_code))
    parameters: dict[Path, set[tuple[int, str]]] = {}
    reports = []
    for item in vulture.get_unused_code(min_confidence=min_confidence):
        path = Path(item.filename)
        if path not in parameters:
            parameters[path] = interface_parameters(path.read_text(encoding="utf-8"))
        if (item.first_lineno, item.name) not in parameters[path]:
            reports.append(item.get_report())
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--min-confidence", type=int, default=80)
    options = parser.parse_args(argv)
    reports = unused_code(options.paths, options.min_confidence)
    for report in reports:
        print(report)
    return 1 if reports else 0


if __name__ == "__main__":
    sys.exit(main())
