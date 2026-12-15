"""Phase 1.2-1.4 (A7 + C11): startup isolation, lazy dispatch, and monkeypatch safety tests."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys

import pytest

import assistant_cli
from custom_agents import agent_catalog


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_interactive_apps_identifiers_does_not_import_registry_or_base() -> None:
    """Phase 1.2: importing interactive_apps.identifiers stays decoupled from registry/base/contracts."""

    script = (
        "import json, sys\n"
        "import assistant_gateway.interactive_apps.identifiers\n"
        "loaded = {\n"
        "    m: (m in sys.modules)\n"
        "    for m in (\n"
        "        'assistant_gateway.interactive_apps.registry',\n"
        "        'assistant_gateway.interactive_apps.base',\n"
        "        'assistant_gateway.interactive_apps.contracts',\n"
        "    )\n"
        "}\n"
        "import assistant_gateway.interactive_apps as pkg\n"
        "assert pkg.InteractiveAppRegistry is not None\n"
        "assert pkg.BaseInteractiveApp is not None\n"
        "assert pkg.INTERACTIVE_APP_PLUGIN_API_VERSION is not None\n"
        "print(json.dumps(loaded))\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    loaded = json.loads(res.stdout.strip().splitlines()[-1])
    assert loaded == {
        "assistant_gateway.interactive_apps.registry": False,
        "assistant_gateway.interactive_apps.base": False,
        "assistant_gateway.interactive_apps.contracts": False,
    }


def test_agent_catalog_does_not_import_custom_tools_registry_and_respects_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 1.3: importing agent_catalog does not import custom_tools.registry or strands."""

    script = (
        "import json, sys\n"
        "import custom_agents.agent_catalog\n"
        "print(json.dumps({\n"
        "    'custom_tools.registry': 'custom_tools.registry' in sys.modules,\n"
        "    'strands': 'strands' in sys.modules,\n"
        "}))\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    loaded = json.loads(res.stdout.strip().splitlines()[-1])
    assert loaded == {"custom_tools.registry": False, "strands": False}

    sentinel = object()
    monkeypatch.setattr(agent_catalog, "ALL_PROVIDER_TOOLS", (sentinel,), raising=False)
    assert agent_catalog._provider_tools() == (sentinel,)


def test_assistant_cli_help_avoids_heavy_imports_in_fresh_subprocess() -> None:
    """Phase 1.4 (A7 + C11): running `assistant_cli.py --help` loads none of the heavy runtime stacks."""

    cli_help = subprocess.run(
        [sys.executable, "assistant_cli.py", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_help.returncode == 0, cli_help.stderr
    assert "usage: assistant_cli.py" in cli_help.stdout
    for expected_sub in ("onboard", "run-gateway", "run-secure-tool-broker", "memory", "team", "nats", "hosts", "team-links"):
        assert expected_sub in cli_help.stdout

    probe = (
        "import json, sys\n"
        "import assistant_cli\n"
        "sys.argv = ['assistant_cli.py', '--help']\n"
        "try:\n"
        "    assistant_cli.main()\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0\n"
        "forbidden = [\n"
        "    'strands',\n"
        "    'nats',\n"
        "    'custom_messages.wire.models',\n"
        "    'custom_tools.registry',\n"
        "    'assistant_gateway.gateway',\n"
        "    'psycopg',\n"
        "    'yaml',\n"
        "    'dateparser',\n"
        "]\n"
        "present = [m for m in forbidden if m in sys.modules]\n"
        "print(json.dumps({'present': present}))\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    report = json.loads(res.stdout.strip().splitlines()[-1])
    assert report["present"] == [], f"Unexpected heavy modules imported on --help: {report['present']}"


def test_assistant_cli_parser_formats_all_subcommands_without_heavy_imports() -> None:
    """Every subcommand parser (including memory and team) builds and formats --help cleanly."""

    parser = assistant_cli.build_parser()
    screens: dict[str, str] = {}

    def _walk(node: argparse.ArgumentParser, prefix: tuple[str, ...] = ()) -> None:
        screens[" ".join(prefix) or "<root>"] = node.format_help()
        for action in node._actions:
            if isinstance(action, argparse._SubParsersAction):
                for name, sub in sorted(action.choices.items()):
                    _walk(sub, (*prefix, name))

    _walk(parser)
    assert len(screens) >= 90
    for required in ("<root>", "memory", "memory export", "team", "team export", "hosts", "federation", "team-links"):
        assert required in screens and "usage:" in screens[required]


def test_assistant_cli_lazy_symbols_honor_monkeypatch_in_handlers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C11: patching any lazy attribute on assistant_cli routes _lazy(name) to the patched fake,
    and no runtime code in assistant_cli.py bypasses _lazy() for deferred symbols."""

    # 1. Direct attribute patches on all symbols commonly patched by tests
    patched_names = (
        "UserGateway",
        "run_secure_tool_broker",
        "resolve_secure_tool_broker_internal_base_url",
        "InteractiveAppManager",
        "DEFAULT_UNEXPECTED_CLOSE_EXIT_GRACE_SECONDS",
        "INTERACTIVE_SESSION_HELP",
        "BROKER_CREDENTIAL_STATE_ENV_KEYS",
        "load_dotenv",
        "readline",
        "yaml",
    )
    for name in patched_names:
        sentinel = object()
        monkeypatch.setattr(assistant_cli, name, sentinel)
        assert assistant_cli._lazy(name) is sentinel, f"_lazy({name!r}) ignored monkeypatch"

    # 2. Nested method patches on lazy classes (matching existing test patterns)
    fake_runtime = object()
    monkeypatch.setattr(
        "assistant_cli.NatsGatewayManagerRuntime.for_gateway_service",
        staticmethod(lambda *a, **kw: fake_runtime),
    )
    assert assistant_cli._lazy("NatsGatewayManagerRuntime").for_gateway_service() is fake_runtime

    fake_cfg = object()
    monkeypatch.setattr(
        assistant_cli.GatewayInstanceConfig,
        "load_for_process",
        staticmethod(lambda _path: fake_cfg),
    )
    assert assistant_cli._lazy("GatewayInstanceConfig").load_for_process("ignored.yaml") is fake_cfg

    # 3. Structural AST check: no bare runtime Load of any lazy symbol in assistant_cli.py
    cli_path = REPO_ROOT / "assistant_cli.py"
    tree = ast.parse(cli_path.read_text(encoding="utf-8"))
    lazy_names = (
        set(assistant_cli._LAZY_IMPORTS)
        | set(assistant_cli._OPTIONAL_LAZY_IMPORTS)
        | {"INTERACTIVE_SESSION_HELP", "BROKER_CREDENTIAL_STATE_ENV_KEYS"}
    )
    offenders: list[tuple[int, str]] = []

    class _Checker(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            for dec in node.decorator_list:
                self.visit(dec)
            for d in node.args.defaults + [x for x in node.args.kw_defaults if x]:
                self.visit(d)
            for stmt in node.body:
                self.visit(stmt)

        visit_AsyncFunctionDef = visit_FunctionDef  # type: ignore[assignment]

        def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
            if node.value is not None:
                self.visit(node.value)

        def visit_Import(self, node: ast.Import) -> None:
            pass

        def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
            pass

        def visit_If(self, node: ast.If) -> None:
            if isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
                return
            self.generic_visit(node)

        def visit_Name(self, node: ast.Name) -> None:
            if isinstance(node.ctx, ast.Load) and node.id in lazy_names:
                offenders.append((node.lineno, node.id))

    _Checker().visit(tree)
    assert offenders == [], f"Bare runtime loads of lazy symbols in assistant_cli.py: {offenders}"
