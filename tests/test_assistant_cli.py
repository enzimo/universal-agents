"""Phase 1.2-1.4 (A7 + C11 + C47-C50): startup isolation, lazy dispatch, and monkeypatch safety tests."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys

import pytest

import assistant_cli


REPO_ROOT = Path(__file__).resolve().parents[1]

# C48: Allow-list of lightweight project modules permitted on `assistant_cli.py --help`.
_ALLOWED_HELP_PROJECT_MODULES = frozenset(
    {
        "assistant_cli",
        "custom_agents",
        "custom_agents.pinned_memory_cli",
        "custom_messages",
        "custom_messages.contracts",
        "custom_messages.contracts.authorization_presentation_mode",
        "custom_messages.contracts.runtime_v1",
        "default_values",
        "runtime_settings",
        "runtime_settings.code_sandbox_contract",
        "runtime_settings.common",
        "runtime_settings.security",
        "runtime_settings.values",
        "team_transfer",
        "team_transfer.cli_parsers",
        "ua_kernel",
        "ua_kernel.broker_defaults",
        "ua_kernel.memory_defaults",
        "ua_kernel.model_request_options",
        "ua_kernel.removed_env_vars",
        "ua_kernel.schedule_worker_defaults",
        "ua_kernel.secrets_source",
        "ua_kernel.storage_backends",
    }
)

# C48: Allow-list of third-party top-level packages permitted on `assistant_cli.py --help`.
_ALLOWED_HELP_THIRD_PARTY = frozenset(
    {
        "annotated_types",
        "pydantic",
        "pydantic_core",
        "typing_extensions",
        "typing_inspection",
    }
)


def test_interactive_app_identifiers_does_not_import_registry_or_base() -> None:
    """Importing runtime_settings.interactive_app_identifiers stays decoupled from registry/base/contracts."""

    script = (
        "import json, sys\n"
        "import runtime_settings.interactive_app_identifiers\n"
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


def test_agent_catalog_import_and_load_do_not_import_tool_registry_until_tools_read() -> None:
    """Phase 1.3 + C47 + C49: importing agent_catalog AND calling load_agent_catalog() keep
    custom_tools.registry and strands out of sys.modules until a definition's .tools is read."""

    script = (
        "import json, sys\n"
        "from runtime_wiring import wire_cli_ports\n"
        "wire_cli_ports()\n"
        "from custom_agents.agent_catalog import load_agent_catalog\n"
        "after_import = {\n"
        "    'custom_tools.registry': 'custom_tools.registry' in sys.modules,\n"
        "    'strands': 'strands' in sys.modules,\n"
        "}\n"
        "catalog = load_agent_catalog(include_configured=False)\n"
        "assert len(catalog.agent_types) > 0\n"
        "after_load = {\n"
        "    'custom_tools.registry': 'custom_tools.registry' in sys.modules,\n"
        "    'strands': 'strands' in sys.modules,\n"
        "}\n"
        "first_def = next(iter(catalog.agent_types.values()))\n"
        "tools = first_def.tools\n"
        "assert len(tools) > 0\n"
        "after_tools = {\n"
        "    'custom_tools.registry': 'custom_tools.registry' in sys.modules,\n"
        "}\n"
        "print(json.dumps({'after_import': after_import, 'after_load': after_load, 'after_tools': after_tools}))\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    report = json.loads(res.stdout.strip().splitlines()[-1])
    assert report["after_import"] == {"custom_tools.registry": False, "strands": False}
    assert report["after_load"] == {"custom_tools.registry": False, "strands": False}
    assert report["after_tools"] == {"custom_tools.registry": True}


def test_assistant_cli_help_avoids_heavy_imports_in_fresh_subprocess() -> None:
    """Phase 1.4 (A7 + C11 + C48): running `assistant_cli.py --help` loads only the lightweight
    allow-listed project modules and pydantic third-party packages."""

    cli_help = subprocess.run(
        [sys.executable, "assistant_cli.py", "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_help.returncode == 0, cli_help.stderr
    assert "usage: assistant_cli.py" in cli_help.stdout
    for expected_sub in (
        "onboard",
        "run-gateway",
        "run-secure-tool-broker",
        "memory",
        "team",
        "nats",
        "hosts",
        "team-links",
    ):
        assert expected_sub in cli_help.stdout

    probe = (
        "import json, sys\n"
        "from pathlib import Path\n"
        f"repo = Path({str(REPO_ROOT)!r}).resolve()\n"
        "preloaded = set(sys.modules)\n"
        "import assistant_cli\n"
        "sys.argv = ['assistant_cli.py', '--help']\n"
        "try:\n"
        "    assistant_cli.main()\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0\n"
        "project_mods = []\n"
        "third_party_tops = set()\n"
        "for name, mod in list(sys.modules.items()):\n"
        "    if name in preloaded:\n"
        "        continue\n"
        "    mod_file = getattr(mod, '__file__', None)\n"
        "    if not mod_file:\n"
        "        continue\n"
        "    p = Path(mod_file).resolve()\n"
        "    if repo in p.parents:\n"
        "        project_mods.append(name)\n"
        "    elif 'site-packages' in p.parts or 'dist-packages' in p.parts:\n"
        "        third_party_tops.add(name.split('.', 1)[0])\n"
        "print(json.dumps({'project_mods': sorted(project_mods), 'third_party': sorted(third_party_tops)}))\n"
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
    extra_project = sorted(set(report["project_mods"]) - _ALLOWED_HELP_PROJECT_MODULES)
    extra_third_party = sorted(set(report["third_party"]) - _ALLOWED_HELP_THIRD_PARTY)
    assert extra_project == [], (
        f"Unexpected project modules loaded on --help: {extra_project}. "
        "Add the import to _LAZY_IMPORTS and use _lazy()."
    )
    assert extra_third_party == [], (
        f"Unexpected third-party packages loaded on --help: {extra_third_party}. "
        "Add the import to _LAZY_IMPORTS and use _lazy()."
    )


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


def test_assistant_cli_lazy_symbols_honor_monkeypatch_and_validate_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C11 + C48 + C50:
    1. Every _LAZY_IMPORTS entry resolves via getattr(assistant_cli, name).
    2. Patching any lazy attribute on assistant_cli routes _lazy(name) to the patched fake,
       and patching a source module does not leak across tests (no stale caching in globals()).
    3. AST check: zero bare runtime loads of deferred symbols AND every _lazy(...) call passes
       a string literal present in the lazy table."""

    # 1. C48: Resolve every entry in _LAZY_IMPORTS so wrong module/attribute paths fail here.
    for name in sorted(assistant_cli._LAZY_IMPORTS):
        assert getattr(assistant_cli, name) is not None, f"Failed to resolve lazy symbol {name!r}"
        assert name not in assistant_cli.__dict__, (
            f"C50: __getattr__({name!r}) must not cache in globals() so source-module patches cannot leak"
        )

    # 2. Direct attribute patches on all symbols commonly patched by tests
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

    # Nested method patches on lazy classes (matching existing test patterns)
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

    # 3. C48: Structural AST check (both bare loads AND every _lazy(...) string literal argument)
    cli_path = REPO_ROOT / "assistant_cli.py"
    tree = ast.parse(cli_path.read_text(encoding="utf-8"))
    valid_lazy_keys = (
        set(assistant_cli._LAZY_IMPORTS)
        | set(assistant_cli._OPTIONAL_LAZY_IMPORTS)
        | {"INTERACTIVE_SESSION_HELP", "BROKER_CREDENTIAL_STATE_ENV_KEYS"}
    )
    bare_offenders: list[tuple[int, str]] = []
    bad_lazy_calls: list[tuple[int, str]] = []
    lazy_call_count = 0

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

        def visit_Call(self, node: ast.Call) -> None:
            nonlocal lazy_call_count
            if isinstance(node.func, ast.Name) and node.func.id == "_lazy":
                lazy_call_count += 1
                if (
                    len(node.args) != 1
                    or node.keywords
                    or not isinstance(node.args[0], ast.Constant)
                    or not isinstance(node.args[0].value, str)
                ):
                    bad_lazy_calls.append((node.lineno, ast.unparse(node)))
                elif node.args[0].value not in valid_lazy_keys:
                    bad_lazy_calls.append((node.lineno, node.args[0].value))
            self.generic_visit(node)

        def visit_Name(self, node: ast.Name) -> None:
            if isinstance(node.ctx, ast.Load) and node.id in valid_lazy_keys:
                bare_offenders.append((node.lineno, node.id))

    _Checker().visit(tree)
    assert bare_offenders == [], f"Bare runtime loads of lazy symbols in assistant_cli.py: {bare_offenders}"
    assert bad_lazy_calls == [], f"Invalid or unknown _lazy(...) calls in assistant_cli.py: {bad_lazy_calls}"
    assert lazy_call_count >= 140


def test_interactive_prompts_load_readline_lazily_while_help_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F1: Interactive readline hooks load on interactive input paths, never during --help."""
    loaded: list[str] = []
    real_lazy = assistant_cli._lazy

    def _spy_lazy(name: str):
        loaded.append(name)
        return real_lazy(name)

    monkeypatch.setattr(assistant_cli, "_lazy", _spy_lazy)
    monkeypatch.setattr("builtins.input", lambda _prompt="": "hello")

    import asyncio

    console = assistant_cli.InteractiveCliConsole()
    assert asyncio.run(console.read_input("> ")) == "hello"
    assert "readline" in loaded

    loaded.clear()
    assert assistant_cli._prompt_text("Name", default="alice") == "hello"
    assert "readline" in loaded

    loaded.clear()
    parser = assistant_cli.build_parser()
    assert parser is not None
    assert "readline" not in loaded
