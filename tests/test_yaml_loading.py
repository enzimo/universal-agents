"""The shared YAML reader (``ua_kernel.yaml_loading``) and that every runtime module uses it."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml

from ua_kernel.yaml_loading import SafeYamlLoader, load_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
READER = Path("ua_kernel/yaml_loading.py")
# Operator scripts run on their own and never on a running process's event loop.
SKIPPED_TOP_FOLDERS = frozenset({"tests", "scripts"})
DIRECT_READERS = frozenset(
    {"load", "load_all", "safe_load", "safe_load_all", "full_load", "full_load_all", "unsafe_load", "unsafe_load_all"}
)
PYTHON_LOADERS = frozenset({"SafeLoader", "Loader", "FullLoader", "UnsafeLoader"})


def runtime_modules() -> list[Path]:
    paths = []
    for path in REPO_ROOT.rglob("*.py"):
        relative = path.relative_to(REPO_ROOT)
        if any(part.startswith(".") or part == "node_modules" for part in relative.parts):
            continue
        if relative.parts[0] not in SKIPPED_TOP_FOLDERS and relative != READER:
            paths.append(relative)
    return paths


def test_every_runtime_module_reads_yaml_through_the_shared_reader() -> None:
    direct = []
    for relative in runtime_modules():
        source = (REPO_ROOT / relative).read_text(encoding="utf-8")
        if "yaml" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "yaml"
                and node.attr in DIRECT_READERS | PYTHON_LOADERS
            ) or (
                isinstance(node, ast.ImportFrom)
                and node.module == "yaml"
                and {alias.name for alias in node.names} & (DIRECT_READERS | PYTHON_LOADERS)
            ):
                direct.append(f"{relative}:{node.lineno}")
    assert direct == [], "read YAML with ua_kernel.yaml_loading.load_yaml"


def shipped_yaml_files() -> list[Path]:
    return [REPO_ROOT / "config.example.yaml", *sorted((REPO_ROOT / "ua_definitions").rglob("*.yaml"))]


@pytest.mark.parametrize("path", shipped_yaml_files(), ids=lambda path: str(path.relative_to(REPO_ROOT)))
def test_shipped_files_read_the_same_as_with_the_python_loader(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    assert repr(load_yaml(text)) == repr(yaml.load(text, Loader=yaml.SafeLoader))
    assert repr(load_yaml(path.read_bytes())) == repr(load_yaml(text))


@pytest.mark.parametrize(
    "text",
    [
        "a: 0o17\nb: 017\nc: 1:20\nd: yes\ne: 2020-01-01\nf: 1e3\ng: .inf\nh: ~\n",
        "base: &b {x: 1}\nuse:\n  <<: *b\n  y: 2\n",
        "a: |\n  one\n   two\n\nb: >\n  p\n  q\n",
        "\ufeffa: \U0001f600 \u00e9\r\nb: 'it''s'\r\n",
        "a: 1\na: 2\n",
        "",
        "# only a comment\n",
    ],
)
def test_values_match_the_python_loader(text: str) -> None:
    assert repr(load_yaml(text)) == repr(yaml.load(text, Loader=yaml.SafeLoader))


@pytest.mark.parametrize(
    "text",
    [
        "a: [1, 2",
        "a: b: c",
        "\ta: 1",
        "a: *missing",
        "a: 1\n---\nb: 2\n",
        "a: \x07",
        "a: !!python/object/apply:os.system ['true']",
        "a: \ud800",
        "[" * 100_000,
        "{a: " * 100_000,
    ],
    ids=["open list", "nested key", "tab", "alias", "two documents", "control", "python object", "surrogate",
         "deep lists", "deep mappings"],
)
def test_text_it_cannot_read_is_always_a_yaml_error(text: str) -> None:
    with pytest.raises(yaml.YAMLError):
        load_yaml(text)


def test_a_broken_file_names_its_line_and_column() -> None:
    with pytest.raises(yaml.MarkedYAMLError) as raised:
        load_yaml("a: 1\nb: [1, 2\nc: 3\n")
    mark = raised.value.problem_mark
    assert mark is not None
    assert (mark.line, mark.column) == (2, 1)


def test_a_stricter_loader_applies() -> None:
    class NoMappings(SafeYamlLoader):
        def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
            raise yaml.constructor.ConstructorError(None, None, "no mappings", node.start_mark)

    assert load_yaml("[1]", loader=NoMappings) == [1]
    with pytest.raises(yaml.YAMLError, match="no mappings"):
        load_yaml("a: 1", loader=NoMappings)
