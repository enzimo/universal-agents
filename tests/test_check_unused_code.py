"""Tests for the unused-code check of the Security Quality workflow."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.check_unused_code import main


def _check(tmp_path: Path, source: str) -> int:
    module = tmp_path / "module.py"
    module.write_text(source, encoding="utf-8")
    return main([str(module), "--min-confidence", "80"])


@pytest.mark.parametrize(
    "base", ["Protocol", "typing.Protocol", "Protocol[T]", "Base, Protocol"]
)
@pytest.mark.parametrize("body", ["...", "pass", "'''Explain.'''"])
def test_parameters_of_interface_methods_are_not_reported(tmp_path: Path, base: str, body: str) -> None:
    source = f"class Port({base}):\n    async def load(self, record_id, *, limit=None): {body}\n"
    assert _check(tmp_path, source) == 0


@pytest.mark.parametrize(
    "source",
    [
        "def load(record_id):\n    return 1\n",
        "class Store:\n    def load(self, record_id):\n        return 1\n",
        "class Port(Protocol):\n    def load(self, record_id):\n        return 1\n",
        # The same name in an interface does not hide the unused one.
        "class Port(Protocol):\n    def load(self, record_id): ...\n\ndef load(record_id):\n    return 1\n",
    ],
)
def test_other_unused_parameters_are_still_reported(
    tmp_path: Path, source: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _check(tmp_path, source) == 1
    assert capsys.readouterr().out.count("unused variable 'record_id'") == 1


def test_a_file_that_cannot_be_parsed_fails_the_check(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as stopped:
        _check(tmp_path, "def broken(:\n")
    assert stopped.value.code == 1
