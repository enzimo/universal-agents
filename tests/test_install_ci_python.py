"""CI installs Python packages with uv from the committed lock files."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.install_ci_python import UV_LOCK, cache_parent_for_python, package_requirement, uv_requirement

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def test_uv_is_installed_from_the_locks_version_and_every_hash() -> None:
    lock = (
        "urllib3==2.0 \\\n    --hash=sha256:aa\n"
        "uv==0.13.15 \\\n    --hash=sha256:bb \\\n    --hash=sha256:cc\n    # via -r requirements-dev.txt\n"
        "uvicorn==0.57.0 \\\n    --hash=sha256:dd\n"
    )
    assert uv_requirement(lock) == "uv==0.13.15 \\\n    --hash=sha256:bb \\\n    --hash=sha256:cc\n"


def test_package_requirement_extracts_standalone_security_tools() -> None:
    lock_text = UV_LOCK.read_text(encoding="utf-8")
    for pkg in ("ruff", "complexipy", "vulture"):
        entry = package_requirement(lock_text, pkg)
        assert entry.startswith(f"{pkg}==")
        assert "--hash=sha256:" in entry
        # --only installs with --no-deps, so fail loudly if any of these ever gains a dependency.
        assert f"# via {pkg}\n" not in lock_text


def test_cache_parent_stays_next_to_venv_even_when_python_is_symlink_to_system_bin(tmp_path: Path) -> None:
    venv_bin = tmp_path / ".ci-skillspector" / "bin"
    venv_bin.mkdir(parents=True)
    venv_python = venv_bin / "python"
    venv_python.symlink_to("/usr/bin/python3")
    assert cache_parent_for_python(str(venv_python)) == str(tmp_path)


def test_the_committed_lock_pins_uv_with_hashes() -> None:
    requirement = uv_requirement(UV_LOCK.read_text(encoding="utf-8"))
    assert requirement.startswith("uv==")
    assert requirement.count("--hash=sha256:") > 5


def test_a_lock_without_uv_is_refused() -> None:
    with pytest.raises(ValueError, match="does not pin uv"):
        uv_requirement("uvicorn==0.57.0 \\\n    --hash=sha256:dd\n")


def test_only_the_runtime_install_check_still_uses_pip() -> None:
    lines = [
        line.strip()
        for name in ("tests.yml", "security-quality.yml", "dependency-audit.yml", "publish-docs.yml")
        for line in (WORKFLOWS / name).read_text(encoding="utf-8").splitlines()
        if "pip install" in line
    ]
    assert lines == [".ci-runtime/bin/python -m pip install --require-hashes -r requirements.lock.txt"]
