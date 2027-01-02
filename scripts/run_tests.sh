#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
    cat <<'EOF'
Usage: scripts/run_tests.sh [fast|port-types|upgrade|upgrade-postgres|live|live-nats|external|full|collect] [pytest arguments...]

Profiles:
  fast              Strict port-type conformance check plus hermetic tests that do not
                    require live or external services (default).
  port-types        Run scripts/check_port_types.py (mypy --strict port/wiring check).
  upgrade           The fast tests on databases that start with the previous minor version's
                    tables, as after an in-place upgrade (tests/upgrade_schemas.py).
  upgrade-postgres  Live PostgreSQL in-place upgrade tests starting from the previous minor
                    version's PostgreSQL schema fixture (UPGRADE_FROM_POSTGRES).
  live       Live local/service tests, excluding external providers.
  live-nats  Live tests that require NATS/JetStream.
  external   Opt-in tests that call external providers or mutate auth state.
  full       Every collected pytest test; opt-in tests retain their own skip guards.
  collect    Collect every pytest test without executing it.

UA_TEST_PROCESSES=N shares the fast or upgrade profile's test files between N
pytest processes (pytest-xdist). Each needs about 1.5 GB of memory.
EOF
}

# The previous minor version's tables: releases upgrade in place from it.
UPGRADE_FROM="tests/fixtures/upgrade/0.10-sqlite.sql"
UPGRADE_FROM_POSTGRES="tests/fixtures/upgrade/0.10-postgres.sql"

profile="${1:-fast}"
profile_args=()
if [[ "${profile}" == fast || "${profile}" == upgrade || "${profile}" == collect ]]; then
    # Hermetic collection also imports dependency adapters directly.
    export LITELLM_LOCAL_MODEL_COST_MAP=true
fi
if [[ $# -gt 0 ]]; then
    shift
fi

run_port_types=false
run_pytest=true
case "${profile}" in
    fast)
        run_port_types=true
        profile_args=(-m "not live and not external and not postgres and not nats")
        ;;
    port-types)
        run_port_types=true
        run_pytest=false
        ;;
    upgrade)
        profile_args=(-m "not live and not external and not postgres and not nats" --upgrade-from "${UPGRADE_FROM}")
        ;;
    upgrade-postgres)
        profile_args=(-m "live and postgres and not external" tests/test_upgrade_schemas.py)
        ;;
    live)
        profile_args=(-m "live and not external")
        ;;
    live-nats)
        profile_args=(-m "live and nats and not external")
        ;;
    external)
        profile_args=(-m "external" --tb=short --show-capture=no)
        ;;
    full)
        profile_args=(--tb=short --show-capture=no)
        ;;
    collect)
        profile_args=(--collect-only)
        ;;
    -h|--help|help)
        usage
        exit 0
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac

# Which Python runs the profile. PYTHON and PYTEST name it outright. Otherwise
# scripts/find_dev_python.sh picks this checkout's .venv, the main checkout's
# .venv (git worktrees share it), an activated environment or PATH, and runs
# each candidate first: a .venv whose base Python was moved still has
# executable files, which then fail with "bad interpreter". pytest runs as
# "python -m pytest" for the same reason (bin/pytest holds an absolute path).
python_command=()
if [[ -n "${PYTHON:-}" ]]; then
    python_command=("${PYTHON}")
elif [[ "${run_port_types}" == true || -z "${PYTEST:-}" ]]; then
    required_module=pytest
    if [[ "${run_pytest}" != true ]]; then
        required_module=mypy
    fi
    if ! found_python="$(sh "${ROOT_DIR}/scripts/find_dev_python.sh" "${required_module}")"; then
        echo "run_tests.sh: no Python here can run the '${profile}' profile (see above). Create .venv as CONTRIBUTING.md describes, or set PYTHON." >&2
        exit 1
    fi
    python_command=("${found_python}")
fi

if [[ -n "${PYTEST:-}" ]]; then
    pytest_command=("${PYTEST}")
else
    pytest_command=("${python_command[@]}" -m pytest)
fi

cd "${ROOT_DIR}"
if [[ "${run_pytest}" != true ]]; then
    exec "${python_command[@]}" scripts/check_port_types.py "$@"
fi
if [[ "${run_port_types}" == true ]]; then
    "${python_command[@]}" scripts/check_port_types.py
fi
if [[ "${UA_TEST_PROCESSES:-1}" != 1 && ( "${profile}" == fast || "${profile}" == upgrade ) ]]; then
    # Whole files, never single tests: module fixtures and tests that depend on
    # their file's order behave as they do in one process.
    profile_args+=(-n "${UA_TEST_PROCESSES}" --dist loadfile)
fi
if [[ ${#profile_args[@]} -gt 0 ]]; then
    exec "${pytest_command[@]}" "${profile_args[@]}" "$@"
fi
exec "${pytest_command[@]}" "$@"
