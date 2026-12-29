#!/bin/sh
# Prints the Python interpreter that can run this checkout's developer tools
# (tests, type checks). .githooks/pre-push and scripts/run_tests.sh both use it,
# so they agree on which environment is "the" environment.
#
# Usage: scripts/find_dev_python.sh [MODULE ...]
#
# Candidates, in order:
#   1. this checkout's .venv
#   2. the main checkout's .venv (a git worktree usually has none of its own)
#   3. an activated environment ($VIRTUAL_ENV)
#   4. python3, then python, on PATH
#
# A candidate is chosen only when it starts and can import every MODULE.
# Testing that a file is executable is not enough: an environment that was
# moved, or whose base Python was removed, keeps executable files that fail
# with "bad interpreter". For the same reason callers run tools as
# "<python> -m <tool>" and never through a console script such as bin/pytest,
# whose first line holds the absolute path the environment was created at.
#
# Prints the interpreter's path and exits 0. When no candidate qualifies, says
# on standard error what was tried and exits 1. An environment that exists but
# cannot be used is reported even when a later candidate works, so a broken
# .venv does not go unnoticed behind a fallback.
set -u

ME="find_dev_python"

import_list=""
for module in "$@"; do
    case "${module}" in
        "" | *[!A-Za-z0-9_.]*)
            echo "${ME}: not a module name: '${module}'" >&2
            echo "usage: find_dev_python.sh [MODULE ...]" >&2
            exit 2
            ;;
    esac
    import_list="${import_list:+${import_list}, }${module}"
done

ROOT_DIR="$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)"

# The main checkout holds the shared .git folder. Git older than 2.31 does not
# know --path-format and echoes the option back, so only an absolute path counts.
MAIN_DIR=""
common_git_dir="$(git -C "${ROOT_DIR}" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
case "${common_git_dir}" in
    /*) MAIN_DIR="$(dirname -- "${common_git_dir}")" ;;
esac

# Sets `reason` and returns 1 when the interpreter cannot be used.
reason=""
usable() {
    if ! "$1" -c "pass" </dev/null >/dev/null 2>&1; then
        reason="it does not start"
        return 1
    fi
    if [ -n "${import_list}" ] && ! "$1" -c "import ${import_list}" </dev/null >/dev/null 2>&1; then
        reason="it cannot import all of: ${import_list}"
        return 1
    fi
    return 0
}

tried=""
note_tried() {
    tried="${tried}
  $1"
}

seen_envs=":"
try_env() {
    # $1: what the environment is, $2: its folder.
    case "${seen_envs}" in
        *":$2:"*) return 1 ;;
    esac
    seen_envs="${seen_envs}$2:"
    # -L also catches a .venv link whose target was removed.
    if [ ! -e "$2" ] && [ ! -L "$2" ]; then
        note_tried "$1 ($2): not present"
        return 1
    fi
    if usable "$2/bin/python"; then
        printf '%s\n' "$2/bin/python"
        return 0
    fi
    note_tried "$1 ($2): ${reason}"
    echo "${ME}: cannot use $1 at $2: ${reason}. Recreate it if it was moved or its base Python was removed." >&2
    return 1
}

try_env "this checkout's .venv" "${ROOT_DIR}/.venv" && exit 0
if [ -n "${MAIN_DIR}" ]; then
    try_env "the main checkout's .venv" "${MAIN_DIR}/.venv" && exit 0
fi
if [ -n "${VIRTUAL_ENV:-}" ]; then
    try_env "the activated environment" "${VIRTUAL_ENV}" && exit 0
fi

for name in python3 python; do
    found="$(command -v "${name}" 2>/dev/null || true)"
    if [ -z "${found}" ]; then
        note_tried "${name} on PATH: not found"
    elif usable "${found}"; then
        printf '%s\n' "${found}"
        exit 0
    else
        note_tried "${name} on PATH (${found}): ${reason}"
    fi
done

echo "${ME}: no usable Python${import_list:+ that can import ${import_list}}. Tried:${tried}" >&2
exit 1
