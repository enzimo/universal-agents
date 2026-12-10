#!/bin/sh
set -eu

case "$0" in
    /*) helper_dir="${0%/*}" ;;
    *)
        echo "SSH askpass helper must be invoked by absolute path." >&2
        exit 1
        ;;
esac

if [ -f "${helper_dir}/_ssh_askpass_helper.py" ]; then
    target="${helper_dir}/_ssh_askpass_helper.py"
elif [ -f "${helper_dir}/_ssh_askpass_helper.pyc" ]; then
    target="${helper_dir}/_ssh_askpass_helper.pyc"
else
    echo "SSH askpass helper not found: ${helper_dir}/_ssh_askpass_helper.py or ${helper_dir}/_ssh_askpass_helper.pyc" >&2
    exit 1
fi

if [ -n "${UA_SSH_ASKPASS_PYTHON:-}" ]; then
    case "${UA_SSH_ASKPASS_PYTHON}" in
        /*)
            if [ -f "${UA_SSH_ASKPASS_PYTHON}" ] && [ -x "${UA_SSH_ASKPASS_PYTHON}" ]; then
                exec "${UA_SSH_ASKPASS_PYTHON}" -I -S -B "${target}"
            fi
            ;;
    esac
    echo "Configured SSH askpass Python interpreter is not an executable absolute path." >&2
    exit 1
fi

if command -v python3 >/dev/null 2>&1; then
    exec python3 -I -S -B "${target}"
elif command -v python >/dev/null 2>&1; then
    exec python -I -S -B "${target}"
fi

echo "Python interpreter not found for SSH askpass helper." >&2
exit 1
