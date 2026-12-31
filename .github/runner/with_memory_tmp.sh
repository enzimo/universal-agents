#!/usr/bin/env bash
# Run a command with its temporary folder (TMPDIR) in memory instead of on disk.
# Usage: with_memory_tmp.sh SIZE COMMAND [ARGUMENT...]     (SIZE as for tmpfs: 2g)
#
# The Linux runners' disk is a hard drive. The tests write thousands of small
# databases, and waiting for that disk made the fast profile take 36 minutes
# instead of 12. The memory disk lives in a mount namespace only the command can
# see: it needs no root, changes nothing on the host, cannot grow past SIZE, and
# is gone when the command ends, also after a crash.
#
# The folder is under /tmp on purpose. Agent sandboxes may read /dev and /opt, so
# the sandbox tests fail when their "private" files are there (/dev/shm, or the
# runner's own temporary folder under /opt).
set -euo pipefail

size="$1"
shift
TMPDIR="/tmp/ua-memory-${UA_CI_ID:?Run this inside a CI job}"
export TMPDIR
mkdir -m 700 "$TMPDIR"
trap 'rmdir "$TMPDIR"' EXIT

# The capabilities that allow the mount are dropped again before the command runs.
unshare --user --map-current-user --keep-caps --mount bash -euo pipefail -c '
  mount -t tmpfs -o "size=$1,mode=700,nosuid,nodev" tmpfs "$TMPDIR"
  shift
  exec setpriv --inh-caps=-all --ambient-caps=-all --bounding-set=-all "$@"
' with_memory_tmp "$size" "$@"
