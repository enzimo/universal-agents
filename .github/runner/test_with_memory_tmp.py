import os
import subprocess
import sys
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("with_memory_tmp.sh")
JOB = "0123456789abcdef01234567"
FOLDER = Path(f"/tmp/ua-memory-{JOB}")


@unittest.skipUnless(sys.platform == "linux", "Mount namespaces are a Linux feature")
class MemoryTmpTests(unittest.TestCase):
    def run_script(self, *command, size="16m"):
        return subprocess.run(
            [str(SCRIPT), size, *command], env={**os.environ, "UA_CI_ID": JOB},
            capture_output=True, text=True, timeout=30, check=False,
        )

    def test_the_command_gets_a_limited_private_memory_folder(self):
        result = self.run_script(
            "bash", "-c",
            'echo "$TMPDIR"; stat -f -c %T "$TMPDIR"; stat -c "%a %u" "$TMPDIR"; grep CapEff /proc/self/status; '
            'echo kept > "$TMPDIR/file"; head -c 32m /dev/zero > "$TMPDIR/big" || echo full',
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            str(FOLDER), "tmpfs", f"700 {os.getuid()}", "CapEff:\t0000000000000000", "full",
        ])
        self.assertFalse(FOLDER.exists())

    def test_the_commands_exit_status_and_arguments_pass_through(self):
        result = self.run_script("bash", "-c", 'printf "%s|" "$@"; exit 7', "name", "two words", "")
        self.assertEqual((result.returncode, result.stdout), (7, "two words||"))
        self.assertFalse(FOLDER.exists())


if __name__ == "__main__":
    unittest.main()
