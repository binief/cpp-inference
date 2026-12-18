import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class StartScriptTest(unittest.TestCase):
    def test_wrapt_is_installed_before_other_dependencies_and_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            venv = tmp / 'venv'
            (venv / 'bin').mkdir(parents=True)
            fake = venv / 'bin/python'
            fake.write_text('''#!/usr/bin/env bash
set -eu
printf '%s\\n' "$*" >> "$TEST_LOG"
if [[ "$1" == '-c' && "$2" == 'import wrapt' ]]; then
  [[ -f "$TEST_MARKER" ]]
elif [[ "$1" == '-m' && "$2" == 'pip' && "$3" == 'install' && "$4" == 'wrapt' ]]; then
  touch "$TEST_MARKER"
elif [[ "$1" == '-c' ]]; then
  exit 1
else
  exit 7
fi
''')
            fake.chmod(0o755)
            log, marker = tmp / 'calls', tmp / 'installed'
            env = dict(os.environ, VENV_DIR=str(venv), TEST_LOG=str(log), TEST_MARKER=str(marker))
            for _ in range(2):
                result = subprocess.run(['bash', 'start.sh'], cwd=ROOT, env=env, capture_output=True, text=True)
                # Stop deliberately at the other dependency installation, before building.
                self.assertEqual(result.returncode, 7, result.stderr)
            calls = log.read_text().splitlines()
            self.assertEqual(sum(call == '-m pip install wrapt' for call in calls), 1)
            self.assertLess(calls.index('-m pip install wrapt'), next(i for i, x in enumerate(calls) if x.startswith('-m pip install numpy')))


if __name__ == '__main__':
    unittest.main()
