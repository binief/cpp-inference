import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class StartScriptTest(unittest.TestCase):
    def test_default_uses_playwright_fetch_mcp_and_checks_runtime_setup(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fake_bin = tmp / 'bin'
            fake_bin.mkdir()
            log = tmp / 'calls'
            deps = tmp / 'deps-installed'
            venv = tmp / 'venv'
            (venv / 'bin').mkdir(parents=True)
            model = tmp / 'model'
            (model / 'tokenizer').mkdir(parents=True)
            (model / 'config.json').write_text('{}')
            (model / 'weights.bin').touch()
            playwright_install = tmp / 'playwright-install'

            (fake_bin / 'node').write_text('''#!/usr/bin/env bash
if [[ "$1" == '-p' ]]; then echo 20; else echo v20.0.0; fi
''')
            (fake_bin / 'npm').write_text('''#!/usr/bin/env bash
if [[ "$1" == '--version' ]]; then echo 10.9.8; else exit 1; fi
''')
            (fake_bin / 'npx').write_text('''#!/usr/bin/env bash
printf 'npx %s\\n' "$*" >> "$TEST_LOG"
''')
            (fake_bin / 'uvx').write_text('''#!/usr/bin/env bash
exit 0
''')
            (fake_bin / 'cmake').write_text('''#!/usr/bin/env bash
printf 'cmake %s\\n' "$*" >> "$TEST_LOG"
''')
            fake_python = venv / 'bin/python'
            fake_python.write_text(r'''#!/usr/bin/env bash
set -eu
printf 'python %s\\n' "$*" >> "$TEST_LOG"
if [[ "$1" == 'tools/openai_server.py' ]]; then
  printf 'server %s\\n' "$*" >> "$TEST_LOG"
  exit 42
elif [[ "$1" == '-m' && "$2" == 'pip' && "$3" == '--version' ]]; then
  exit 0
elif [[ "$1" == '-c' && "$2" == *'version_info'* ]]; then
  echo 3.11
elif [[ "$1" == '-c' && "$2" == 'import wrapt' ]]; then
  exit 0
elif [[ "$1" == '-c' && "$2" == *'import sys, numpy'* ]]; then
  [[ -f "$DEPS_MARKER" ]]
elif [[ "$1" == '-m' && "$2" == 'pip' && "$3" == 'install' ]]; then
  touch "$DEPS_MARKER"
else
  exit 99
fi
''')
            for path in fake_bin.iterdir():
                path.chmod(0o755)
            fake_python.chmod(0o755)
            env = dict(os.environ)
            for key in ('WEB_SEARCH_BACKEND', 'MCP_SERVER_PATH', 'MCP_FREE_SEARCH_COMMAND',
                        'MCP_PLAYWRIGHT_COMMAND', 'MCP_FETCH_COMMAND'):
                env.pop(key, None)
            env.update({
                'PATH': str(fake_bin) + os.pathsep + env['PATH'],
                'PYTHON_BIN': 'python3', 'VENV_DIR': str(venv), 'MODEL_DIR': str(model),
                'PLAYWRIGHT_INSTALL_DIR': str(playwright_install),
                'TEST_LOG': str(log), 'DEPS_MARKER': str(deps),
            })
            for _ in range(2):
                result = subprocess.run(['bash', 'start.sh'], cwd=ROOT, env=env,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 42, result.stderr)
            calls = log.read_text()
            install_deps = 'npx --yes --package=@playwright/mcp@latest playwright install-deps chromium'
            install_browser = 'npx --yes --package=@playwright/mcp@latest playwright install chromium'
            self.assertEqual(calls.count(install_deps), 1)
            self.assertEqual(calls.count(install_browser), 2)
            self.assertLess(calls.index(install_deps), calls.index(install_browser))
            self.assertTrue((playwright_install / '.cpp-inference-playwright-deps-ready').exists())
            self.assertIn('--search-backend mcp --search-count 3', calls)
            self.assertIn('--playwright-command npx --yes @playwright/mcp@latest --headless --no-sandbox', calls)
            self.assertIn('--fetch-command uvx mcp-server-fetch', calls)
            self.assertIn('--free-search-command uvx free-search-mcp', calls)

    def test_free_search_backend_skips_playwright_setup_and_is_selected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fake_bin = tmp / 'bin'
            fake_bin.mkdir()
            log = tmp / 'calls'
            deps = tmp / 'deps-installed'
            venv = tmp / 'venv'
            (venv / 'bin').mkdir(parents=True)
            model = tmp / 'model'
            (model / 'tokenizer').mkdir(parents=True)
            (model / 'config.json').write_text('{}')
            (model / 'weights.bin').touch()

            (fake_bin / 'uvx').write_text('''#!/usr/bin/env bash
exit 0
''')
            (fake_bin / 'cmake').write_text('''#!/usr/bin/env bash
printf 'cmake %s\\n' "$*" >> "$TEST_LOG"
''')
            fake_python = venv / 'bin/python'
            fake_python.write_text(r'''#!/usr/bin/env bash
set -eu
printf 'python %s\\n' "$*" >> "$TEST_LOG"
if [[ "$1" == 'tools/openai_server.py' ]]; then
  printf 'server %s\\n' "$*" >> "$TEST_LOG"
  exit 42
elif [[ "$1" == '-m' && "$2" == 'pip' && "$3" == '--version' ]]; then
  exit 0
elif [[ "$1" == '-c' && "$2" == *'version_info'* ]]; then
  echo 3.11
elif [[ "$1" == '-c' && "$2" == 'import wrapt' ]]; then
  exit 0
elif [[ "$1" == '-c' && "$2" == *'import sys, numpy'* ]]; then
  [[ -f "$DEPS_MARKER" ]]
elif [[ "$1" == '-m' && "$2" == 'pip' && "$3" == 'install' ]]; then
  touch "$DEPS_MARKER"
else
  exit 99
fi
''')
            for path in fake_bin.iterdir():
                path.chmod(0o755)
            fake_python.chmod(0o755)
            env = dict(os.environ)
            for key in ('WEB_SEARCH_BACKEND', 'MCP_FREE_SEARCH_COMMAND', 'MCP_PLAYWRIGHT_COMMAND',
                        'MCP_FETCH_COMMAND'):
                env.pop(key, None)
            env.update({
                'PATH': str(fake_bin) + os.pathsep + env['PATH'],
                'PYTHON_BIN': 'python3', 'VENV_DIR': str(venv), 'MODEL_DIR': str(model),
                'WEB_SEARCH_BACKEND': 'free-search', 'TEST_LOG': str(log),
                'DEPS_MARKER': str(deps),
            })
            result = subprocess.run(['bash', 'start.sh'], cwd=ROOT, env=env,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 42, result.stderr)
            calls = log.read_text()
            self.assertIn('--search-backend free-search --search-count 3', calls)
            self.assertIn('--free-search-command uvx free-search-mcp', calls)
            self.assertNotIn('npx --yes --package=@playwright', calls)
            self.assertNotIn('playwright install', calls)

    def test_legacy_backend_installs_and_selects_web_search_mcp(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fake_bin = tmp / 'bin'
            fake_bin.mkdir()
            log = tmp / 'calls'
            deps = tmp / 'deps-installed'
            venv = tmp / 'venv'
            (venv / 'bin').mkdir(parents=True)
            model = tmp / 'model'
            (model / 'tokenizer').mkdir(parents=True)
            (model / 'config.json').write_text('{}')
            (model / 'weights.bin').touch()
            mcp = tmp / 'web-search-mcp'

            (fake_bin / 'node').write_text(r'''#!/usr/bin/env bash
if [[ "$1" == '-p' ]]; then echo 20; else echo v20.0.0; fi
''')
            (fake_bin / 'npm').write_text(r'''#!/usr/bin/env bash
set -eu
printf 'npm %s\n' "$*" >> "$TEST_LOG"
case "$1" in
  --version) echo 10.9.8 ;;
  install)
    mkdir -p node_modules/.bin
    cat > node_modules/.bin/playwright <<'PLAY'
#!/usr/bin/env bash
printf 'playwright %s\n' "$*" >> "$TEST_LOG"
PLAY
    chmod +x node_modules/.bin/playwright
    ;;
  run)
    mkdir -p dist
    touch dist/index.js
    ;;
  *) exit 1 ;;
esac
''')
            (fake_bin / 'git').write_text(r'''#!/usr/bin/env bash
set -eu
if [[ "$1" == 'clone' ]]; then
  dest="${@: -1}"
  mkdir -p "$dest/.git"
  printf '{}\n' > "$dest/package.json"
  printf 'git %s\n' "$*" >> "$TEST_LOG"
elif [[ "$1" == '-C' && "$3" == 'rev-parse' ]]; then
  echo e694d8d5da11d1509b9bf0976d380035f648d6f9
else
  exit 1
fi
''')
            (fake_bin / 'cmake').write_text(r'''#!/usr/bin/env bash
printf 'cmake %s\n' "$*" >> "$TEST_LOG"
''')
            fake_python = venv / 'bin/python'
            fake_python.write_text(r'''#!/usr/bin/env bash
set -eu
printf 'python %s\n' "$*" >> "$TEST_LOG"
if [[ "$1" == 'tools/openai_server.py' ]]; then
  printf 'server %s\n' "$*" >> "$TEST_LOG"
  exit 42
elif [[ "$1" == '-m' && "$2" == 'pip' && "$3" == '--version' ]]; then
  exit 0
elif [[ "$1" == '-c' && "$2" == *'version_info'* ]]; then
  echo 3.11
elif [[ "$1" == '-c' && "$2" == 'import wrapt' ]]; then
  exit 0
elif [[ "$1" == '-c' && "$2" == *'import sys, numpy'* ]]; then
  [[ -f "$DEPS_MARKER" ]]
elif [[ "$1" == '-m' && "$2" == 'pip' && "$3" == 'install' ]]; then
  touch "$DEPS_MARKER"
else
  exit 99
fi
''')
            for path in fake_bin.iterdir():
                path.chmod(0o755)
            fake_python.chmod(0o755)
            env = dict(os.environ)
            env['WEB_SEARCH_BACKEND'] = 'legacy-mcp'
            env.pop('MCP_SERVER_PATH', None)
            env.update({
                'PATH': str(fake_bin) + os.pathsep + env['PATH'],
                'PYTHON_BIN': 'python3', 'VENV_DIR': str(venv), 'MODEL_DIR': str(model),
                'MCP_INSTALL_DIR': str(mcp), 'TEST_LOG': str(log), 'DEPS_MARKER': str(deps),
            })
            result = subprocess.run(['bash', 'start.sh'], cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 42, result.stderr)
            calls = log.read_text()
            self.assertIn('git clone --depth 1 --branch v0.3.2', calls)
            self.assertIn('npm install --no-audit --no-fund', calls)
            self.assertIn('npm run build', calls)
            self.assertIn('playwright install-deps chromium firefox', calls)
            self.assertIn('playwright install chromium firefox', calls)
            self.assertLess(calls.index('playwright install-deps chromium firefox'),
                            calls.index('playwright install chromium firefox'))
            self.assertLess(calls.index('playwright install chromium firefox'), calls.index('npm run build'))
            self.assertTrue((mcp / '.cpp-inference-playwright-deps-ready').exists())
            self.assertIn(f'--search-backend legacy-mcp --search-count 3 --mcp-server {mcp}/dist/index.js', calls)
            self.assertTrue((mcp / '.cpp-inference-ready').exists())

            # Existing MCP installs from before the system-dependency marker
            # must repair Playwright's missing Linux libraries on the next start.
            (mcp / '.cpp-inference-playwright-deps-ready').unlink()
            result = subprocess.run(['bash', 'start.sh'], cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 42, result.stderr)
            calls = log.read_text()
            self.assertEqual(calls.count('npm install --no-audit --no-fund'), 1)
            self.assertEqual(calls.count('npm run build'), 1)
            self.assertEqual(calls.count('playwright install-deps chromium firefox'), 2)

    def test_wrapt_is_installed_before_other_dependencies_and_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            venv = tmp / 'venv'
            (venv / 'bin').mkdir(parents=True)
            fake = venv / 'bin/python'
            fake.write_text('''#!/usr/bin/env bash
set -eu
printf '%s\\n' "$*" >> "$TEST_LOG"
if [[ "$1" == '-m' && "$2" == 'pip' && "$3" == '--version' ]]; then
  exit 0
elif [[ "$1" == '-c' && "$2" == *'version_info'* ]]; then
  echo 3.11
elif [[ "$1" == '-c' && "$2" == 'import wrapt' ]]; then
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
            env = dict(os.environ, VENV_DIR=str(venv), TEST_LOG=str(log), TEST_MARKER=str(marker),
                       WEB_SEARCH_BACKEND='off')
            for _ in range(2):
                result = subprocess.run(['bash', 'start.sh'], cwd=ROOT, env=env, capture_output=True, text=True)
                # Stop deliberately at the other dependency installation, before building.
                self.assertEqual(result.returncode, 7, result.stderr)
            calls = log.read_text().splitlines()
            self.assertEqual(sum(call == '-m pip install wrapt' for call in calls), 1)
            self.assertLess(calls.index('-m pip install wrapt'), next(i for i, x in enumerate(calls) if x.startswith('-m pip install numpy')))


    def test_missing_ensurepip_and_partial_venv_bootstraps_from_base_pip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            venv = tmp / 'venv'
            (venv / 'bin').mkdir(parents=True)
            target = venv / 'bin/python'
            target.write_text('''#!/usr/bin/env bash
set -eu
printf 'venv %s\\n' "$*" >> "$TEST_LOG"
if [[ "$1" == '-m' && "$2" == 'pip' && "$3" == '--version' ]]; then
  [[ -f "$TEST_MARKER" ]]
elif [[ "$1" == '-m' && "$2" == 'ensurepip' ]]; then
  exit 1
elif [[ "$1" == '-c' && "$2" == *'version_info'* ]]; then
  echo 3.13
elif [[ "$1" == '-c' && "$2" == 'import wrapt' ]]; then
  exit 0
elif [[ "$1" == '-c' ]]; then
  exit 1
else
  exit 7
fi
''')
            target.chmod(0o755)
            base = tmp / 'base-python'
            base.write_text('''#!/usr/bin/env bash
set -eu
printf 'base %s\\n' "$*" >> "$TEST_LOG"
if [[ "$1" == '-m' && "$2" == 'pip' && "$3" == '--version' ]]; then
  exit 0
elif [[ "$1" == '-m' && "$2" == 'pip' && "$3" == '--python' ]]; then
  touch "$TEST_MARKER"
else
  exit 1
fi
''')
            base.chmod(0o755)
            log, marker = tmp / 'calls', tmp / 'pip-installed'
            env = dict(os.environ, VENV_DIR=str(venv), PYTHON_BIN=str(base), TEST_LOG=str(log),
                       TEST_MARKER=str(marker), WEB_SEARCH_BACKEND='off')
            result = subprocess.run(['bash', 'start.sh'], cwd=ROOT, env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 7, result.stderr)
            calls = log.read_text()
            self.assertIn(f'base -m pip --python {target} install pip', calls)
            self.assertIn('venv -m pip install numpy>=2,<3 torch transformers==4.49.0 sentencepiece', calls)
            self.assertTrue(marker.exists())



if __name__ == '__main__':
    unittest.main()
