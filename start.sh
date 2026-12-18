#!/usr/bin/env bash
# Install search/runtime dependencies, export TinyLlama once and serve.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [[ "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: ./start.sh
Starts a local OpenAI-compatible TinyLlama chat endpoint. By default it uses
Playwright MCP for browser search and Fetch MCP for page retrieval. Select the
keyless free-search-mcp alternative with WEB_SEARCH_BACKEND=free-search. The
script downloads/exports the model on the first run. Environment overrides:
HOST, PORT, MODEL_DIR, MODEL_SOURCE, MODEL_CONTEXT, MAX_OUTPUT_TOKENS,
OPENAI_API_KEY, OMP_NUM_THREADS, PYTHON_BIN, VENV_DIR, WEB_SEARCH_BACKEND,
WEB_SEARCH_COUNT, MCP_FREE_SEARCH_COMMAND, MCP_PLAYWRIGHT_COMMAND,
MCP_FETCH_COMMAND, MCP_SEARCH_URL, PLAYWRIGHT_INSTALL_DIR, MCP_SERVER_PATH,
MCP_INSTALL_DIR, and optional BRAVE_SEARCH_API_KEY/BRAVE_SEARCH_COUNTRY. The old
web-search-mcp backend remains selectable with WEB_SEARCH_BACKEND=legacy-mcp.
See README.md.
EOF
  exit 0
fi
if [[ $# -ne 0 ]]; then echo 'Unknown argument; use --help' >&2; exit 2; fi
command -v "${PYTHON_BIN:-python3}" >/dev/null || { echo 'Python 3 is required.' >&2; exit 1; }
command -v g++ >/dev/null || { echo 'A C++17 compiler (g++) is required.' >&2; exit 1; }
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]] || ! grep -qm1 -w avx2 /proc/cpuinfo || ! grep -qm1 -w fma /proc/cpuinfo; then
  echo 'This build requires Linux x86_64 with AVX2 and FMA.' >&2; exit 1
fi
VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/tinyllama-f32}"
MODEL_SOURCE="${MODEL_SOURCE:-TinyLlama/TinyLlama-1.1B-Chat-v1.0}"
MODEL_CONTEXT="${MODEL_CONTEXT:-2048}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-256}"
WEB_SEARCH_BACKEND="${WEB_SEARCH_BACKEND:-mcp}"
WEB_SEARCH_COUNT="${WEB_SEARCH_COUNT:-3}"
MCP_INSTALL_DIR="${MCP_INSTALL_DIR:-$ROOT/build/web-search-mcp}"
MCP_SERVER_PATH="${MCP_SERVER_PATH:-}"
MCP_FREE_SEARCH_COMMAND="${MCP_FREE_SEARCH_COMMAND:-uvx free-search-mcp}"
MCP_PLAYWRIGHT_COMMAND="${MCP_PLAYWRIGHT_COMMAND:-npx --yes @playwright/mcp@latest --headless --no-sandbox}"
MCP_FETCH_COMMAND="${MCP_FETCH_COMMAND:-uvx mcp-server-fetch}"
PLAYWRIGHT_INSTALL_DIR="${PLAYWRIGHT_INSTALL_DIR:-$ROOT/build/playwright-mcp}"
case "$WEB_SEARCH_BACKEND" in
  mcp|free-search|legacy-mcp|brave|off) ;;
  *) echo 'WEB_SEARCH_BACKEND must be mcp, free-search, legacy-mcp, brave, or off.' >&2; exit 2 ;;
esac
if ! [[ "$WEB_SEARCH_COUNT" =~ ^[1-5]$ ]]; then
  echo 'WEB_SEARCH_COUNT must be between 1 and 5.' >&2; exit 2
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
BASE_PY="${PYTHON_BIN:-python3}"

if [[ "$WEB_SEARCH_BACKEND" == free-search && "$MCP_FREE_SEARCH_COMMAND" == 'uvx free-search-mcp' ]] &&
   ! command -v uvx >/dev/null 2>&1; then
  echo 'Free Search MCP requires uvx (install uv) or set MCP_FREE_SEARCH_COMMAND to another stdio server command.' >&2
  exit 1
fi

# The default workflow starts the supplied stdio MCP servers on demand:
# Playwright searches with a headless Chromium browser, and Fetch retrieves
# only the candidate URLs returned by that search.
if [[ "$WEB_SEARCH_BACKEND" == mcp ]]; then
  if ! command -v node >/dev/null 2>&1; then
    echo 'Playwright MCP requires Node.js 20+; install Node.js 20+ or select WEB_SEARCH_BACKEND=free-search or brave.' >&2
    exit 1
  fi
  NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
  if ! [[ "$NODE_MAJOR" =~ ^[0-9]+$ ]] || (( NODE_MAJOR < 20 )); then
    echo "Playwright MCP requires Node.js 20+ (found $(node --version))." >&2
    exit 1
  fi
  if ! command -v npm >/dev/null 2>&1 || ! command -v npx >/dev/null 2>&1; then
    echo 'Playwright MCP setup requires npm 8+ and npx.' >&2
    exit 1
  fi
  NPM_VERSION="$(npm --version)"
  NPM_MAJOR="${NPM_VERSION%%.*}"
  if ! [[ "$NPM_MAJOR" =~ ^[0-9]+$ ]] || (( NPM_MAJOR < 8 )); then
    echo "Playwright MCP setup requires npm 8+ (found $NPM_VERSION)." >&2
    exit 1
  fi
  if [[ "$MCP_FETCH_COMMAND" == 'uvx mcp-server-fetch' ]] && ! command -v uvx >/dev/null 2>&1; then
    echo 'Fetch MCP requires uvx (install uv) or set MCP_FETCH_COMMAND to another Fetch MCP stdio command.' >&2
    exit 1
  fi
  PLAYWRIGHT_DEPS_READY="$PLAYWRIGHT_INSTALL_DIR/.cpp-inference-playwright-deps-ready"
  mkdir -p "$PLAYWRIGHT_INSTALL_DIR"
  if [[ ! -f "$PLAYWRIGHT_DEPS_READY" ]]; then
    echo 'Installing Playwright Chromium Linux dependencies (requires apt/root)...'
    if ! npx --yes --package=@playwright/mcp@latest playwright install-deps chromium; then
      echo 'Could not install Playwright Linux dependencies. Run start.sh as root or install the missing libraries reported above.' >&2
      exit 1
    fi
    printf '%s\n' 'system-dependencies-installed' > "$PLAYWRIGHT_DEPS_READY"
  fi
  # Recheck the browser binary on each start so an @latest version change can
  # download its required Chromium revision without reinstalling OS libraries.
  echo 'Installing/checking the Playwright Chromium browser...'
  npx --yes --package=@playwright/mcp@latest playwright install chromium
fi

# Optional compatibility backend for installations made by earlier releases.
if [[ "$WEB_SEARCH_BACKEND" == legacy-mcp ]]; then
  if ! command -v node >/dev/null 2>&1; then
    echo 'The legacy web-search-mcp backend requires Node.js 18+.' >&2
    exit 1
  fi
  NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
  if ! [[ "$NODE_MAJOR" =~ ^[0-9]+$ ]] || (( NODE_MAJOR < 18 )); then
    echo "Legacy web-search-mcp requires Node.js 18+ (found $(node --version))." >&2
    exit 1
  fi
  if [[ -n "$MCP_SERVER_PATH" ]]; then
    if [[ ! -f "$MCP_SERVER_PATH" ]]; then
      echo "MCP_SERVER_PATH does not exist: $MCP_SERVER_PATH" >&2
      exit 1
    fi
  else
    if ! command -v npm >/dev/null 2>&1 || ! command -v git >/dev/null 2>&1; then
      echo 'Automatic MCP setup requires npm 8+ and git. Install them or provide MCP_SERVER_PATH.' >&2
      exit 1
    fi
    NPM_VERSION="$(npm --version)"
    NPM_MAJOR="${NPM_VERSION%%.*}"
    if ! [[ "$NPM_MAJOR" =~ ^[0-9]+$ ]] || (( NPM_MAJOR < 8 )); then
      echo "MCP web search requires npm 8+ (found $NPM_VERSION)." >&2
      exit 1
    fi
    MCP_SERVER_PATH="$MCP_INSTALL_DIR/dist/index.js"
    MCP_READY="$MCP_INSTALL_DIR/.cpp-inference-ready"
    MCP_VERSION_TAG='v0.3.2'
    MCP_PINNED_COMMIT='e694d8d5da11d1509b9bf0976d380035f648d6f9'
    MCP_NEEDS_BUILD=0
    if [[ ! -f "$MCP_READY" || ! -f "$MCP_SERVER_PATH" || ! -d "$MCP_INSTALL_DIR/node_modules" ]]; then
      MCP_NEEDS_BUILD=1
      mkdir -p "$(dirname "$MCP_INSTALL_DIR")"
      if [[ ! -d "$MCP_INSTALL_DIR/.git" ]]; then
        if [[ -e "$MCP_INSTALL_DIR" ]]; then
          echo "MCP install path exists but is incomplete: $MCP_INSTALL_DIR. Choose a new MCP_INSTALL_DIR or repair/remove that directory." >&2
          exit 1
        fi
        echo "Installing web-search-mcp $MCP_VERSION_TAG..."
        git clone --depth 1 --branch "$MCP_VERSION_TAG" \
          https://github.com/mrkrsl/web-search-mcp.git "$MCP_INSTALL_DIR"
      fi
      MCP_ACTUAL_COMMIT="$(git -C "$MCP_INSTALL_DIR" rev-parse HEAD)"
      if [[ "$MCP_ACTUAL_COMMIT" != "$MCP_PINNED_COMMIT" ]]; then
        echo "Unexpected web-search-mcp revision $MCP_ACTUAL_COMMIT; expected $MCP_PINNED_COMMIT." >&2
        exit 1
      fi
      if [[ ! -f "$MCP_INSTALL_DIR/package.json" ]]; then
        echo "web-search-mcp checkout is incomplete: $MCP_INSTALL_DIR" >&2
        exit 1
      fi
      echo 'Installing web-search-mcp npm dependencies...'
      (cd "$MCP_INSTALL_DIR" && npm install --no-audit --no-fund)
    fi
    MCP_ACTUAL_COMMIT="$(git -C "$MCP_INSTALL_DIR" rev-parse HEAD)"
    if [[ "$MCP_ACTUAL_COMMIT" != "$MCP_PINNED_COMMIT" ]]; then
      echo "Unexpected web-search-mcp revision $MCP_ACTUAL_COMMIT; expected $MCP_PINNED_COMMIT." >&2
      exit 1
    fi
    if [[ ! -x "$MCP_INSTALL_DIR/node_modules/.bin/playwright" ]]; then
      echo 'Playwright was not installed with web-search-mcp; check npm output.' >&2
      exit 1
    fi
    MCP_PLAYWRIGHT_DEPS_READY="$MCP_INSTALL_DIR/.cpp-inference-playwright-deps-ready"
    if [[ ! -f "$MCP_PLAYWRIGHT_DEPS_READY" ]]; then
      echo 'Installing Playwright Linux system dependencies (requires apt/root)...'
      if ! (cd "$MCP_INSTALL_DIR" && ./node_modules/.bin/playwright install-deps chromium firefox); then
        echo 'Could not install Playwright Linux dependencies. Run start.sh as root or install the missing libraries reported above.' >&2
        exit 1
      fi
      printf '%s\n' "$MCP_PINNED_COMMIT" > "$MCP_PLAYWRIGHT_DEPS_READY"
    fi
    echo 'Installing/checking Playwright Chromium and Firefox browsers...'
    (cd "$MCP_INSTALL_DIR" && ./node_modules/.bin/playwright install chromium firefox)
    if [[ "$MCP_NEEDS_BUILD" == 1 ]]; then
      echo 'Building web-search-mcp...'
      (cd "$MCP_INSTALL_DIR" && npm run build)
      if [[ ! -f "$MCP_SERVER_PATH" ]]; then
        echo "web-search-mcp build did not produce $MCP_SERVER_PATH" >&2
        exit 1
      fi
    fi
    printf '%s\n' "$MCP_PINNED_COMMIT" > "$MCP_READY"
  fi
fi
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  # Kaggle/Debian Python installations can omit ensurepip entirely.
  "$BASE_PY" -m venv --system-site-packages --without-pip "$VENV_DIR"
fi
PY="$VENV_DIR/bin/python"
# Also repairs an existing virtual environment left behind by a failed venv run.
if ! "$PY" -m pip --version >/dev/null 2>&1; then
  if "$PY" -m ensurepip --version >/dev/null 2>&1; then
    echo 'Bootstrapping pip using ensurepip...'
    "$PY" -m ensurepip --upgrade --default-pip
  elif "$BASE_PY" -m pip --version >/dev/null 2>&1; then
    echo 'Bootstrapping pip using the base Python pip...'
    if ! "$BASE_PY" -m pip --python "$PY" install pip; then
      echo 'Could not install pip in the virtual environment; check pip output and internet access.' >&2
      exit 1
    fi
  elif command -v pip3 >/dev/null 2>&1; then
    echo 'Bootstrapping pip using pip3...'
    if ! pip3 --python "$PY" install pip; then
      echo 'pip3 could not bootstrap the virtual environment. It must support --python; check the output above.' >&2
      exit 1
    fi
  else
    echo 'Python has neither ensurepip nor pip. Install python3-pip (or select a Python with pip using PYTHON_BIN) and rerun ./start.sh.' >&2
    exit 1
  fi
  if ! "$PY" -m pip --version >/dev/null 2>&1; then
    echo 'pip is still unavailable in the virtual environment; check the error above.' >&2
    exit 1
  fi
fi
# Transformers 4.44 / NumPy 1.x lack Python 3.13 wheels. Keep the
# previously tested versions on older Python and select compatible wheels on 3.13.
PY_VERSION="$("$PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
case "$PY_VERSION" in
  3.9|3.10|3.11|3.12) TRANSFORMERS_VERSION=4.44.2; NUMPY_SPEC='numpy<2'; NUMPY_MAJOR=1 ;;
  3.13) TRANSFORMERS_VERSION=4.49.0; NUMPY_SPEC='numpy>=2,<3'; NUMPY_MAJOR=2 ;;
  *) echo "Unsupported Python $PY_VERSION; use Python 3.9 through 3.13." >&2; exit 1 ;;
esac
# Kaggle's inherited sitecustomize may import wrapt on Python startup. Its
# absence usually prints a non-fatal warning, but can break notebook hooks.
# Install it separately first so subsequent pip and Python invocations can load it.
if ! "$PY" -c 'import wrapt' >/dev/null 2>&1; then
  echo 'Installing wrapt for Python startup hooks...'
  if ! "$PY" -m pip install wrapt; then
    echo 'Could not install wrapt. Check pip output and Kaggle internet access, then retry ./start.sh.' >&2
    exit 1
  fi
fi
echo 'Checking Python dependencies...'
check_dependencies() {
  "$PY" -c 'import sys, numpy, torch, transformers, sentencepiece; assert transformers.__version__ == sys.argv[1] and int(numpy.__version__.split(".")[0]) == int(sys.argv[2])' "$TRANSFORMERS_VERSION" "$NUMPY_MAJOR"
}
if ! check_dependencies >/dev/null 2>&1; then
  echo "Installing PyTorch, Transformers $TRANSFORMERS_VERSION and tokenizer dependencies (may take several minutes)..."
  "$PY" -m pip install "$NUMPY_SPEC" torch "transformers==$TRANSFORMERS_VERSION" sentencepiece
  if ! check_dependencies; then
    echo 'Python dependencies are still unavailable after installation; check the error above.' >&2
    exit 1
  fi
fi
mkdir -p build
if command -v cmake >/dev/null 2>&1; then
  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
  cmake --build build --target cpu_llm_tokens -j "${BUILD_JOBS:-4}"
else
  echo 'CMake not found; building with g++ directly.'
  g++ -std=c++17 -O3 -march=native -mavx2 -mfma -fopenmp -Iinclude \
    src/tokens_main.cpp src/engine.cpp src/model.cpp src/tokenizer.cpp src/sampler.cpp src/avx2_kernels.cpp \
    -o build/cpu_llm_tokens
fi
if [[ ! -e "$MODEL_DIR" ]]; then
  echo 'Downloading and exporting TinyLlama (requires internet, RAM and disk space)...'
  "$PY" tools/export_tinyllama.py --model "$MODEL_SOURCE" --out "$MODEL_DIR" --context "$MODEL_CONTEXT"
elif [[ ! -f "$MODEL_DIR/config.json" || ! -f "$MODEL_DIR/weights.bin" || ! -d "$MODEL_DIR/tokenizer" ]]; then
  echo "Model directory is incomplete: $MODEL_DIR. Choose a new MODEL_DIR or repair it." >&2; exit 1
fi
echo 'Loading model; first response may take a while...'
exec "$PY" tools/openai_server.py --model "$MODEL_DIR" --engine "$ROOT/build/cpu_llm_tokens" \
  --host "$HOST" --port "$PORT" --max-output "$MAX_OUTPUT_TOKENS" \
  --search-backend "$WEB_SEARCH_BACKEND" --search-count "$WEB_SEARCH_COUNT" \
  --mcp-server "$MCP_SERVER_PATH" --playwright-command "$MCP_PLAYWRIGHT_COMMAND" \
  --fetch-command "$MCP_FETCH_COMMAND" --free-search-command "$MCP_FREE_SEARCH_COMMAND"
