#!/usr/bin/env bash
# Start the separate llama.cpp CPU server with a single >=65K context slot.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/qwen3-4b-instruct-2507-q5_k_m}"
MODEL_FILE="${MODEL_FILE:-Qwen_Qwen3-4B-Instruct-2507-Q5_K_M.gguf}"
MODEL_PATH="${MODEL_PATH:-$MODEL_DIR/$MODEL_FILE}"
LLAMA_CPP_REF="${LLAMA_CPP_REF:-b13435}"
LLAMA_INSTALL_DIR="${LLAMA_INSTALL_DIR:-$ROOT/build/qwen3_cpu/llama-$LLAMA_CPP_REF}"
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-}"
CTX_SIZE="${CTX_SIZE:-65536}"
THREADS="${THREADS:-2}"
THREADS_BATCH="${THREADS_BATCH:-$THREADS}"
BATCH_SIZE="${BATCH_SIZE:-512}"
UBATCH_SIZE="${UBATCH_SIZE:-128}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CACHE_TYPE_K="${CACHE_TYPE_K:-f16}"
CACHE_TYPE_V="${CACHE_TYPE_V:-f16}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.8}"
TOP_K="${TOP_K:-20}"
MIN_P="${MIN_P:-0}"

require_positive_integer() {
  local name="$1" value="$2"
  if ! [[ "$value" =~ ^[1-9][0-9]*$ ]]; then
    echo "$name must be a positive integer (got: $value)" >&2
    exit 2
  fi
}

for pair in \
  "CTX_SIZE:$CTX_SIZE" \
  "THREADS:$THREADS" \
  "THREADS_BATCH:$THREADS_BATCH" \
  "BATCH_SIZE:$BATCH_SIZE" \
  "UBATCH_SIZE:$UBATCH_SIZE" \
  "PORT:$PORT"; do
  require_positive_integer "${pair%%:*}" "${pair#*:}"
done
if (( CTX_SIZE < 65536 )); then
  echo "CTX_SIZE must be at least 65536 for this setup (got: $CTX_SIZE)." >&2
  exit 2
fi
if (( CTX_SIZE > 262144 )); then
  echo "CTX_SIZE exceeds Qwen3-4B-Instruct-2507's native 262144-token context." >&2
  exit 2
fi
if (( PORT > 65535 )); then
  echo "PORT must be between 1 and 65535 (got: $PORT)." >&2
  exit 2
fi
if [[ ! -s "$MODEL_PATH" ]]; then
  echo "GGUF model file not found or empty: $MODEL_PATH" >&2
  echo "Run: python3 experiments/qwen3_cpu/download_model.py" >&2
  exit 1
fi
if [[ -z "$LLAMA_SERVER_BIN" ]]; then
  LLAMA_SERVER_BIN="$(find "$LLAMA_INSTALL_DIR" -type f -name llama-server -perm /111 -print -quit 2>/dev/null || true)"
fi
if [[ ! -x "$LLAMA_SERVER_BIN" ]]; then
  echo "llama-server executable not found under: $LLAMA_INSTALL_DIR" >&2
  echo "Run: bash experiments/qwen3_cpu/install_llama_cpp.sh" >&2
  echo "Or set LLAMA_SERVER_BIN to a compatible prebuilt executable." >&2
  exit 1
fi

# The release tarball is relocatable; include likely library locations as a
# fallback for Linux loaders that do not honor the archive's embedded RPATH.
LLAMA_SERVER_DIR="$(dirname -- "$LLAMA_SERVER_BIN")"
export LD_LIBRARY_PATH="$LLAMA_SERVER_DIR:$LLAMA_SERVER_DIR/../lib:$LLAMA_INSTALL_DIR:$LLAMA_INSTALL_DIR/lib:$LLAMA_INSTALL_DIR/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

printf 'Starting CPU-only Qwen3 server: %s\n' "$MODEL_PATH"
printf 'Context: %s tokens total; threads: %s; host: %s; port: %s\n' \
  "$CTX_SIZE" "$THREADS" "$HOST" "$PORT"
printf 'KV cache types: K=%s V=%s\n' "$CACHE_TYPE_K" "$CACHE_TYPE_V"

# Enable OpenAI tool calls and keep hidden reasoning out of the tool-call payload.
exec "$LLAMA_SERVER_BIN" \
  --model "$MODEL_PATH" \
  --ctx-size "$CTX_SIZE" \
  --parallel 1 \
  --threads "$THREADS" \
  --threads-batch "$THREADS_BATCH" \
  --batch-size "$BATCH_SIZE" \
  --ubatch-size "$UBATCH_SIZE" \
  --n-gpu-layers 0 \
  --jinja \
  --reasoning off \
  --cache-type-k "$CACHE_TYPE_K" \
  --cache-type-v "$CACHE_TYPE_V" \
  --temp "$TEMPERATURE" \
  --top-p "$TOP_P" \
  --top-k "$TOP_K" \
  --min-p "$MIN_P" \
  --host "$HOST" \
  --port "$PORT"
