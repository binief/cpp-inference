#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 /path/to/model.gguf [prompt] [threads]"
  exit 2
fi
MODEL="$1"
PROMPT="${2:-}"
THREADS="${3:-4}"
CLI="$ROOT/llama.cpp/build/bin/llama-cli"
if [[ ! -x "$CLI" ]]; then
  echo "llama.cpp not built. First run: $ROOT/scripts/build_llama.sh" >&2
  exit 1
fi
if [[ ! -f "$MODEL" ]]; then
  echo "GGUF model not found: $MODEL" >&2
  exit 1
fi
args=(-m "$MODEL" -t "$THREADS" -c 4096)
if [[ -n "$PROMPT" ]]; then args+=(-p "$PROMPT"); fi
exec "$CLI" "${args[@]}"
