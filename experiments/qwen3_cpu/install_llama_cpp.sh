#!/usr/bin/env bash
# Install an upstream prebuilt Linux x64 CPU llama.cpp release (no local build).
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
DEFAULT_REF="b13435"
DEFAULT_SHA256="019514439e3397a7c83686c3529132bfe75787e6fd9893214a1416b84763f045"
LLAMA_CPP_REF="${LLAMA_CPP_REF:-$DEFAULT_REF}"
if ! [[ "$LLAMA_CPP_REF" =~ ^[[:alnum:]._-]+$ ]]; then
  echo "LLAMA_CPP_REF must contain only letters, digits, dot, underscore, or hyphen." >&2
  exit 2
fi
LLAMA_CPP_SHA256="${LLAMA_CPP_SHA256:-}"
if [[ -z "$LLAMA_CPP_SHA256" && "$LLAMA_CPP_REF" == "$DEFAULT_REF" ]]; then
  LLAMA_CPP_SHA256="$DEFAULT_SHA256"
fi
if ! [[ "$LLAMA_CPP_SHA256" =~ ^[[:xdigit:]]{64}$ ]]; then
  echo "Provide LLAMA_CPP_SHA256 (64 hexadecimal characters) for release $LLAMA_CPP_REF." >&2
  exit 2
fi
LLAMA_CPP_SHA256="${LLAMA_CPP_SHA256,,}"
LLAMA_INSTALL_DIR="${LLAMA_INSTALL_DIR:-$ROOT/build/qwen3_cpu/llama-$LLAMA_CPP_REF}"
ASSET_NAME="llama-${LLAMA_CPP_REF}-bin-ubuntu-x64.tar.gz"
ASSET_URL="${LLAMA_CPP_ASSET_URL:-https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_CPP_REF/$ASSET_NAME}"
WORK_DIR="$ROOT/build/qwen3_cpu"

case "$(uname -s):$(uname -m)" in
  Linux:x86_64) ;;
  *)
    echo "This prebuilt archive targets Linux x86_64; found $(uname -s) $(uname -m)." >&2
    echo "Set up a matching llama.cpp binary manually and pass LLAMA_SERVER_BIN to serve.sh." >&2
    exit 2
    ;;
esac
for tool in curl tar find sha256sum; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "Required installer tool not found: $tool" >&2
    exit 1
  fi
done

case "$LLAMA_INSTALL_DIR" in
  /*) ;;
  *) LLAMA_INSTALL_DIR="$ROOT/$LLAMA_INSTALL_DIR" ;;
esac
mkdir -p "$WORK_DIR" "$(dirname -- "$LLAMA_INSTALL_DIR")"

find_server() {
  [[ -d "$1" ]] || return 1
  find "$1" -type f -name llama-server -perm /111 -print -quit 2>/dev/null
}

if [[ -d "$LLAMA_INSTALL_DIR" ]]; then
  EXISTING_SERVER="$(find_server "$LLAMA_INSTALL_DIR" || true)"
  if [[ -n "$EXISTING_SERVER" ]]; then
    echo "Prebuilt llama-server already installed: $EXISTING_SERVER"
    "$EXISTING_SERVER" --version
    exit 0
  fi
  echo "Install directory exists but has no executable llama-server: $LLAMA_INSTALL_DIR" >&2
  echo "Use a fresh LLAMA_INSTALL_DIR; this installer will not remove existing files." >&2
  exit 1
fi

STAGING_DIR="$(mktemp -d "$WORK_DIR/.llama-install.XXXXXX")"
trap 'rm -rf "$STAGING_DIR"' EXIT
ARCHIVE="$STAGING_DIR/$ASSET_NAME"
EXTRACT_DIR="$STAGING_DIR/extracted"
mkdir -p "$EXTRACT_DIR"

echo "Downloading prebuilt llama.cpp CPU archive: $ASSET_URL"
curl --fail --location --retry 3 --connect-timeout 20 --output "$ARCHIVE" "$ASSET_URL"
if [[ ! -s "$ARCHIVE" ]]; then
  echo "Downloaded archive is empty: $ARCHIVE" >&2
  exit 1
fi
if ! printf '%s  %s\n' "$LLAMA_CPP_SHA256" "$ARCHIVE" | sha256sum --check --status; then
  echo "SHA-256 mismatch for the llama.cpp release archive." >&2
  exit 1
fi

if tar -tzf "$ARCHIVE" | grep -Eq '(^/|(^|/)\.\.(/|$))'; then
  echo "Archive contains an unsafe path; refusing to extract it." >&2
  exit 1
fi
tar -xzf "$ARCHIVE" --no-same-owner --no-same-permissions -C "$EXTRACT_DIR"
SERVER_PATH="$(find_server "$EXTRACT_DIR" || true)"
if [[ -z "$SERVER_PATH" ]]; then
  echo "Archive did not contain an executable llama-server. Check that the release asset matches this platform." >&2
  exit 1
fi

SERVER_DIR="$(dirname -- "$SERVER_PATH")"
export LD_LIBRARY_PATH="$SERVER_DIR:$SERVER_DIR/../lib:$EXTRACT_DIR:$EXTRACT_DIR/lib:$EXTRACT_DIR/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if ! "$SERVER_PATH" --version >"$STAGING_DIR/version.txt" 2>&1; then
  cat "$STAGING_DIR/version.txt" >&2
  echo "Prebuilt llama-server could not start; check Linux shared-library compatibility." >&2
  exit 1
fi
cat "$STAGING_DIR/version.txt"

mv "$EXTRACT_DIR" "$LLAMA_INSTALL_DIR"
INSTALLED_SERVER="$(find_server "$LLAMA_INSTALL_DIR")"
printf 'Installed prebuilt llama-server: %s\n' "$INSTALLED_SERVER"
printf 'Set LLAMA_CPP_REF=%s when launching serve.sh if using a non-default release.\n' "$LLAMA_CPP_REF"
