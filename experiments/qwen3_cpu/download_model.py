#!/usr/bin/env python3
"""Download the selected Qwen3-4B-Instruct-2507 Q5_K_M GGUF from Hugging Face."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ID = "bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF"
FILENAME = "Qwen_Qwen3-4B-Instruct-2507-Q5_K_M.gguf"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = REPO_ROOT / "models" / "qwen3-4b-instruct-2507-q5_k_m"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=REPO_ID, help="Hugging Face repository ID")
    parser.add_argument("--file", default=FILENAME, help="GGUF filename to download")
    parser.add_argument("--revision", default="main", help="Hugging Face revision (default: main)")
    parser.add_argument(
        "--local-dir", type=Path, default=DEFAULT_DIR,
        help=f"download directory (default: {DEFAULT_DIR})",
    )
    args = parser.parse_args()

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print(
            "huggingface_hub is required. Install it with:\n"
            "  python3 -m pip install -U huggingface_hub",
            file=sys.stderr,
        )
        return 2

    destination = args.local_dir.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    try:
        local_path = Path(
            hf_hub_download(
                repo_id=args.repo,
                filename=args.file,
                revision=args.revision,
                local_dir=str(destination),
            )
        ).resolve()
    except Exception as exc:  # surface Hub/network/authentication errors without hiding them
        print(f"Model download failed: {exc}", file=sys.stderr)
        return 1

    if not local_path.is_file() or local_path.stat().st_size == 0:
        print(f"Download did not produce a non-empty model file: {local_path}", file=sys.stderr)
        return 1
    print(local_path)
    print(f"Downloaded {local_path.stat().st_size:,} bytes", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
