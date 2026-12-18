#!/usr/bin/env python3
"""Tokenize TinyLlama chat with Hugging Face and run the C++ token engine."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True, help='Exported TinyLlama directory')
    ap.add_argument('--prompt', required=True, help='User message')
    ap.add_argument('--engine', default='./build/cpu_llm_tokens')
    ap.add_argument('--max-tokens', type=int, default=128)
    args = ap.parse_args()
    if args.max_tokens < 1:
        ap.error('--max-tokens must be positive')
    try:
        from transformers import AutoTokenizer
        model = Path(args.model)
        cfg = json.loads((model / 'config.json').read_text())
        tokenizer = AutoTokenizer.from_pretrained(model / 'tokenizer', local_files_only=True)
        tokens = tokenizer.apply_chat_template([{'role': 'user', 'content': args.prompt}],
                                               tokenize=True, add_generation_prompt=True)
        if len(tokens) + args.max_tokens > cfg['max_seq_len']:
            raise ValueError('Prompt plus requested tokens exceeds context; shorten the prompt or lower --max-tokens')
        result = subprocess.run([args.engine, '--model', str(model), '--max-tokens', str(args.max_tokens)],
                                input=' '.join(map(str, tokens)), text=True, stdout=subprocess.PIPE, check=True)
        generated = [int(x) for x in result.stdout.split()]
        print(tokenizer.decode(generated, skip_special_tokens=True))
    except (ImportError, OSError, ValueError, subprocess.CalledProcessError, KeyError) as exc:
        print(f'Inference failed: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
