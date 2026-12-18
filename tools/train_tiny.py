#!/usr/bin/env python3
"""Train the bundled f32 prototype on a deliberately narrow synthetic QA task.

This is an educational experiment, not a general web-answering model.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import struct
import sys

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError:
    sys.exit("PyTorch is required; install it with: python3 -m pip install torch")


def encode(text, vocab):
    # Match the C++ tokenizer byte-for-byte. Reject unknown bytes rather than
    # silently dropping training data. Training examples avoid whitespace,
    # which the prototype vocabulary cannot currently represent correctly.
    text = text.replace(" ", "▁").replace("\n", "Ċ").replace("\t", "ĉ").encode()
    tokens = {k.encode(): v for k, v in vocab.items()}
    max_len = max(map(len, tokens))
    result = []
    i = 0
    while i < len(text):
        for n in range(min(max_len, len(text) - i), 0, -1):
            if text[i:i+n] in tokens:
                result.append(tokens[text[i:i+n]])
                i += n
                break
        else:
            fallback = f"<0x{text[i]:02X}>".encode()
            if fallback not in tokens:
                raise ValueError(f"Tokenizer cannot represent byte 0x{text[i]:02X}")
            result.append(tokens[fallback])
            i += 1
    return result


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, kv, f = c['n_embd'], c['n_kv_head'] * c['head_dim'], c['ffn_dim']
        self.attn_norm = nn.Parameter(torch.ones(d))
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, kv, bias=False)
        self.wv = nn.Linear(d, kv, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.ffn_norm = nn.Parameter(torch.ones(d))
        self.w1 = nn.Linear(d, f, bias=False)
        self.w2 = nn.Linear(f, d, bias=False)
        self.w3 = nn.Linear(d, f, bias=False)

    def forward(self, x, c):
        batch, seq, dim = x.shape
        def norm(x, weight):
            return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + c['rms_eps']) * weight
        h = norm(x, self.attn_norm)
        q = self.wq(h).view(batch, seq, c['n_head'], c['head_dim'])
        k = self.wk(h).view(batch, seq, c['n_kv_head'], c['head_dim'])
        v = self.wv(h).view(batch, seq, c['n_kv_head'], c['head_dim'])
        freq = c['rope_theta'] ** (-2 * torch.arange(c['head_dim'] // 2, device=x.device, dtype=x.dtype) / c['head_dim'])
        angle = torch.arange(seq, device=x.device, dtype=x.dtype)[:, None] * freq
        cs, sn = angle.cos()[None, :, None, :], angle.sin()[None, :, None, :]
        def rope(t):
            a, b = t[..., 0::2], t[..., 1::2]
            return torch.stack((a*cs-b*sn, a*sn+b*cs), dim=-1).flatten(-2)
        q, k = rope(q), rope(k)
        repeats = c['n_head'] // c['n_kv_head']
        k = k.repeat_interleave(repeats, dim=2)
        v = v.repeat_interleave(repeats, dim=2)
        scores = torch.einsum('bthd,bshd->bhts', q, k) / math.sqrt(c['head_dim'])
        scores = scores.masked_fill(torch.ones(seq, seq, device=x.device, dtype=torch.bool).triu(1), float('-inf'))
        attention = torch.einsum('bhts,bshd->bthd', scores.softmax(-1), v).reshape(batch, seq, dim)
        x = x + self.wo(attention)
        h = norm(x, self.ffn_norm)
        return x + self.w2(F.silu(self.w1(h)) * self.w3(h))


class TinyModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config['vocab_size'], config['n_embd'])
        self.layers = nn.ModuleList(Layer(config) for _ in range(config['n_layer']))
        self.final_norm = nn.Parameter(torch.ones(config['n_embd']))
        self.output = nn.Linear(config['n_embd'], config['vocab_size'], bias=False)

    def ordered(self):
        yield self.embedding.weight
        for layer in self.layers:
            for name in ('attn_norm', 'wq', 'wk', 'wv', 'wo', 'ffn_norm', 'w1', 'w2', 'w3'):
                value = getattr(layer, name)
                yield value.weight if isinstance(value, nn.Linear) else value
        yield self.final_norm
        yield self.output.weight

    def forward(self, ids):
        x = self.embedding(ids)
        for layer in self.layers:
            x = layer(x, self.config)
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.config['rms_eps']) * self.final_norm
        return self.output(x)

    def load_binary(self, path):
        raw = bytearray(Path(path).read_bytes())
        offset = 0
        with torch.no_grad():
            for param in self.ordered():
                size = param.numel() * 4
                if offset + size > len(raw):
                    raise ValueError('Truncated weights.bin')
                param.copy_(torch.frombuffer(raw, dtype=torch.float32, count=param.numel(), offset=offset).reshape(param.shape))
                offset += size
        if offset != len(raw):
            raise ValueError('Unexpected trailing weights')

    def save_binary(self, path):
        with open(path, 'wb') as f:
            for param in self.ordered():
                values = param.detach().cpu().contiguous().view(-1).tolist()
                f.write(struct.pack('<' + 'f' * len(values), *values))


def examples():
    # Hold out combinations, not merely paraphrases of exact training strings.
    colors = ['red', 'blue', 'gold', 'pink']
    names = ['A', 'B', 'C', 'D']
    train, test = [], []
    for i, name in enumerate(names):
        for j, color in enumerate(colors):
            pair = (f'Fact:{name}={color};Question:{name}?Answer:', color)
            (test if i == j else train).append(pair)
    return train, test


def format_example(prompt, answer, vocab, c):
    prefix = [c['bos_token_id']] + encode(prompt, vocab)
    target = encode(answer, vocab) + [c['eos_token_id']]
    ids = prefix + target
    if len(ids) > c['max_seq_len']:
        raise ValueError('Example exceeds model context')
    # Predict answer and EOS only; do not train on prompt tokens.
    labels = [-100] * (len(prefix) - 1) + target
    return ids[:-1], labels


def answer(model, prompt, vocab, c, device):
    tokens = [c['bos_token_id']] + encode(prompt, vocab)
    start = len(tokens)
    with torch.no_grad():
        for _ in range(8):
            if len(tokens) >= c['max_seq_len']:
                break
            nxt = int(model(torch.tensor([tokens], device=device))[0, -1].argmax())
            if nxt == c['eos_token_id']:
                break
            tokens.append(nxt)
    inverse = {v: k for k, v in vocab.items()}
    return ''.join(inverse.get(t, '') for t in tokens[start:])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', default='examples/tiny_model')
    ap.add_argument('--out', required=True, help='New output directory (must not be the input model)')
    ap.add_argument('--steps', type=int, default=500)
    ap.add_argument('--lr', type=float, default=0.001)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = ap.parse_args()
    if args.steps < 1 or args.threads < 1 or args.lr <= 0:
        ap.error('steps, threads and learning rate must be positive')
    src, out = Path(args.model).resolve(), Path(args.out).resolve()
    if src == out or out.exists():
        ap.error('output must be a new directory distinct from the input model')
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(args.threads)
    c = json.loads((src / 'config.json').read_text())
    if c['quant'] != 'f32' or c['tie_embeddings'] or not c['add_bos']:
        ap.error('this experiment requires an untied f32 model with BOS enabled')
    vocab = json.loads((src / 'vocab.json').read_text())
    model = TinyModel(c).to(args.device)
    model.load_binary(src / 'weights.bin')
    train, test = examples()
    samples = [format_example(p, a, vocab, c) for p, a in train]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    model.train()
    for step in range(args.steps):
        ids, labels = samples[step % len(samples)]
        logits = model(torch.tensor([ids], device=args.device))
        loss = F.cross_entropy(logits.view(-1, c['vocab_size']), torch.tensor(labels, device=args.device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == args.steps:
            print(f'step {step + 1}/{args.steps} answer loss={loss.item():.4f}', flush=True)
    model.eval()
    for label, split in [('train', train), ('held-out combinations', test)]:
        correct = 0
        for prompt, expected in split:
            got = answer(model, prompt, vocab, c, args.device)
            correct += got == expected
            print(f'{label}: {prompt} expected={expected!r} got={got!r}')
        print(f'{label} exact match: {correct}/{len(split)}')
    print('Out-of-distribution probes (no accuracy claim):')
    for prompt in ('Fact:A=red;Question:B?Answer:', 'Fact:A=green;Question:A?Answer:'):
        print(f'{prompt} got={answer(model, prompt, vocab, c, args.device)!r}')
    out.mkdir(parents=True)
    shutil.copyfile(src / 'config.json', out / 'config.json')
    shutil.copyfile(src / 'vocab.json', out / 'vocab.json')
    model.save_binary(out / 'weights.bin')
    print(f'Exported f32 model to {out}')


if __name__ == '__main__':
    main()
