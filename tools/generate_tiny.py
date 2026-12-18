#!/usr/bin/env python3
"""Generate a tiny random model for testing the C++ engine without downloading HF weights.
Creates: config.json, weights.bin (f32), vocab.json
Usage: python3 tools/generate_tiny.py --out /tmp/tiny_model
"""
import argparse, json, struct, random, os

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-embd", type=int, default=64)
    ap.add_argument("--n-layer", type=int, default=2)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-kv-head", type=int, default=2)
    ap.add_argument("--ffn-dim", type=int, default=128)
    ap.add_argument("--vocab-size", type=int, default=256)
    ap.add_argument("--max-seq-len", type=int, default=512)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    head_dim = args.n_embd // args.n_head
    cfg = {
        "vocab_size": args.vocab_size,
        "n_embd": args.n_embd,
        "n_layer": args.n_layer,
        "n_head": args.n_head,
        "n_kv_head": args.n_kv_head,
        "ffn_dim": args.ffn_dim,
        "head_dim": head_dim,
        "max_seq_len": args.max_seq_len,
        "rope_theta": 10000.0,
        "rms_eps": 1e-6,
        "quant": "f32",
        "tie_embeddings": False,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "add_bos": True,
    }
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    # Vocab: simple tokens
    vocab = {}
    # 0: <unk>, 1: <s>, 2: </s>
    vocab["<unk>"] = 0
    vocab["<s>"] = 1
    vocab["</s>"] = 2
    # byte tokens + common words
    words = ["Hello", " world", "The", " capital", " of", " France", " is", " Paris",
             "a", "b", "c", "1", "2", "3", ".", ",", "!", "?", "\n", "Ġ", "Ċ"]
    # add single chars
    for i in range(32, 127):
        ch = chr(i)
        tok = "Ġ" + ch if ch == " " else ch
        if tok not in vocab:
            vocab[tok] = len(vocab)
    for w in words:
        if w not in vocab:
            vocab[w] = len(vocab)
    # pad to vocab_size
    idx = len(vocab)
    while idx < args.vocab_size:
        vocab[f"<pad{idx}>"] = idx
        idx += 1
    with open(os.path.join(args.out, "vocab.json"), "w") as f:
        json.dump(vocab, f, ensure_ascii=False)

    random.seed(42)
    def rand_vec(n, scale=0.02):
        return [random.gauss(0, scale) for _ in range(n)]

    with open(os.path.join(args.out, "weights.bin"), "wb") as f:
        def write_f32(vec):
            f.write(struct.pack(f"<{len(vec)}f", *vec))
        # token_embd [vocab, n_embd]
        for _ in range(args.vocab_size):
            write_f32(rand_vec(args.n_embd))
        kv_dim = args.n_kv_head * head_dim
        q_dim = args.n_head * head_dim
        for _ in range(args.n_layer):
            write_f32([1.0]*args.n_embd)  # attn_norm
            write_f32(rand_vec(q_dim * args.n_embd))  # wq
            write_f32(rand_vec(kv_dim * args.n_embd)) # wk
            write_f32(rand_vec(kv_dim * args.n_embd)) # wv
            write_f32(rand_vec(args.n_embd * q_dim))  # wo
            write_f32([1.0]*args.n_embd)  # ffn_norm
            write_f32(rand_vec(args.ffn_dim * args.n_embd)) # w1 gate
            write_f32(rand_vec(args.n_embd * args.ffn_dim)) # w2 down
            write_f32(rand_vec(args.ffn_dim * args.n_embd)) # w3 up
        write_f32([1.0]*args.n_embd)  # final_norm
        for _ in range(args.vocab_size):
            write_f32(rand_vec(args.n_embd))  # output

    print(f"Tiny model written to {args.out}")
    print(f"  n_embd={args.n_embd} n_layer={args.n_layer} vocab={args.vocab_size}")

if __name__ == "__main__":
    main()
