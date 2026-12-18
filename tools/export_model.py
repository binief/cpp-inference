#!/usr/bin/env python3
"""Export a HuggingFace causal LM to our C++ engine format.
Supports Llama, Qwen2, Mistral, Phi, etc. via AutoModelForCausalLM.

Usage:
  pip install torch transformers numpy
  python3 tools/export_model.py --model TinyLlama/TinyLlama-1.1B-Chat-v0.4 --out ./models/tinyllama-f32 --quant f32
  python3 tools/export_model.py --model Qwen/Qwen2.5-3B-Instruct --out ./models/qwen3b-q4_0 --quant q4_0

Output dir contains: config.json, weights.bin, vocab.json
Weights order matches src/model.cpp: token_embd, per-layer [attn_norm,wq,wk,wv,wo,ffn_norm,w1,w2,w3], final_norm, output
"""
import argparse, json, os, struct, sys

def quantize_q4_0_block(block):
    # block: 32 floats -> (scale float32, 16 bytes packed int4)
    # Center at 8: q = round(w/scale)+8 clamped 0..15, scale = max_abs/7
    import numpy as np
    max_abs = float(np.max(np.abs(block))) + 1e-8
    scale = max_abs / 7.0
    qs = np.clip(np.round(block / scale) + 8, 0, 15).astype(np.uint8)
    packed = bytearray(16)
    for i in range(16):
        packed[i] = (qs[2*i] & 0xF) | ((qs[2*i+1] & 0xF) << 4)
    return struct.pack("<f", scale) + bytes(packed)

def quantize_q8_0_block(block):
    import numpy as np
    max_abs = float(np.max(np.abs(block))) + 1e-8
    scale = max_abs / 127.0
    qs = np.clip(np.round(block / scale), -128, 127).astype(np.int8)
    return struct.pack("<f", scale) + qs.tobytes()

def write_linear(f, weight_np, quant):
    """weight_np: [out, in] float32. Writes in engine format."""
    import numpy as np
    out_f, in_f = weight_np.shape
    if quant == "f32":
        f.write(weight_np.astype(np.float32).tobytes())
    elif quant in ("q4_0", "q8_0"):
        assert in_f % 32 == 0, f"in_features {in_f} must be %32==0 for {quant}"
        for r in range(out_f):
            row = weight_np[r]
            for b in range(in_f // 32):
                blk = row[b*32:(b+1)*32]
                if quant == "q4_0":
                    f.write(quantize_q4_0_block(blk))
                else:
                    f.write(quantize_q8_0_block(blk))
    else:
        raise ValueError(quant)

def find_tensor(sd, candidates):
    for c in candidates:
        if c in sd:
            return sd[c]
    # fuzzy: endswith
    for k, v in sd.items():
        for c in candidates:
            if k.endswith(c):
                return v
    raise KeyError(f"none of {candidates} in state_dict keys: {list(sd.keys())[:20]}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id or local path")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", choices=["f32","q4_0","q8_0"], default="f32")
    ap.add_argument("--experimental", action="store_true", help="acknowledge that exported HF models are not yet supported correctly")
    args = ap.parse_args()
    if not args.experimental:
        ap.error("HF model inference is not yet supported correctly; see README. Use --experimental only for development.")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import numpy as np
    except ImportError:
        print("Missing deps. Run: pip install torch transformers numpy", file=sys.stderr)
        sys.exit(1)

    print(f"Loading {args.model} ...")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()
    cfg_hf = model.config
    sd = model.state_dict()

    # Infer dims
    n_embd = cfg_hf.hidden_size
    n_layer = cfg_hf.num_hidden_layers
    n_head = cfg_hf.num_attention_heads
    n_kv_head = getattr(cfg_hf, "num_key_value_heads", n_head)
    ffn_dim = getattr(cfg_hf, "intermediate_size", None)
    if ffn_dim is None:
        # Llama: ffn_dim = 4*hidden rounded? fallback to w1 shape
        w1 = find_tensor(sd, ["layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.gate_proj.weight"])
        ffn_dim = w1.shape[0]
    vocab_size = cfg_hf.vocab_size
    head_dim = n_embd // n_head
    rope_theta = getattr(cfg_hf, "rope_theta", 10000.0)
    if isinstance(rope_theta, dict):
        rope_theta = rope_theta.get("default", 10000.0)
    rms_eps = getattr(cfg_hf, "rms_norm_eps", 1e-6)
    tie = getattr(cfg_hf, "tie_word_embeddings", False)

    cfg = {
        "vocab_size": vocab_size,
        "n_embd": n_embd,
        "n_layer": n_layer,
        "n_head": n_head,
        "n_kv_head": n_kv_head,
        "ffn_dim": ffn_dim,
        "head_dim": head_dim,
        "max_seq_len": getattr(cfg_hf, "max_position_embeddings", 4096),
        "rope_theta": float(rope_theta),
        "rms_eps": float(rms_eps),
        "quant": args.quant,
        "tie_embeddings": bool(tie),
        "bos_token_id": tok.bos_token_id if tok.bos_token_id is not None else 1,
        "eos_token_id": tok.eos_token_id if tok.eos_token_id is not None else 2,
        "add_bos": True,
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"Config: {cfg}")

    # Vocab: use tokenizer vocab (token -> id)
    vocab = tok.get_vocab()
    with open(os.path.join(args.out, "vocab.json"), "w") as f:
        json.dump(vocab, f, ensure_ascii=False)
    print(f"Vocab size: {len(vocab)}")

    def to_np(t):
        return t.detach().cpu().numpy().astype(np.float32)

    with open(os.path.join(args.out, "weights.bin"), "wb") as f:
        emb = find_tensor(sd, ["model.embed_tokens.weight", "embed_tokens.weight", "transformer.wte.weight"])
        f.write(to_np(emb).tobytes())
        print("wrote token_embd")
        for l in range(n_layer):
            prefixes = [f"model.layers.{l}.", f"layers.{l}.", f"transformer.h.{l}."]
            def get(suffixes):
                for p in prefixes:
                    for s in suffixes:
                        if p+s in sd:
                            return sd[p+s]
                # fuzzy
                for k,v in sd.items():
                    if f".{l}." in k:
                        for s in suffixes:
                            if k.endswith(s):
                                return v
                raise KeyError(f"layer {l} suffixes {suffixes}")
            attn_norm = get(["input_layernorm.weight", "ln_1.weight"])
            f.write(to_np(attn_norm).tobytes())
            wq = get(["self_attn.q_proj.weight", "attn.q_proj.weight", "attn.c_attn.weight"])
            # Handle fused QKV (GPT-2 style): split
            if wq.shape[0] == n_embd*3 or wq.shape[0] == (n_head+n_kv_head*2)*head_dim:
                # fused: [q;k;v] concatenated
                qd = n_head*head_dim; kvd = n_kv_head*head_dim
                wq_np = to_np(wq)
                wk_np = wq_np[qd:qd+kvd]; wv_np = wq_np[qd+kvd:qd+2*kvd]
                write_linear(f, wq_np[:qd], args.quant)
                write_linear(f, wk_np, args.quant)
                write_linear(f, wv_np, args.quant)
            else:
                wk = get(["self_attn.k_proj.weight", "attn.k_proj.weight"])
                wv = get(["self_attn.v_proj.weight", "attn.v_proj.weight"])
                write_linear(f, to_np(wq), args.quant)
                write_linear(f, to_np(wk), args.quant)
                write_linear(f, to_np(wv), args.quant)
            wo = get(["self_attn.o_proj.weight", "attn.out_proj.weight", "attn.c_proj.weight"])
            write_linear(f, to_np(wo), args.quant)
            ffn_norm = get(["post_attention_layernorm.weight", "ln_2.weight"])
            f.write(to_np(ffn_norm).tobytes())
            w1 = get(["mlp.gate_proj.weight", "mlp.c_fc.weight"])
            w3 = get(["mlp.up_proj.weight"])
            w2 = get(["mlp.down_proj.weight", "mlp.c_proj.weight"])
            # GPT-2 style single c_fc: split gate/up half
            if w3 is None:
                raise KeyError("up_proj not found (GPT-2 style needs special handling)")
            write_linear(f, to_np(w1), args.quant)
            write_linear(f, to_np(w2), args.quant)
            write_linear(f, to_np(w3), args.quant)
            print(f"wrote layer {l+1}/{n_layer}")
        final_norm = find_tensor(sd, ["model.norm.weight", "norm.weight", "ln_f.weight"])
        f.write(to_np(final_norm).tobytes())
        if not tie:
            out = find_tensor(sd, ["lm_head.weight", "model.lm_head.weight"])
            f.write(to_np(out).tobytes())
        print("done")
    print(f"Exported to {args.out} (quant={args.quant})")

if __name__ == "__main__":
    main()
