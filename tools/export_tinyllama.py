#!/usr/bin/env python3
"""Export an unmodified Hugging Face LlamaForCausalLM to the engine's FP32 format.

Designed for TinyLlama-1.1B-Chat-v1.0, not arbitrary architectures or GGUF.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile


def export_weights(model, output, context=None):
    import torch
    cfg = model.config
    if cfg.model_type != 'llama':
        raise ValueError('Only Hugging Face Llama models are supported')
    if getattr(cfg, 'rope_scaling', None) or getattr(cfg, 'attention_bias', False) or getattr(cfg, 'mlp_bias', False):
        raise ValueError('RoPE scaling and attention/MLP biases are not supported')
    if getattr(cfg, 'hidden_act', None) != 'silu':
        raise ValueError('Only SiLU gated MLP is supported')
    hidden, heads = cfg.hidden_size, cfg.num_attention_heads
    kv_heads = cfg.num_key_value_heads
    head_dim = hidden // heads
    if (hidden % heads or heads % kv_heads or head_dim % 2 or
        getattr(cfg, 'head_dim', head_dim) != head_dim or not math.isfinite(cfg.rope_theta) or cfg.rope_theta <= 0):
        raise ValueError('Unsupported head dimensions or RoPE configuration')
    if not isinstance(cfg.eos_token_id, int) or not 0 <= cfg.eos_token_id < cfg.vocab_size:
        raise ValueError('Expected a single valid EOS token')
    max_context = cfg.max_position_embeddings
    if context is None:
        context = min(max_context, 2048)
    if context < 1 or context > max_context:
        raise ValueError('Context must be within the model maximum')
    config = {'vocab_size': cfg.vocab_size, 'n_embd': hidden,
              'n_layer': cfg.num_hidden_layers, 'n_head': heads, 'n_kv_head': kv_heads,
              'ffn_dim': cfg.intermediate_size, 'head_dim': head_dim,
              'max_seq_len': context, 'rope_theta': cfg.rope_theta, 'rms_eps': cfg.rms_norm_eps,
              'quant': 'f32', 'tie_embeddings': False, 'bos_token_id': cfg.bos_token_id or 0,
              'eos_token_id': cfg.eos_token_id, 'add_bos': False}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')

    # HF Llama rotates paired coordinates in two halves. The engine uses
    # adjacent pairs, so interleave q/k projection rows within each head.
    def interleave(weight, nheads):
        return weight.detach().reshape(nheads, 2, head_dim // 2, hidden).transpose(1, 2).reshape(nheads * head_dim, hidden)

    def write(f, tensor):
        array = tensor.detach().to(device='cpu', dtype=torch.float32).contiguous().numpy()
        f.write(array.astype('<f4', copy=False).tobytes())

    with (output / 'weights.bin').open('wb') as f:
        write(f, model.model.embed_tokens.weight)
        for i, layer in enumerate(model.model.layers):
            write(f, layer.input_layernorm.weight)
            write(f, interleave(layer.self_attn.q_proj.weight, heads))
            write(f, interleave(layer.self_attn.k_proj.weight, kv_heads))
            for tensor in (layer.self_attn.v_proj.weight, layer.self_attn.o_proj.weight,
                           layer.post_attention_layernorm.weight, layer.mlp.gate_proj.weight,
                           layer.mlp.down_proj.weight, layer.mlp.up_proj.weight):
                write(f, tensor)
            print(f'exported layer {i+1}/{cfg.num_hidden_layers}', flush=True)
        write(f, model.model.norm.weight)
        write(f, model.lm_head.weight)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='TinyLlama/TinyLlama-1.1B-Chat-v1.0', help='HF ID or local model directory')
    parser.add_argument('--out', required=True, help='New output directory')
    parser.add_argument('--context', type=int, default=2048, help='Maximum context allocated by C++ engine')
    args = parser.parse_args()
    out = Path(args.out).resolve()
    if out.exists():
        parser.error('--out must not already exist')
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f'Loading {args.model} (this can require several GB of RAM)...', flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
        model.eval()
        if tokenizer.eos_token_id != model.config.eos_token_id:
            raise ValueError('Tokenizer and model EOS token IDs do not match')
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.tinyllama-export-', dir=out.parent) as tmp:
            work = Path(tmp) / 'model'
            export_weights(model, work, args.context)
            tokenizer.save_pretrained(work / 'tokenizer')
            work.rename(out)
        print(f'Exported to {out}')
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        print(f'Export failed: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
