# CPU LLM Inference Engine — AVX2 C++ Engine
Target: Intel Xeon @ 2.20GHz, 4 vCPU, AVX2 + FMA, 30GB RAM

A complete, from-scratch C++ LLM inference engine optimized for AVX2.
No llama.cpp dependency at runtime — pure C++17 + OpenMP + AVX2 intrinsics.

## What It Does
- Loads a model from `config.json + weights.bin + vocab.json`
- Runs full transformer forward: Embedding → RMSNorm → Q/K/V → RoPE → GQA Attention (KV cache) → SwiGLU MLP → LM Head
- AVX2+FMA kernels for MatVec (FP32 / Q4_0 / Q8_0), RMSNorm, RoPE, Softmax, SwiGLU
- Sampling: greedy / temperature / top-k / top-p
- CLI + interactive REPL + benchmark mode
- Tested: tiny random model generates at 2700+ tok/s (sandbox, 2 threads)

## Run a GGUF model directly (recommended today)

The custom engine currently uses its own exported weight format; it does not yet load `.gguf` natively. For GGUF, the included llama.cpp scripts run the model directly with AVX2/FMA optimizations:

```bash
./scripts/build_llama.sh
./scripts/run_gguf.sh /path/to/model.gguf "Your prompt here" 4
# Interactive chat: omit the prompt argument
./scripts/run_gguf.sh /path/to/model.gguf
```

Start with a 3B Q4_K_M GGUF on this 4-vCPU Xeon; try 3 threads if 4 is slower. For an instruct/chat-tuned model, llama.cpp applies its model chat template automatically in interactive mode.

## Quick Start (custom engine)

```bash
# 1. Build
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j4
cd ..

# 2. Test with bundled tiny model (random weights, just to verify pipeline)
./build/cpu_llm --model examples/tiny_model --prompt "Hello" --max-tokens 20 --temp 0

# 3. Export a real model (needs torch + transformers)
pip install torch transformers numpy
python3 tools/export_model.py --model Qwen/Qwen2.5-3B-Instruct --out ./models/qwen3b-q4_0 --quant q4_0
# or Llama-3.2-3B, TinyLlama, Mistral-7B, etc.

# 4. Run it
./build/cpu_llm --model ./models/qwen3b-q4_0 --prompt "The capital of France is" --max-tokens 128 --temp 0.7
./build/cpu_llm --model ./models/qwen3b-q4_0 --interactive
./build/cpu_llm --model ./models/qwen3b-q4_0 --prompt "Hello" --benchmark
```

## Model Format
```
model_dir/
  config.json   # vocab_size, n_embd, n_layer, n_head, n_kv_head, ffn_dim, head_dim, max_seq_len, rope_theta, rms_eps, quant, tie_embeddings, bos/eos
  weights.bin   # token_embd, per-layer [attn_norm, wq, wk, wv, wo, ffn_norm, w1, w2, w3], final_norm, output
  vocab.json    # {"token": id, ...} HF style
```
- `quant: "f32"` — all weights FP32 (large, for testing)
- `quant: "q4_0"` — projections in Q4_0 blocks (32 weights/block, FP32 scale), embd/norms FP32. **Recommended for your CPU.**
- `quant: "q8_0"` — projections in Q8_0 blocks. Slower than Q4 on AVX2-only (no VNNI), use Q4.

Export script handles Llama / Qwen2 / Mistral / Phi weight naming.

## Project Structure
```
include/
  config.h, model.h, tokenizer.h, sampler.h, engine.h, avx2_kernels.h
src/
  avx2_kernels.cpp  # AVX2+FMA: matvec_f32/q4_0/q8_0, rms_norm, rope, swiglu, softmax, dot, attention
  model.cpp         # weight loading + transformer forward (one token)
  tokenizer.cpp     # HF vocab.json loader, greedy longest-match encode, decode
  sampler.cpp       # greedy/temp/top-k/top-p
  engine.cpp        # KV cache, prefill, generate loop
  main.cpp          # CLI
  benchmark.cpp     # kernel micro-benchmark
tools/
  export_model.py   # HF -> engine format (f32/q4_0/q8_0)
  generate_tiny.py  # tiny random model for testing
examples/
  tiny_model/       # bundled test model (random weights)
scripts/
  build_llama.sh    # optional: build llama.cpp for comparison
  check_bandwidth.sh
```

## Tuning for Your 4-Core Xeon
- Threads: OpenMP uses all cores. Try `OMP_NUM_THREADS=4` vs `3` — on hypervisor VMs, 3 sometimes wins.
- Model choice: **3B Q4_K_M/Q4_0** for 15-25 tok/s, **8B Q4** for 6-10 tok/s. Avoid 13B+ on 4 cores.
- Context: 4096 is safe. KV cache for 8B @ 4k ≈ 1.2GB, @ 8k ≈ 2.5GB.
- Build flags already set: `-O3 -march=native -mfma -mavx2 -mbmi2 -mf16c`

## Roadmap / Next Optimizations
1. [x] FP32 + Q4_0/Q8_0 MatVec with AVX2 FMA
2. [x] KV cache + GQA + RoPE + SwiGLU + sampler
3. [ ] Flash-style tiled attention (avoid materializing scores)
4. [ ] Fast exp approximation for SwiGLU/softmax (Sleef)
5. [ ] Speculative decoding with 0.5B draft model
6. [ ] GGUF loader (load .gguf directly, no export step)
7. [ ] Continuous batching / paged KV cache

## Notes
- Decode is memory-bandwidth bound: `tok/s ≈ Bandwidth / Model Size`. AVX2+FMA ensures you actually hit that bandwidth.
- No AVX512/VNNI on your CPU — Q4 dequant to FP32 + FMA is the fastest path.
- Prefill is compute-bound and will be slower on 2.2GHz — keep prompts short.
