# CPU inference engine (experimental)

A standalone C++17 transformer inference prototype targeting AVX2/FMA CPUs,
including Kaggle CPU instances. It does not use or require llama.cpp. The C++
runtime uses the standard library and optionally OpenMP; Python dependencies are
only used by the experimental model conversion tools.

**Current status:** the bundled random tiny model exercises the inference pipeline,
but this is not yet a usable engine for pretrained Hugging Face models or GGUF.
In particular, the tokenizer is a greedy approximation, not the model's actual
BPE/SentencePiece tokenizer; RoPE layout, projection biases, model-specific
configuration and chat templates are not generally supported. The export script
is retained for development only and requires `--experimental`; its output must
not be assumed to produce correct answers. GGUF cannot be loaded. There are no
credible real-model token/s measurements yet.

## Build and test on Kaggle CPU

In a Kaggle notebook with a C++ compiler and CMake installed:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
OMP_NUM_THREADS=4 ./build/cpu_llm --model examples/tiny_model --prompt "Hello" --max-tokens 20 --temp 0
```

The executable requires an x86 CPU with AVX2 and FMA. `-march=native` targets
the CPU used for the build; rebuild on the Kaggle machine rather than copying a
binary built elsewhere. `OMP_NUM_THREADS=3` or `4` are useful starting points,
but Kaggle hardware varies. The tiny model has random weights and cannot produce
meaningful text. The CLI's displayed tokens/s includes prompt processing and
printing, so it is not a decode-only benchmark.

## Current implementation

- Decoder transformer with RMSNorm, RoPE, grouped-query attention, KV cache and SwiGLU.
- AVX2 FP32, Q4 and Q8 matrix-vector kernels; OpenMP parallelizes matrix rows.
- Sampling with greedy, temperature, top-k and top-p.
- Custom `config.json`, `weights.bin`, `vocab.json` format; this project's Q4/Q8
  block layouts are custom and are not GGUF-compatible.
- FP32 embeddings, output head and KV cache. Cache memory in bytes is
  `2 * layers * context * kv_heads * head_dim * 4`, excluding model weights and
  scratch buffers. Large advertised context lengths can exhaust a 30 GB machine.

## Path to real-model inference

1. Choose one specific pretrained model architecture and tokenizer, and implement
   its exact tokenizer, RoPE convention, biases, special tokens and chat template.
2. Compare tokenization and per-token logits against a trusted reference at multiple
   positions, including quantized weights; test real generation end-to-end.
3. Add memory-efficient conversion/loading and configurable context length for
   30 GB hosts, then benchmark prefill and decode separately on Kaggle.
4. Profile real models before optimizing further (quantized output head, fewer
   OpenMP synchronizations, batched prefill and more efficient attention/cache).

Speed depends on model size, memory bandwidth, context and actual Kaggle hardware;
no specific throughput is guaranteed.
