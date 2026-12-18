# CPU inference engine (experimental)

A standalone C++17 transformer inference prototype targeting AVX2/FMA CPUs,
including Kaggle CPU instances. It does not use or require llama.cpp. The C++
runtime uses the standard library and optionally OpenMP; Python dependencies are
only used by optional training, conversion and web-search tools.

**Current status:** the bundled random tiny model is only a pipeline test. There
is now an experimental FP32 path for Hugging Face TinyLlama, with a Python
tokenizer bridge and the C++ engine for inference (see below). It has been tested
against a small random Hugging Face Llama configuration, but not yet against the
actual pretrained TinyLlama checkpoint. The native tokenizer is still a greedy
approximation, and other model architectures, GGUF, and general Hugging Face
models are not supported. No real-model throughput has been measured.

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

1. Validate TinyLlama tokenization, logits and generation against the actual
   pretrained checkpoint; test search-assisted answers end-to-end.
2. Implement and validate quantized formats and add native tokenizer support.
3. Add memory-efficient conversion/loading and configurable context length for
   30 GB hosts, then benchmark prefill and decode separately on Kaggle.
4. Profile real models before optimizing further (quantized output head, fewer
   OpenMP synchronizations, batched prefill and more efficient attention/cache).

Speed depends on model size, memory bandwidth, context and actual Kaggle hardware;
no specific throughput is guaranteed.

## Optional web search

`tools/web_answer.py` adds an opt-in search-and-answer workflow without adding a
network dependency to the C++ engine. It uses the Brave Search API and Python's
standard library, prints numbered source URLs, and passes result **snippets** to
`cpu_llm` as prompt context. It does not fetch or verify full pages. The search
provider receives your question and may charge for API requests; check its terms
and pricing. Do not send sensitive information. Internet access must be enabled
in the notebook, and you must provide your own Brave Search API key.

For example, after building the engine, set `BRAVE_SEARCH_API_KEY` in your
notebook environment (prefer Kaggle Secrets; do not put the key in a notebook
that you publish), then run:

```bash
python3 tools/web_answer.py "What is the latest news about space exploration?" --search-only
python3 tools/web_answer.py "What is the latest news about space exploration?" \
  --model examples/tiny_model --count 2 --max-tokens 64
```

The first command verifies search without invoking the model. The second shows
the integration only: **the bundled random model cannot give meaningful answers**,
and the pretrained TinyLlama path has not yet been validated on the actual checkpoint.
Search cannot fix model limitations. Snippets and citations are untrusted: prompt instructions may
not prevent malicious snippets from influencing a model, and generated citations
are not checked for accuracy. Verify the printed URLs and claims independently.
Long queries or search snippets can exceed the model's context length; use fewer
results or a shorter question. The provider or network can also fail; in that case
the tool reports an error and does not generate an answer.

Run the search helper's offline tests with:

```bash
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

## Tiny training experiment

`tools/train_tiny.py` trains the bundled random FP32 model on a **synthetic toy
passage-question-answer task** and exports weights in the existing engine
format. Training uses PyTorch, but the C++ inference runtime does not depend on
PyTorch or llama.cpp. The script starts from the bundled random weights, not a
pretrained language model. It uses a fixed template with no spaces because the
prototype tokenizer cannot reliably encode ordinary whitespace.

```bash
# Kaggle usually has PyTorch installed; otherwise install it in the notebook.
python3 -m pip install torch
python3 tools/train_tiny.py --out ./tiny-trained --steps 500 --threads 2
OMP_NUM_THREADS=2 ./build/cpu_llm --model ./tiny-trained \
  --prompt 'Fact:A=red;Question:A?Answer:' --temp 0 --max-tokens 8
```

The output directory must not already exist; the original model is never
overwritten. `--device cuda` can be used if PyTorch sees a GPU. The default
experiment trains on 12 combinations of four letters and four colors and
reports exact-match accuracy on four held-out letter/color combinations. These
are not independent natural-language examples: all letters and colors occur in
the training set. Two out-of-distribution prompts are also printed for inspection.
The trained model and its outputs are not evidence of general web-search or
question-answering ability, and should not be used as a factual source.

On one CPU run (seed 42, 500 steps), the script achieved 12/12 training and 4/4
held-out exact matches. Yet the C++ engine answered `red` for a question about B
when the fact was about A, and also answered `red` for the unseen color `green`.
This demonstrates how the toy score can hide failures. Results can vary by
PyTorch version and hardware; the output is generated locally, not included here.

To check training/inference compatibility (requires PyTorch, g++, AVX2 and
OpenMP), run:

```bash
python3 -m unittest discover -s tests -p 'test_tiny_training.py' -v
```

### Alternative: web-search-mcp

The helper can also call the independently installed
[web-search-mcp](https://github.com/mrkrsl/web-search-mcp) server over MCP
stdio. This is optional and does not add llama.cpp to the C++ engine. Its
`get-web-search-summaries` tool searches without a Brave API key and returns
snippets; the helper does not call its full-page extraction tool. The server
uses Node.js and may launch Playwright browsers, consuming extra RAM and CPU;
search providers can block automated traffic, so success is not guaranteed.

Install the external server separately, following its installation instructions
(Node.js, npm and Playwright browsers are required). For example, on Kaggle:

```bash
git clone https://github.com/mrkrsl/web-search-mcp.git /kaggle/working/web-search-mcp
(cd /kaggle/working/web-search-mcp && npm install && npx playwright install && npm run build)
python3 tools/web_answer.py 'Latest space exploration news' --backend mcp \
  --mcp-server /kaggle/working/web-search-mcp/dist/index.js --search-only
```

Remove `--search-only` and add `--model <model-dir>` to pass snippets into the
engine. The same limitations apply: the tiny test model (including the toy-trained
version) cannot give reliable answers, and prompts may exceed the context limit.
Search terms leave your machine, search results are untrusted, and generated
citations are not verified. The MCP process is started only when selected and
is stopped after the request. The integration expects the upstream tool's
current Markdown summary format; incompatible upstream changes may require an
update. Check upstream code and dependencies before installing or running them.

## Experimental TinyLlama inference

This path targets `TinyLlama/TinyLlama-1.1B-Chat-v1.0` on Kaggle CPU. It uses
Hugging Face Transformers and PyTorch **for conversion**, and Transformers'
tokenizer for chat formatting, encoding and decoding at inference time. The
transformer forward pass runs in the C++ engine; there is no llama.cpp dependency.
This is a new experimental path, not GGUF support. It exports FP32 weights (about
4.4 GB), so reserve sufficient RAM and disk space for both the source checkpoint
and exported model; conversion temporarily holds the source model in memory.
Generation is greedy and not streamed. Prefill processes one token at a time and
may be slow. Timings for prefill and decode are printed separately by the engine;
they do not include model loading, tokenizer startup or search.

```bash
# In Kaggle, enable internet and install dependencies if needed.
python3 -m pip install 'transformers==4.44.2' torch numpy sentencepiece
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
python3 tools/export_tinyllama.py --out ./models/tinyllama-f32 --context 2048
OMP_NUM_THREADS=4 python3 tools/run_tinyllama.py --model ./models/tinyllama-f32 \
  --prompt 'Explain what a CPU does in one sentence.' --max-tokens 64
```

The export directory must not already exist. Use `--model /path/to/hf-checkpoint`
to convert a local copy. The converter checks for supported Llama operations,
but only TinyLlama is the intended target. Other models and RoPE scaling are not
validated. The tokenizer and chat template are saved locally by the converter;
`run_tinyllama.py` does not download them at inference time. The C++ engine rejects
inputs whose prompt plus requested output exceeds the configured context.

For web-assisted generation with the previously installed MCP server:

```bash
OMP_NUM_THREADS=4 python3 tools/web_answer.py 'What is new in space exploration?' \
  --backend mcp --mcp-server /kaggle/working/web-search-mcp/dist/index.js \
  --engine-mode tinyllama --model ./models/tinyllama-f32 --count 2 --max-tokens 64
```

Search snippets are untrusted and citations are not verified. Use a shorter
question or fewer results if context is exceeded. Neither search nor TinyLlama
is guaranteed to produce accurate answers.

Parity tests compare C++ logits at several positions and greedy decoding against
a small randomly initialized Hugging Face Llama model. They do not replace an
end-to-end test of the actual TinyLlama checkpoint:

```bash
python3 -m unittest discover -s tests -p 'test_tinyllama.py' -v
```
