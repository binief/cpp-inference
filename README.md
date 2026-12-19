# CPU inference engine (experimental)

A standalone C++17 transformer inference prototype targeting AVX2/FMA CPUs,
including Kaggle CPU instances. The prototype's custom C++ runtime uses the
standard library and optionally OpenMP; it does not use or require llama.cpp.
Python dependencies are only used by optional training, conversion and
web-search tools. A separate, optional Qwen3 + llama.cpp CPU experiment is
scaffolded in [`experiments/qwen3_cpu/`](experiments/qwen3_cpu/README.md); it does
not replace or validate the custom engine.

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

`tools/web_answer.py` adds a search-and-answer workflow without adding a
network dependency to the C++ engine. Its default `mcp` backend uses Playwright
MCP to search DuckDuckGo's HTML page, extracts candidate links in the browser,
and uses Fetch MCP to retrieve those known URLs. The retrieved page excerpts—
not the search-page snippets—are numbered, printed, and passed to `cpu_llm` as
untrusted prompt context. If search or retrieval fails, the helper does not
generate a model-only answer.

The alternative `--backend free-search` runs the keyless `free-search-mcp`
server through `uvx free-search-mcp`; it calls the server's sandboxed
`web.research` API to search and read top pages, without Chromium or a search
API key. If research is unavailable, it can use Free Search's own search
summaries instead. Install `uv` (which provides `uvx`), or set
`MCP_FREE_SEARCH_COMMAND` / `--free-search-command` to another compatible MCP
stdio command. The default `mcp` backend still needs Node.js 20+, npm/npx, a
Playwright Chromium browser and its Linux runtime libraries, and `uvx` with
Python 3.10+ for Fetch; `start.sh` provisions/checks the browser and system
libraries for that workflow. Search queries leave your machine and pages are
retrieved from their websites; do not send sensitive information.
`MCP_SEARCH_URL` can change the browser-search page (the query is added as its
`q` parameter). To use Brave snippets instead, pass `--backend brave` and set
`BRAVE_SEARCH_API_KEY` using a secret manager. The previous `web-search-mcp`
backend remains available as `--backend legacy-mcp`.

```bash
# Exercise the Free Search alternative without invoking the model.
python3 tools/web_answer.py "What is the latest news about space exploration?" \
  --backend free-search --search-only
# The default browser-based Playwright+Fetch backend.
python3 tools/web_answer.py "What is the latest news about space exploration?" --search-only
# Search and pass excerpts to the local inference engine.
python3 tools/web_answer.py "What is the latest news about space exploration?" \
  --model examples/tiny_model --count 2 --max-tokens 64
```

The first command tests Free Search without invoking the model; the second
checks the default Playwright+Fetch workflow. The third shows the inference
handoff only: **the bundled random model cannot give meaningful answers**, and
the pretrained TinyLlama path has not yet been validated on the actual
checkpoint. Search cannot fix model limitations.
Retrieved excerpts and citations are untrusted: instructions in a page may
influence a model, and generated citations are not checked for accuracy. Verify
the printed URLs and claims independently. Long pages, queries, or excerpts can
exceed the model's context length; use fewer results or a shorter question. A
provider, browser, site, robots policy, or network can fail; in that case the
tool reports an error and does not generate an answer.

### Live search in the AnythingLLM-compatible API

The OpenAI-compatible endpoint searches **before every reply** by default. Its
`mcp` backend uses Playwright MCP's browser tools to search, extracts candidate
links, then calls Fetch MCP on those URLs and passes retrieved page excerpts
into the model prompt. Select `WEB_SEARCH_BACKEND=free-search` to use
`free-search-mcp` instead; this calls its `exec` tool to run `web.research`
(search plus top-page retrieval), with a search-snippet fallback when research
cannot provide page text. The system prompt asks the model to use only these
current excerpts, and the response includes numbered excerpts and source links.
If the selected provider cannot return usable evidence, the endpoint returns
HTTP 503 instead of silently answering from model memory. Search excerpts are
shortened and lower-ranked results dropped when needed to fit the remaining
context. If the conversation and requested `max_tokens` still leave no room for
a short excerpt, the API returns `context_length_exceeded`; shorten the chat
history or lower `max_tokens`. Verify important details at the linked pages; the
model can misread excerpts and generated citations are not independently
verified.

By default, `start.sh` uses the supplied stdio servers:

```json
{
  "mcpServers": {
    "playwright": {
      "command": "npx",
      "args": ["--yes", "@playwright/mcp@latest", "--headless", "--no-sandbox"]
    },
    "fetch": {
      "command": "uvx",
      "args": ["mcp-server-fetch"]
    }
  }
}
```

The default search page is DuckDuckGo HTML (`MCP_SEARCH_URL` can override the
page; the workflow appends a `q` query parameter). Playwright MCP `@latest`
requires Node.js 20+ and npm/npx 8+. On first setup, `start.sh` invokes the
Playwright CLI to install Chromium's Linux system dependencies and browser;
this requires internet access and apt/root access for system packages. The
Playwright cache lives under `build/` for the dependency marker and in the
normal Playwright browser cache. The Fetch command requires `uvx` (install
`uv`); the Python runtime selected by `uvx` must be Python 3.10 or newer. It
installs/runs `mcp-server-fetch` on demand. There is no Brave API key
requirement. Later starts check the Chromium browser revision, and each search
starts the two MCP stdio processes as needed.

To use Free Search instead of the default browser workflow, run
`WEB_SEARCH_BACKEND=free-search ./start.sh`. This skips Playwright/Chromium
setup and launches `uvx free-search-mcp` on demand. Install `uv` so `uvx` is
available, or override the server command with `MCP_FREE_SEARCH_COMMAND`.

`MCP_PLAYWRIGHT_COMMAND` and `MCP_FETCH_COMMAND` can override the two stdio
commands. Set `MCP_SEARCH_URL` to use another search page with a `q` parameter.
Search terms leave the notebook and the selected result pages are fetched from
their websites; do not include sensitive information. If you prefer Brave
Search, set `WEB_SEARCH_BACKEND=brave` and provide `BRAVE_SEARCH_API_KEY` through
Kaggle Secrets (never commit or share the key); Brave contributes snippets, not
fetched page content. `BRAVE_SEARCH_COUNTRY` filters Brave results (default
`IN`). `WEB_SEARCH_COUNT` controls the result count (1–5, default 3).
`WEB_SEARCH_BACKEND=off` disables grounding and permits ungrounded model-only
answers; it is not recommended for current facts. The previous pinned
`web-search-mcp` integration is retained as `WEB_SEARCH_BACKEND=legacy-mcp`;
that option uses `MCP_SERVER_PATH`/`MCP_INSTALL_DIR` and requires Node.js 18+.
No backend silently falls back to model memory when live search fails.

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

### MCP providers for the standalone search helper

The default `mcp` backend uses Playwright+Fetch; no pre-existing
`web-search-mcp` checkout is needed:

```bash
python3 tools/web_answer.py 'Latest space exploration news' --search-only
```

To try the Free Search alternative, install `uv` and run:

```bash
python3 tools/web_answer.py 'Latest space exploration news' \
  --backend free-search --search-only
```

This starts `uvx free-search-mcp` over MCP stdio and calls its `exec` tool to
run the `web.research` API. The returned page text is preferred as evidence;
if research cannot provide usable page text, the helper can use Free Search's
own search-result excerpts. Override the command with `MCP_FREE_SEARCH_COMMAND`
or `--free-search-command` if using a local binary or another compatible MCP
stdio launcher. Search terms leave your machine, and retrieved content and
citations are untrusted; check important claims at the source URLs. The MCP
process is started for each search and shut down afterward.

Search pages can block automated traffic and individual sites can block
fetching or disallow automated access, so results are not guaranteed. To keep
using the previous dedicated server, select `--backend legacy-mcp` and pass
`--mcp-server ./build/web-search-mcp/dist/index.js`.

## Experimental TinyLlama inference

This path targets `TinyLlama/TinyLlama-1.1B-Chat-v1.0` on Kaggle CPU. It uses
Hugging Face Transformers and PyTorch **for conversion**, and Transformers'
tokenizer for chat formatting, encoding and decoding at inference time. The
transformer forward pass runs in the C++ engine; there is no llama.cpp dependency.
This is a new experimental path, not GGUF support. It exports FP32 weights (about
4.4 GB), so reserve sufficient RAM and disk space for both the source checkpoint
and exported model; conversion temporarily holds the source model in memory.
Generation is greedy. The OpenAI-compatible endpoint supports server-sent event
(SSE) streaming when requested; prefill still processes one token at a time and
may be slow before the first generated text arrives. Timings for prefill and
decode are printed separately by the engine; they do not include model loading,
tokenizer startup or search.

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

For web-assisted generation on Kaggle, use the Playwright+Fetch MCP defaults
(after enabling notebook internet and installing Node.js 20+, `uvx`, Chromium,
and its Linux libraries):

```bash
OMP_NUM_THREADS=4 python3 tools/web_answer.py 'What is new in space exploration?' \
  --backend mcp --engine-mode tinyllama --model ./models/tinyllama-f32 \
  --count 2 --max-tokens 64
```

Fetched excerpts are untrusted and citations are not verified. Use a shorter
question or fewer results if context is exceeded. Kaggle network policy,
robots.txt, search-engine challenges, browser dependencies, and target sites
can prevent a search or fetch; this live Kaggle workflow has not been verified.
Neither search nor TinyLlama is guaranteed to produce accurate answers.

Parity tests compare C++ logits at several positions and greedy decoding against
a small randomly initialized Hugging Face Llama model. They do not replace an
end-to-end test of the actual TinyLlama checkpoint:

```bash
python3 -m unittest discover -s tests -p 'test_tinyllama.py' -v
```

## One-command OpenAI-compatible endpoint

For the default MCP backend, use a **Linux x86-64 CPU with AVX2 and FMA**,
Python 3 with `venv`/pip, g++ (with OpenMP), Node.js 20+, npm/npx 8+, `uvx`
using Python 3.10+, internet access, and adequate RAM/disk. Alternatively,
`WEB_SEARCH_BACKEND=free-search` avoids Node.js/npm/Chromium but still needs
`uvx`; `WEB_SEARCH_BACKEND=brave` avoids both the Node and uvx requirements:

```bash
git clone https://github.com/binief/cpp-inference.git
cd cpp-inference
./start.sh
```

The script creates a local virtual environment, installs missing Python
packages, builds the C++ worker, downloads and exports TinyLlama on the first
run, then serves `http://127.0.0.1:8000/v1`. Later runs reuse the export. The
first run may take a long time and downloads several GB; plan for the source
checkpoint, approximately 4.4 GB of FP32 exported weights, Python dependencies,
and additional working RAM. Kaggle internet must be enabled. This path remains
experimental: the actual TinyLlama checkpoint has not yet been verified here.
The supported platform is not literally every environment (e.g. ARM, Windows,
and machines without AVX2/FMA are not supported).

In another terminal, or another notebook cell if the server was launched as a
background subprocess, test it with:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"tinyllama","messages":[{"role":"user","content":"Hello!"}],"max_tokens":64,"temperature":0}'
```

Request an OpenAI-compatible SSE response with `stream: true` (use `curl -N` to
disable curl's output buffering):

```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"tinyllama","messages":[{"role":"user","content":"Hello!"}],"max_tokens":64,"stream":true,"stream_options":{"include_usage":true}}'
```

The server sends `chat.completion.chunk` events and ends with `data: [DONE]`.
Text deltas are decoded incrementally; unstable trailing Unicode bytes are held
until they decode cleanly. The first generated text still waits for prompt
prefill, which may take time on CPU.

For a Kaggle notebook where you want to keep using other cells, launch the script
with `subprocess.Popen(["./start.sh"])` from the repository directory and stop
that process when finished. The endpoint is local to the notebook; accessing it
from outside requires networking provided and secured by the environment.

### Endpoint behavior and security

- Implements `GET /v1/models`, `GET /health`, and `POST /v1/chat/completions`
  for the model ID `tinyllama` with text-only `system`, `user`, and `assistant`
  messages. Requests can use ordinary JSON responses or SSE (`"stream": true`);
  optional `stream_options: {"include_usage": true}` adds a final usage chunk.
  By default, every request first performs live web search and includes numbered
  source links in the answer; configure a search provider as described above.
  The model stays loaded and requests are processed one at a time.
- Only greedy decoding (`temperature: 0`, `top_p: 1`, `n: 1`) is supported;
  omitted temperature defaults to greedy. Tools, images, and other unsupported
  parameters return an error rather than being silently ignored.
- Default maximum output is 256 tokens, with the prompt and requested output
  together limited by the exported context window. Live-search excerpts are
  shortened and lower-ranked sources dropped as needed; if even one short
  excerpt cannot fit, shorten the conversation or reduce `max_tokens`.
  TinyLlama quality and speed are not guaranteed, and the previous random-model
  tests aren't a validation of the actual checkpoint.
- The server binds to localhost by default and has **no API key** unless
  `OPENAI_API_KEY` is set. To allow access from another host, set `HOST=0.0.0.0`
  and a strong `OPENAI_API_KEY`; clients must then send `Authorization: Bearer
  <key>`. This simple server has no TLS, rate limiting, or production hardening;
  use a trusted network or a secured reverse proxy, and don't expose it publicly
  as-is. Kaggle may restrict inbound access regardless of bind address.
- Optional environment settings: `PORT` (default 8000), `HOST`, `MODEL_DIR`,
  `MODEL_SOURCE`, `MODEL_CONTEXT` (first export only), `MAX_OUTPUT_TOKENS`,
  `OMP_NUM_THREADS`, `PYTHON_BIN`, `VENV_DIR`, and `BUILD_JOBS`. Search settings:
  `WEB_SEARCH_BACKEND` (`mcp` by default, or `free-search`/`legacy-mcp`/`brave`/`off`),
  `WEB_SEARCH_COUNT` (1–5, default 3), `MCP_FREE_SEARCH_COMMAND`
  (default `uvx free-search-mcp`), `MCP_PLAYWRIGHT_COMMAND`, `MCP_FETCH_COMMAND`,
  and `MCP_SEARCH_URL` (default DuckDuckGo HTML). The legacy backend also uses
  `MCP_SERVER_PATH` and `MCP_INSTALL_DIR`; Playwright setup uses
  `PLAYWRIGHT_INSTALL_DIR` for its Linux-dependency marker. Brave settings
  are `BRAVE_SEARCH_API_KEY` and `BRAVE_SEARCH_COUNTRY` (default `IN`). For
  example, `PORT=8080 OMP_NUM_THREADS=3 ./start.sh`. Changing `MODEL_CONTEXT`
  does not modify an existing export; choose a new `MODEL_DIR` to re-export.

Run the offline server tests with:

```bash
python3 -m unittest discover -s tests -p 'test_openai_server.py' -v
```

They use a tiny random fixture and do not download or validate the real
pretrained checkpoint.

### Kaggle Python startup warning

Some Kaggle images have a `sitecustomize` hook that imports `wrapt`. If it is
missing, Python may print `Error in sitecustomize: No module named 'wrapt'`.
That message is often non-fatal, but the startup script now checks for and
installs `wrapt` before installing the other dependencies. The first pip command
may still print the warning before the package is installed. If installation
fails, check the **full pip output** and confirm that Kaggle internet is enabled;
rerun `./start.sh` after resolving the error. An existing `.venv` is reused.


### Python without ensurepip

Some Kaggle images ship Python without `ensurepip`. Startup creates new virtual
environments without pip, then uses a visible base `pip` (or `pip3` supporting
`--python`) to install pip into the virtual environment if needed. It also
checks an existing environment left by an earlier failed start. This requires
internet access if pip is not already available in the environment. If neither
`ensurepip` nor a working base pip is available, install a Python/pip package
provided by your environment, or select another Python using `PYTHON_BIN`.

Python 3.13 uses Transformers 4.49 and NumPy 2 because the older pinned versions
lack Python 3.13 wheels. Python 3.13/Kaggle has not yet been tested end to end.
If changing Python versions, use a fresh `VENV_DIR` to avoid reusing an existing
virtual environment tied to the previous interpreter. In a notebook, check
`sys.executable` to find the notebook's Python, which may differ from
`/usr/bin/python3`.
