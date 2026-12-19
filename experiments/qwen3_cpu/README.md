# Qwen3-4B CPU experiment

This is an **optional, separate** Qwen3 runtime path. It uses upstream
[`llama.cpp`](https://github.com/ggml-org/llama.cpp) and a GGUF file; it does
not use or modify this repository's experimental custom C++ engine. The custom
exporter in `tools/export_tinyllama.py` cannot load Qwen3.

## Chosen starting point

- **Model:** Qwen3-4B-Instruct-2507, a non-thinking 4B instruct model with a
  native 262,144-token context.
- **Weights:** third-party `bartowski` Q5_K_M GGUF conversion
  (`Qwen_Qwen3-4B-Instruct-2507-Q5_K_M.gguf`, about 2.9 GB).
- **Runtime:** the prebuilt upstream Linux x86_64 CPU archive for llama.cpp
  release `b13435`; no compiler or local CMake build is needed. Override
  `LLAMA_CPP_REF` to select another compatible build-number release that
  provides the same `llama-<ref>-bin-ubuntu-x64.tar.gz` asset.
- **Window:** 65,536 total tokens by default. This budget includes the system
  prompt, chat-template tokens, conversation, user input, and generated output.
  For a 65,536-token input **plus** up to an 8,192-token response, use
  `CTX_SIZE=73728` and send `max_tokens: 8192`.

The FP16 K/V cache is approximately 9 GiB at a 65,536-token context and
10.1 GiB at 73,728 tokens (`36 layers × 8 KV heads × 128 dimensions × K/V × 2
bytes × context`). The Q5_K_M model file is about 2.9 GB; runtime buffers and
the operating system need additional memory. This looks plausible if the
reported 30 GB is **system RAM**, but the earlier hardware description said
“30GB VRAM” while also saying there is no VRAM access. Confirm which memory is
available before treating the fit estimate as established. A 65K prefill and
inference latency on a two-core Kaggle CPU have not been benchmarked and may be
very slow.

Qwen3-4B-Instruct-2507 supports this window natively, so this launcher does not
apply YaRN or another RoPE extension. Do not routinely send a 65K prompt just
because the model can accept one: use retrieval for large collections and pass
only relevant evidence; reserve full-context prompts for tasks that need them.
Long-context capacity is not a guarantee of answer quality. Evaluate with a
held-out set relevant to your tasks, including correctness, grounding, output
format, and latency.

## Kaggle / Linux setup

Run these commands from the repository root (the model and build artifacts stay
under the ignored `models/` and `build/` directories):

```bash
bash experiments/qwen3_cpu/install_llama_cpp.sh
python3 -m pip install -U huggingface_hub
python3 experiments/qwen3_cpu/download_model.py
bash experiments/qwen3_cpu/serve.sh
```

The installer downloads the upstream prebuilt Ubuntu x86_64 CPU archive for
`b13435` and verifies its SHA-256 before extraction. That release's CPU build
uses runtime CPU variants, so it can select supported instructions such as
AVX2 without compiling specifically for this host. It needs `curl`, `tar`,
`find`, `sha256sum`, and a compatible Linux runtime, but not CMake or a compiler.
For another build-number release, set `LLAMA_CPP_REF` and provide that archive's
64-character `LLAMA_CPP_SHA256`. The model download is about 2.9 GB and needs
Hugging Face/network access in the Kaggle environment. No model weights or
llama.cpp binaries are included in this repository.

The server binds to `127.0.0.1` by default. In a trusted environment where a
separate client must reach it, set `HOST=0.0.0.0`; do not expose an unauthenticated
server to an untrusted network. `PORT`, `THREADS`, `THREADS_BATCH`, `BATCH_SIZE`,
`UBATCH_SIZE`, and `LLAMA_SERVER_BIN` can also be overridden.

To check that the model loads and the API responds, keep the server running and
use another notebook cell or terminal:

```bash
python3 experiments/qwen3_cpu/smoke_test.py
```

The smoke test is deliberately a short request; it does **not** prove that a
65,536-token prompt was processed successfully or measure full-context speed.
For a single very long request, make sure `prompt_tokens + max_tokens` (plus
chat formatting) fits inside `CTX_SIZE`; the server has one slot so the full
configured window is available to that request. Long-prompt tests can take a
long time on two CPU cores.

## OpenAI-compatible API example

With the default server settings:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-4b-instruct-2507","messages":[{"role":"user","content":"Explain the difference between RAM and VRAM."}],"max_tokens":256}'
```

The launcher starts with Qwen's suggested sampling values: temperature 0.7,
top-p 0.8, top-k 20, and min-p 0.0. It also enables llama.cpp's Jinja tool
calling and disables Qwen's hidden reasoning channel so tool calls are exposed
as OpenAI-compatible `tool_calls`. Override sampling with `TEMPERATURE`,
`TOP_P`, `TOP_K`, or `MIN_P` if your evaluation calls for different settings.
To reserve a longer response alongside a 65,536-token input, start the server
as follows:

```bash
CTX_SIZE=73728 THREADS=2 bash experiments/qwen3_cpu/serve.sh
```

## Web search and grounded answers

The model does not browse by itself. `search_answer.py` connects the existing
repository search providers to the running llama.cpp API: it retrieves pages,
marks them as untrusted evidence, fits excerpts using llama.cpp's own
`/v1/chat/completions/input_tokens` endpoint, sends the bounded chat request,
and prints the answer with numbered source URLs.

Start the server in one terminal/cell, then run a search in another:

```bash
python3 experiments/qwen3_cpu/search_answer.py "What changed recently in battery recycling?"
```

The default backend is the repository's Playwright + Fetch MCP workflow. It
requires Node.js/npx and `uvx` with the dependencies described in the root
README. To use the keyless Free Search MCP alternative instead:

```bash
python3 experiments/qwen3_cpu/search_answer.py "What changed recently in battery recycling?" \
  --backend free-search
```

Search without invoking the model with `--search-only`. Brave is also available
with `--backend brave` and `BRAVE_SEARCH_API_KEY`; it supplies search snippets
rather than fetched page text. If you launch the model with a non-default
context, pass the same size to the adapter—for example,
`python3 experiments/qwen3_cpu/search_answer.py --context-size 73728 "..."`.
The wrapper checks prompt tokens plus the requested `--max-tokens` against that
configured context and shortens or drops low-ranked evidence when needed.

### Automatic, model-initiated search through an OpenAI-compatible gateway

Calling llama-server directly on port `8080` does **not** browse. For tool
calling, restart any existing server with the updated `serve.sh` (which enables
Jinja and disables hidden reasoning), then start the gateway in a second
terminal or notebook cell:

```bash
python3 experiments/qwen3_cpu/web_search_proxy.py
```

The default backend is the existing Playwright + Fetch MCP workflow (Node.js /
`npx` and `uvx` required). For the keyless Free Search MCP provider instead,
run `python3 experiments/qwen3_cpu/web_search_proxy.py --backend free-search`.
Other existing choices are `--backend brave` (requires
`BRAVE_SEARCH_API_KEY`) and `--backend legacy-mcp`.

Point your OpenAI-compatible client at **`http://127.0.0.1:8081/v1`**, not the
llama-server URL. The gateway adds an internal `web_search` tool and a policy
asking Qwen to use it for current, recent, or otherwise changing facts, and to
answer stable-knowledge questions directly. Search is executed only when Qwen
returns a `web_search` tool call. The gateway fits excerpts against the actual
llama.cpp tokenizer, gives them back to the model as untrusted evidence, then
returns the model's final answer. Search failures return an error rather than
silently falling back to a guess from training data. The proxy supports one
completion choice (`n=1`) and reserves tool control for its search function;
client-supplied tools/functions are not supported.

For example, with both processes running:

```bash
curl http://127.0.0.1:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-4b-instruct-2507","messages":[{"role":"user","content":"What are the top news stories today? Include source links."}],"max_tokens":384}'
```

If the server uses a non-default `CTX_SIZE`, pass the same value to the
proxy—for example, start llama-server with `CTX_SIZE=73728`, then run:

```bash
python3 experiments/qwen3_cpu/web_search_proxy.py --context-size 73728
```

The proxy listens on `127.0.0.1:8081` by default. It accepts `--host` and
`--port` overrides; only bind to `0.0.0.0` on a trusted network and do not
expose this unauthenticated gateway or llama-server to the public internet.
Streaming requests are returned as server-sent events, but the proxy waits for
the search/tool loop and final model response before sending the first event.

This is a setup scaffold, not a claim that the model has been run or benchmarked
on the user's Kaggle instance. The first evaluation should measure both a normal
prompt and a representative long prompt, then compare outputs against a
small, held-out task set before committing to this model or quantization.
