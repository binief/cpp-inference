#include "engine.h"
#include <iostream>
#include <chrono>
#include <string>

static void usage(const char* prog) {
    std::cout <<
"CPU LLM Engine (AVX2) - C++ inference\n"
"Usage:\n"
"  " << prog << " --model <dir> --prompt \"Hello\" [options]\n"
"Options:\n"
"  --model <dir>       Model dir with config.json, weights.bin, vocab.json\n"
"  --prompt <text>     Prompt text\n"
"  --max-tokens N      Max new tokens (default 128)\n"
"  --temp F            Temperature (default 0.8, 0=greedy)\n"
"  --top-p F           Top-p (default 0.95)\n"
"  --top-k N           Top-k (default 40)\n"
"  --interactive       REPL mode\n"
"  --benchmark         Run benchmark (prefill + decode timing)\n"
"  --help              Show this help\n";
}

int main(int argc, char** argv) {
    std::string model_dir, prompt;
    int max_tokens = 128;
    SamplerConfig sc;
    bool interactive = false, benchmark = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name)->std::string{
            if (i+1 >= argc) { std::cerr << "missing value for " << name << "\n"; exit(1); }
            return argv[++i];
        };
        if (a=="--model") model_dir = need("--model");
        else if (a=="--prompt") prompt = need("--prompt");
        else if (a=="--max-tokens") max_tokens = std::stoi(need("--max-tokens"));
        else if (a=="--temp") sc.temperature = std::stof(need("--temp"));
        else if (a=="--top-p") sc.top_p = std::stof(need("--top-p"));
        else if (a=="--top-k") sc.top_k = std::stoi(need("--top-k"));
        else if (a=="--interactive") interactive = true;
        else if (a=="--benchmark") benchmark = true;
        else if (a=="--help"||a=="-h") { usage(argv[0]); return 0; }
        else { std::cerr << "unknown arg: " << a << "\n"; usage(argv[0]); return 1; }
    }
    if (model_dir.empty()) { std::cerr << "--model is required\n"; usage(argv[0]); return 1; }
    if (sc.temperature <= 0.0f) sc.greedy = true;

    Engine engine;
    try {
        std::cout << "Loading model from " << model_dir << " ...\n";
        auto t0 = std::chrono::steady_clock::now();
        engine.load(model_dir);
        auto t1 = std::chrono::steady_clock::now();
        double load_ms = std::chrono::duration<double,std::milli>(t1-t0).count();
        std::cout << "Loaded in " << load_ms << " ms. "
                  << "vocab=" << engine.model.cfg.vocab_size
                  << " n_embd=" << engine.model.cfg.n_embd
                  << " n_layer=" << engine.model.cfg.n_layer
                  << " quant=" << engine.model.cfg.quant << "\n";
    } catch (std::exception& e) {
        std::cerr << "Load failed: " << e.what() << "\n";
        return 1;
    }

    auto run_once = [&](const std::string& p) {
        std::cout << "\nPrompt: " << p << "\n";
        auto t0 = std::chrono::steady_clock::now();
        int gen_count = 0;
        std::string out = engine.generate(p, max_tokens, sc,
            [&](const std::string& piece){
                std::cout << piece << std::flush;
                ++gen_count;
            });
        auto t1 = std::chrono::steady_clock::now();
        double total_ms = std::chrono::duration<double,std::milli>(t1-t0).count();
        double tps = gen_count > 0 ? gen_count / (total_ms/1000.0) : 0.0;
        std::cout << "\n---\nGenerated " << gen_count << " tokens in " << total_ms << " ms (" << tps << " tok/s)\n";
        return out;
    };

    if (benchmark) {
        std::string p = prompt.empty() ? "The capital of France is" : prompt;
        std::cout << "Benchmark prompt: " << p << "\n";
        run_once(p);
        return 0;
    }
    if (interactive) {
        std::cout << "Interactive mode. Type prompt, empty line to quit.\n";
        std::string line;
        while (true) {
            std::cout << "\n>>> " << std::flush;
            if (!std::getline(std::cin, line)) break;
            if (line.empty()) break;
            run_once(line);
        }
        return 0;
    }
    if (prompt.empty()) prompt = "Hello, my name is";
    run_once(prompt);
    return 0;
}
