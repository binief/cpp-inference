#include "engine.h"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

// Token IDs are supplied by a model-specific tokenizer over stdin. Stdout is
// deliberately machine-readable; status and timing go to stderr.
int main(int argc, char** argv) {
    try {
        std::string dir;
        int max_tokens = 128;
        bool logits = false;
        for (int i = 1; i < argc; ++i) {
            std::string arg(argv[i]);
            if (arg == "--model" && i + 1 < argc) dir = argv[++i];
            else if (arg == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
            else if (arg == "--logits") logits = true;
            else throw std::runtime_error("usage: cpu_llm_tokens --model DIR [--max-tokens N] [--logits]");
        }
        if (dir.empty() || max_tokens < 0) throw std::runtime_error("invalid model path or max-tokens");
        Engine engine;
        engine.load(dir, false);
        std::vector<int> ids;
        int id;
        while (std::cin >> id) {
            if (id < 0 || id >= engine.model.cfg.vocab_size) throw std::runtime_error("token id out of range");
            ids.push_back(id);
            if (ids.size() > static_cast<size_t>(engine.model.cfg.max_seq_len)) throw std::runtime_error("prompt exceeds context");
        }
        if (!std::cin.eof()) throw std::runtime_error("invalid token input");
        if (ids.empty()) throw std::runtime_error("empty prompt");
        if (!logits && ids.size() + static_cast<size_t>(max_tokens) > static_cast<size_t>(engine.model.cfg.max_seq_len))
            throw std::runtime_error("prompt plus max-tokens exceeds context");
        auto start = std::chrono::steady_clock::now();
        engine.prefill(ids);
        auto prefilled = std::chrono::steady_clock::now();
        if (logits) {
            std::cout << std::setprecision(9);
            for (float x : engine.logits_buf) std::cout << x << ' ';
        } else {
            SamplerConfig cfg;
            cfg.greedy = true;
            Sampler sampler(cfg);
            int count = 0;
            for (int i = 0; i < max_tokens; ++i) {
                int token = engine.generate_one(sampler);
                if (token < 0) break;
                std::cout << token << ' ';
                ++count;
            }
            auto end = std::chrono::steady_clock::now();
            std::cerr << "prefill: " << ids.size() << " tokens in "
                      << std::chrono::duration<double>(prefilled-start).count() << " s; decode: "
                      << count << " tokens in " << std::chrono::duration<double>(end-prefilled).count() << " s\n";
        }
        std::cout << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
