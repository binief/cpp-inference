#include "engine.h"
#include <chrono>
#include <iomanip>
#include <sstream>
#include <iostream>
#include <stdexcept>
#include <string>

// Token IDs are supplied by a model-specific tokenizer over stdin. Stdout is
// deliberately machine-readable; status and timing go to stderr.
int main(int argc, char** argv) {
    try {
        std::string dir;
        int max_tokens = 128;
        bool logits = false, server = false;
        for (int i = 1; i < argc; ++i) {
            std::string arg(argv[i]);
            if (arg == "--model" && i + 1 < argc) dir = argv[++i];
            else if (arg == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
            else if (arg == "--logits") logits = true;
            else if (arg == "--server") server = true;
            else throw std::runtime_error("usage: cpu_llm_tokens --model DIR [--max-tokens N] [--logits]");
        }
        if (dir.empty() || max_tokens < 0) throw std::runtime_error("invalid model path or max-tokens");
        Engine engine;
        engine.load(dir, false);
        if (server) {
            if (logits) throw std::runtime_error("--server cannot be combined with --logits");
            std::cout << "READY" << std::endl;
            // Requests are "LIMIT IDS..." or "stream LIMIT IDS...". Stream
            // mode writes a flushed token record followed by one done record.
            std::string line;
            while (std::getline(std::cin, line)) {
                try {
                    std::istringstream input(line);
                    int limit, token;
                    bool streaming = line.rfind("stream ", 0) == 0;
                    if (streaming) {
                        std::string command;
                        input >> command;
                    }
                    if (!(input >> limit) || limit < 1 || limit > engine.model.cfg.max_seq_len)
                        throw std::runtime_error("invalid max tokens");
                    std::vector<int> prompt;
                    while (input >> token) {
                        if (token < 0 || token >= engine.model.cfg.vocab_size)
                            throw std::runtime_error("invalid token id");
                        prompt.push_back(token);
                        if (prompt.size() > static_cast<size_t>(engine.model.cfg.max_seq_len))
                            throw std::runtime_error("prompt exceeds context");
                    }
                    if (!input.eof() || prompt.empty() || prompt.size() + static_cast<size_t>(limit) > static_cast<size_t>(engine.model.cfg.max_seq_len))
                        throw std::runtime_error("invalid prompt or context length");
                    engine.reset();
                    engine.prefill(prompt);
                    SamplerConfig cfg;
                    cfg.greedy = true;
                    Sampler sampler(cfg);
                    std::vector<int> generated;
                    bool stopped = false;
                    for (int i = 0; i < limit; ++i) {
                        int next = engine.generate_one(sampler);
                        if (next < 0) { stopped = true; break; }
                        if (streaming) std::cout << "token " << next << std::endl;
                        else generated.push_back(next);
                    }
                    if (streaming) std::cout << "done ";
                    std::cout << (stopped ? "stop" : "length");
                    for (int next : generated) std::cout << ' ' << next;
                    std::cout << std::endl;
                } catch (const std::exception& e) {
                    std::cerr << "Worker request error: " << e.what() << '\n';
                    std::cout << "error" << std::endl;
                }
            }
            return 0;
        }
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
