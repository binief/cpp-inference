#pragma once
#include <vector>
#include <random>

struct SamplerConfig {
    float temperature = 0.8f;
    float top_p = 0.95f;
    int top_k = 40;
    bool greedy = false;
    int seed = 42;
};

class Sampler {
public:
    explicit Sampler(const SamplerConfig& cfg);
    int sample(const float* logits, int vocab_size);
    void set_config(const SamplerConfig& cfg) { cfg_ = cfg; rng_.seed(cfg.seed); }
private:
    SamplerConfig cfg_;
    std::mt19937 rng_;
};
