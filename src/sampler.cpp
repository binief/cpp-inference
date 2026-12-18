#include "sampler.h"
#include <algorithm>
#include <cmath>
#include <vector>

Sampler::Sampler(const SamplerConfig& cfg) : cfg_(cfg), rng_(cfg.seed) {}

int Sampler::sample(const float* logits, int vocab_size) {
    if (cfg_.greedy || cfg_.temperature <= 0.0f) {
        int best = 0; float bv = logits[0];
        for (int i=1;i<vocab_size;++i) if (logits[i] > bv) { bv=logits[i]; best=i; }
        return best;
    }
    float inv_t = 1.0f / cfg_.temperature;
    // Find max for stability
    float mx = logits[0];
    for (int i=1;i<vocab_size;++i) mx = std::max(mx, logits[i]);

    std::vector<std::pair<float,int>> cand;
    cand.reserve(vocab_size);
    for (int i=0;i<vocab_size;++i) {
        float p = std::exp((logits[i]-mx)*inv_t);
        cand.emplace_back(p, i);
    }
    // Top-k
    if (cfg_.top_k > 0 && cfg_.top_k < vocab_size) {
        std::partial_sort(cand.begin(), cand.begin()+cfg_.top_k, cand.end(),
            [](auto& a, auto& b){ return a.first > b.first; });
        cand.resize(cfg_.top_k);
    } else {
        std::sort(cand.begin(), cand.end(),
            [](auto& a, auto& b){ return a.first > b.first; });
    }
    // Top-p (nucleus)
    float sum = 0.0f;
    for (auto &pr : cand) sum += pr.first;
    float cum = 0.0f;
    size_t keep = cand.size();
    for (size_t i=0;i<cand.size();++i) {
        cum += cand[i].first / sum;
        if (cum >= cfg_.top_p) { keep = i+1; break; }
    }
    cand.resize(keep);
    sum = 0.0f;
    for (auto &pr : cand) sum += pr.first;
    std::uniform_real_distribution<float> dist(0.0f, sum);
    float r = dist(rng_);
    float acc = 0.0f;
    for (auto &pr : cand) {
        acc += pr.first;
        if (r <= acc) return pr.second;
    }
    return cand.back().second;
}
