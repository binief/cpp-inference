#pragma once
#include "model.h"
#include "tokenizer.h"
#include "sampler.h"
#include <vector>
#include <string>
#include <functional>

class Engine {
public:
    Model model;
    Tokenizer tokenizer;
    std::vector<float> kv_k; // [n_layer, max_seq, n_kv_head*head_dim]
    std::vector<float> kv_v;
    int pos = 0;

    // scratch buffers (allocated once)
    std::vector<float> x_buf, h_buf, q_buf, k_buf, v_buf, attn_buf, gate_buf, up_buf, logits_buf;

    void load(const std::string& model_dir, bool load_tokenizer = true);
    void reset();

    // Process prompt tokens, return logits for next token
    void prefill(const std::vector<int>& prompt_ids);
    // Generate one token (samples internally), returns token id or -1 if EOS/max
    int generate_one(Sampler& sampler);
    // Full generate: prompt text -> generated text
    std::string generate(const std::string& prompt, int max_new_tokens,
                         const SamplerConfig& sampler_cfg,
                         std::function<void(const std::string&)> on_token = nullptr);
};
