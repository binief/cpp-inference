#include "engine.h"
#include <stdexcept>

void Engine::load(const std::string& model_dir, bool load_tokenizer) {
    std::string base = model_dir;
    if (!base.empty() && base.back()=='/') base.pop_back();
    model.load(base);
    if (load_tokenizer) tokenizer.load(base + "/vocab.json");
    int kv_dim = model.cfg.n_kv_head * model.cfg.head_dim;
    size_t kv_size = (size_t)model.cfg.n_layer * model.cfg.max_seq_len * kv_dim;
    kv_k.assign(kv_size, 0.0f);
    kv_v.assign(kv_size, 0.0f);
    int c = model.cfg.n_embd;
    x_buf.assign(c, 0.0f); h_buf.assign(c, 0.0f);
    q_buf.assign(model.cfg.n_head * model.cfg.head_dim, 0.0f);
    k_buf.assign(kv_dim, 0.0f); v_buf.assign(kv_dim, 0.0f);
    attn_buf.assign(model.cfg.n_head * model.cfg.head_dim, 0.0f);
    gate_buf.assign(model.cfg.ffn_dim, 0.0f);
    up_buf.assign(model.cfg.ffn_dim, 0.0f);
    logits_buf.assign(model.cfg.vocab_size, 0.0f);
    reset();
}

void Engine::reset() {
    pos = 0;
    // Entries before pos are overwritten before they are read.
}

void Engine::prefill(const std::vector<int>& prompt_ids) {
    for (int id : prompt_ids) {
        if (pos >= model.cfg.max_seq_len) throw std::runtime_error("context overflow in prefill");
        model.forward_token(id, pos, kv_k, kv_v, logits_buf.data(),
                            x_buf.data(), h_buf.data(), q_buf.data(), k_buf.data(), v_buf.data(),
                            attn_buf.data(), gate_buf.data(), up_buf.data());
        ++pos;
    }
}

int Engine::generate_one(Sampler& sampler) {
    int next = sampler.sample(logits_buf.data(), model.cfg.vocab_size);
    if (next == model.cfg.eos_token_id) return -1;
    if (pos >= model.cfg.max_seq_len) return -1;
    model.forward_token(next, pos, kv_k, kv_v, logits_buf.data(),
                        x_buf.data(), h_buf.data(), q_buf.data(), k_buf.data(), v_buf.data(),
                        attn_buf.data(), gate_buf.data(), up_buf.data());
    ++pos;
    return next;
}

std::string Engine::generate(const std::string& prompt, int max_new_tokens,
                             const SamplerConfig& sampler_cfg,
                             std::function<void(const std::string&)> on_token) {
    reset();
    auto ids = tokenizer.encode(prompt, model.cfg.add_bos, model.cfg.bos_token_id);
    if (ids.empty()) ids.push_back(model.cfg.bos_token_id);
    prefill(ids);
    Sampler sampler(sampler_cfg);
    std::string out;
    for (int i = 0; i < max_new_tokens; ++i) {
        int tok = generate_one(sampler);
        if (tok < 0) break;
        std::string piece = tokenizer.decode_token(tok);
        out += piece;
        if (on_token) on_token(piece);
    }
    return out;
}
