#include "model.h"
#include <stdexcept>
#include <cstring>
#include <cmath>

static void read_exact(FILE* f, void* dst, size_t bytes, const char* what) {
    size_t got = fread(dst, 1, bytes, f);
    if (got != bytes) throw std::runtime_error(std::string("short read on ") + what);
}

void Linear::init(int in_f, int out_f, const std::string& q) {
    in_features = in_f; out_features = out_f; quant = q;
    w_f32.clear(); w_q4.clear(); w_q8.clear();
    if (q == "f32") w_f32.assign((size_t)out_f * in_f, 0.0f);
    else if (q == "q4_0") {
        if (in_f % 32 != 0) throw std::runtime_error("q4_0 requires in_features % 32 == 0");
        w_q4.assign((size_t)out_f * (in_f/32), {});
    } else if (q == "q8_0") {
        if (in_f % 32 != 0) throw std::runtime_error("q8_0 requires in_features % 32 == 0");
        w_q8.assign((size_t)out_f * (in_f/32), {});
    } else throw std::runtime_error("unknown quant: " + q);
}

size_t Linear::load(FILE* f) {
    if (quant == "f32") {
        read_exact(f, w_f32.data(), w_f32.size()*sizeof(float), "linear f32");
        return w_f32.size()*sizeof(float);
    } else if (quant == "q4_0") {
        read_exact(f, w_q4.data(), w_q4.size()*sizeof(avx2::BlockQ4_0), "linear q4_0");
        return w_q4.size()*sizeof(avx2::BlockQ4_0);
    } else {
        read_exact(f, w_q8.data(), w_q8.size()*sizeof(avx2::BlockQ8_0), "linear q8_0");
        return w_q8.size()*sizeof(avx2::BlockQ8_0);
    }
}

void Linear::forward(const float* x, float* y) const {
    if (quant == "f32") avx2::matvec_f32(w_f32.data(), x, y, out_features, in_features);
    else if (quant == "q4_0") avx2::matvec_q4_0(w_q4.data(), x, y, out_features, in_features);
    else avx2::matvec_q8_0(w_q8.data(), x, y, out_features, in_features);
}

void Model::load(const std::string& model_dir) {
    std::string base = model_dir;
    if (!base.empty() && base.back()=='/') base.pop_back();
    cfg = load_config_json(base + "/config.json");
    FILE* f = fopen((base + "/weights.bin").c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open weights.bin in " + model_dir);

    token_embd.assign((size_t)cfg.vocab_size * cfg.n_embd, 0.0f);
    read_exact(f, token_embd.data(), token_embd.size()*sizeof(float), "token_embd");

    layers.resize(cfg.n_layer);
    int kv_dim = cfg.n_kv_head * cfg.head_dim;
    int q_dim = cfg.n_head * cfg.head_dim;
    for (int l = 0; l < cfg.n_layer; ++l) {
        auto &L = layers[l];
        L.attn_norm.assign(cfg.n_embd, 0.0f);
        read_exact(f, L.attn_norm.data(), cfg.n_embd*sizeof(float), "attn_norm");
        L.wq.init(cfg.n_embd, q_dim, cfg.quant); L.wq.load(f);
        L.wk.init(cfg.n_embd, kv_dim, cfg.quant); L.wk.load(f);
        L.wv.init(cfg.n_embd, kv_dim, cfg.quant); L.wv.load(f);
        L.wo.init(q_dim, cfg.n_embd, cfg.quant); L.wo.load(f);
        L.ffn_norm.assign(cfg.n_embd, 0.0f);
        read_exact(f, L.ffn_norm.data(), cfg.n_embd*sizeof(float), "ffn_norm");
        L.w1.init(cfg.n_embd, cfg.ffn_dim, cfg.quant); L.w1.load(f);
        L.w2.init(cfg.ffn_dim, cfg.n_embd, cfg.quant); L.w2.load(f);
        L.w3.init(cfg.n_embd, cfg.ffn_dim, cfg.quant); L.w3.load(f);
    }
    final_norm.assign(cfg.n_embd, 0.0f);
    read_exact(f, final_norm.data(), cfg.n_embd*sizeof(float), "final_norm");
    if (!cfg.tie_embeddings) {
        output.assign((size_t)cfg.vocab_size * cfg.n_embd, 0.0f);
        read_exact(f, output.data(), output.size()*sizeof(float), "output");
    }
    fclose(f);
}

void Model::forward_token(int token_id, int pos,
                          const std::vector<float>& kv_k,
                          const std::vector<float>& kv_v,
                          float* logits,
                          float* x_buf, float* h_buf,
                          float* q_buf, float* k_buf, float* v_buf,
                          float* attn_buf, float* gate_buf, float* up_buf) {
    const auto& c = cfg;
    int kv_dim = c.n_kv_head * c.head_dim;
    int q_dim = c.n_head * c.head_dim;
    int n_kv_per_head = c.n_head / c.n_kv_head;
    float scale = 1.0f / std::sqrt((float)c.head_dim);

    // Embedding
    const float* emb = &token_embd[(size_t)token_id * c.n_embd];
    memcpy(x_buf, emb, c.n_embd*sizeof(float));

    // RoPE freqs for this position: cos/sin pairs
    // freqs[i] = theta^(-2i/head_dim), angle = pos * freq
    std::vector<float> freqs(c.head_dim); // cos0,sin0,cos1,sin1...
    for (int i = 0; i < c.head_dim/2; ++i) {
        float freq = std::pow(c.rope_theta, -2.0f*i / c.head_dim);
        float ang = pos * freq;
        freqs[2*i] = std::cos(ang);
        freqs[2*i+1] = std::sin(ang);
    }

    for (int l = 0; l < c.n_layer; ++l) {
        const auto& L = layers[l];
        // --- Attention block ---
        avx2::rms_norm(x_buf, L.attn_norm.data(), h_buf, c.n_embd, c.rms_eps);
        L.wq.forward(h_buf, q_buf);
        L.wk.forward(h_buf, k_buf);
        L.wv.forward(h_buf, v_buf);
        // RoPE: q has n_head heads, k has n_kv_head heads.
        // Apply per-head with same freqs.
        // q: [n_head, head_dim], k: [n_kv_head, head_dim]
        // Reuse avx2::rope which expects q,k with same n_heads - do manually here for GQA.
        for (int h = 0; h < c.n_head; ++h) {
            float* qh = q_buf + h*c.head_dim;
            for (int i = 0; i < c.head_dim/2; ++i) {
                float cs = freqs[2*i], sn = freqs[2*i+1];
                float a = qh[2*i], b = qh[2*i+1];
                qh[2*i] = a*cs - b*sn; qh[2*i+1] = a*sn + b*cs;
            }
        }
        for (int h = 0; h < c.n_kv_head; ++h) {
            float* kh = k_buf + h*c.head_dim;
            for (int i = 0; i < c.head_dim/2; ++i) {
                float cs = freqs[2*i], sn = freqs[2*i+1];
                float a = kh[2*i], b = kh[2*i+1];
                kh[2*i] = a*cs - b*sn; kh[2*i+1] = a*sn + b*cs;
            }
        }
        // Store K,V into cache at pos
        size_t kv_stride = (size_t)c.max_seq_len * kv_dim;
        float* kc = const_cast<float*>(&kv_k[(size_t)l * kv_stride + (size_t)pos * kv_dim]);
        float* vc = const_cast<float*>(&kv_v[(size_t)l * kv_stride + (size_t)pos * kv_dim]);
        memcpy(kc, k_buf, kv_dim*sizeof(float));
        memcpy(vc, v_buf, kv_dim*sizeof(float));

        // Attention per head
        int seq_len = pos + 1;
        for (int h = 0; h < c.n_head; ++h) {
            int kv_h = h / n_kv_per_head;
            const float* qh = q_buf + h*c.head_dim;
            const float* Kh = &kv_k[(size_t)l * kv_stride + (size_t)kv_h * c.head_dim];
            const float* Vh = &kv_v[(size_t)l * kv_stride + (size_t)kv_h * c.head_dim];
            // Note: cache layout is [seq, kv_dim] = [seq, n_kv_head*head_dim]
            // So head h slice at time t is offset t*kv_dim + kv_h*head_dim.
            // attention_one_head expects contiguous [seq, head_dim] - need strided version.
            // Implement inline strided attention here:
            // scores[t] = dot(qh, K[t, kv_h])
            // To avoid extra alloc, do it directly:
            // (We call a small local loop instead of attention_one_head for strided layout.)
            // --- strided attention ---
            // Allocate scores
            // Use static thread_local buffer
            // For simplicity allocate vector (seq_len small in decode)
            std::vector<float> scores(seq_len);
            for (int t = 0; t < seq_len; ++t) {
                const float* kt = &kv_k[(size_t)l * kv_stride + (size_t)t * kv_dim + (size_t)kv_h * c.head_dim];
                scores[t] = avx2::dot(qh, kt, c.head_dim) * scale;
            }
            avx2::softmax(scores.data(), seq_len);
            float* out_h = attn_buf + h*c.head_dim;
            for (int d = 0; d < c.head_dim; ++d) out_h[d] = 0.0f;
            for (int t = 0; t < seq_len; ++t) {
                const float* vt = &kv_v[(size_t)l * kv_stride + (size_t)t * kv_dim + (size_t)kv_h * c.head_dim];
                float w = scores[t];
                for (int d = 0; d < c.head_dim; ++d) out_h[d] += w * vt[d];
            }
            (void)Kh; (void)Vh;
        }
        // Output projection + residual
        // Reuse h_buf as temp for wo output? Need separate: use gate_buf as temp (size ffn_dim >= n_embd? not guaranteed)
        // Allocate temp via attn? Use a static approach: wo output into a temp vector
        // To keep signature simple, compute wo into h_buf after saving? h_buf no longer needed.
        L.wo.forward(attn_buf, h_buf);
        for (int i = 0; i < c.n_embd; ++i) x_buf[i] += h_buf[i];

        // --- MLP block ---
        avx2::rms_norm(x_buf, L.ffn_norm.data(), h_buf, c.n_embd, c.rms_eps);
        L.w1.forward(h_buf, gate_buf);
        L.w3.forward(h_buf, up_buf);
        avx2::swiglu(gate_buf, up_buf, gate_buf, c.ffn_dim); // reuse gate as silu(gate)*up
        L.w2.forward(gate_buf, h_buf);
        for (int i = 0; i < c.n_embd; ++i) x_buf[i] += h_buf[i];
    }

    // Final norm + LM head
    avx2::rms_norm(x_buf, final_norm.data(), h_buf, c.n_embd, c.rms_eps);
    const float* out_w = c.tie_embeddings ? token_embd.data() : output.data();
    avx2::matvec_f32(out_w, h_buf, logits, c.vocab_size, c.n_embd);
}
