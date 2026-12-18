#pragma once
#include "config.h"
#include "avx2_kernels.h"
#include <vector>
#include <string>
#include <cstdio>

class Linear {
public:
    int in_features = 0;
    int out_features = 0;
    std::string quant = "f32";
    std::vector<float> w_f32;
    std::vector<avx2::BlockQ4_0> w_q4;
    std::vector<avx2::BlockQ8_0> w_q8;

    void init(int in_f, int out_f, const std::string& q);
    // Read weights from open file in model format order. Returns bytes read.
    size_t load(FILE* f);
    void forward(const float* x, float* y) const;
};

struct LayerWeights {
    std::vector<float> attn_norm;
    Linear wq, wk, wv, wo;
    std::vector<float> ffn_norm;
    Linear w1, w2, w3; // gate, down, up
};

class Model {
public:
    ModelConfig cfg;
    std::vector<float> token_embd; // [vocab, n_embd]
    std::vector<LayerWeights> layers;
    std::vector<float> final_norm;
    std::vector<float> output; // [vocab, n_embd], empty if tied

    void load(const std::string& model_dir);
    // Forward one token: token_id -> logits (size vocab_size)
    void forward_token(int token_id, int pos,
                       const std::vector<float>& kv_k,
                       const std::vector<float>& kv_v,
                       float* logits,
                       float* x_buf, float* h_buf,
                       float* q_buf, float* k_buf, float* v_buf,
                       float* attn_buf, float* gate_buf, float* up_buf);
};
