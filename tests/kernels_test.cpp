#include "avx2_kernels.h"
#include "config.h"
#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
    avx2::BlockQ4_0 weights[4]{};
    float x[64], y[2];
    for (int i = 0; i < 64; ++i) x[i] = (i % 11 - 5) * 0.13f;
    for (int b = 0; b < 4; ++b) {
        weights[b].scale = 0.1f * (b + 1);
        for (int i = 0; i < 16; ++i)
            weights[b].qs[i] = ((i * 3 + b) % 16) | (((i * 7 + b + 1) % 16) << 4);
    }
    avx2::matvec_q4_0(weights, x, y, 2, 64);
    for (int r = 0; r < 2; ++r) {
        float expected = 0;
        for (int i = 0; i < 64; ++i) {
            const auto& b = weights[r * 2 + i / 32];
            unsigned char packed = b.qs[(i % 32) / 2];
            int q = (i % 2) ? packed >> 4 : packed & 15;
            expected += (q - 8) * b.scale * x[i];
        }
        if (std::abs(y[r] - expected) > 1e-4f) {
            std::cerr << "Q4 matvec mismatch: " << y[r] << " vs " << expected << '\n';
            return 1;
        }
    }
    ModelConfig cfg;
    cfg.n_kv_head = 0;
    try { cfg.validate(); return 1; } catch (const std::runtime_error&) {}
    return 0;
}
