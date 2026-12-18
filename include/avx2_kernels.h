#pragma once
#include <cstdint>
#include <cstddef>
#include <immintrin.h>

// AVX2 + FMA kernels optimized for Intel Xeon 2.2GHz (no VNNI, no AVX512)
// All buffers should be 32-byte aligned for _mm256_load_ps

namespace avx2 {

// Horizontal sum of __m256 -> float
inline float hsum256_ps(__m256 v) {
    __m128 low = _mm256_castps256_ps128(v);
    __m128 high = _mm256_extractf128_ps(v, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehl_ps(sum128, sum128);
    sum128 = _mm_add_ps(sum128, shuf);
    shuf = _mm_shuffle_ps(sum128, sum128, 1);
    sum128 = _mm_add_ss(sum128, shuf);
    return _mm_cvtss_f32(sum128);
}

// FP32 MatVec: y = W * x, W is [rows, cols] row-major
// Decode path: cols is typically 4096, rows is 4096/11008 etc.
// Parallelize over rows with OpenMP.
void matvec_f32(const float* __restrict__ W,
                const float* __restrict__ x,
                float* __restrict__ y,
                int rows, int cols);

// Q4_0 MatVec: weights are int4 packed, block_size=32, with FP32 scale per block
// Layout per block: [scale: float][32 x int4 packed into 16 bytes]
// This matches ggml Q4_0 layout. Dequantizes on-the-fly, no FP32 materialization.
struct BlockQ4_0 {
    float scale;
    uint8_t qs[16]; // 32 weights, 2 per byte
};
static_assert(sizeof(BlockQ4_0) == 20, "BlockQ4_0 should be 20 bytes");

void matvec_q4_0(const BlockQ4_0* __restrict__ W,
                 const float* __restrict__ x,
                 float* __restrict__ y,
                 int rows, int cols);

// Q8_0 MatVec: weights are int8, block_size=32, FP32 scale per block
struct BlockQ8_0 {
    float scale;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_0) == 36, "BlockQ8_0 should be 36 bytes");

void matvec_q8_0(const BlockQ8_0* __restrict__ W,
                 const float* __restrict__ x,
                 float* __restrict__ y,
                 int rows, int cols);

// RMSNorm: y = x / sqrt(mean(x^2)+eps) * weight
void rms_norm(const float* __restrict__ x,
              const float* __restrict__ weight,
              float* __restrict__ y,
              int n, float eps = 1e-6f);

// RoPE: apply rotary embedding in-place to q/k vectors
// head_dim must be even, freqs precomputed
void rope(float* __restrict__ q, float* __restrict__ k,
          const float* __restrict__ freqs,
          int head_dim, int n_heads);

// SwiGLU: out = silu(gate) * up, fused
void swiglu(const float* __restrict__ gate,
            const float* __restrict__ up,
            float* __restrict__ out,
            int n);

// Softmax in-place and AVX2 dot product helpers.
void softmax(float* x, int n);
float dot(const float* a, const float* b, int n);
void attention_one_head(const float* q, const float* K, const float* V,
                        float* out, int seq_len, int head_dim, float scale);

} // namespace avx2
