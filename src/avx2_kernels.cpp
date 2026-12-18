#include "avx2_kernels.h"
#include <immintrin.h>
#include <cmath>
#include <algorithm>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace avx2 {

// ---------------------------------------------------------------
// FP32 MatVec - AVX2 FMA, 8 floats per iteration
// ---------------------------------------------------------------
void matvec_f32(const float* __restrict__ W,
                const float* __restrict__ x,
                float* __restrict__ y,
                int rows, int cols) {
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const float* w_row = W + (size_t)r * cols;
        __m256 sum = _mm256_setzero_ps();
        int j = 0;
        // Main loop: 8 at a time
        for (; j + 8 <= cols; j += 8) {
            __m256 w = _mm256_loadu_ps(w_row + j);
            __m256 v = _mm256_loadu_ps(x + j);
            sum = _mm256_fmadd_ps(w, v, sum);
        }
        float acc = hsum256_ps(sum);
        // Tail
        for (; j < cols; ++j) acc += w_row[j] * x[j];
        y[r] = acc;
    }
}

// ---------------------------------------------------------------
// Q4_0 MatVec - dequantize on fly
// Block size 32: 1 scale + 16 bytes of int4
// cols must be multiple of 32
// ---------------------------------------------------------------
void matvec_q4_0(const BlockQ4_0* __restrict__ W,
                 const float* __restrict__ x,
                 float* __restrict__ y,
                 int rows, int cols) {
    const int blocks_per_row = cols / 32;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const BlockQ4_0* w_row = W + (size_t)r * blocks_per_row;
        __m256 sum = _mm256_setzero_ps();

        for (int b = 0; b < blocks_per_row; ++b) {
            float scale = w_row[b].scale;
            __m256 vscale = _mm256_set1_ps(scale);
            const uint8_t* qs = w_row[b].qs;
            const float* x_block = x + b * 32;

            // Process 32 weights as 4x AVX2 vectors of 8
            // Each byte holds 2 int4 weights: low nibble first
            #pragma unroll 4
            for (int k = 0; k < 4; ++k) {
                // Load 4 bytes -> 8 int4 values
                uint32_t packed = ((uint32_t)qs[k*2]) | ((uint32_t)qs[k*2+1] << 8);
                // Extract nibbles: 8 values in 32-bit int
                // Low nibbles: bits 0,8,16,24 ; High nibbles: bits 4,12,20,28
                __m128i lo = _mm_set_epi32(
                    (packed >> 24) & 0xF, (packed >> 16) & 0xF,
                    (packed >> 8) & 0xF, packed & 0xF);
                __m128i hi = _mm_set_epi32(
                    (packed >> 28) & 0xF, (packed >> 20) & 0xF,
                    (packed >> 12) & 0xF, (packed >> 4) & 0xF);
                // Convert int4 (0-15) to float centered at 8: (val - 8)
                // Use _mm_cvtepi32_ps after widening
                __m256i w_int = _mm256_set_m128i(hi, lo); // 8 ints
                __m256 w_f = _mm256_cvtepi32_ps(w_int);
                w_f = _mm256_sub_ps(w_f, _mm256_set1_ps(8.0f));
                w_f = _mm256_mul_ps(w_f, vscale);

                __m256 v = _mm256_loadu_ps(x_block + k * 8);
                sum = _mm256_fmadd_ps(w_f, v, sum);
            }
        }
        y[r] = hsum256_ps(sum);
    }
}

// ---------------------------------------------------------------
// Q8_0 MatVec - int8 weights, block 32
// No VNNI on your CPU, so we widen to int32 then to float.
// This is slower than Q4_0 on AVX2-only machines - prefer Q4.
// ---------------------------------------------------------------
void matvec_q8_0(const BlockQ8_0* __restrict__ W,
                 const float* __restrict__ x,
                 float* __restrict__ y,
                 int rows, int cols) {
    const int blocks_per_row = cols / 32;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const BlockQ8_0* w_row = W + (size_t)r * blocks_per_row;
        __m256 sum = _mm256_setzero_ps();
        for (int b = 0; b < blocks_per_row; ++b) {
            __m256 vscale = _mm256_set1_ps(w_row[b].scale);
            const int8_t* qs = w_row[b].qs;
            const float* x_block = x + b * 32;
            for (int k = 0; k < 4; ++k) {
                __m128i w8 = _mm_loadu_si128((const __m128i*)(qs + k * 8));
                __m256i w32 = _mm256_cvtepi8_epi32(w8);
                __m256 w_f = _mm256_cvtepi32_ps(w32);
                w_f = _mm256_mul_ps(w_f, vscale);
                __m256 v = _mm256_loadu_ps(x_block + k * 8);
                sum = _mm256_fmadd_ps(w_f, v, sum);
            }
        }
        y[r] = hsum256_ps(sum);
    }
}

// ---------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------
void rms_norm(const float* __restrict__ x,
              const float* __restrict__ weight,
              float* __restrict__ y,
              int n, float eps) {
    __m256 sum_sq = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        sum_sq = _mm256_fmadd_ps(v, v, sum_sq);
    }
    float ss = hsum256_ps(sum_sq);
    for (; i < n; ++i) ss += x[i] * x[i];
    float inv_rms = 1.0f / std::sqrt(ss / n + eps);

    __m256 vinv = _mm256_set1_ps(inv_rms);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 w = _mm256_loadu_ps(weight + i);
        __m256 out = _mm256_mul_ps(_mm256_mul_ps(v, vinv), w);
        _mm256_storeu_ps(y + i, out);
    }
    for (; i < n; ++i) y[i] = x[i] * inv_rms * weight[i];
}

// ---------------------------------------------------------------
// RoPE (in-place, interleaved pairs)
// freqs: [head_dim/2] cos/sin interleaved or separate - here cos/sin pairs
// Simplified: freqs[i] = theta^(-2i/d), angle = pos * freq
// Caller should pass precomputed cos/sin for current position.
// ---------------------------------------------------------------
void rope(float* __restrict__ q, float* __restrict__ k,
          const float* __restrict__ freqs,
          int head_dim, int n_heads) {
    // freqs layout: [cos0, sin0, cos1, sin1, ...] for head_dim/2 pairs
    int half = head_dim / 2;
    for (int h = 0; h < n_heads; ++h) {
        float* qh = q + h * head_dim;
        float* kh = k + h * head_dim;
        for (int i = 0; i < half; ++i) {
            float c = freqs[2*i];
            float s = freqs[2*i+1];
            float q0 = qh[2*i], q1 = qh[2*i+1];
            qh[2*i]   = q0 * c - q1 * s;
            qh[2*i+1] = q0 * s + q1 * c;
            float k0 = kh[2*i], k1 = kh[2*i+1];
            kh[2*i]   = k0 * c - k1 * s;
            kh[2*i+1] = k0 * s + k1 * c;
        }
    }
}

// ---------------------------------------------------------------
// SwiGLU: silu(gate) * up
// silu(x) = x / (1 + exp(-x))
// ---------------------------------------------------------------
void swiglu(const float* __restrict__ gate,
            const float* __restrict__ up,
            float* __restrict__ out,
            int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        // exp approximation: use _mm256_exp_ps if available via Sleef,
        // fallback to scalar expf for portability (still correct)
        // For max perf, replace with fast exp approximation.
        __m256 silu;
        // Manual: silu = g * sigmoid(g), sigmoid = 1/(1+exp(-g))
        // Using _mm256_rcp_ps + exp via _mm256_exp_ps is non-standard,
        // so we do it with expf in a small unrolled loop for correctness.
        // TODO: plug in Sleef_exp_u10 or similar for 3x speedup.
        alignas(32) float g_buf[8], u_buf[8], o_buf[8];
        _mm256_store_ps(g_buf, g);
        _mm256_store_ps(u_buf, u);
        for (int j = 0; j < 8; ++j) {
            float gv = g_buf[j];
            float sig = 1.0f / (1.0f + std::exp(-gv));
            o_buf[j] = gv * sig * u_buf[j];
        }
        _mm256_storeu_ps(out + i, _mm256_load_ps(o_buf));
    }
    for (; i < n; ++i) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + std::exp(-g));
        out[i] = g * sig * up[i];
    }
}

float dot(const float* a, const float* b, int n) {
    __m256 sum = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        sum = _mm256_fmadd_ps(_mm256_loadu_ps(a+i), _mm256_loadu_ps(b+i), sum);
    float acc = hsum256_ps(sum);
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

void softmax(float* x, int n) {
    if (n <= 0) return;
    float mx = x[0];
    for (int i=1; i<n; ++i) mx = std::max(mx, x[i]);
    float sum = 0.0f;
    for (int i=0; i<n; ++i) { x[i] = std::exp(x[i]-mx); sum += x[i]; }
    for (int i=0; i<n; ++i) x[i] /= sum;
}

void attention_one_head(const float* q, const float* K, const float* V,
                        float* out, int seq_len, int head_dim, float scale) {
    std::vector<float> scores(seq_len);
    for (int t=0; t<seq_len; ++t)
        scores[t] = dot(q, K + (size_t)t*head_dim, head_dim) * scale;
    softmax(scores.data(), seq_len);
    std::fill(out, out+head_dim, 0.0f);
    for (int t=0; t<seq_len; ++t)
        for (int d=0; d<head_dim; ++d)
            out[d] += scores[t] * V[(size_t)t*head_dim+d];
}

} // namespace avx2
