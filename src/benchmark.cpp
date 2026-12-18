#include "avx2_kernels.h"
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <random>
#ifdef _OPENMP
#include <omp.h>
#endif

static double now_ms() {
    using namespace std::chrono;
    return duration_cast<duration<double, std::milli>>(steady_clock::now().time_since_epoch()).count();
}

int main() {
    printf("=== AVX2 Kernel Benchmark (Xeon 2.2GHz, 4 cores) ===\n");
    printf("Threads: ");
#ifdef _OPENMP
    printf("%d\n", omp_get_max_threads());
#else
    printf("1 (no OpenMP)\n");
#endif

    // Test sizes mimicking Llama 8B: hidden=4096, intermediate=14336
    const int HIDDEN = 4096;
    const int INTER = 14336;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);

    // --- FP32 MatVec 4096x4096 ---
    {
        std::vector<float> W((size_t)HIDDEN * HIDDEN);
        std::vector<float> x(HIDDEN), y(HIDDEN);
        for (auto &v : W) v = dist(rng);
        for (auto &v : x) v = dist(rng);
        // warmup
        avx2::matvec_f32(W.data(), x.data(), y.data(), HIDDEN, HIDDEN);
        double t0 = now_ms();
        int iters = 20;
        for (int i = 0; i < iters; ++i)
            avx2::matvec_f32(W.data(), x.data(), y.data(), HIDDEN, HIDDEN);
        double dt = (now_ms() - t0) / iters;
        double gflops = 2.0 * HIDDEN * HIDDEN / (dt / 1000.0) / 1e9;
        printf("[FP32 4096x4096] %.2f ms/iter  %.2f GFLOPS  y[0]=%.4f\n", dt, gflops, y[0]);
    }

    // --- Q4_0 MatVec 4096x4096 ---
    {
        int rows = HIDDEN, cols = HIDDEN;
        int blocks = cols / 32;
        std::vector<avx2::BlockQ4_0> W((size_t)rows * blocks);
        std::vector<float> x(cols), y(rows);
        for (auto &b : W) {
            b.scale = 0.01f;
            for (int i = 0; i < 16; ++i) b.qs[i] = (uint8_t)rng();
        }
        for (auto &v : x) v = dist(rng);
        avx2::matvec_q4_0(W.data(), x.data(), y.data(), rows, cols);
        double t0 = now_ms();
        int iters = 50;
        for (int i = 0; i < iters; ++i)
            avx2::matvec_q4_0(W.data(), x.data(), y.data(), rows, cols);
        double dt = (now_ms() - t0) / iters;
        double gbs = (double)sizeof(avx2::BlockQ4_0) * rows * blocks / (dt / 1000.0) / 1e9;
        printf("[Q4_0 4096x4096] %.2f ms/iter  %.2f GB/s effective  y[0]=%.4f\n", dt, gbs, y[0]);
        printf("  -> Q4 model 4.7GB at this BW ~= %.1f tok/s theoretical max\n", gbs / 4.7);
    }

    // --- RMSNorm 4096 ---
    {
        std::vector<float> x(HIDDEN), w(HIDDEN), y(HIDDEN);
        for (auto &v : x) v = dist(rng);
        for (auto &v : w) v = 1.0f;
        double t0 = now_ms();
        int iters = 10000;
        for (int i = 0; i < iters; ++i)
            avx2::rms_norm(x.data(), w.data(), y.data(), HIDDEN);
        double dt = (now_ms() - t0) / iters;
        printf("[RMSNorm 4096] %.4f ms/iter  y[0]=%.4f\n", dt, y[0]);
    }

    printf("\nDone. If Q4 GB/s < 15, your VM bandwidth is low - prefer 3B models.\n");
    printf("If > 30 GB/s, 8B Q4 should hit 6-10 tok/s.\n");
    return 0;
}
