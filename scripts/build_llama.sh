#!/bin/bash
set -e
# Build llama.cpp optimized for Intel Xeon AVX2+FMA, 4 cores
# Run from cpu-llm-engine/ directory

echo "=== Building llama.cpp for Xeon AVX2 ==="
git clone https://github.com/ggerganov/llama.cpp.git || true
cd llama.cpp

cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_AVX2=ON \
  -DGGML_FMA=ON \
  -DGGML_F16C=ON \
  -DGGML_AVX=ON \
  -DGGML_BMI2=ON \
  -DGGML_NATIVE=ON \
  -DCMAKE_C_FLAGS="-O3 -march=native -mfma -mavx2 -mbmi2 -mf16c" \
  -DCMAKE_CXX_FLAGS="-O3 -march=native -mfma -mavx2 -mbmi2 -mf16c" \
  -DGGML_OPENMP=ON

cmake --build build --config Release -j 4

echo ""
echo "=== Build done ==="
echo "Benchmark:"
echo "  ./build/bin/llama-bench -m <model.gguf> -p 512 -n 128 -t 4"
echo "  ./build/bin/llama-bench -m <model.gguf> -p 512 -n 128 -t 3"
echo ""
echo "Interactive:"
echo "  ./build/bin/llama-cli -m <model.gguf> -t 4 --temp 0.7"
echo ""
echo "Recommended models for 4-core Xeon:"
echo "  - Qwen2.5-3B-Instruct-Q4_K_M.gguf  (~1.9GB, fastest)"
echo "  - Llama-3.2-3B-Instruct-Q4_K_M.gguf (~1.9GB)"
echo "  - Llama-3.1-8B-Instruct-Q4_K_M.gguf (~4.7GB, best quality/speed)"
