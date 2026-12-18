#!/bin/bash
echo "=== CPU & Memory Check ==="
lscpu | grep -E "Model name|CPU\(s\)|Thread|Core|MHz|Flags" | head -20
echo ""
free -h
echo ""
echo "=== Flags check ==="
grep -m1 flags /proc/cpuinfo | tr ' ' '\n' | grep -E "^(avx2|fma|avx512|vnni|bmi2|f16c)$" || echo "none found"
echo ""
echo "=== Steal time (hypervisor overhead) ==="
grep -m1 "^cpu " /proc/stat
echo "If steal % > 5%, your vCPUs are throttled - expect lower tok/s"
echo ""
echo "=== Memory bandwidth quick test (STREAM-like) ==="
# Simple bandwidth test using dd + python if available
python3 -c "
import time
n = 200_000_000
a = bytearray(n)
t0 = time.time()
for i in range(0, n, 4096):
    a[i] = 1
t1 = time.time()
print(f'Touched {n/1e9:.2f} GB in {t1-t0:.2f}s = {n/(t1-t0)/1e9:.2f} GB/s (rough)')
" 2>/dev/null || echo "python3 not available, install stream benchmark manually"
echo ""
echo "=== Recommended next step ==="
echo "Run: ./scripts/build_llama.sh then llama-bench with a 3B Q4 model"
