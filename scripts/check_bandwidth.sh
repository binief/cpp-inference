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
echo "Inspect CPU flags and available RAM above. For actual memory bandwidth,"
echo "use a dedicated benchmark such as STREAM; page touching is not a bandwidth test."
