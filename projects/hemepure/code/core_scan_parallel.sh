#!/usr/bin/env bash
# Run the core probe on all logical CPUs simultaneously and print a sorted table.
# If vCPU->physical-core placement were static (1:1), a hybrid CPU would show a
# fast group (P-cores) and a slow group (E-cores). If times are uniform, the
# hypervisor places vCPUs transparently and guest-side pinning cannot select
# physical core types.
set -u
cd "$(dirname "$0")"
total=$(nproc)
for ((c = 0; c < total; c++)); do
    taskset -c "$c" ./core_scan > "scan-$c.txt" 2>&1 &
done
wait
for ((c = 0; c < total; c++)); do
    printf 'vcpu=%-2d %s\n' "$c" "$(cat "scan-$c.txt")"
done
