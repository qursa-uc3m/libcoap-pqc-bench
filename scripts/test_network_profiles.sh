#!/bin/bash
# Linux only. The inner shell runs only if both namespace creations succeed.
set -euo pipefail
cd "$(dirname "$0")/.."
export BENCH_DATA_ROOT="${BENCH_DATA_ROOT:-$PWD/.deps/network-test}"
export BENCH_KEEP_PCAP=true
exec unshare --user --map-root-user --net bash -euc '
    ip link set lo up
    for name in fiducial smart-home smart-factory public-transport; do
        if [[ $name != fiducial ]]; then
            read -ra params <<< "$(python3 network_emulation/profiles.py "$name")"
            tc qdisc replace dev lo root netem "${params[@]}" seed 3791
        fi
        benchmark/run_benchmarks.sh -n 1 -security pki -protocol coap -scenarios A \
            -backend mixed -seed 142 -deadline 15 -network "$name" -report -y
    done
'
