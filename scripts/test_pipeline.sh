#!/bin/bash
# Exercise the actual controller, packet capture, processing and plots.
# The same suite can be run on a development laptop without a system broker.
set -euo pipefail
cd "$(dirname "$0")/.."
export BENCH_DATA_ROOT="$PWD/.deps/pipeline-test"
export MQTTSN_BROKER_PORT=31883 MQTTSN_GATEWAY_PORT=31000
export COAP_PORT=32683 COAPS_PORT=32684 MQTTSN_CLIENT_TIMEOUT=20s
export MEASURE_ENERGY=false
mkdir -p "$BENCH_DATA_ROOT"
work=$(mktemp -d "$BENCH_DATA_ROOT/broker.XXXXXX")
printf 'listener %s 127.0.0.1\nallow_anonymous true\n' "$MQTTSN_BROKER_PORT" >"$work/broker.conf"
mosquitto -c "$work/broker.conf" -v >"$work/broker.log" 2>&1 &
broker=$!
trap 'kill "$broker" 2>/dev/null || true; wait "$broker" || true' EXIT
sleep .3
kill -0 "$broker"
common=(-n 2 -network development -pause 0 -security pki,nosec -report -y)
./benchmark/run_benchmarks.sh "${common[@]}" -protocol coap -scenarios A,C \
    -groups X25519,ML_KEM_768 -signatures EC_P256,ML_DSA_65 -parallelization parallel
./benchmark/run_benchmarks.sh "${common[@]}" -protocol mqttsn -scenarios pub,sub \
    -backend liboqs -parallelization background -iterations 2
for operation in PUBLISH SUBSCRIBE; do
    [[ $(grep -c "Received $operation " "$work/broker.log") -ge 8 ]] || {
        echo "Missing broker operations. See $work/broker.log" >&2
        exit 1
    }
done
echo "Pipeline checks passed. See $BENCH_DATA_ROOT/plots"
