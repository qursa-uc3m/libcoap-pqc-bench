#!/bin/bash
set -eo pipefail
out=$(realpath "$(dirname "$0")/..")
cd "$out/../../../.."
source certs/config_certs.sh
set -a
source config.env
source benchmark/groups.sh
set +a
for name in "${!CERT_CONFIGS[@]}"; do export "BENCH_CERT_$name=${CERT_CONFIGS[$name]}"; done
export SIGNATURES=$(sed -n 's/^ALL_SIGNATURES="\(.*\)"/\1/p' benchmark/run_benchmarks.sh)
export LOCAL_SERVER_ADDRESS=127.0.0.1 MQTTSN_BROKER_HOST=127.0.0.1 MQTTSN_GATEWAY_HOST=127.0.0.1 MQTTSN_BROKER_PORT=31883 BENCH_QOS=1 BENCH_MESSAGES=1 BENCH_GATEWAY_WAKEUP=eventfd MEASURE_ENERGY=false
export PYTHONPATH=$PWD/benchmark OPENBLAS_NUM_THREADS=1
work="$out/raw/$1"
mkdir -p "$work"
exec unshare --user --map-root-user --net --ipc bash -ec '
ip link set lo up
ip route add 224.0.0.0/4 dev lo
printf "user root\nlistener 31883 127.0.0.1\nallow_anonymous true\n" >"$1/broker.conf"
mosquitto -c "$1/broker.conf" >"$1/broker.log" 2>&1 &
broker=$!
trap "kill $broker 2>/dev/null || true" EXIT
sleep .25
kill -0 "$broker"
.bench-env/bin/python -u "$2/capture/sweep.py" "$1" "$3" "$4" "$5"
' -- "$work" "$out" "$2" "$3" "$4"
