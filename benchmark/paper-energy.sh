#!/bin/bash
# Paired loopback observations for libcoap-plots/paper.py.
set -eu
dest=$(realpath -m "${1:?Supply a destination for the batch ledgers}")
mkdir -p "$dest"
cd "$(dirname "$0")/.."
# Keep the broker and network settings private. Do not configure the host.
unshare --user --map-root-user --net --ipc bash -eu -s -- "$dest" <<'PRIVATE'
dest=$1
ip link set lo up
ip route add 224.0.0.0/4 dev lo
export COAP_PORT=32961 COAPS_PORT=32962 MQTTSN_BROKER_PORT=31883 MQTTSN_GATEWAY_PORT=32964
export MQTTSN_GATEWAY_HOST=127.0.0.1 MQTTSN_BROKER_HOST=127.0.0.1 LOCAL_SERVER_ADDRESS=127.0.0.1
export BENCH_QOS=1 BENCH_MESSAGES=1 BENCH_DEADLINE=8 BENCH_GATEWAY_WAKEUP=eventfd
export MEASURE_ENERGY=true ENERGY_MONITOR_TYPE=codecarbon TIMING_CLIENT_POLL=0.09 OPENBLAS_NUM_THREADS=1
printf "user root\nlistener 31883 127.0.0.1\nallow_anonymous true\n" >"$dest/broker.conf"
mosquitto -c "$dest/broker.conf" >"$dest/broker.log" 2>&1 &
broker=$!
trap 'kill "$broker" 2>/dev/null || true' EXIT
sleep .25
kill -0 "$broker"
for run in libcoap-A-pq paho-pub-ec wolfmqtt-sub-pq libcoap-C-ec paho-sub-pq wolfmqtt-pub-ec libcoap-A-ec paho-pub-pq libcoap-C-pq wolfmqtt-sub-ec paho-sub-ec wolfmqtt-pub-pq; do
    IFS=- read -r stack role config <<< "$run"
    export BENCH_MQTTSN_CLIENT=$stack BENCH_DATA_DIR="$dest/$run"
    if [[ -f "$BENCH_DATA_DIR/complete" ]];then continue;fi
    export BENCH_GROUP=X25519
    cert=EC_P256
    if [[ "$config" == pq ]];then export BENCH_GROUP=ML_KEM_768;cert=ML_DSA_65;fi
    args=(-n 120 -sec-mode pki -cert-config "$cert")
    echo "$(date -Is) $run"
    if [[ "$stack" == libcoap ]];then
        confirm=con
        if [[ "$role" == C ]];then confirm=non;fi
        cmd=(benchmark/coap_benchmark.sh "${args[@]}" -r time -confirm "$confirm")
    else
        cmd=(benchmark/mqttsn_benchmark.sh "${args[@]}" -role "$role")
    fi
    for attempt in 1 2 3 4; do
        log=$(mktemp "$dest/$run.XXXXXX")
        if "${cmd[@]}" >"$log" 2>&1; then break; fi
        tail -4 "$log"
        grep -q 'Reused port' "$log" || exit 1
        if [[ "$attempt" == 4 ]];then exit 1;fi
    done
    .bench-env/bin/python - "$BENCH_DATA_DIR" <<'PY'
import sys,pathlib,json
folder=pathlib.Path(sys.argv[1])
r=json.loads(next(folder.glob('*.outcome.json')).read_text())
print(r.get('server_cpu_ms'), r.get('cycles'), r['window'])
assert (r.get('server_cpu_ms') or r.get('cycles') or 0) > 0 and r['window']['gross_j']>0 and all(c['success'] for c in r['clients'])
(folder/'complete').touch()
PY
done
PRIVATE
