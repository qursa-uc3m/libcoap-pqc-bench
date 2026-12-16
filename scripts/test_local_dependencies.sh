#!/bin/bash
# Exercise the installed binaries without perf, packet capture or a system broker.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
source "$root/benchmark/groups.sh"
source "$root/certs/config_certs.sh"
signature=${1:-ML_DSA_65}
validate_cert_files "$signature"
IFS=';' read -r cert key ca <<< "$(get_cert_paths "$signature")"
coap="$root/libcoap/build/bin"
gateway="$root/paho-mqttsn-gateway/MQTTSNGateway/bin-dtls/MQTT-SNGateway"
clients="$root/pq-mqtt-sn-clients/build/bin"
export BENCH_DATA_DIR
BENCH_DATA_DIR=$(mktemp -d)
cd "$BENCH_DATA_DIR"
pids=()
cleanup() {
    local status=$?
    for pid in "${pids[@]}"; do
        kill -TERM "$pid" 2>/dev/null || true
    done
    sleep .2
    for pid in "${pids[@]}"; do
        kill -KILL "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    if (( status )); then
        echo "Test failed. See $BENCH_DATA_DIR" >&2
    else
        rm -f -- ./*.log ./*.conf ./*.key ./time_output.txt
        rmdir "$BENCH_DATA_DIR"
    fi
}
trap cleanup EXIT

printf 'listener 31883 127.0.0.1\nallow_anonymous true\n' > broker.conf
mosquitto -c broker.conf -v >broker.log 2>&1 &
pids+=("$!")
"$coap/coap-server" -A ::1 -p 32683 -c "$cert" -j "$key" -n >server.log 2>&1 &
pids+=("$!")
sed -e 's/^BrokerPortNo=.*/BrokerPortNo=31883/' \
    -e 's/^GatewayPortNo=.*/GatewayPortNo=31000/' \
    -e 's/^MulticastPortNo=.*/MulticastPortNo=31884/' \
    -e "s|^DtlsCertsKey=.*|DtlsCertsKey=$cert|" \
    -e "s|^DtlsPrivKey=.*|DtlsPrivKey=$key|" \
    "$root/benchmark/mqttsn-gateway-config/gateway.conf" > gateway.conf
"$gateway" -f "$PWD/gateway.conf" >gateway.log 2>&1 &
pids+=("$!")
sleep 1
kill -0 "${pids[@]}"

if [[ ${BENCH_KEM_BACKEND:-native} == liboqs ]]; then
    ALL_GROUPS=$OQS_GROUPS
fi
IFS=, read -ra groups <<< "$ALL_GROUPS"
for group in "${groups[@]}"; do
    echo "$signature with $group"
    expected=$group
    if [[ $group == P-* ]]; then expected="SECP${group#P-}R1"; fi
    COAP_WOLFSSL_GROUPS="$group" timeout 10 "$coap/coap-client" -v 7 -V 7 \
        -B 6 -w -C "$ca" 'coaps://[::1]:32684/time' >coap.log 2>&1
    grep -Fq 'c:2.05' coap.log
    MQTT_WOLFSSL_GROUPS="$group" timeout 10 "$clients/sn-pub" \
        -h 127.0.0.1 -p 31000 -t -A "$ca" >mqtt.log 2>&1
    for log in coap.log mqtt.log; do
        grep -Fq "Negotiated DTLSv1.3 group $expected" "$log"
        if [[ ${BENCH_KEM_BACKEND:-native} == liboqs ]]; then
            grep -q 'liboqs keygen' "$log"
            grep -q 'liboqs decaps' "$log"
        fi
    done
done
if [[ ${BENCH_KEM_BACKEND:-native} == liboqs ]]; then
    for log in server.log gateway.log; do
        [[ $(grep -c 'liboqs encaps' "$log") -ge ${#groups[@]} ]]
    done
fi
MQTT_WOLFSSL_GROUPS=ML_KEM_768 timeout 10 "$clients/sn-sub" \
    -h 127.0.0.1 -p 31000 -t -A "$ca" >subscriber.log 2>&1
grep -q 'Received SUBSCRIBE' broker.log
[[ $(grep -c 'Received PUBLISH' broker.log) == "${#groups[@]}" ]]
[[ $(wc -l < time_output.txt) == $((2 * ${#groups[@]} + 1)) ]]
echo "CoAP, MQTT-SN publish/subscribe and timing checks passed."
