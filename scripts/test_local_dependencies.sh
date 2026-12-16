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
source "$root/benchmark/mqttsn-client.sh"
clients="$root/$mqttsn_client_dir/build/bin"
if [[ ${BENCH_MQTTSN_CLIENT:-paho} == paho && -x "$root/pq-mqtt-sn-clients/build/bin/sn-pub" ]]; then
    python3 "$root/$mqttsn_client_dir/tests/wire.py" "$root/pq-mqtt-sn-clients/build/bin" \
        Wire.test_publish Wire.test_subscribe
fi
export BENCH_DATA_DIR
BENCH_DATA_DIR=$(mktemp -d)
cd "$BENCH_DATA_DIR"
pids=()
gateway_pid=
backend=${BENCH_KEM_BACKEND:-native}
unset MQTTSN_DTLS_GROUPS
case "$backend" in
    native) ;;
    liboqs)
        ALL_GROUPS=$OQS_GROUPS
        revision=$(<"$root/benchmark/oqs/woqs.rev")
        ;;
    oqs-experimental)
        ALL_GROUPS=$EXPERIMENTAL_GROUPS
        # These groups call liboqs directly, without the ML-KEM callback.
        unset BENCH_KEM_BACKEND
        export COAP_WOLFSSL_GROUPS=${ALL_GROUPS//,/:}
        export MQTTSN_DTLS_GROUPS=$COAP_WOLFSSL_GROUPS
        ;;
    *) echo "Invalid KEM backend $backend" >&2; exit 1 ;;
esac
cleanup() {
    local status=$?
    # Paho's worker loops handle SIGINT. Let the gateway release its
    # shared-memory keys before a subsequent benchmark reuses the directory.
    if [[ -n ${gateway_pid:-} ]]; then
        kill -INT "$gateway_pid" 2>/dev/null || true
        for ((i=0; i<100; i++)); do
            kill -0 "$gateway_pid" 2>/dev/null || break
            sleep .1
        done
    fi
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
"$coap/coap-server" -A 127.0.0.1 -p 32683 -c "$cert" -j "$key" -n >server.log 2>&1 &
pids+=("$!")
sed -e 's/^BrokerPortNo=.*/BrokerPortNo=31883/' \
    -e 's/^GatewayPortNo=.*/GatewayPortNo=31000/' \
    -e 's/^MulticastPortNo=.*/MulticastPortNo=31884/' \
    -e "s|^DtlsCertsKey=.*|DtlsCertsKey=$cert|" \
    -e "s|^DtlsPrivKey=.*|DtlsPrivKey=$key|" \
    "$root/benchmark/mqttsn-gateway-config/gateway.conf" > gateway.conf
MQTTSN_DTLS_BIND=127.0.0.1 MQTTSN_DTLS_TRACE=1 "$gateway" -f "$PWD/gateway.conf" >gateway.log 2>&1 &
gateway_pid=$!
pids+=("$gateway_pid")
sleep 1
kill -0 "${pids[@]}"

IFS=, read -ra groups <<< "$ALL_GROUPS"
for group in "${groups[@]}"; do
    echo "$signature with $group"
    expected=$group
    if [[ $group == P-* ]]; then expected="SECP${group#P-}R1"; fi
    COAP_WOLFSSL_GROUPS="$group" timeout 10 "$coap/coap-client" -v 7 -V 7 \
        -B 6 -w -C "$ca" 'coaps://127.0.0.1:32684/time' >coap.log 2>&1
    grep -Fq 'c:2.05' coap.log
    MQTT_WOLFSSL_GROUPS="$group" timeout 10 "$clients/sn-pub" \
        -h 127.0.0.1 -p 31000 -t -A "$ca" >mqtt.log 2>&1
    grep -Fq "DTLS accepted version=DTLSv1.3 group=$expected " gateway.log
    for log in coap.log mqtt.log; do
        grep -Fq "Negotiated DTLSv1.3 group $expected" "$log"
        if [[ $backend == liboqs ]]; then
            grep -Fq "wolfssl-oqs-callback $revision" "$log"
        fi
        if [[ $backend != native ]]; then
            grep -q 'liboqs keygen' "$log"
            grep -q 'liboqs decaps' "$log"
        fi
    done
done
if [[ $backend != native ]]; then
    for log in server.log gateway.log; do
        if [[ $backend == liboqs ]]; then
            grep -Fq "wolfssl-oqs-callback $revision" "$log"
        fi
        [[ $(grep -c 'liboqs encaps' "$log") -ge ${#groups[@]} ]]
    done
fi
subscriber_group=ML_KEM_768
if [[ $backend == oqs-experimental ]]; then subscriber_group=HQC_1; fi
MQTT_WOLFSSL_GROUPS="$subscriber_group" timeout 10 "$clients/sn-sub" \
    -h 127.0.0.1 -p 31000 -t -A "$ca" >subscriber.log 2>&1
grep -Fq "Negotiated DTLSv1.3 group $subscriber_group" subscriber.log
grep -q 'Received SUBSCRIBE' broker.log
[[ $(grep -c 'Received PUBLISH' broker.log) == "${#groups[@]}" ]]
[[ $(wc -l < time_output.txt) == $((2 * ${#groups[@]} + 1)) ]]
echo "CoAP, MQTT-SN publish/subscribe and timing checks passed."
