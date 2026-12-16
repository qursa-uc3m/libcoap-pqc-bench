#!/bin/bash
set -e
source "$(dirname "$0")/dependencies.sh"
source "$REPO_ROOT/benchmark/groups.sh"
dir="$REPO_ROOT/paho-mqttsn-gateway"
checkout_dependency "$dir" qursa-uc3m/paho.mqtt-sn.embedded-c.wolfssl-pq 102f69037619e283bf080b5e79b792416cc13a9c
ln -sfn "$REPO_ROOT/certs" "$dir/certs"
gateway="$dir/MQTTSNGateway"
apply_benchmark_patch "$dir" "$REPO_ROOT/benchmark/mqttsn-gateway-config/broker-wakeup.patch"

build_gateway() {
    local transport=$1 build="$dir/build.gateway.$1" output="$gateway/bin-$1"
    local args=(-DSENSORNET="$transport")
    if [[ $transport == dtls ]]; then
        require_wolfssl
        install_oqs_header
        apply_benchmark_patch "$dir" "$REPO_ROOT/benchmark/mqttsn-gateway-config/fragmented-hello.patch"
        apply_benchmark_patch "$dir" "$REPO_ROOT/benchmark/mqttsn-gateway-config/experimental-groups.patch"
        apply_benchmark_patch "$dir" "$REPO_ROOT/benchmark/mqttsn-gateway-config/listener.patch"
        args+=(-DSSL_LIB=wolfssl -DWOLFSSL_GROUPS="${ALL_GROUPS//,/:}"
               -DWOLFSSL_LIBRARY="$PREFIX/lib/libwolfssl.so" -DWOLFSSL_INCLUDE_DIR="$PREFIX/include")
    fi
    mkdir -p "$output" "$gateway/bin"
    cmake -S "$dir" -B "$build" "${args[@]}"
    # Upstream writes both transports to one output. Force a relink when switching.
    cmake --build "$build" --target MQTT-SNGateway --clean-first -j "$JOBS"
    cp "$gateway/bin/MQTT-SNGateway" "$output/MQTT-SNGateway.new"
    mv "$output/MQTT-SNGateway.new" "$output/MQTT-SNGateway"
    cp "$REPO_ROOT/benchmark/mqttsn-gateway-config/"*.conf "$output/"
}
case "${1:-both}" in
    both) build_gateway udp; build_gateway dtls; default=dtls ;;
    dtls|udp) build_gateway "$1"; default=$1 ;;
    *) echo "Usage: $0 [both|dtls|udp]" >&2; exit 1 ;;
esac
cp "$gateway/bin-$default/"*.conf "$gateway/bin/"
