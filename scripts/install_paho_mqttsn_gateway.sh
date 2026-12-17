#!/bin/bash
set -e
source "$(dirname "$0")/dependencies.sh"
source "$REPO_ROOT/benchmark/groups.sh"

case "${1:-both}" in
    both) transports=(udp dtls) ;;
    dtls|udp) transports=("$1") ;;
    *) echo "Usage: $0 [both|dtls|udp]" >&2; exit 1 ;;
esac
dir="$REPO_ROOT/paho-mqttsn-gateway"
revision=8a7bb20674d48dec1838777bb410ddb86d46bc30
patch="$REPO_ROOT/benchmark/mqttsn-clients-patches/gateway-connect.patch"
if [[ -e "$dir/.git" ]] && ! git -C "$dir" diff --quiet HEAD -- &&
   ! git -C "$dir" diff HEAD -- | cmp -s - "$patch"; then
    echo "Gateway checkout contains local changes or legacy patches. Move it aside before rebuilding." >&2
    exit 1
fi
checkout_dependency "$dir" qursa-uc3m/paho.mqtt-sn.embedded-c.wolfssl-pq "$revision"
if [[ $(git -C "$dir" rev-parse HEAD) != "$revision" ]]; then
    echo "Expected gateway revision $revision" >&2
    exit 1
fi

apply_benchmark_patch "$dir" "$patch"

build_gateway() {
    local transport=$1 build="$dir/build.gateway.$1" name binary output
    local args=(-DSENSORNET="$transport")
    if [[ $transport == dtls ]]; then
        require_wolfssl
        install_oqs_header
        args+=(-DSSL_LIB=wolfssl -DWOLFSSL_GROUPS="${ALL_GROUPS//,/:}"
               -DWOLFSSL_CONTEXT_SOURCE="$REPO_ROOT/benchmark/oqs/mqttsn-context.cpp"
               -DWOLFSSL_LIBRARY="$PREFIX/lib/libwolfssl.so" -DWOLFSSL_INCLUDE_DIR="$PREFIX/include")
    else
        args+=(-DSSL_LIB=openssl)
    fi
    cmake -S "$dir" -B "$build" "${args[@]}"
    # Upstream writes both transports to one output. Force a relink when switching.
    cmake --build "$build" --target MQTT-SNGateway MQTT-SN2Gateway --clean-first -j "$JOBS"
    for name in MQTTSNGateway MQTTSN2Gateway; do
        binary=${name/MQTT/MQTT-}
        output="$dir/$name/bin-$transport"
        mkdir -p "$output"
        cp "$dir/$name/bin/$binary" "$output/$binary.new"
        mv "$output/$binary.new" "$output/$binary"
        cp "$REPO_ROOT/benchmark/mqttsn-gateway-config/"*.conf "$output/"
        cp "$output/"*.conf "$dir/$name/bin/"
    done
}

for transport in "${transports[@]}"; do
    build_gateway "$transport"
done
