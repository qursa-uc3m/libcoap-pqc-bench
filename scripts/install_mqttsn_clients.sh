#!/bin/bash
set -e
source "$(dirname "$0")/dependencies.sh"
require_wolfssl
install_oqs_header
if [[ ! -e "$PREFIX/lib/libwolfmqtt.so" ]]; then
    "$REPO_ROOT/scripts/install_wolfmqtt.sh"
fi
dir="$REPO_ROOT/pq-mqtt-sn-clients"
checkout_dependency "$dir" qursa-uc3m/pq-mqtt-sn-clients 8ab2a4bbb2f0a5b472443ab3841a25c65027319a
patches="$REPO_ROOT/benchmark/mqttsn-clients-patches"
for file in sn-pub.c sn-sub.c; do
    if ! cmp -s "$patches/$file" "$dir/src/$file"; then
        git -C "$dir" diff --quiet HEAD -- "src/$file" || {
            echo "Local changes in $dir/src/$file. Preserve these before rebuilding." >&2
            exit 1
        }
        cp "$patches/$file" "$dir/src/"
    fi
done
apply_benchmark_patch "$dir" "$patches/wolfssl.patch"
# Background clients must not poll a closed stdin while waiting for DTLS.
cmake -S "$dir" -B "$dir/build" -DCMAKE_C_FLAGS=-DWOLFMQTT_NO_STDIN_CAP \
    -DWOLFSSL_INCLUDE_DIR="$PREFIX/include" -DWOLFSSL_LIBRARY="$PREFIX/lib/libwolfssl.so" \
    -DWOLFMQTT_INCLUDE_DIR="$PREFIX/include" -DWOLFMQTT_LIBRARY="$PREFIX/lib/libwolfmqtt.so"
cmake --build "$dir/build" -j "$JOBS"
