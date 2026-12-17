#!/bin/bash
set -e
source "$(dirname "$0")/dependencies.sh"
require_wolfssl
install_oqs_header
if ! sha256sum --check --status "$PREFIX/share/wolfmqtt-dtls.sha256" 2>/dev/null; then
    "$REPO_ROOT/scripts/install_wolfmqtt.sh"
fi
dir="$REPO_ROOT/pq-mqtt-sn-clients"
checkout_dependency "$dir" qursa-uc3m/pq-mqtt-sn-clients 8ab2a4bbb2f0a5b472443ab3841a25c65027319a
patches="$REPO_ROOT/benchmark/mqttsn-clients-patches"
for file in sn-pub.c sn-sub.c; do
    if ! cmp -s "$patches/$file" "$dir/src/$file"; then
        # Permit upgrades from our previous timing hooks without replacing user edits.
        previous=7f6ffed11fada9b4b89d7bd32359a78d73aea5fe9fcd04e7df309d047a0b498f
        if [[ $file == sn-sub.c ]]; then previous=e8366058f36288a410885c7f91572d87765289483413a0514fe2a80182b59ceb; fi
        single_send=82adfd42d4031027ae653134d5b98d6d6c4ad428e4339c0ea70164a89a753a76
        if [[ $file == sn-sub.c ]]; then single_send=087078a52cab2a05aceaba4587b057a64ff9af46dcd0bdb06b0cb4cab7234eb4; fi
        current=$(sha256sum "$dir/src/$file" | cut -d' ' -f1)
        [[ $current == "$previous" || $current == "$single_send" ]] ||
        git -C "$dir" diff --quiet HEAD -- "src/$file" || {
            echo "Local changes in $dir/src/$file. Preserve these before rebuilding." >&2
            exit 1
        }
        cp "$patches/$file" "$dir/src/"
    fi
done
apply_benchmark_patch "$dir" "$patches/wolfssl.patch"
apply_benchmark_patch "$dir" "$patches/socket.patch"
# Background clients must not poll a closed stdin while waiting for DTLS.
cmake -S "$dir" -B "$dir/build" -DCMAKE_C_FLAGS=-DWOLFMQTT_NO_STDIN_CAP \
    -DWOLFSSL_INCLUDE_DIR="$PREFIX/include" -DWOLFSSL_LIBRARY="$PREFIX/lib/libwolfssl.so" \
    -DWOLFMQTT_INCLUDE_DIR="$PREFIX/include" -DWOLFMQTT_LIBRARY="$PREFIX/lib/libwolfmqtt.so"
cmake --build "$dir/build" -j "$JOBS"
