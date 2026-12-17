#!/bin/bash
set -e
source "$(dirname "$0")/dependencies.sh"

case "${1:-paho}" in
    wolfmqtt) exec "$REPO_ROOT/scripts/install_wolfmqtt_clients.sh" ;;
    both) "$REPO_ROOT/scripts/install_wolfmqtt_clients.sh" ;;
    paho) ;;
    *) echo "Usage: $0 [paho|wolfmqtt|both]" >&2; exit 1 ;;
esac

require_wolfssl
install_oqs_header
dir="$REPO_ROOT/paho-mqttsn-pqc-clients"
checkout_dependency "$dir" qursa-uc3m/paho-mqttsn-pqc-clients 93eca24fbedbefa349fc9890ba1de9e08c71e3a2
apply_benchmark_patch "$dir" "$REPO_ROOT/benchmark/mqttsn-clients-patches/paho-retry.patch"
# Reuse the gateway's packet sources only when they match the client's
# Eclipse Paho pin (4c9da82). Otherwise let CMake fetch that pin.
gateway="$REPO_ROOT/paho-mqttsn-gateway"
packet_tree=5ecb9542e04bb6aab021116d5f978042e17062f2
paho_source=
if [[ -e "$gateway/.git" && -d "$gateway/MQTTSNPacket/src" ]] &&
   [[ $(git -C "$gateway" rev-parse HEAD:MQTTSNPacket/src) == "$packet_tree" ]] &&
   git -C "$gateway" diff --quiet HEAD -- MQTTSNPacket/src &&
   [[ -z $(git -C "$gateway" ls-files --others -- MQTTSNPacket/src) ]]; then
    paho_source=$gateway
fi
cmake -S "$dir" -B "$dir/build" \
    -DPAHO_SOURCE_DIR="$paho_source" -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$dir/build/lib" \
    -DBUILD_TESTING=ON -DWOLFSSL_INCLUDE_DIR="$PREFIX/include" -DWOLFSSL_LIBRARY="$PREFIX/lib/libwolfssl.so" \
    -DWOLFSSL_CONTEXT_SOURCE="$REPO_ROOT/benchmark/oqs/mqttsn-context.cpp"
cmake --build "$dir/build" -j "$JOBS"
ctest --test-dir "$dir/build" --output-on-failure
