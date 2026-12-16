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
cmake -S "$dir" -B "$dir/build" \
    -DPAHO_SOURCE_DIR= -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$dir/build/lib" \
    -DBUILD_TESTING=ON -DWOLFSSL_INCLUDE_DIR="$PREFIX/include" -DWOLFSSL_LIBRARY="$PREFIX/lib/libwolfssl.so" \
    -DWOLFSSL_CONTEXT_SOURCE="$REPO_ROOT/benchmark/oqs/mqttsn-context.cpp"
cmake --build "$dir/build" -j "$JOBS"
ctest --test-dir "$dir/build" --output-on-failure
