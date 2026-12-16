#!/bin/bash
# Keep experimental algorithms separate from the protocol and provider builds.
set -e
source "$(dirname "$0")/dependencies.sh"
dir="$REPO_ROOT/liboqs"
checkout_dependency "$dir" open-quantum-safe/liboqs 0.17.0
build="$REPO_ROOT/.deps/oqs-tools"
cmake -S "$dir" -B "$build" -DCMAKE_BUILD_TYPE=Release -DOQS_USE_OPENSSL=OFF \
    -DOQS_MINIMAL_BUILD="${OQS_ALGORITHMS-KEM_hqc_1;KEM_hqc_3;KEM_hqc_5;KEM_ml_kem_768;SIG_ml_dsa_65}"
cmake --build "$build" -j "$JOBS" --target test_kem test_sig speed_kem speed_sig
echo "Tools in $build/tests"
