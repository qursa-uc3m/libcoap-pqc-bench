#!/bin/bash
# Shared liboqs subset for the certificate provider and optional DTLS callback.
set -e
source "$(dirname "$0")/dependencies.sh"
dir="$REPO_ROOT/liboqs"
checkout_dependency "$dir" open-quantum-safe/liboqs 0.17.0
cmake -S "$dir" -B "$dir/build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DOQS_BUILD_ONLY_LIB=ON -DOQS_USE_OPENSSL=OFF \
    -DOQS_MINIMAL_BUILD='SIG_falcon_512;SIG_falcon_1024;SIG_ml_dsa_44;SIG_ml_dsa_65;SIG_ml_dsa_87;KEM_ml_kem_512;KEM_ml_kem_768;KEM_ml_kem_1024'
cmake --build "$dir/build" -j "$JOBS"
cmake --install "$dir/build"

if [[ -f "$PREFIX/include/wolfssl/options.h" ]]; then
    callback="$REPO_ROOT/.deps/wolfssl-oqs-callback"
    revision=$(<"$REPO_ROOT/benchmark/oqs/woqs.rev")
    checkout_oqs_extension "$callback" "${WOQS_REPO:-qursa-uc3m/wolfssl-oqs-callback}" "$revision"
    # Compile against the exact wolfSSL and static liboqs used by this build.
    "${CC:-cc}" -std=c11 -O2 -Wall -Wextra -fPIC -shared \
        -I"$callback/include" -I"$PREFIX/include" -DWOQS_REVISION="\"$revision\"" \
        "$REPO_ROOT/benchmark/oqs/adapter.c" "$callback/src/woqs.c" "$PREFIX/lib/liboqs.a" \
        -L"$PREFIX/lib" -Wl,-rpath,"$PREFIX/lib" -Wl,-z,defs -lwolfssl -lm \
        -o "$PREFIX/lib/bench_oqs.so.new"
    mv "$PREFIX/lib/bench_oqs.so.new" "$PREFIX/lib/bench_oqs.so"
fi
