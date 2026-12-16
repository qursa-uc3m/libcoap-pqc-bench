#!/bin/bash
set -e
source "$(dirname "$0")/dependencies.sh"

version=v5.9.4-stable
case "${1:-}" in
    --release) version=${2:-$version} ;;
    "") ;;
    --fork) echo "The old liboqs fork lacks the gateway's native DTLS APIs. Use the previous checkout for legacy experiments." >&2; exit 1 ;;
    *) echo "Usage: $0 [--release [tag]]"; [[ $1 == --help || $1 == -h ]]; exit ;;
esac
checkout_dependency "$REPO_ROOT/wolfssl" wolfSSL/wolfssl "$version"
cd "$REPO_ROOT/wolfssl"
./autogen.sh
mkdir -p build-native
cd build-native
# 'all' selects both Kyber and ML-KEM, but key sizes must be explicit.
../configure --prefix="$PREFIX" --enable-all --disable-rpk \
    --enable-dtls --enable-dtls13 --enable-dtls-frag-ch --enable-dtls-mtu \
    --enable-experimental --enable-mlkem=all,512,768,1024 \
    --enable-tls-mlkem-standalone --enable-pqc-hybrids --enable-extra-pqc-hybrids \
    --enable-mldsa --enable-falcon --disable-examples
make -j"$JOBS"
make install
