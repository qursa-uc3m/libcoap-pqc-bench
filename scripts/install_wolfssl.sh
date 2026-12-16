#!/bin/bash
set -e
source "$(dirname "$0")/dependencies.sh"

version=v5.9.4-stable
case "${1:-}" in
    --release) version=${2:-$version} ;;
    --experimental-oqs)
        [[ $# == 1 || ( $# == 2 && $2 == --trace-dtls ) ]] || exit 1 ;;
    "") ;;
    --fork) echo "The old liboqs fork lacks the gateway's native DTLS APIs. Use the previous checkout for legacy experiments." >&2; exit 1 ;;
    *) echo "Usage: $0 [--release [tag] | --experimental-oqs [--trace-dtls]]"; [[ $1 == --help || $1 == -h ]]; exit ;;
esac
checkout_dependency "$REPO_ROOT/wolfssl" wolfSSL/wolfssl "$version"
profile=(--enable-all --disable-rpk --enable-pqc-hybrids --enable-extra-pqc-hybrids
         --enable-mldsa --enable-falcon)
if [[ ${1:-} == --experimental-oqs ]]; then
    groups="$REPO_ROOT/.deps/wolfssl-oqs-groups"
    revision=$(<"$REPO_ROOT/benchmark/oqs/groups.rev")
    checkout_oqs_extension "$groups" "${WOQS_GROUPS_REPO:-qursa-uc3m/wolfssl-oqs-groups}" "$revision"
    checkout_dependency "$REPO_ROOT/liboqs" open-quantum-safe/liboqs 0.17.0
    if [[ ${2:-} == --trace-dtls ]]; then
        # Compose patches in a private export. Keep both pinned checkouts clean.
        diagnostic=$(mktemp -d "$REPO_ROOT/.deps/record-trace.XXXXXXXX")
        trap 'rm -rf -- "$diagnostic"' EXIT
        git -C "$groups" archive "$revision" | tar -x -C "$diagnostic"
        groups=$diagnostic
        cat "$REPO_ROOT/benchmark/wolfssl-patches/5.9.4/records.patch" >> "$groups/versions/5.9.4/groups.patch"
    fi
    # Export pristine tagged snapshots. The project's own pins must match.
    WOLFSSL_VERSION=5.9.4 WOLFSSL_SOURCE="$REPO_ROOT/wolfssl" LIBOQS_SOURCE="$REPO_ROOT/liboqs" \
        PREFIX="$PREFIX" JOBS="$JOBS" OQS_TRACE=1 BUILD_ROOT="$REPO_ROOT/.deps/woqs-build" \
        "$groups/scripts/build.sh" "${profile[@]}"
    mkdir -p "$PREFIX/share"
    printf '%s %s\n' "$revision" "$(sha256sum "$PREFIX/lib/libwolfssl.so" | cut -d' ' -f1)" \
        > "$PREFIX/share/woqs-groups.rev"
    if [[ ${2:-} == --trace-dtls ]]; then
        sha256sum "$PREFIX/lib/libwolfssl.so" | cut -d' ' -f1 > "$PREFIX/share/dtls-trace.sha256"
    fi
    exit 0
fi
cd "$REPO_ROOT/wolfssl"
./autogen.sh
mkdir -p build-native
cd build-native
# 'all' selects both Kyber and ML-KEM, but key sizes must be explicit.
../configure --prefix="$PREFIX" "${profile[@]}" \
    --enable-dtls --enable-dtls13 --enable-dtls-frag-ch --enable-dtls-mtu \
    --enable-experimental --enable-mlkem=all,512,768,1024 \
    --enable-tls-mlkem-standalone --disable-examples
make -j"$JOBS"
make install
