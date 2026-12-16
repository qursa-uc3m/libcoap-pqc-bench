#!/bin/bash
set -e
source "$(dirname "$0")/dependencies.sh"
dir="$REPO_ROOT/libcoap"
install_dir="$dir/build"
backend=openssl
mode=default
skip_clone=false
for arg in "$@"; do
    case "$arg" in
        wolfssl) backend=wolfssl ;;
        --skip-clone) skip_clone=true ;;
        --install-dir=*) install_dir=$(realpath -m "${arg#*=}") ;;
        --install-mode=*) mode=${arg#*=} ;;
        --groups-spec=*) groups=${arg#*=} ;;
        --sigalgs-spec) echo "Choose the PKI certificate with run_benchmarks.sh -signatures instead." >&2; exit 1 ;;
        --custom-server) CPPFLAGS="${CPPFLAGS:-} -DINITIAL_EXAMPLE_SIZE=500" ;;
        *) echo "Unknown option: $arg" >&2; exit 1 ;;
    esac
done
if [[ $backend == wolfssl ]]; then
    require_wolfssl
    install_oqs_header
fi
if [[ -n ${groups:-} ]]; then
    CPPFLAGS="${CPPFLAGS:-} -DCOAP_${backend^^}_GROUPS=\\\"$groups\\\""
fi
export CPPFLAGS
if ! $skip_clone; then
    checkout_dependency "$dir" obgm/libcoap 0e4d76502cff2183e781af34f03d3b86e69145b0
fi
patches="$REPO_ROOT/benchmark/libcoap-patches"
if ! git -C "$dir" apply --reverse --check "$patches/events.patch" 2>/dev/null; then
    apply_benchmark_patch "$dir" "$patches/benchmark.patch"
    apply_benchmark_patch "$dir" "$patches/events.patch"
fi
CPPFLAGS="-I$REPO_ROOT/benchmark ${CPPFLAGS:-}"
cd "$dir"
if [[ $mode == default ]]; then
    ./autogen.sh
    ./configure --prefix="$install_dir" --enable-dtls "--with-$backend" \
        --disable-manpages --disable-doxygen --enable-tests
    make -j"$JOBS"
    make install
else
    cmake -S . -B build-cmake -DENABLE_DTLS=ON -DDTLS_BACKEND="$backend" \
        -DCMAKE_INSTALL_PREFIX="$install_dir" -DCMAKE_INSTALL_RPATH="$PREFIX/lib;$install_dir/lib" \
        -DCMAKE_C_FLAGS="${CPPFLAGS:-}" -DENABLE_EXAMPLES=ON
    cmake --build build-cmake -j "$JOBS"
    cmake --install build-cmake
fi
