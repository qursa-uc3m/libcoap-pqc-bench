#!/bin/bash
set -e
source "$(dirname "$0")/../../scripts/dependencies.sh"
"$REPO_ROOT/scripts/install_liboqs_for_wolfssl.sh"
openssl="$REPO_ROOT/.deps/openssl"
target="$REPO_ROOT/.deps/openssl-local"
provider="$REPO_ROOT/oqs-provider"
checkout_dependency "$openssl" openssl/openssl openssl-3.6.5
checkout_dependency "$provider" open-quantum-safe/oqs-provider 9b60faa92e846af9d1e840b7c57f74d6d1bc78f5
# Keep certificate tooling separate from the benchmark libraries.
cd "$openssl"
./Configure --prefix="$target" --libdir=lib no-tests "-Wl,-rpath,$target/lib"
make -j"$JOBS"
make install_sw
cmake -S "$provider" -B "$provider/build" -DCMAKE_BUILD_TYPE=Release \
    -DOPENSSL_ROOT_DIR="$target" -DCMAKE_PREFIX_PATH="$PREFIX;$target"
cmake --build "$provider/build" --target oqsprovider -j "$JOBS"
