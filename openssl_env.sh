#!/bin/bash
# Source this file for the local OpenSSL 3 CLI and its certificate providers.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export OPENSSL_DIR="$REPO_ROOT/.deps/openssl-local"
export OPENSSL_MODULES="${PROVIDER_PATH:-$REPO_ROOT/oqs-provider/build/lib}"
export OPENSSL_CONF="$REPO_ROOT/certs/oqs_prov_install/openssl.cnf"
export PATH="$OPENSSL_DIR/bin:$PATH"
