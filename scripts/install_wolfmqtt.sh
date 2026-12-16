#!/bin/bash
set -e
source "$(dirname "$0")/dependencies.sh"
require_wolfssl
checkout_dependency "$REPO_ROOT/wolfMQTT" wolfSSL/wolfMQTT v2.2.0
cd "$REPO_ROOT/wolfMQTT"
./autogen.sh
./configure --prefix="$PREFIX" --with-libwolfssl-prefix="$PREFIX" --enable-sn
make -j"$JOBS"
make install
