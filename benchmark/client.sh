#!/bin/bash
# Keep GNU parallel, background and sequential runs on the same logging path.
set -eu
export BENCH_CLIENT=$1
export BENCH_DATA_DIR="$BENCH_DATA_DIR/clients/$1"
shift
rc=0
"$@" >"$BENCH_DATA_DIR/client.log" 2>&1 || rc=$?
printf '%s\n' "$rc" >"$BENCH_DATA_DIR/status"
