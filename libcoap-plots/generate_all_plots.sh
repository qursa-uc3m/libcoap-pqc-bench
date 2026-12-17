#!/bin/bash
# Accept real session directories instead of a fixed list of historical runs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
python="$here/../.bench-env/bin/python"
[[ -x $python ]] || python=python3
export MPLBACKEND=Agg
if [[ ${1:-} == --classic ]]; then
    exec "$python" "$here/bench-data-plots.py" "$@"
fi
exec "$python" "$here/comprehensive.py" "$@"
