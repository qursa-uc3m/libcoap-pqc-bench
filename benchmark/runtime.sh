# Keep the existing shell entry points and config.env overrides.
set -e
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$root/certs/config_certs.sh"
measurement=${MEASURE_ENERGY-}
set -a
source "$root/config.env"
if [[ -f "$root/config.local.env" ]]; then source "$root/config.local.env"; fi
set +a
if [[ -n $measurement ]]; then export MEASURE_ENERGY=$measurement; fi
for arg in "$@"; do
    if [[ $arg == -list-certs ]]; then list_cert_configs; exit; fi
done
for name in "${!CERT_CONFIGS[@]}"; do
    export "BENCH_CERT_$name=${CERT_CONFIGS[$name]}"
done
python="$root/.bench-env/bin/python"
if [[ ! -x $python ]]; then python=python3; fi
exec "$python" "$root/benchmark/runner.py" "$@"
