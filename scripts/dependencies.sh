# Shared by the native installers. Keep installations inside this checkout.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PREFIX="$REPO_ROOT/.deps/local"
JOBS="${JOBS:-$(nproc)}"
export PKG_CONFIG_PATH="$PREFIX/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
export CMAKE_PREFIX_PATH="$PREFIX${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
export LDFLAGS="-L$PREFIX/lib -Wl,-rpath,$PREFIX/lib ${LDFLAGS:-}"

# Fetch only when the pinned revision is absent. Never merge a moving branch
# into a benchmark checkout or replace a user's uncommitted changes.
checkout_dependency() {
    local dir=$1 repo=$2 ref=$3 commit
    if [[ ! -e "$dir/.git" ]]; then
        if [[ $ref =~ ^[0-9a-f]{40}$ ]]; then
            git clone --depth 1 "https://github.com/$repo.git" "$dir"
        else
            git clone --depth 1 --branch "$ref" "https://github.com/$repo.git" "$dir"
        fi
    fi
    if ! commit=$(git -C "$dir" rev-parse --verify --quiet "$ref^{commit}"); then
        git -C "$dir" fetch --depth 1 "https://github.com/$repo.git" "$ref"
        commit=$(git -C "$dir" rev-parse 'FETCH_HEAD^{commit}')
    fi
    if [[ $(git -C "$dir" rev-parse HEAD) != "$commit" ]]; then
        git -C "$dir" switch --detach "$commit"
    fi
}

apply_benchmark_patch() {
    local dir=$1 patch=$2
    if ! git -C "$dir" apply --reverse --check "$patch" 2>/dev/null; then
        git -C "$dir" apply "$patch"
    fi
}

require_wolfssl() {
    export LDFLAGS="$LDFLAGS -ldl"
    if [[ ! -f "$PREFIX/lib/pkgconfig/wolfssl.pc" ]]; then
        echo "Build the local wolfSSL first with scripts/install_wolfssl.sh" >&2
        exit 1
    fi
    install -m 644 "$REPO_ROOT/benchmark/bench_events.h" "$PREFIX/include/bench_events.h"
}

install_oqs_header() {
    {
        printf '#define BENCH_OQS_PATH "%s/lib/bench_oqs.so"\n' "$PREFIX"
        cat "$REPO_ROOT/benchmark/oqs/bench_oqs.h"
    } > "$PREFIX/include/bench_oqs.h"
}

# Check source identity before running an external build or compiling a callback.
checkout_oqs_extension() {
    local dir=$1 repo=$2 revision=$3
    [[ $revision =~ ^[0-9a-f]{40}$ ]] || { echo "Invalid revision for $repo" >&2; exit 1; }
    checkout_dependency "$dir" "$repo" "$revision"
    if [[ $(git -C "$dir" rev-parse HEAD) != "$revision" ]] ||
       [[ -n $(git -C "$dir" status --porcelain) ]]; then
        echo "Expected clean $repo sources at $revision in $dir" >&2
        exit 1
    fi
}
