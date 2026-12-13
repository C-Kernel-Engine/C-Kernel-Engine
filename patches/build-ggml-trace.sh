#!/usr/bin/env bash
# Apply only to a fresh snapshot of the selected commit.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
repo=${LLAMA_CPP_DIR:-"$root/llama.cpp"}
patch="$root/patches/ggml-cpu-trace.patch"
[[ -e "$repo/.git" ]] || { echo "Missing llama.cpp checkout at $repo" >&2; exit 1; }
sha=$(git -C "$repo" rev-parse HEAD)
mkdir -p "$root/build"
out=$(mktemp -d "$root/build/ggml-trace.${sha:0:10}.XXXXXX")
git clone --quiet --local --no-checkout "$repo" "$out"
git -C "$out" checkout --quiet --detach "$sha"
git -C "$out" apply --check "$patch"
git -C "$out" apply "$patch"
cmake -S "$out" -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DGGML_NATIVE=ON -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build "$out/build" -j "${JOBS:-4}" --target ggml ggml-cpu
echo "Trace checkout: $out"
