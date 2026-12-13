# Comparing CPU prefill with llama.cpp

Use the gitlink as the reference for merge gates. To test upstream separately,
set both variables to an isolated checkout and its full commit before building.
Run these commands from the CKE root on Linux.

```bash
git submodule update --init -- third_party/oracles/llama.cpp
export LLAMA_CPP_DIR="$PWD/third_party/oracles/llama.cpp"
export LLAMA_CPP_COMMIT=$(git rev-parse HEAD:third_party/oracles/llama.cpp)
test "$(git -C "$LLAMA_CPP_DIR" rev-parse HEAD)" = "$LLAMA_CPP_COMMIT" || exit 1
cmake -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON -DGGML_OPENMP=OFF
cmake --build "$LLAMA_CPP_DIR/build" -j4 --target ggml ggml-cpu
make -j4
make test
make llamacpp-parity-full
```

Use a separate build per revision. The smoke test compiles
`test-kernel-parity.cpp` directly and leaves upstream sources untouched.
`python scripts/run_llamacpp_rolling_compat.py` checks upstream independently.
The report includes Q4/Q6 production graphs, FP16 attention and GEMM.
Set `CK_LLAMA_ROLLING_CAPTURE_MODEL` to a local supported GGUF for callback
evidence. Missing capture evidence leaves compatibility incomplete.

## Find a slow prompt length

```bash
make test-q4k-prefill-sweep
cp build/q4k-prefill.json build/reference.json
# After rebuilding CKE on the same host, choose an explicit noise budget.
CK_Q4K_BASELINE=build/reference.json CK_Q4K_MAX_REGRESSION_PCT=10 make test-q4k-prefill-sweep
```

This nightly gate uses the CKE prefill dispatcher and GGML repacked CPU
mul_mat with identical Q4_K weights. It checks every FP32 result bit and
rejects nonfinite values. It includes activation conversion and warm graph
execution. Weight preparation is outside the timed region. For each length
the report retains three process runs of seven iterations. A ratio above
one means CKE took longer. The median ratio must stay at or below
`CK_Q4K_LLAMA_MAX_RATIO` (default 2.5). A saved baseline also checks median
CKE milliseconds per length. Keep the CPU idle and use the same affinity,
thread count (`CK_Q4K_PERF_THREADS`, default 4), and GGML binary.
The original 4096-wide gate remains `make test-q4k-q8k-llama-performance`.

For a narrower comparison, `make llamacpp-parity-perf` and
`make llamacpp-parity-perf-large` write `build/q4k.json` and
`build/q4k-large.json`. These use full matrices through C wrappers including
Q8_K packing. They compare with GGML reference packing and row dots, which
can give a different ranking from the repacked graph. Inspect raw samples,
medians and p95 separately for single-token and prefill shapes. Neither
measurement establishes end-to-end model throughput.

## Trace the upstream graph

```bash
make check-llama-patch       # also required by make llamacpp-parity-full
make patch                   # isolated trace build only
make llamacpp-parity-trace   # fresh build, Q4/Q6 replay and trace assertions

```

The trace target prints the log and checkout paths. Each checkout includes
`cke-diagnostics.json` with the gitlink SHA and patch hashes.
The script clones the pinned commit into a fresh build directory, checks
the patch and builds GGML there. Drift fails this build. Only the trace
build understands `CK_GGML_TRACE=1`. Each line records the first node and
operation, output type and dimensions, first input type and width, worker
count, fused span and elapsed microseconds. For a 2D MUL_MAT the output
dimensions start with outputs and tokens. Times include synchronization.
Use traces for attribution and repeat measurements on an unpatched build.
For activation-level checks use `scripts/test_llamacpp_xray_callback_v8.py`.
Legacy debug diffs and standalone dump tools are outside these gates.
