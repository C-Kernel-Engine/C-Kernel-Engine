# CPU runtime performance history

The runtime benchmarks append to `runtime_trials_v1` in the planner's SQLite
file. Set `CK_PERFORMANCE_LEDGER` to override
`$XDG_CACHE_HOME/ck-engine/performance-ledger.sqlite3` (default cache
`~/.cache`). Existing projection and workflow tables are left intact.
The primary key hashes the canonical JSON record. Inserts are idempotent for
identical evidence. Completed measurements are written after timing. Failed
processes and incomplete output raise errors. A finite numerical mismatch
retains the samples with an unscored verdict.

```sh
python benchmarks/runtime_ledger.py --family qwen3.8
python benchmarks/runtime_ledger.py --export "$TRIAL_ID" > trial.json
```

The paired CKE benchmark records its two builds without external ranking. The
Qwen3-VL receipt comparison scores fresh CLI process latency only after every
answer passes the receipt check. The three-engine attention comparison checks
every FP32 output element, then compares medians. With at least five equal-length
sample sets, a ratio of CKE latency over the faster rival's latency at most
1.05 passes. A ratio below one means CKE ran faster. Treat verdicts as scoped
to a single shape, machine, build and workload. These records never authorize
a dispatch change. Keep raw samples and rerun on idle cores before promotion.

## Rebuild the external probes

Use the project llama.cpp pin c0c90515ab6c9f3c891e6a8e138d6f5a55d83c61
and ik_llama.cpp 2bdaeff87b60f04b25577d7fc27b01fe4124243b. Set LLAMA and
IK to the corresponding trusted source directories. The adapters run in separate
processes to isolate the two GGML ABIs. Neither library enters production CKE.

```sh
make build/libckernel_engine.so
for item in upstream ik-build; do
    source_dir="$LLAMA"
    if [ "$item" = ik-build ]; then source_dir="$IK"; fi
    cmake -S "$source_dir" -B "build/$item" -DGGML_NATIVE=ON \
        -DGGML_CUDA=OFF -DGGML_BLAS=OFF -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
    cmake --build "build/$item" -j4 --target ggml
done
g++ -O3 -I"$LLAMA/ggml/include" benchmarks/bench_llama_long_gqa.cpp \
    -Lbuild/upstream/bin -Wl,-rpath,"$PWD/build/upstream/bin" \
    -lggml -lggml-cpu -lggml-base -o build/llama-gqa
g++ -O3 -DCK_BENCH_IK -I"$IK/ggml/include" benchmarks/bench_llama_long_gqa.cpp \
    -Lbuild/ik-build/ggml/src -Wl,-rpath,"$PWD/build/ik-build/ggml/src" \
    -lggml -o build/ik-gqa
OPENBLAS_NUM_THREADS=1 taskset -c 0-14:2 python benchmarks/compare_runtime_gqa.py \
    --llama build/llama-gqa --ik build/ik-gqa --library build/libckernel_engine.so \
    --family qwen3.8 --rows 471 --past 4097 --kv-alignment 128 --rounds 9 --seed 73 \
    --require-target
```

Choose CPU IDs from the machine's physical topology. Each round rotates engine
order and warms each engine before one timed call. The reference timers cover
GGML graph compute. CKE times its auto workspace ABI including the ctypes call.
Both exclude file I/O, tensor preparation and output validation. Reference arrays
are transposed to head-major layout outside timing. Only use trusted local binaries.
Record separate hashes for each adapter, linked GGML libraries and CKE.

The numerical screen requires exact CKE replay and reference agreement within
absolute tolerance 1e-5 plus relative tolerance 1e-4. This is a benchmark
screen only. It does not replace a model's independent numerical contract.
For 471 new rows following 4097 prior rows, ik_llama.cpp differed by 0.00374
at exact-sized capacity 4568. Setting physical capacity to 4608, masking every
extra slot and keeping active positions unchanged brought the maximum difference
below 5e-7 on the two tested hosts at seed 42. Preserve both rows.

Use 24 query heads, four KV heads and width 256 for the Qwen3.8 example
and the 4096-row Qwen4 experimental fixture. For Muse Glimmer 1.5 geometry
use `--heads 32 --kv-heads 2 --dim 128`. The latter uses synthetic FP16
cache attention. Its actual ring-cache execution needs a separate workload.
No checkpoint, logits, training step or tool session is measured by this probe.
