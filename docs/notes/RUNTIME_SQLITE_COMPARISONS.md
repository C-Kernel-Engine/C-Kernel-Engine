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

## Run the nine-case CPU gate

```sh
taskset -c 0-14:2 benchmarks/check_runtime_gqa.sh \
    --llama build/llama-gqa --ik build/ik-gqa --library build/libckernel_engine.so \
    > build/gqa-matrix.jsonl
```

Use eight physical cores on one host without competing jobs. The gate continues
after individual failures and exits nonzero for any gap, missing measurement or
numerical failure. Inspect stderr and require nine rows. Keep the unpadded
4568-slot diagnostic separate until the cross-engine discrepancy is explained.
Latency ratio is median CKE time divided by the lower of the two reference
medians. Smaller is better. The pass threshold is 1.05 inclusive.

### December 28 CPU measurements

The first seven cases used nine rotations at seed 73. The two longest
histories used six at seed 76. Both hosts used eight workers. The candidate
included the causal tile skip and FP16 packing changes built on f11449cc4f.
The ledger fingerprints the actual binaries. The Ryzen host used CPUs 8-15.

| Geometry | New rows | History | i7-14700T | Ryzen 9950X3D |
| --- | ---: | ---: | ---: | ---: |
| Muse Glimmer | 128 | 0 | 1.409 | 0.754 |
| Muse Glimmer | 512 | 0 | 0.916 | 0.647 |
| Qwen3.8 | 512 | 0 | 0.744 | 0.553 |
| Qwen3.8 | 1024 | 0 | 0.750 | 0.541 |
| Qwen3.8 | 128 | 4096 | 0.900 | 0.995 |
| Qwen3.8 padded | 471 | 4097 | 0.700 | 1.029 |
| Qwen4 experimental | 4096 | 0 | 0.624 | 0.500 |
| Qwen3.8 | 128 | 16384 | 0.770 | 1.074 |
| Qwen3.8 | 128 | 32768 | 0.896 | 0.991 |

All 18 matched llama.cpp bitwise and passed the ik_llama.cpp numerical
screen. The two misses returned 0.883 and 0.935 in separate 21-round runs
with seed 233. Both inputs and timing conditions changed. Retain the misses
and repeat on reserved hardware before treating either result as stable.

In ten paired runs of the 1024-row Qwen3.8 fixture, the combined changes
gave 3.22x speedup over 408219e862 on Intel. On Ryzen the packing and
masking changes gave 1.46x over the tile skip alone. Each comparison retained
bitwise CKE results. These baselines differ and cannot rank the processors.
