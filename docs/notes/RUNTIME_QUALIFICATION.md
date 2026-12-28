# Qualifying CPU runtime changes

Use the same model weights, fixture, affinity, thread count and numerical
contract for each comparison. Pin physical cores and reserve the host for
promotion measurements. Preserve the original timestamps and library hashes.
A trial describes one workload. The circuit inventory lists declarations
only. It does not project measurements to other models, CPUs or modes.

## Reproduce a gate

```sh
python benchmarks/runtime_qualification.py > build/qualification.json
python benchmarks/runtime_qualification.py --require "$ID1" "$ID2"
taskset -c 0-14:2 benchmarks/check_runtime_gqa.sh --library build/libckernel_engine.so \
    --llama build/llama-gqa --ik build/ik-gqa >build/qualified.jsonl
CK_NUM_THREADS=1 taskset -c 6 python benchmarks/bench_training_phases.py \
    --library build/libckernel_engine.so --rows 128 --width 5120
taskset -c 6 python benchmarks/bench_q8_strided.py build/before.so build/libckernel_engine.so
```

See RUNTIME_SQLITE_COMPARISONS.md for reference builds. Historical verdicts
remain median-only observations. Qualification recomputes from a consistent
read-only SQLite snapshot, rejects damaged payloads and excludes corrected
imports. Specify a nonempty set of unique required IDs for CI. Missing or
superseded IDs fail. No rows are pooled. Each verified cell needs an even
number of paired samples, at least ten. Median latency divided by each
reference median must be at most 1.05. Both alternating subsets must have
median paired ratios at most 1.05 and at least 80% of the holdout pairs
must meet that bound. Twelve rotations balance all three positions in each
subset. Determinism covers inputs, scheduling order and verdicts given the
same records. CPU clocks, contention and operating system scheduling vary.

Training checks use PyTorch CPU FP32 for RMSNorm, its two gradients and
thirteen consecutive AdamW updates including both moments. The first step
warms each API. Timings include Python API overhead. This tests primitives,
not a full training graph. Keep separate gates for model-level training.

## Process-level workloads

Run `python benchmarks/check_runtime_workflow.py build/workloads.json`
only on a trusted manifest. The file is a nonempty JSON array. Each item
has a family, a mode (raw, cli, repl or harness), stdin and expected file
paths and an engines object keyed by cke, llama.cpp and ik_llama.cpp.
Each engine supplies an argv string array and an artifacts array of file
paths covering model weights, adapter dependencies and generated code.
Paths are relative to the manifest. Use distinct commands and binaries
built for the same model. The driver never invokes a shell on its own.
For example, one engine entry can be
`{"argv":["./run-cke","--seed","73"],"artifacts":["weights.bump","libmodel.so"]}`.
Use a trusted independent, deterministic stdout fixture. Keep logs on stderr.
For REPL workloads pass the complete multi-turn transcript to one process,
including the exit command. For long context use token fixtures with the
intended history already present. Measure the entire process including load,
I/O and exit. Use separate manifests for startup and resident workloads.

The driver fingerprints dependencies before timing and checks every stdout
byte including warmup. It continues after a failed workload and returns
nonzero if any workload fails. Process errors have no complete timing series
and appear on stdout. Never interpret partial output as a successful matrix.

## Native execution

The Q8 path uses four-row panels and pairs columns on AVX512 VNNI+BW+VL
with FMA. The existing strict path, two-row tail, odd rows and wide input
fallback remain. The Q4 direct route is opt-in with
`CK_EXPERIMENTAL_DIRECT_Q4_DECODE=1`. It only applies to the two FFN
geometries in the generated dispatch table after prepared x16 lookup.
Do not preload the probe for an integrated run. The default remains packed.
Use `make v8-regenerate-kernel-registry` after editing the map.

In five shared Ryzen requests per prompt length, Qwen3.8 27B median
prefill moved from 6.312 to 5.056 seconds at 128 and 19.481 to 15.403
seconds at 512 when the FP32-input dispatcher began feeding four-row
panels to the same Q8 kernel. Both runs used the isolated Q4 probe. With
the map-selected direct Q4 route instead, medians were 5.334 and 15.510
seconds. The 512 first decode took 0.484 seconds. Full-vocabulary hashes
matched at the prefill endpoint and four forced steps on every request.
These sequential runs do not establish cross-engine qualification.

## Predict before measuring a dispatch

```sh
OPENBLAS_NUM_THREADS=1 taskset -c 8-15 python benchmarks/plan_q8_contract.py \
  --pair build/pair.so --wide build/wide.so --header build/q8.h
```

Use matching AVX512 VNNI builds with identical weights, toolchain and
runtime options. For the pair build, preinclude a header produced by
`q8_header([])` when compiling ck_parallel_prefill_v8.c. For the wide
build omit that header. Use one shared L3 domain and verify thread affinity.
The tool fingerprints each library, its own source and the planner. Do not
reuse the generated header on another CPU, build or scheduling policy.

For an M by K input and N by K Q8_0 weights, equivalent work is 2MNK.
The single-pass payload is 4MK + 34NK/32 + 4MN bytes. Logical repeated
weight reads scale with row panels. They need not reach DRAM. Calibrate
effective operation and payload rates per tile and cache band. Estimate the
larger of compute and payload times. The provisional weight-size bands are
up to 90%, through 115%, and above 115% of shared L3. These thresholds
are hypotheses from Ryzen measurements. They are not hardware guarantees.

The tool writes calibration IDs, fitted rates and all predictions to SQLite
before measuring validation shapes. Bands with fewer than three calibration
geometries have no fitted route. Each validation row links the frozen
prediction and stores actual/predicted minus one. A wider route requires
exact output, predicted and measured gain of at least 1.05, at most 15%
absolute residual on both routes and consistent held-out wins. These are
experimental admission criteria. The two-engine route gate is separate
from the three-runtime comparison.

Pass `-include build/q8.h` to the C compiler for the prefill dispatcher.
With a plan, unmatched dimensions or worker counts use the pair fallback.
Without a plan, supported CPUs use the native four-row implementation.
Target-specific headers are local artifacts. Compiler selection is static.
Runtime timings, cache residency and the global optimum are not guaranteed.
