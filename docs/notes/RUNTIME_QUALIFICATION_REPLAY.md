# Replaying CPU planner evidence

See RUNTIME_QUALIFICATION.md for the two builds and calibration commands.
All commands below share the same performance ledger. Set
`CK_PERFORMANCE_LEDGER` to a writable SQLite path for experiments or
use `--database` for a snapshot. Measurement inserts happen outside timers.

## From a Q8 calibration to model calls

```sh
python benchmarks/rebuild_q8_plan.py "$PREDICTION_ID" > build/replayed.h
taskset -c 8-15 python benchmarks/plan_lowered_q8.py \
    --prediction "$PREDICTION_ID" --family qwen3.8-27b --rows 512 --refit-rows \
    --lowered "$BUNDLE/lowered_prefill_call.json" \
    --pair build/pair.so --wide build/wide.so --header build/trial512.h
python benchmarks/rebuild_q8_plan.py --lowered "$PLAN_128" "$PLAN_512" > build/diagnostic.h
python benchmarks/rebuild_q8_plan.py --lowered --check-native "$PLAN_128" "$PLAN_512"
```

Use the prediction_id from plan_q8_contract and the id from plan_lowered_q8
for each prompt length. Keep distinct output paths. The first command
recalculates the calibration, predictions and header from stored samples
with matching source fingerprints. The lowered replay checks the frozen
forecast against the referenced validation records and regenerates decisions.
It rejects mixed graph and build identities, missing samples, duplicate
route keys and header drift.

The lowered driver counts the concrete Q8 FP32-input contract operations
in the graph body. Last-logit footers, other providers and other operations
are excluded. It times generated shapes with seeded weights and activations
outside the full model. With --refit-rows it uses disjoint widths at the
requested prompt length to calibrate three L3 bands. The timing model
projects each geometry's cost and multiplies it by the number of calls.
The resulting total excludes packing elsewhere in the graph, unrelated
operators, inter-kernel cache interactions and the host application.

Use --check-native before considering deployment. This compares the sum
of each selected route's measured median times its call count to the same
sum for the native four-row implementation. A higher cost for **any** plan
fails the check. In that case keep native execution and use the generated
header for diagnosis only. Even a passing check requires paired full-model
validation before release. No measurement changes global dispatch at runtime.

## Why the 512-token plan stayed experimental

On December 28 the Ryzen eight-worker test shared a 32 MiB L3. Fitting
one rate pair per route admitted only one of five validation shapes.
Weights on the four misses were near or above L3 capacity. Two new runs
using size bands yielded identical four-entry headers out of eight shapes.
Both headers reproduced from SQLite without timing a kernel.

The Qwen3.8 27B prefill body had 288 calls of this type across six shapes.
At 512 rows the original calibration admitted none. Recalibrating with the
same row count accepted three shapes covering 112 calls. The weighted
estimate was 7.753 seconds for those six geometries under the proposed
schedule. The weighted measured cost was 6.585 seconds, versus 5.768
seconds for native wide execution. The native check rejected that schedule.

| Ryzen build | Median PP128 seconds | Median PP512 seconds |
| --- | ---: | ---: |
| Two-row dispatcher and direct Q4 probe | 6.312 | 19.481 |
| Four-row dispatcher and direct Q4 probe | 5.056 | 15.403 |
| Four-row dispatcher with integrated direct Q4 | 5.334 | 15.510 |
| Restricted dispatch from initial eight-shape sweep | 6.040 | 22.515 |
| Restricted dispatch recalibrated by prompt length | 5.423 | 16.970 |

Five requests per length used the same deterministic prompt and forced
continuations, on a shared host in separate sessions. The last two rows
used integrated direct Q4. Full-vocabulary endpoint and four subsequent
logit hashes matched the baseline. The separate experiment retaining
load-admitted x8 packs from #1875 gave 4.912 and 16.771 seconds. That
experiment is outside this change. None of these sequential observations
allows a three-engine gate pass.

## Full model, smoke and Muse

```sh
taskset -c 16-19 python benchmarks/record_model_replay.py "$BUNDLE" \
    --family qwen3 --rows 128 --steps 4 --repeats 5
python benchmarks/import_runtime_smoke.py "$REPORT_ROOT" --cpu "$CPU_NAME"
```

The resident driver requires a trusted last-logit v8 bundle. It fingerprints
the mapped engine, checkpoint, manifest and model, resets history and
checks active positions and output bytes after each replay. It stores one
warmup and every measured step. Equal hashes establish repeatability only.
The smoke importer reads actual phase durations printed by each successful
or failed command, preserves status and leaves affinity unknown.

For Muse Glimmer build bench_muse_glimmer_llama.cpp once against the
pinned llama.cpp and once with -DCK_MUSE_IK against the ik pin documented
in RUNTIME_SQLITE_COMPARISONS.md. Run each adapter with the same GGUF and
thread count, then supply their captured stdout to the CKE driver.

```sh
CK_NUM_THREADS=8 taskset -c 16-23 python benchmarks/bench_muse_glimmer_gguf.py \
  "$GGUF" --reference build/llama.out --ik-reference build/ik.out
```

The ik pin failed with a float32 V cache in both flash and nonflash
configurations. Its adapter uses FP16 flash attention. The other two
use FP32 cache. The six requests matched all nine greedy tokens, including
warmup. The last five gave CKE 5.16 prompt and 1.45 generated tokens/s,
llama.cpp 5.09 and 1.30, and ik_llama.cpp 7.75 and 2.08. Keep these
unscored because cache precision and run order differ.
