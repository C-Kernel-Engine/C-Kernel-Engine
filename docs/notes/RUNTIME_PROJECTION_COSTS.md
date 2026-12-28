# CPU projection cost and qualification

## Measurement boundaries

The projection gate times one CPU core, FP32 input and native weight bytes. CK calls the public serial entry points and packs activations inside the timer. Each GGML process reuses a one-node graph, including its normal activation conversion in graph execution. Graph construction, process creation, file I/O and comparison stay outside the timer. The three persistent processes rotate first position across twelve rounds after warmup. Use a reserved physical core with an idle SMT sibling.

The test uses synthetic dyadic values. For K quants, one activation per 32 values is set to -127/16. This aligns the maxima for the tested ik Q8_2_X4 and Q8_K conversions. Check every output including warmup against an independent FP64 matrix product. A single mismatch leaves the comparison unverified. This fixture isolates execution cost and cannot establish application quality on natural activations.

Use the pinned GGML trees and shared builds from [the comparison guide](RUNTIME_SQLITE_COMPARISONS.md). Run from the repository root.

```bash
src=benchmarks/bench_projection_cpu.cpp
g++ -O3 -DCK_BENCH_CKE "$src" -ldl -o build/cke-projection
g++ -O3 "$src" -I"$LLAMA/ggml/include" -Lbuild/upstream/bin \
    -Wl,-rpath,"$PWD/build/upstream/bin" -lggml -lggml-cpu -lggml-base -o build/llama-projection
g++ -O3 -DCK_BENCH_IK "$src" -I"$IK/ggml/include" -Lbuild/ik-build/ggml/src \
    -Wl,-rpath,"$PWD/build/ik-build/ggml/src" -lggml -o build/ik-projection
OPENBLAS_NUM_THREADS=1 taskset -c 2 python benchmarks/compare_projection_cpu.py \
    --cke build/cke-projection --llama build/llama-projection --ik build/ik-projection \
    --library build/libckernel_engine.so --family cpu-1024 --width 1024 --depth 1024 \
    --rows 1 32 128 --require-qualified
```

The command appends samples, checks and binary identities to the runtime SQLite ledger. It finishes the matrix before returning failure on any gap, instability or mismatch. Check the paired gate in the JSON output, since the ledger's historical median verdict alone does not enforce holdout stability. For a fixed geometry the latency budget is 1.05 times the smaller reference median. The paired calibration and holdout medians must also pass independently, with at least five of six holdout passes per reference.

## Planning VNNI Q8 columns

Build two identical native engine configurations on an AVX512 VNNI host. Compile the first normally. For the second, force-include the following probe header when compiling ck_parallel_prefill_v8.c. Leave CK_Q8_PLAN_V1 undefined in both builds. The probe is for measuring candidate shapes only.

```c
#define CK_Q8_COLUMNS_V1 1
#define ck_q8_octets_v1(m,n,k,workers) 1
```

```bash
OPENBLAS_NUM_THREADS=1 taskset -c 0-7 python benchmarks/plan_q8_columns.py \
    --four four/libckernel_engine.so --eight octets/libckernel_engine.so \
    --lowered "$RUN/lowered_prefill_call.json" --family qwen38 --rows 128 512 \
    --header build/columns.h >build/columns.json
plan=$(python -c 'import json; print(json.load(open("build/columns.json"))["id"])')
python benchmarks/rebuild_q8_columns.py "$plan" >build/replayed.h
cmp build/columns.h build/replayed.h
```

Each measured point contains twelve alternating pairs. Two disjoint neighboring widths estimate cost at fixed M, K, worker count and L3 residency band. The linear interpolation assumes fixed activation packing and dispatch overhead with weight traffic and multiply work proportional to width. The runner records the predictions before timing any target shape. It skips boundary crossings, incomplete tiles and calibration collisions. Replay checks the linked trial hashes, corrections, contexts, samples and decisions. The report uses the shared decision vocabulary. Pair means four columns here and wide means eight. Both process four rows.

Force-include the resulting numeric header in the same prefill translation unit for a candidate build. Bind the build to the recorded CPU, affinity and cache domain externally. The generated C checks dimensions and worker count only. An unmatched call retains native dispatch. The default build enables no new column policy. The runner trusts the supplied build configurations. Compare the generated workload against native and both rivals before deploying any schedule.

## Observations on shared CPUs

At 1024 by 1024 and 128 input rows, the Intel BF16 projection fell from 49.66 ms to about 5.8 ms in separate runs. It retained sequential FP32 accumulation with BF16-rounded inputs. The Intel Q5_0 ratio against the faster rival fell from 5.51 to 2.63 after sharing weight reconstruction over four rows. Ryzen Q5_0 moved from 10.90 to 5.81. The Q6_K 128-row ik output failed exact verification on both machines. Preserve that failure when evaluating follow-up work.

On Ryzen, eight of twelve Qwen3.8 Q8 shapes passed the column selection checks. Gemma admitted one of two. Qwen3.5 admitted neither. At 512 tokens the selected Qwen Q8 calls summed to 3.238 s predicted and 3.232 s measured after weighting by lowered counts. At 128 tokens the corresponding totals were 0.908 and 1.128 s. These sums omit all other operations and interactions.

Two 27B model replays per build gave 14.62 and 12.39 s with the header and 13.82 and 13.59 s without it at 512 tokens. The saved prefill endpoint and four decode logits matched in every replay. The two reference sessions were separate and one llama.cpp run overlapped a microbenchmark. All full-model observations remain unscored. No universal deployment or speed claim follows from this calibration.
