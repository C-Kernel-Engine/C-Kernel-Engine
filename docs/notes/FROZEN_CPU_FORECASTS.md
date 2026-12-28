# Frozen CPU latency forecasts

The planner estimates local costs from four neighboring geometries, saves the prediction in SQLite and then times the withheld target. Identical evidence and arithmetic reproduce the decision. Frequency, scheduling, cache contention and background tasks can change a future measurement.

## Single-core projections

Build the three [projection adapters](RUNTIME_PROJECTION_COSTS.md) and set a dedicated ledger path for a run. The model holds row count, depth, format, input seed, CPU affinity and binaries fixed. It probes two pairs of widths around the target. At fixed row count and depth, input packing and call setup have roughly fixed cost. Weight traffic, output stores and arithmetic grow with width. Averaging a symmetric pair cancels the first-order width term. The final estimate weights the inner pair twice as much as the outer pair. Disagreement signals a possible cache transition or a noisy host. These are inclusive estimates. The fit cannot attribute individual seconds to packing, memory traffic or synchronization.

```bash
export CK_PERFORMANCE_LEDGER="$PWD/build/forecast.sqlite3"
OPENBLAS_NUM_THREADS=1 taskset -c 2 python benchmarks/plan_projection_cpu.py \
    --cke build/cke-projection --llama build/llama-projection --ik build/ik-projection \
    --library build/libckernel_engine.so --width 1024 --depth 1024 --rows 32 128 \
    --step 64 --family cpu-1024 --require-accurate >build/forecast.jsonl
python benchmarks/plan_projection_cpu.py --replay "$REPORT_ID" --require-qualified
```

The report ID is the top-level id on each output line. Each engine does a warmup and twelve timed requests at each width. An exact output failure at any anchor suppresses the prediction. An unverified target cannot pass. The forecast gate checks all three engine latencies and the ratio to the faster rival, requires at most 5% absolute relative error, and rejects a crossing of the 1.05 threshold. It also rejects a greater than 5% odd/even timing split or disagreement between symmetric pairs. The stricter qualification option additionally requires the paired runtime speed gate. Both options evaluate every requested case before exiting with failure.

The pinned ik implementation changes its Q6_K weight path at 64 rows. See iqk_mul_mat.cpp and iqk_convert_q6_k_q8_0_r8 in iqk_gemm_kquants.cpp. The conversion shares a new FP16 scale across two 16-value subgroups. A separate diagnostic rounds each set of 32 logical weights onto this grid and compares the first ik output against the resulting matrix product. On Intel at 128 rows the largest absolute residual decreased from 1.8416 to about 0.00010. The exact oracle remains the original logical matrix. Do not use the converted diagnostic to approve timing or change the CKE numerical contract.

## Generated sessions

Use a trusted local Linux generated bundle and one fresh process per model. Pin the CPU set and keep the bundle unchanged. The runner loads the bundle's own model, tokenizer and engine. It excludes model initialization, KV reset, token construction, logit validation and hashing. Prefill includes embedding and forward. Four forced tokens follow prefill. Total latency is the median of per-request sums. All five logits buffers must be finite and their concatenated hash must repeat for every request at a given length. This checks repeatability within a build. A separate independent model oracle is necessary for cross-engine qualification.

```bash
OPENBLAS_NUM_THREADS=1 taskset -c 0-7 python benchmarks/plan_generated_session.py \
    --bundle "$RUN" --family qwen35 --prompt 128 --step 32 --alignment 64 \
    --require-accurate
python benchmarks/rebuild_generated_session.py "$REPORT_ID" --require-accurate
```

Calibration rotates four prompt lengths for twelve rounds. The 128-token example uses lengths 64, 192, 96 and 160. With the provisional 64-row alignment, only 64 and 192 have the same residue as 128. Those two estimate prefill and total. The other pair still tests for a tail penalty. Decode uses all four. At 256 tokens with step 64 all four neighbors match. The temporal check compares the first six and last six anchor measurements as well as alternating samples. Drift, disagreement, jitter or phase error over 5% blocks acceptance. The benchmark treats this alignment as a hypothesis. The benchmark does not modify production dispatch.

Use the SQLite snapshot and explicit IDs for replay. The tools verify content hashes, correction exclusions, linked scopes, recalculated forecasts and target results. Session replay also rebuilds the three timing series from the five individual step durations. The ledger retains misses and failed numerical comparisons. A raw generated session excludes CLI, REPL, training and multimodal preprocessing costs.
