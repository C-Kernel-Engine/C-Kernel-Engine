# Parametric AI runtime performance plan

CKE compiles forward and backward programs. Measure each execution phase and use
the same evidence to choose portable kernel and compiler improvements. The first
experiment focuses on causal attention in forward execution.

## Work queue

1. **Qwen3.8 27B on Ryzen and the i7-14700T (P3).** Start with the generated C,
   retain the lowered call IR and inspect the loaded libraries. Record CPU affinity,
   sibling load, compiler and flags, weight digest, cache layout, executable hashes
   and actual provider. Compare one change per rebuild. Split samples into load,
   prefill, forced decode, append and cache commit. Attribute samples through the
   generated operation, tensor dimensions and worker dispatch. Start the next
   projection experiment with the 10240 by 5120 Q8 recurrent QKV projection
   and 6144 by 5120 gate seen in the 27B artifact. Compare Q8 row dispatch with
   paired rows, then measure Q4 packing and reuse. Check whether the current
   dispatcher has already removed a cost seen in older artifacts.
2. **Qwen3.8 and Qwen4 long conversations.** Test actual consumed context of
   2K, 8K, 16K, 32K and 128K where supported. Append 1, 63, 64, 65, 128, 471 and
   512 rows to aligned and unaligned prefixes. Record committed positions, rows
   executed by decode, rows processed in batches, logits and all mutable state.
   Compare historical attention with full causal replay. A current-chunk provider
   needs a prior-cache implementation before advertising batched continuation.
   Check recurrent state and cancellation before changing compiler eligibility.
3. **Muse Glimmer and INTELLECT-4.** Replay the same expert routes, check top-k
   and cache state and record active weight traffic, page faults, packing lifetime
   and storage reads. Separate graph, cache publication, sampling and export.
   Confirm each checkpoint's numerical reference independently.
4. **Interactive execution.** Feed identical token traces to the raw ABI and
   llama.cpp, then compare cold CLI, loaded REPL, growing conversation, resident
   server and a repository scan, tool result and compaction. Record load, first
   token, suffix processing, decode, streaming and completed task latency. Compare
   matching owner and cache policies. Withhold workflow speed ratios on different
   generated results. Use actual transport for the server measurement.
5. **Backpropagation.** For supported training graphs measure forward, saved
   activations, backward, optimizer and peak memory separately. Compare outputs,
   input and parameter gradients and a multi-step parameter trajectory to the
   appropriate training reference. Count recomputation and persistent memory
   when comparing schedules. Never infer backward parity from a forward gate.
6. **Promotion.** Profile generic and selected providers with Linux perf and
   flamegraphs, then use Intel VTune software hotspots on Intel. Time without
   instrumentation. Use alternating paired runs with warmup, held-out prompts,
   tail shapes and cold controls. Report distributions, RSS and regressions.
   Express a winning schedule in provider capabilities and map geometry shared
   across families. Inspect regenerated C and verify actual dispatch. Retain
   the fallback for unsupported shapes, CPUs and numerical modes. Replicate on
   the smaller Core i3 and additional hosts after inventorying their capabilities.

## First change on top of 408219e862

The common tiled worker used to visit every KV tile, including tiles entirely
beyond the last causal query in a job. Bound both passes by the visible extent
and skip future local work within cooperative groups. Keep the boundary tile,
all bidirectional keys and the team barriers. No model-specific code generation
is needed for callers already using these providers.

To compare, save a clean baseline engine before rebuilding the candidate.
Use an absolute path outside the build directory for the baseline. For the
i7 P cores used here the paired invocation is

```sh
CK_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 taskset -c 0-14:2 \
  python benchmarks/bench_qwen38_long_attention.py \
  --reference-library "$BASELINE" --library build/libckernel_engine.so \
  --query-tokens 1024 --contexts 1024 --repeats 10
```

Use CPUs 0-7 on the measured Ryzen. For suffixes repeat with 129 queries at
4226 total tokens and 471 at 4568. The paired mode uses the Qwen3.8 production
auto ABI, seed 42, one untimed warmup per library and alternating order.
It checks every output bit against the baseline and rejects unwritten rows.
The 24 query heads, four KV heads and head width 256 match the generated
model. This measures one provider with synthetic activations. It excludes
projections, recurrence, application overhead and model initialization.

## Measurements on December 28

Ten timed pairs per row, eight physical cores on each host. All output rows
matched the original library bit for bit. Times are medians in milliseconds.

| CPU | Queries | Past | Original | Candidate | Paired wins |
|---|---:|---:|---:|---:|---:|
| i7-14700T | 512 | 0 | 35.24 | 22.81 | 10 |
| i7-14700T | 1024 | 0 | 121.47 | 79.53 | 10 |
| Ryzen 9950X3D | 1024 | 0 | 21.27 | 11.77 | 10 |
| i7-14700T | 129 | 4097 | 100.96 | 101.34 | 6 |
| Ryzen 9950X3D | 129 | 4097 | 17.60 | 16.68 | 8 |
| i7-14700T | 471 | 4097 | 287.72 | 223.88 | 10 |
| Ryzen 9950X3D | 471 | 4097 | 47.53 | 46.32 | 10 |

Fresh 1024-row prefill visits 136 of 256 key tiles per query head. Most
historical keys remain necessary for short suffixes. A separate i7 experiment
with different inputs and reversed starting order saw the 471-row case move
from 217.53 to 220.51 ms. Do not extrapolate a reliable append gain from this
table. The actual tool workflow also requires historical append eligibility.

VTune software sampling on the i7 across 512, 1024 and 129 appended rows
showed the tiled worker consuming 7.61 versus 5.57 CPU seconds and the 6x2
microkernel 4.06 versus 2.59. Sampling and uninstrumented trials are separate.

On Ryzen, Linux perf sampled 35,148 user-cycle events in the October 13
Qwen3.8 27B 16K-capacity artifact across loading, two prompts (128 and 512
tokens) and four forced decode calls per prompt. Q8 x4 GEMV accounted for
37.52% and packed Q4 x8 jobs for 33.55%. These are combined shares.
The recorded model source contains its own parallel dispatch integration.
Recompile that source with current headers as a separate comparison.

On the original model library with rebuilt engines, single PP512 measurements
were 19.68 and 20.10 seconds. With the recompiled model source, baseline PP512
took 49.41 and 16.76 seconds versus 16.23 and 16.25 seconds on the candidate.
The large baseline spread prevents a speedup claim. All configurations produced
identical concatenated full-vocabulary FP32 hashes at the prefill endpoint
and four subsequent forced positions for each prompt. Inputs were token IDs
100 + (i modulo 97), then 202 through 205. This replay does not compare
llama.cpp, intermediate KV state or natural language quality.
