# INTELLECT-4 CPU bring-up

Keep the checkpoint download gated on synthetic execution. The published
[configuration](https://huggingface.co/PrimeIntellect/INTELLECT-4/blob/main/config.json)
uses DeepSeek V4. Use the [GGUF layouts](https://huggingface.co/bartowski/INTELLECT-4-GGUF/tree/d55a07a3a8774bdaff8dd2d4abb2b8876d9e114f/layouts)
to inventory each projection independently.

1. Implement checked packed CPU projections, GGUF geometry and DSL bindings.
   Compare synthetic blocks with the pinned GGML decoder, including negative
   scales, unaligned input, multiple rows, bad spans and nonfinite blocks.
2. Enumerate mixed gate/up/down formats per layer. Verify generated C on
   reduced expert banks and compare clipping, accumulation and routing with
   independent references. Start with IQ2_XS including IQ3_S exceptions.
3. Verify four-stream hyper-connections, 20 Sinkhorn iterations, token lookup
   on layers 0–2, then bias-corrected sqrt-softplus top six and one shared expert.
4. Verify the 128-token window, 21 sparse layers (4×, index top 512) and 20
   heavy layers (128×). Compare prefill, chunks, decode and restored state at
   lengths immediately around 4, 128, 256, 512 and 2048.
5. Lower the 43-layer circuit through all three IR stages, link generated C,
   and validate offsets, cache lifetimes and peak memory without real weights.
6. Run non-nightly gates. Once all checks pass, measure available RAM and disk
   on an idle target. Compare one IQ2_XS checkpoint with llama.cpp before
   profiling or expanding to Q3_K_M, IQ1 and Q4. Validate tokenizer, reasoning
   and tool-call handling separately before claiming agent compatibility.

## Reproducing the projection and selected-expert checks

Run from the repository root with the V8 Python environment active.

```sh
python -m version.v8.scripts.intellect4_preflight
python -m pytest -q tests/test_v8_low_bit_projection.py tests/test_v8_intellect4_expert.py tests/test_v8_intellect4_router.py tests/test_v8_intellect4_streams.py
```

The inventory records the byte totals of the published shards, SHA256 of
each tensor-types file, and layer numbers grouped by gate/up/down format.
The report checks the map names and computes 64-bit packed sizes for all
256 experts using 4096 × 2048 projections. Other tensor assignments are
counts only. The report does not authorize downloading a checkpoint.

The projection fixture uses GGML at c0c90515 and deterministic packed
blocks. Set CK_Q3_K_GGML_BASE to the corresponding libggml-base.so to
recompute the projection oracle during testing. The selected-expert
fixture stores one GGML-decoded row per format from the test's block()
generator, repeated across 256 output channels. Each format triple
runs through generated C at reduced geometry. The scalar reference
clamps gate to at most 10 and up to ±10 before applying SiLU and
multiplication. These checks cover one preselected expert at a time.
Full routing, shared expert accumulation and checkpoint quality remain open.

The routing probe uses an identity projection to isolate score math.
It checks token table order in layer 2 and bias-corrected membership in
layer 3, including repeated IDs across rows, ties, underflow, invalid tokens
and nonfinite logits. Only unbiased scores participate in normalization.
The top-six reduction uses a 2^-14 denominator floor and scale 1.5.

The stream probe starts with projected 24-channel mix logits. It checks
four pre weights, four post weights and a source-major 4 × 4 matrix
using 20 Sinkhorn iterations, followed by reduction and residual injection
at width 4096. The branch is an external test input. The mix projection,
normalization and final head still need full decoder integration.

## Performance planning

```sh
python -m benchmarks.plan_intellect4 --memory-gib 160 --reserve-gib 24 --bandwidth-gbs 60
CK_NUM_THREADS=4 python -m benchmarks.plan_intellect4 --benchmark IQ2_XS --repetitions 5
```

The first command models weight residency and routed reads. Supply measured
sustained bandwidth in decimal GB/s and installed memory in GiB. Reserve
space for the OS, other processes, cache state, scratch and staging. The
planner excludes dense and shared operations from traffic. For IQ2_XS the
selected weights total 1,905,131,520 bytes per token. The checked projection
computes twice to avoid partial output on a failed call. It therefore reads
3,810,263,040 logical bytes across the selected experts. Neither figure
predicts DRAM traffic or end-to-end speed.

The second command times one generated expert per distinct format triple at
production dimensions. It omits compilation and the first warm-up. Reused
synthetic weights can stay in cache. Compare thread counts on an idle host
before tuning. Measure ordered accumulation, block decode and double execution
separately. Try a staged output buffer to remove the second dot pass while
preserving failure atomicity. Keep Q8 activation approximations on a separate
contract and compare every change to the ordered reference.

The nightly runner registers five suites for source spans, generated projections,
expert combinations, routing, stream mixing and planner arithmetic. Timing is
diagnostic only. Numerical parity is the regression criterion.

[Local smoke measurements](reports/intellect4-selected-experts-20261226.json)
cover IQ1_S, IQ2_XS, Q3_K_M and Q4_K_M on a shared i7-14700T with four
workers. The host was running other builds and the samples show substantial
variance. Use them to verify benchmark coverage. Re-measure on the target
machine before choosing a format or drawing speed conclusions.
