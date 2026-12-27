# Muse Glimmer 1.5 30B on CKE v8

The experimental CPU runner maps the [Unsloth UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)
directly and uses the [Meta tokenizer](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B).
It supports single-turn text chat and raw completion with greedy decoding.
It does not implement image or video inputs, tool execution, HTTP serving,
or the v8 compiler's BUMP conversion path. The older Muse BF16 certificate
does not cover this checkpoint.

## Run from the repository root

Use the project's Python environment with numpy, gguf (tested with 0.19.0),
tokenizers (0.22.2), and Jinja2. Set MODEL_DIR to storage with room for
the 15,686,273,120-byte GGUF and tokenizer. Use trusted checkpoint files.

```bash
make build/libckernel_engine.so
mkdir -p "$MODEL_DIR"
curl -fL https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf -o "$MODEL_DIR/muse.gguf"
curl -fL https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/resolve/main/tokenizer.json -o "$MODEL_DIR/tokenizer.json"
CK_NUM_THREADS=10 .venv/bin/python version/v8/scripts/run_muse_glimmer_gguf_v8.py \
  "$MODEL_DIR/muse.gguf" --tokenizer "$MODEL_DIR/tokenizer.json" \
  --raw --prompt 'The capital of France is' --max-new-tokens 8
```

Remove `--raw` for the embedded chat template. Use `--reasoning-effort low`
for a short smoke test and allow enough generated tokens for the answer.
The JSON contains prompt IDs, generated IDs and raw decoded text including
protocol markers. The runner stops at EOT, EOS or the requested token limit.

## Execution and memory

Python schedules CKE's native Q4_K × Q8_K GEMM and GEMV, RMSNorm, pairwise
RoPE, grouped-query attention and SwiGLU. The GGUF already includes the
layer norm offsets and the Q scale in the norm vectors. The decoder uses
FP32 activations and KV storage, with Q8_K inputs to the projections.
The prompt runs in chunks of up to 256 tokens. Only the final prompt row
needs the output projection.

The 39 local layers retain up to 2,048 KV positions each. The 13 global
layers retain the requested sequence length. The 1,048,576-token metadata
limit would require 26 GiB for global KV alone and has not been tested.
Use a short prompt and a modest generation budget first.

Run the focused tests with a built engine to include native kernels.

```bash
.venv/bin/python -m pytest -q tests/test_v8_muse_glimmer_gguf.py tests/test_v8_muse_glimmer_text.py
```

## Full checkpoint smoke test

The tested GGUF SHA-256 was
`638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa`.
The tokenizer SHA-256 was
`c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d`.

With the raw prompt above, all eight greedy IDs on each host matched its own
llama.cpp oracle at `c0c90515ab6c9f3c891e6a8e138d6f5a55d83c61` using
CPU, FP32 K and V, and one input token per batch. CKE used a six-token
prompt batch including BOS. The two oracle builds diverge at decision
six. The AVX2 host repeats France and Paris, while Ryzen continues with
Italy and Rome. The portable smoke test accepts either complete recorded
trajectory and checks the separate nine-decision benchmark trajectory.
Use the same-host benchmark for a strict local oracle comparison.
To include the stored reference IDs in the tests, run

```bash
CK_NUM_THREADS=10 CK_MUSE15_GGUF="$MODEL_DIR/muse.gguf" .venv/bin/python -m pytest -q tests/test_v8_muse_glimmer_gguf.py
```

The following single-turn chat used 165 prompt tokens and generated 40 tokens
through EOT. The final user-facing answer was `4`. The raw JSON includes
the model's other channels. Peak RSS was about 28.6 GiB on this host,
including mapped weights.

```bash
CK_NUM_THREADS=12 .venv/bin/python version/v8/scripts/run_muse_glimmer_gguf_v8.py \
  "$MODEL_DIR/muse.gguf" --tokenizer "$MODEL_DIR/tokenizer.json" \
  --prompt 'What is 2+2? Reply with just the number.' \
  --reasoning-effort low --date 2026-12-27 --max-new-tokens 64
```

## Ryzen 9 9950X3D comparison

The table shows median warm throughput in tokens per second on December 27,
2026. Each process ran one warmup and five measured sequences with 16
threads on CPUs 16–31, FP32 KV, a context capacity of 512, the same
synthetic token IDs, and greedy sampling. The runs were sequential on a
shared host. Timings exclude loading, tokenization and cache allocation.
Prefill includes the first token decision. Decode times eight further steps.
All nine decisions matched across both CKE paths and llama.cpp on every run.

| CPU path | First prefill | Warm prefill (32) | Warm decode (8) |
|---|---:|---:|---:|
| Original CKE Q4_K dispatch | 5.63 | 25.41 | 2.868 |
| CKE pairwise Q4_K dispatch | 16.08 | 47.93 | 2.868 |
| llama.cpp | 53.20 | 58.90 | 2.987 |

The pairwise kernel raised warm prefill throughput by 89%. CKE reached
81.4% of llama.cpp prefill throughput and 96.0% of its decode throughput.
The biggest remaining cost for short requests is initial weight packing.
These [individual timings and token IDs](artifacts/muse15_ryzen_2026-12-27.json)
cover one Q4_K_XL prompt length. They do not establish long-context performance
or throughput for other quantizations. To repeat with the pinned oracle, use

```bash
src=third_party/oracles/llama.cpp
out=build/muse15-oracle
cmake -S "$src" -B "$out" -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$out" --target llama -j8
g++ -O3 -I"$src/include" -I"$src/ggml/include" benchmarks/bench_muse_glimmer_llama.cpp \
  -L"$out/bin" -Wl,-rpath,"$PWD/$out/bin" -lllama -o "$out/compare"
taskset -c 16-31 "$out/compare" "$MODEL_DIR/muse.gguf" 16 > "$out/reference.txt"
CK_NUM_THREADS=16 taskset -c 16-31 .venv/bin/python benchmarks/bench_muse_glimmer_gguf.py \
  "$MODEL_DIR/muse.gguf" --reference "$out/reference.txt"
```

## Quantization coverage

[The release inventory](artifacts/muse15_gguf_inventory_2026-12-27.json)
records 16 base text GGUFs. It excludes separate vision projectors and
DFlash drafts. The loader dispatches each matrix by its GGML type.
For example, UD-Q2_K_XL contains 174 Q4_K, 148 IQ3_S, 64 IQ3_XXS,
16 IQ2_S and 16 Q5_K matrices. No matrix in that file uses Q2_K.

| Weight families | Execution |
|---|---|
| IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q3_K | Parallel dense dots with Q8_K activations |
| Q4_K, Q6_K | Existing Q8_K GEMV and GEMM, with pairwise Q4_K prefill |
| Q5_K, BF16 | Existing CKE providers taking FP32 inputs |
| NVFP4, Q8_0 | Q8_0 activations, with the GGUF weight scale applied for NVFP4 |
| IQ1_S, IQ1_M, Q2_K, IQ4_XS | Ordered FP32 reference accumulation with blockwise unpacking |

All 16 directories passed shape checks using sparse payloads and placeholder
NVFP4 scales. For each non-F32 type in each file, the first 64 rows of its
first matrix were also fetched from the publisher and tested as a projection.
With NumPy default_rng(41) standard normal FP32 input, the largest relative
L2 difference across 58 samples against gguf.dequantize and FP32 matmul
was 0.93%. This measures activation rounding and kernel error on those rows.
Only UD-Q4_K_XL has full-model generation evidence. IQ1_S, IQ1_M, IQ2_XS
and Q2_K have synthetic tests only. Unsloth did not list a 1-bit or 7-bit
base file. There is no 7-bit provider in this change.
