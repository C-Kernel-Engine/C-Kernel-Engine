# What ran on the shared circuits

The five new BERT profiles are in [#2032](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/2032), stacked on [#2031](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/2031). The remaining work in this document is a local follow-up to #2032. Use [the encoder guide](../site/bert-embeddings.html) for the thirteen BERT profiles and the twenty pinned configuration records added to [family_targets.json](../../version/v8/regression/family_targets.json) for architecture screening.

## Earlier mixed GGUF comparisons

These historical comparisons used the shared Llama circuit. The dedicated circuits in the native release section have a separate serving check. The CPU was an i7-14700T, using four CKE threads, context 256, a fixed eight-token request and a second request with the native prompt IDs from “What is 2 + 3?”. The two schedules were batched prefill and sequential decode. Each check compares the first output logit vector against the same GGUF and token IDs in llama.cpp at c92e806d1c81091c9035edce99c35374da1b465e. CKE repeated each case twice with identical logits. Passing requires top-1 agreement and at least half the top 16 in common. The maximum absolute differences are reported separately. Passing here says nothing about subsequent generated tokens, long context or server behavior.

| Checkpoint | Q4_K | Q5_0 | Q6_K | Q8_0 | Additional prepared MiB | Passing checks |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2 135M | 16 | 136 | 14 | 15 | 7.9 | 4/4 |
| SmolLM2 360M | 16 | 144 | 16 | 17 | 21.8 | 4/4 |
| SmolLM2 1.7B | 120 | 0 | 25 | 0 | 754.3 | 3/4 |
| Llama 3.2 1B | 80 | 0 | 17 | 0 | 461.0 | 4/4 |
| Llama 3.2 3B | 140 | 0 | 29 | 0 | 1344.5 | 4/4 |
| TinyLlama Chat 1.1B | 113 | 0 | 21 | 0 | 470.9 | 4/4 |

The four storage columns count packed entries in the converted manifests. The prepared bytes come from the runtime prefill preparation log and exclude the rest of the process. The Q4_K_M label alone cannot predict the mix. For SmolLM2 135M and 360M, Q5_0 accounts for most packed entries. The [report](../../version/v8/reports/llama_mixed_probes.json) records the GGUF revisions, hashes, actual template digests, token IDs and errors.

SmolLM2 1.7B selected 34 against 504 on the 38-token sequential request. Top-16 overlap was 14/16 and the largest absolute logit difference was 1.9552. Both implementations chose 504 in batched mode. Replay that case with a layerwise trace before optimizing the projections. The 135M completion was cut off after twelve tokens without a final answer. TinyLlama originally sent eight raw prompt IDs and immediately emitted EOS. Its circuit now selects a role-tag declaration by the publisher template digest. Native formatting matched Jinja with and without a system message. The new response began with the right answer and continued beyond it.

## Evidence for the twenty architecture targets

| Architecture | Deepest verification in this change | Open work |
|---|---|---|
| BERT | 13 profiles, FP32 and BF16 projections, padded batch vs individual unpadded calls | Retrieval, longer inputs and serving |
| GPT-2 | Original GPT-2 and DistilGPT2 FP32 prefill, 7/7 top-1 each, max errors 0.00011444 and 0.00006867 | Cached decode and tokenization |
| GPT-NeoX | Pythia-70M FP32 cached decode, 12/12 top-1, 603648 logits, max error 0.004883 | Larger Pythia and mixed precision |
| Phi-3 | Mini 4K Instruct Q4_K_M generated chat and coding replies | Investigate first-token ranking differences on fixed inputs |
| SmolLM3 | 3B Q4_K_M generated chat, 27 rotary and nine non-rotary layers per phase | Wider tokenizer and long-context comparisons |
| Nomic BERT | Generated split rotary component with 12 heads, dimension 64 and base 1000 | Gated block and retrieval readout |
| ModernBERT | Generated local and global attention visibility at radius 64 on 135 positions | Stitch schedule with local and global RoPE |
| MPNet | all-mpnet-base-v2 FP32 generated normalized embedding, 13 unpadded tokens, max error 1.58e-7 | Dynamic lengths and padding |
| Falcon | Causal ALiBi component checked against Transformers scaled bias | RW-1B block, other variants need separate MQA checks |
| Granite | Generated 0.22 branch scaling before residual addition | Embedding, attention and output scaling together |
| OLMo | Generated identity-affine LayerNorm at width 2048 | Full weight map and tied head |
| StableLM | Generated split rotation on 16 of 64 lanes with suffix preservation | QKV biases and layer composition |
| StarCoder | Generated 12-query-head, single-KV-head causal attention | Packed projections and learned positions |
| StarCoder2 | Generated reduced sliding window and 4096-key range boundary check | Full-window execution and checkpoint import |
| BLOOM | Generated biased attention checked with reference ALiBi slopes | Packed heads and embedding normalization |
| MPT | Generated attention checked with Transformers MPT bias including non-power-of-two head count | Fused projection import and full block |
| T5 | Causal and bidirectional bucket tables for 257 positions matched Transformers | Encoder, decoder and cross-attention stitching |
| Mamba | Three existing SSM convolution parity tests | Selective state recurrence and checkpoint binding |
| Mamba2 | Eleven existing reference tests, including selective update | Full checkpoint execution |
| RWKV7 | Existing recurrent decode oracle, provider and memory tests | Publisher checkpoint replay and long-state qualification |

All twenty configuration files matched their pinned hashes. Configuration inspection and component tests leave the full checkpoint unqualified. The new graphs use existing numerical providers. No changes to IR lowering, the planners, C emission or model-specific server dispatch were required. None of these results qualifies training.

## Reproduction

Run from the repository root. Use the same GGUF for conversion and reference and point CK_LLAMA_CPP_ROOT at a built llama.cpp checkout. A fresh run directory avoids reuse of an older template. The opt-in replay uses the recorded IDs so formatting can be checked independently.

```sh
export CK_NUM_THREADS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CK_Q4_K_M_RUN="$PWD/build/llama-probe"
export CK_MIXED_GGUF=/path/to/pinned.gguf
export CK_LLAMA_CPP_ROOT=/path/to/llama.cpp
python version/v8/scripts/ck_run_v8.py run "$CK_MIXED_GGUF" --run "$CK_Q4_K_M_RUN" \
  --force-convert --context-len 256 --prompt 'What is 2 + 3?' --temperature 0 --max-tokens 12 \
  --token-trace-json "$PWD/build/prompt.json"
python -m pytest -q tests/test_v8_mixed_decoder_replay.py
# For the role-tag TinyLlama checkpoint only
CK_ROLE_TAG_RUN="$CK_Q4_K_M_RUN" python -m pytest -q tests/test_v8_role_tag_chat.py
```

The opt-in cases below consume local SafeTensors directories. The MPNet profile also uses tokenizer.json and 1_Pooling/config.json. Python supplies import and independent oracle execution. The generated numerical entries consume token IDs.

```sh
CK_GPT2_CHECKPOINT=/path/to/gpt2 python -m pytest -q tests/test_v8_gpt2_forward.py
CK_PYTHIA_70M_CHECKPOINT=/path/to/pythia-70m python -m pytest -q tests/test_v8_gpt_neox.py
CK_MPNET_CHECKPOINT=/path/to/all-mpnet-base-v2 python -m pytest -q tests/test_v8_mpnet_encoder.py
python -m pytest -q tests/test_v8_attention_positions.py tests/test_v8_phi3_smollm3_gguf.py
python unittest/test_ssm_conv.py
python unittest/test_mamba2_reference.py
python -m pytest -q tests/test_v8_rwkv7_decode_oracle.py tests/test_v8_rwkv7_context_memory_invariance.py tests/test_v8_rwkv7_providers.py
```


## Conversation smoke test

Build with `--resolve-serving --context-len 1024` and run
`python -m tests.v8_conversation_probe RUN_DIR replies.json`.
Inspect the streamed text on both turns for relevance, repetition and abrupt
cutoff. The follow-up sends the previous reply as history. Completion alone
does not measure factual accuracy or numerical parity.

## Native checkpoint releases

Each of the twelve text circuits in the table contains the publisher Jinja
under `serving.chat_template` and a matching digest and native formatting
contract. The importer checks the original bytes. The compiler reads the
selected circuit and verifies the staged Jinja again before emitting the
formatter. The native worker uses that generated C. The template comparison
covers plain text, one previous turn and an optional system message where
the publisher accepts one. Tools, arbitrary whitespace, custom reasoning
controls and multimodal inputs require separate qualification.

| Publisher checkpoint | Circuit JSON under version/v8/circuits |
|---|---|
| SmolLM2 135M Instruct | smollm2_135m_instruct.json |
| SmolLM2 360M Instruct | smollm2_360m_instruct.json |
| SmolLM2 1.7B Instruct | smollm2_1_7b_instruct.json |
| SmolLM3 3B | smollm3.json |
| Llama 3.2 1B Instruct | llama32_1b_instruct.json |
| Llama 3.2 3B Instruct | llama32_3b_instruct.json |
| TinyLlama 1.1B Chat | tinyllama_1_1b_chat.json |
| Phi-3 Mini 4K Instruct | phi3_mini_4k_instruct.json |
| Mistral 7B Instruct v0.3 | mistral_7b_instruct_v03.json |
| Ministral 3 3B Instruct 2512 | ministral3_3b_instruct.json |
| Yi 1.5 6B Chat | yi_1_5_6b_chat.json |
| Nanbeige 4.1 3B | nanbeige41_3b.json |

Set `CIRCUIT_JSON` to the matching file above. The check compares the full manifest circuit and the staged Jinja bytes against this file before starting the server. Use a new output directory for each model. The existing release target builds
the worker and read-only discovery adapter. Python here runs the compiler,
test client and reference checks. Both deployed processes run with an empty
executable search path.

```sh
make ck-host-release-v8 CK_HOST_MODEL="$GGUF" CK_HOST_DIR="$RUN_DIR"
python -m tests.v8_native_release_probe "$RUN_DIR" reply.json --expect-circuit "$CIRCUIT_JSON"
python -m tests.v8_conversation_probe "$RUN_DIR" stream.json --limit 128
python -m pytest -q tests/test_v8_phi3_smollm3_gguf.py
```

Check the returned text as well as HTTP and discovery status. Nonempty output
can end inside a reasoning block. A successful stop does not prove the advice
is accurate. The C adapter checks availability and does not generate text.

## Real low-bit projection replay

The six rows of metadata in `version/v8/reports/low_bit_row_sources.json`
identify the source revision, shard, byte offset, span and digest for five
complete weight rows per case. Supply either the original GGUF files by
basename or the extracted spans named by their SHA-256. No weights are
included. Each test lowers a checked projection and compares 15 FP32 outputs
with GGML dequantization followed by an independent FP64 matrix product.

```sh
CK_GGUF_ROW_DIR="$SAMPLES" CK_Q3_K_GGML_BASE="$GGML_BASE" \
  python -m pytest -q tests/test_v8_checkpoint_rows.py
```

These projections exercise Kimi-VL A3B, Laguna-S, Laguna-XS and DeepSeek V4
Flash. They do not exercise expert routing, full attention, a tokenizer or
an entire decoder. Keep them outside the served checkpoint count.
