# Generated C reference decoder

This v8 research target specializes one fixed-shape decoder graph into C11 forward
and reverse traversals. A separate one-token entry reuses a caller-owned KV cache.
The host binds local safetensors, tokenizes and samples. Native C computes every
logit, cross-entropy and derivative. The PyTorch dependency in the parity harness
is independent of the native math. This target has its own generator and ABI.
It does not register models with the production serving compiler.

Use a local Hugging Face snapshot. The tested revisions are
[Aleph-Alpha/Bienenelfe-Mini](https://huggingface.co/Aleph-Alpha/Bienenelfe-Mini/tree/ac68e8c826de5646c44fd1f5e1ecb5e02bb6781f)
and [openbmb/MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B/tree/42433e90dad95123ab87729fd7011e7110629556).
Keep the index, all model shards, config, generation config and tokenizer files together.
Use trusted tokenizer templates. Run from the repository root with a C11 compiler
supporting OpenMP, NumPy, safetensors, tokenizers and Jinja2. Tests also use
PyTorch, pytest, defusedxml and the server dependencies.

```bash
export OMP_NUM_THREADS=8
export MODEL=/path/to/Bienenelfe-Mini
python -m version.v8.bienenelfe.compiler "$MODEL/config.json" build/bee/src --tokens 1 --context 2048
python -m pytest -q tests/test_v8_bienenelfe.py server/tests/test_tool_calls.py
python -m tests.bienenelfe_replay.parity "$MODEL" build/bee/en
python -m tests.bienenelfe_replay.parity "$MODEL" build/bee/de --text 'Die Hauptstadt von Frankreich ist Paris'
python -m tests.bienenelfe_replay.generate "$MODEL" build/bee/diagram --chat --tokens 1800 --svg \
  --prompt "$(cat version/v8/bienenelfe/architecture.txt)"
python -m tests.bienenelfe_replay.tool_replay "$MODEL" build/bee/weather
```

The output directory contains generated source and a shared object. SVG mode stops
at the first closing tag and checks a limited static XML subset and topic labels.
This is a structural regression test. Inspect visual quality separately.
The tool canary uses the publisher template and CKE server's tagged JSON parser,
validates the allowed name and schema, inserts a deterministic Heidelberg weather
fixture and checks the second turn. It executes no arbitrary tools.

## Numerical boundary

* Bienenelfe uses rotary embeddings only on local layers, split-half rotation,
  per-head Q/K normalization and sandwich norms. The selection bias changes
  ranking only. The selected logits use independent sigmoid gates plus one
  always-on shared expert. See the [publisher implementation](https://github.com/Aleph-Alpha/aleph-alpha-inference/blob/788960800133f6dbf4d1d6c46df282ab09fc7238/aleph_alpha_inference/bienenelfe1.py).
* E4M3FN weights and inverse block scales or BF16 weights are expanded for FP64
  arithmetic. This checks the dequantized mathematical model. Dynamic activation
  quantization, BF16 rounding and vLLM GPU execution are outside this contract.
* Reverse execution fixes the discrete route and emits additive contributions
  for selected weights in ABI order. Callers must sum repeated uses and scatter
  embedding contributions by token. Inactive experts have zero contribution.
  No gradients are taken through the selection bias, integer IDs, packed bytes or
  scales. There is no optimizer or automatic checkpoint writeback.
* The offline test includes an expired local key, repeated tokens, a global
  layer and a cache overflow rejection. Released evidence under `evidence/`
  compares hidden states, selected IDs, full vocabulary, cached logits, loss,
  all active parameter elements and layer input adjoints against PyTorch
  autograd. The comparison uses absolute tolerance 1e-8 and relative tolerance
  1e-7. Short captures establish parity only on those inputs. Prefill tapes
  support up to 1024 tokens, caches up to 8192, each subject to an 8 GiB limit.

The standalone compiler uses only the Python standard library. All checkpoint
loading, tokenizer and oracle dependencies live in the offline test harness.
The [Ryzen SVG sample](evidence/cke-v8.svg) is raw generated text from
the infographic prompt. Two arrows sit below the lower cards. XML validation
does not establish visual quality or verify the content of generated claims.

## Granite 4.0 H Tiny

The cached inference target binds the [IBM BF16 checkpoint](https://huggingface.co/ibm-granite/granite-4.0-h-tiny/tree/791e0d3d28c86e106c9b6e0b4cecdee0375b6124).
The generator emits the 40-layer schedule and ordered tensor extents. Each stream
requires a zero-initialized cache. Discard the cache after any decode error.
The independent FP64 oracle computes the Mamba recurrence as a batched causal
sum and compares every logit. This path has no backward entry.

```bash
python -m tests.bienenelfe_replay.granite_parity "$GRANITE" build/granite/parity
python -m tests.bienenelfe_replay.generate "$GRANITE" build/granite/svg --chat --tokens 850 --svg \
  --prompt "$(cat version/v8/bienenelfe/compact.txt)"
```

Compact SVG checks permit a leading Markdown code fence. Retain response.txt for
inspection. The Granite sample placed one label outside the viewport.
