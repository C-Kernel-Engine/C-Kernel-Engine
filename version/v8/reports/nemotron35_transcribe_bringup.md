# Nemotron 3.5 Transcribe: first generated boundary

This is NVIDIA's **30B-A4B speech language model**, not the streaming
0.6B ASR checkpoint or a text-only Nemotron-H checkpoint.

## Pinned artifacts

- [Publisher GGUF revision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF/tree/cbd72f20b96fab06e8106dba70408210fd789794)
- [NeMo-Speech.cpp feature stacking and projection](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/speechlm/pee/pee_rope_transformer.cpp#L217)
- Encoder SHA-256: `98b97e3b591a268229762fed39b7cbb26a322aa89a15f0bbee49d340bbdf6fe1`

| Artifact | Observed tensor storage | Tested here |
| --- | --- | --- |
| Encoder-F16 | 259 F16, 627 F32; GGUF architecture `pee` | Two generated pre-encoder projections with released weights |
| IQ4_NL decoder | 48 IQ4_NL, 122 Q8_0, 4 BF16, 243 F32; `nemotron_h_moe` | Directory only |
| NVFP4 decoder | 116 NVFP4, 57 BF16, 522 F32; `nemotron_h_moe` | Directory only; mixed storage and scale tensors are not interchangeable with IQ4_NL |
| DFlash2 BF16 | Separate speculative draft artifact | Out of scope for initial transcription |

Both decoder directories classify as 23 Mamba, 24 MoE, and 6 attention
layers under the existing Nemotron-H classifier. The IQ4_NL artifact
uses IQ4_NL for both routed expert matrices in all 24 MoE layers. NVFP4
uses NVFP4 for both matrices in 23 layers and BF16 for both in one layer.
The generic Nemotron-H converter's weight allowlist does not admit
IQ4_NL or NVFP4. Existing packed providers for other expert activations
are not evidence that the Nemotron-H ReLU-squared expert path works.

## Verified stage

PEE stacks eight consecutive 128-channel frames in frame-major order,
zero-padding a final incomplete group. Its bias-free projections have
1024 input channels and 1280 (ASR) or 512 (diarization) output channels.
The replay reads either F16 or F32 GGUF projection storage, widens the
selected weight to F32, and runs the existing checked projection through
generated C. Python only loads the tensors and lays out the features.
This is not the native packed F16 execution path.

```sh
CK_NEMOTRON35_TRANSCRIBE_ENCODER=/path/to/pinned-encoder.gguf \
python -m pytest -q tests/test_v8_nemotron35_transcribe_preencode.py

python -m version.v8.scripts.replay_nemotron35_transcribe_preencode_v8 \
  --encoder /path/to/pinned-encoder.gguf --branch asr \
  --features asr-branch-input.npy --build-dir new-preencode-build \
  --output projected.npy
```

The released test uses 11 deterministic synthetic input frames, exercises
the zero tail, and compares both outputs with independent FP64 arithmetic.
The model-free nightly tests also reject swapped frame order, wrong
artifact kind, incompatible dimensions and truncated weight data.

## Next acceptance gates

1. Capture the publisher front end and first PEE block on a short public
   WAV. Test normalization, partial RoPE, Q/K normalization and full
   attention separately. Then connect PEE fusion and the audio prefix.
2. Validate the published IQ4_NL decoder against the existing Nemotron-H
   layer map and checked low-bit providers. Verify actual routed-expert
   tensor roles and continuation on a short audio prefix before claiming
   decoder compatibility.
3. Score a complete generated WAV-to-transcript run against the pinned
   NeMo-Speech.cpp release and an independent transcript. Verify normal
   stop and repeat requests. Repeat with a BF16 baseline and the NVFP4
   artifact separately, including scale handling.

No full encoder, audio-to-text, numerical parity with NeMo-Speech.cpp,
latency, or serving result is claimed here.
