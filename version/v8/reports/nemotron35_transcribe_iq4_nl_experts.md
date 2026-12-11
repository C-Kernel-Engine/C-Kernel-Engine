# Nemotron 3.5 Transcribe IQ4_NL expert replay

The [published decoder](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF/tree/cbd72f20b96fab06e8106dba70408210fd789794)
uses IQ4_NL for both routed matrices in all 24 MoE layers. The first
routed block, `blk.1`, has 128 experts with hidden width 2688 and
intermediate width 1856. Its activation is ReLU-squared, not SwiGLU.

The checked provider reads the packed GGML blocks in each dot, reusing the
existing split-half nibble decode. The portable baseline uses FP32
activations, ordered FP64 dots rounded to FP32, a FP32 ReLU-squared
intermediate, and a FP32 weighted sum in route order. Its caller-owned
workspace holds one expert activation plus the staged output. Invalid
routes, malformed spans, and nonfinite results cannot publish output.
This is not an ISA-tuned or reference-backend bitwise contract.

## Reproduce

The portable nightly test needs no model assets. For the optional
released test, fetch the given inclusive byte ranges from the pinned
`NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf` file using HTTP range
requests. Check `Content-Range` and the SHA-256 in the test before using
the files. Each slice contains the first two experts for one weight role.

| Local name | GGUF tensor | Byte range |
| --- | --- | --- |
| `iq4-up.bin` | `blk.1.ffn_up_exps.weight` | 1829662176-1835274719 |
| `iq4-down.bin` | `blk.1.ffn_down_exps.weight` | 1458481632-1464094175 |

```sh
CK_NEMOTRON35_IQ4_EXPERT_SLICES=/path/to/slices \
  python -m pytest -q tests/test_v8_routed_relu2_iq4_nl.py
```

The synthetic and released tests compare the generated operation against
an independent dense FP64 dot reference with the same explicit FP32
boundaries. The synthetic test also checks that an invalid expert ID or
NaN routing weight leaves the previous result unchanged.

The existing production Nemotron-H importer and circuit do not yet select
this provider. The next gate is a complete generated routed block using
the real router and shared expert tensors, followed by the mixed
Mamba/attention decoder and an independent WAV-to-transcript run.
Neither NVFP4 support, end-to-end parity, nor performance is demonstrated
by this fixture.
