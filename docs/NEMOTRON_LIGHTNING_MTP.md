# Nemotron 3.5 Lightning CPU draft replay

This experiment runs one native multi-token prediction (MTP) step from a
fixed prefix of 1–128 rows. The generated C entry takes the target's final
hidden states and the next token IDs aligned to those states. It returns
draft logits and a greedy proposal. The target remains authoritative.

## What the checkpoint contains

The [publisher BF16 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9)
has 6,513 indexed tensors. The base mapping resolves 6,243 names. The other
270 are the MTP module, including 269 BF16 tensors and an FP32 router
correction bias. The base has 23 Mamba layers, 23 MoE layers and six attention
layers. The auxiliary attention and MoE layers together form **one** draft step.
The draft reuses the target embedding and vocabulary projection weights.
The current replay copies them into its own arena.

The [NVFP4 release](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/tree/bee7596271d1495f6992ae224aefde4410e816b8)
has the same draft tensor signature. Its mixed-precision backbone still needs
explicit weight and scale mapping. The converter rejects that case.

## Reproduce the BF16 replay

Use an indexed local checkpoint and fresh output directories. The target
capture was tested with Transformers 5.13.0, PyTorch CPU and Safetensors.
The replay uses the v8 compiler and a local C toolchain.

```bash
python scripts/audit_mtp_sources.py --checkpoint "$CKPT" \
  --repo nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
python -m tests.capture_lightning_mtp --checkpoint "$CKPT" \
  --prompt 1 --output build/lightning-target
OMP_NUM_THREADS=4 python -m tests.replay_lightning_mtp --checkpoint "$CKPT" \
  --target build/lightning-target/target.npz --output build/lightning-draft --repeats 5
python scripts/nightly_runner.py --tests nemotron_lightning_mtp \
  --require-executed --json build/lightning-nightly.json
python scripts/audit_kernel_oracles.py --report build/lightning-nightly.json
```

The test-only target uses the Transformers Nemotron-H blocks with FP32
arithmetic, loading each layer and only the routed experts it uses. It runs
the prompt and then the prompt plus its greedy next token. A prefix decision
change invalidates the capture. Supplying a longer prompt scores each position
independently against the target on the supplied prefix. These comparisons
do not measure acceptance of a recursively generated chain.

The checked circuit implements embedding lookup, separate RMS norms,
embedding-first concatenation, fusion, unrotated grouped-query attention,
residuals, sigmoid top-k routing, shared and selected ReLU-squared experts,
final normalization, vocabulary projection and argmax. The correction bias
only affects expert selection. The expert bank stays BF16. The loader widens
dense weights to FP32 for the ordered reference projections. This costs memory
and avoids intermediate BF16 rounding. The PyTorch draft oracle uses the same
weight mapping with independent tensor operations. It requires identical
expert IDs and draft IDs, and checks every logit with absolute tolerance
0.0002 and relative tolerance 0.0001.

## Scope

The host supplies the target states, validates proposals and measures warm
draft calls. The generated draft recomputes its prefix. It has no incremental
KV cache or Mamba rollback. Production decoding requires a generated target
verifier, transactional state management, EOS and tool event tests, and a
matched target-only throughput baseline before automatic enablement.

## Local evidence, 2026-12-15

On an Intel Core i7-14700T, five warm calls per shape produced the following
medians. These are draft-only latencies including host input staging. Model
loading, compilation, target inference and verification are excluded.

| Prompt token IDs | Median | Max absolute draft logit error | Last C / PyTorch draft | Target |
|---|---:|---:|---|---:|
| 1 | 231 ms | 4.77e-6 | 1278 / 1278 | 1041 |
| 1, 1110 | 374 ms | 4.65e-6 | 1032 / 1032 | 1321 |

Both unique draft positions matched PyTorch, including the six routed expert
IDs per position. Both proposals disagreed with greedy target decoding.
These two short prefixes share the same beginning and cannot establish a
production acceptance rate. A separate three-row synthetic hidden-state
fixture matched all draft IDs with maximum logit error 1.05e-5.

The local replay used all released MTP tensors, the shared embedding and
output tensors, and a subset of the BF16 target checkpoint containing every
weight accessed for these inputs. The subset is specific to these routes.
Use a complete checkpoint for new prompts.
