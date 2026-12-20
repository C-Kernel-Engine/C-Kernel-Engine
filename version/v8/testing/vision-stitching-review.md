# Vision X-ray and circuit stitching review

Review of the retained Gemma 4 [#892](https://github.com/C-Kernel-Engine/C-Kernel-Engine/issues/892) and Qwen3-VL [#893](https://github.com/C-Kernel-Engine/C-Kernel-Engine/issues/893) experiments at `c6ee9d0a4`. The implementation references include open branches. The priority is to localize a real discrepancy without treating a provider pass as a graph pass.

## What the evidence establishes

**Qwen3-VL.** In the synthetic Q8 production flash capture, the first nonzero checkpoint was patch projection plus bias (maximum absolute error 3.34e-6). The first threshold failure was layer 0 Q before RoPE (7.14e-3). The largest of the three projection errors was K (9.37e-3). The normalized inputs differed in all 4,032 rows. Each projection differed in 81 rows and the CKE projection reproduced each side's captures bitwise on its own input. This localizes the observed projection differences to differing operands for this replay. It leaves open where the first difference arose and whether a packing threshold amplified it.

**Gemma 4.** With identical oracle position embeddings the generic dispatch differed on 3,550 of 9,918 rows. The llama-compatible RMSNorm reproduced all 7,617,024 values. In a separate interception experiment the prefix maximum fell from 0.04740545 to 0.043908343, above 0.01. That interception touched 96 calls. The proposed binding resolved 64 operations in a 310-operation IR. The two experiments cannot certify the rebuilt encoder. Position embeddings differed earlier.

Neither fixture establishes an overwrite. Preserve three separate results for connection integrity, matched-operand parity and independent end-to-end parity. A failure or missing capture in one must survive success in the others.

## Checklist for the hardening stack

| Priority and scope | Status | Existing evidence and smallest remaining step |
|---|---|---|
| P0 Graph order | Implemented for captured checkpoints | [Numerical X-ray](../scripts/xray_numerical_parity_v8.py) and the [vision adapter](../scripts/xray_qwen3vl_llamacpp_v8.py) separate first non-exact and first failing checkpoints. [#1734](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1734) adds observed first and peak row coordinates. Keep an incomplete earlier capture visible. Checkpoints do not cover every IR operation. |
| P0 Matched inputs | In progress | Extend [row replay](../scripts/parity_test_v8.py) and the [vision tests](../../../tests/test_v8_xray_vision_interface.py) from QKV to patch projection, bias, position addition and normalization in order. Use the [operation bundle](../scripts/xray_operation_bundle_v8.py) for provider, weights, state and engine identity. [#1739](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1739) addresses the Gemma binding. [#1747](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1747) covers grouped QK normalization separately. |
| P0 Unchanged forward connection | Missing for the failing encoder | Adapt the [training observer](../scripts/xray_train_activations_v8.py) to one selected forward read. Copy after production and before use, including before an in-place write. Check logical bytes and identify the consuming slot. Comparing two post-run pointers misses reuse. |
| P1 Declared transformations | In progress | [#1731](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1731) and [#1732](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1732) check declarations. [#1763](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1763) checks cache arithmetic. Replay the actual declared cast, view, slice, padding, quantization or cache update at a selected connection. Exclude unrelated padding. Treat unsupported transforms as unverified. |
| P1 Actual Q8 operands | Missing | [#1750](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1750) checks batch GEMM. The replay calls `gemm_nt_q8_0_q8_0_contract`. Inspect the emitted provider first. Capture the actual internal block at consumption and compare source values, scale, rounding and codes. A later repack is only a hypothesis. |
| P1 Runtime coverage | Planned | [#1755](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1755) compiles selected block pairs. [#1756](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1756) and [#1762](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1762) inventory providers and composites. Count selected generated connections separately as observed, failed, missing or skipped. Use the resolved graph as denominator. |
| P2 Visualizer | Planned | Link an existing X-ray report to the two operation IDs, provider, region and allocation lifetime. Defer UI changes until one fixture emits this evidence. |
| P2 Backward retention | Implemented for recorded FP32 reads | [ActivationTrace](../scripts/xray_train_activations_v8.py) copies produced slots and compares bytes before each declared backward read. [Fault tests](../../../tests/test_v8_activation_xray.py) cover retention, missing and truncated observations. [#1748](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1748) and [#1749](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1749) cover gradient oracles. Add separate alias, recomputation, accumulation and multi-reader controls before extending this guarantee. |

## First proposed regression

Add one bounded Qwen3-VL case to the existing vision interface suite. Keep captures private and check in only the small deterministic fault controls. Use rows 15 and 109 and one verified unchanged projection row from this fixture. Derive row selection again for new artifacts.

1. Retain the original independent verdict. Require patch-bias drift to precede the Q failure. Replay both captures through each earlier operation with matched inputs and preserve the earliest unresolved boundary.
2. At the normalized input to QKV, key snapshots by step, producer, tensor, generation, consumer and operand slot. Resolve dtype, shape, strides, logical region and allocation offset from call and planner metadata. Validate provider identity before attribution.
3. An intact read with inherited drift must leave the graph red. Inject a one-element overwrite between two reads. Require only the later consumer to fail with its first differing coordinate. A wrong offset, undeclared cast or wrong provider must fail the corresponding contract. Missing evidence stays unverified.
4. Repeat with tracing disabled and require the same independent outcome. Capture packed operands only if the unchanged read is established. Retain the first differing block in the private replay bundle.

For Gemma, rebuild the exact encoder, check generated calls and loaded library identities, and repeat the prefix comparison at 0.01. Trace the earliest remaining difference. OCR quality and serving remain separate under #851 and #894. Both models require fresh artifact-backed runs to establish current end-to-end parity.
