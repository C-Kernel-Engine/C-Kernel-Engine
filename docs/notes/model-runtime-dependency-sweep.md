# V8 runtime dependency sweep

Baseline `3dcb070df` on the Core i7 P3. This is a source and retained-artifact inventory. No external performance exception was granted by this sweep.

| Scope | Result |
| --- | --- |
| 733 provider maps | 28 explicitly name runtime dependencies or an external runtime constraint. Six additional map or function names indicate BLAS without either declaration. Two additional GELU operation interfaces declare the external LP64 ABI without naming its runtime. |
| 40 catalog circuit JSON files | Five name flagged provider IDs directly. Resolution through contracts or Python circuit builders can add others. |
| Model harnesses | 33 v8 `run_*.py` files directly import a package from the scanner's numerical and tokenizer list. Imports may be startup-only, optional or reference-only. |
| Retained P3 ELF artifacts | Inspected 97 co-located shared-library paths with `readelf -Wd`. 45 directly list GNU OpenMP, two list Intel OpenMP, and four Nanbeige build artifacts directly list Intel math/compiler runtimes including `libsvml.so`. Counts are per path and may include duplicate bytes. |
| Retained P3 plans | 48 prefill/decode plans in 24 bundle directories. Two Joey plans selected flagged providers when mapped against this revision. None of the 24 passed the existing registry identity check at this checkout. Rebuild with matching registry lineage before making deployment claims. |

## Priorities

1. **Sigma-3B:** The text harness selects a BLAS-backed projection and prepares the checkpoint using PyTorch. Compare native CPU and LP64 BLAS projections with the same pinned input, scheduler, seed and thread affinity. The harness accepts `--projection-backend native` for this comparison. BLAS remains the default. Native projection selection alone does not remove the Python startup packages.
2. **Cohere Transcribe:** The documented BF16 path uses oneDNN and SLEEF. Measure encoder, prefill and cached decoder time separately on supported hardware. A successful Ryzen measurement cannot establish a P3 capability.
3. **Joey/Qwen3.5:** The retained Joey calls point to SLEEF activation providers and MKL recurrent math. Profile projections and recurrent state updates separately. Audit the pinned-checkpoint path, including its math libraries; portable fixture parity is separate evidence.
4. **Other catalog references:** Instella-MoE, Muse Glimmer Text, Qwen3-VL vision and Qwen4 experimental point directly to flagged providers. Re-resolve the intended dtype/phase/CPU before treating those references as runtime requirements.

### Providers with a BLAS name signal and no explicit dependency declaration

- `attention_cross_sgemm_checked_f32`
- `attention_cross_sgemm_pool_checked_f32`
- `linear_rows_bf16_blas_checked`
- `linear_rows_bf16_cblas_checked`
- `linear_rows_sgemm_checked_f32`
- `routed_geglu_bf16_cblas_checked`

Tracing the C implementations identified the symbols a serving preflight needs to verify.

| Selected operation | Symbol required | Lookup in the C kernel |
| --- | --- | --- |
| FP32 cross-attention (serial and pool) and FP32 linear rows | `cblas_sgemm` | Requires an explicit `CK_BLAS_LIBRARY` path. |
| BF16 linear rows using BLAS | `dgemm_` | Uses the explicit library if configured, otherwise the process symbol table. |
| BF16 linear rows and routed GEGLU using CBLAS | `cblas_gemm_bf16bf16f32` | Routed GEGLU calls the shared linear provider. That provider uses the explicit library if configured, otherwise the process symbol table. |
| Vector-erf GELU (serial and pool) | `vsErf` | Requires an explicit `CK_BLAS_LIBRARY` path. These two additional maps share the SGEMM source file and are detected by their operation interface. |

This establishes **eight existing providers** for follow-up. Missing symbols can reach the kernel's error return after session initialization. A deployment test for these providers should exercise unset, missing-symbol and working-library cases with the same lookup rules as the C implementation. The companion serving-preflight change adds these eight declarations to the selected provider maps. The two declaration mechanisms have different consumers. In particular, the serving resolver reads `runtime_dependencies`; an `external_runtime` constraint alone is not a deployment preflight.

Run `version/v8/scripts/cks-v8-run audit-dependencies --bundles PATH` to produce the complete per-provider, per-circuit, per-harness and per-plan JSON. Supply multiple bundle directories if required. The ELF inventory includes direct dynamic dependencies irrespective of vendor and hashes each inspected binary. Use `--elf PATH` to inspect additional standalone executables or libraries. For release validation, follow with clean-host startup and request replay plus actual dynamic-library load inspection. A zero count of detected signals does not certify runtime independence.

## Scope of other model claims

The following entries summarize retained run instructions from the model audit. They identify workloads for verification. The P3 artifact sweep did not rerun these checkpoints.

| Model and lane | Phase and dependency to verify |
| --- | --- |
| Fish Audio Drama 3 BF16 | Verify the tower prefill and generated codebook frames with both projections. The text backbone has its own oneDNN/MKL/SLEEF requirements. Certify codec output separately before claiming text-to-WAV independence. |
| DaisyRose, Arete, DR-Tulu2 BF16 | Reproduce the pinned exact text-serving path with its oneDNN/MKL/SLEEF versions. Inspect Qwen3.6, Qwen3.8 and Qwen3-VL BF16 providers per phase, including the Qwen3-VL vision encoder. |
| Archived Qwen4 Q4_K_M | Inspect selected sparse-attention and cache calls for BF16 MKL GEMM and SLEEF despite packed weights. Audit the head separately. |
| MedGemma image/text BF16 | Audit MKL/SLEEF in the measured multimodal path. Each quantized alternative needs its own generated-call manifest. |
| Clef, Karpo and Strands full decision backbones | Audit external math from deployed binaries, including symbols supplied by libtorch. Decision-head-only replay has narrower coverage. |
| Bison, Groundhog, TabPFN, Phonon and packed Qwen | Use the existing portable and accelerated lanes as controls. Record selected backend, checkpoint, phase, dtype and loaded process libraries for each comparison. |

Source recipes include [BF16 serving](../site/_pages/serving.html), [the model bring-up guide](../site/_pages/model-bringup-guide.html), [the v8 runbook](../site/_pages/v8-runbook.html), [Clef](../site/_pages/v8-clef-decision-head.html), [Karpo](../site/_pages/v8-karpo-decision-head.html) and [Strands](../site/_pages/v8-strands-adapted-decision.html).
