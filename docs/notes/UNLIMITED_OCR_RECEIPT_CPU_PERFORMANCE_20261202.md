# Unlimited-OCR receipt CPU performance

This measures the pinned Baidu Unlimited-OCR BF16 artifact at
`8249d20b2822a7d8a4c22c8d8c9069b5ac36bda3` on a public synthetic
receipt, using eight physical P-cores of the same Intel i7-14700T.
Neither runtime uses SMT siblings or E-cores. The comparison is with
the explicit PyTorch CPU reference in the test, not a hosted service.

## Decoder

The prompt has 279 rows, including 273 visual rows. Each runtime is
given the prefix from its own image pipeline. The measurement includes
decoder prefill and the cached greedy loop through EOS. It excludes
vision, compilation, and weight loading. Both runtimes emit 138
tokens including EOS.

| Build | CKE prefill / decode (s) | PyTorch prefill / decode (s) | Total CKE / PyTorch |
| --- | ---: | ---: | ---: |
| Control `44ca44b91` | 4.704 / 7.513 | 2.403 / 3.619 | 2.029x |
| Combined candidate, run 1 | 2.501 / 5.827 | 2.361 / 3.580 | 1.402x |
| Combined candidate, run 2 | 2.486 / 5.991 | 2.364 / 3.487 | 1.449x |
| Combined candidate, run 3 | 2.492 / 5.808 | 2.371 / 3.489 | 1.416x |

The candidate combines #1375's fused checked single-row weight loads,
#1376's bounded multirow panels, and #1379's ordered BF16 range
attention. All three runs kept the 138 control CKE token IDs exactly
and recovered all eight annotated receipt fields. PyTorch and CKE
disagreed on two layout-coordinate tokens. This is not exact
cross-runtime numerical parity.

A separate candidate cycle profile attributed 79.7% of sampled prefill
cycles to the bounded projection panel and 83.0% of sampled decode
cycles to the paired single-row projection. Worker code was 7.6% and
range attention 3.4% of sampled decode cycles. Sampled cycles are not
elapsed-time shares, and these profiles were not used as timing runs.

## Fresh image diagnostic

Starting with the same public receipt, each runtime regenerated its
own prefix and matched the bytes of its own retained prefix. The fresh
outputs were passed through the decoder; both reached EOS and passed
all eight fields. The two independent prefix tensors differed by
0.0546875 maximum absolute error and 0.00250341 RMSE.

| Stage (s) | CKE | PyTorch |
| --- | ---: | ---: |
| SAM | 20.799 | 31.989 |
| CLIP | 4.967 | 1.021 |
| Bridge | 0.013 | 0.009 |
| Decoder prefill | 2.510 | 2.365 |
| Cached generation to EOS | 5.866 | 3.482 |
| Sum of measured stages | 34.155 | 38.866 |

This is a single-image sum of separately timed stages. It excludes
image decode and resize, compilation, weight loading, and transitions
between stages. It is not steady-state request latency. No multipage,
live HTTP, or harness run was measured. See tracker #1319 for the
separate serving gate.

## Reproduce the decoder

On the asset-equipped host, locate the pinned checkpoint slices,
tokenizer and independent-prefix archive in
`CK_UNLIMITED_OCR_FULL_DECODER_FIXTURES`. The test checks their content
hashes. Set the affinity list to one logical CPU per physical P-core
on that machine. The example lists the IDs used for this report.

```sh
CK_UNLIMITED_OCR_FULL_DECODER_FIXTURES=/data/cke CK_UNLIMITED_OCR_RING_STEPS=160 \
  CK_NUM_THREADS=8 CK_THREADPOOL_CAPACITY=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  OPENBLAS_NUM_THREADS=1 taskset -c 0,2,4,6,8,10,12,14 \
  python -m pytest -qs tests/test_v8_unlimited_ocr_prefill_logits.py::test_pinned_receipt_full_prefill_logits
```

The full-budget test asserts the CKE token sequence from the control,
EOS from both runtimes, and merchant, date and label-to-price matches
against the public receipt annotation. The timing target is checked on
the matched CPU host, not imposed on portable CI.
