# Unlimited-OCR SAM bring-up

Tracker: [#1319](https://github.com/C-Kernel-Engine/C-Kernel-Engine/issues/1319).
Artifact: [Baidu Unlimited-OCR, revision 8249d20](https://huggingface.co/baidu/Unlimited-OCR/tree/8249d20b2822a7d8a4c22c8d8c9069b5ac36bda3).
This is operation evidence, not image inference or model support.

SAM produces query-dependent relative-position terms along each axis.
For a query at (y, x), the height term for key row ky is the dot
against table row y + H - 1 - ky. The width term is analogous. The
checked provider stores the H height terms followed by the W width
terms, using BF16 inputs, scalar FP64 dot accumulation, and FP32 then
BF16 rounding. The later attention consumer must round the axis sum
at the declared BF16 boundary before applying the score bias.

Equal query and key grids and pre-sized tables are required. The op
does not partition windows, interpolate tables, run attention or
change how padded keys participate. It does not allocate workspace
or materialize a dense per-query attention-bias matrix. The existing
compiler resolves the provider ABI and checks the planned extents.

## Evidence

Run `python -m pytest -q tests/test_v8_relative_position_terms.py`.
The generated asymmetric fixture is asset-free. The optional
PyTorch CPU test uses seeded synthetic BF16 queries and the full local
geometry for one base image: 25 windows by 12 heads, each 14x14 with
64 head channels. CKE and PyTorch 2.6.0 matched all 1,646,400 BF16
terms both with synthetic tables and with the publisher's two
block-0 BF16 tables. This does not establish equivalence with every
PyTorch reduction backend or with the publisher's connected QKV.

To repeat with the checkpoint tables, download the 6,912 byte
inclusive range 5879775536-5879782447 of the pinned
`model-00001-of-000001.safetensors` and set `CK_SAM_RELATIVE_TABLES`
to that file. The test validates the SHA-256 before use. The range was
derived from the shard header, and contains height then width.

Next: test window pack/unpack and consume these terms in window
attention. Prove generated block-0 output on the same Q/K/V before
connecting patch projection, the rest of SAM, CLIP and the decoder.
