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

## Generated attention consumer

The generated probe now composes the relative terms with noncausal
plane-major attention. It adds the two position terms in BF16, then
applies the stored bias to the scaled query-key score. The provider
stages the output in planner-owned scratch, with one FP32 score row,
and publishes it only after successful execution. Padding keys are
ordinary keys in the SAM attention contract; the provider does not
insert a padding mask.

The asset-free rectangular fixture matches an independent NumPy
reference bitwise and checks that a nonfinite key leaves the previous
output untouched. The two-plane, 14x14, 64-channel BF16 case compares
against PyTorch CPU math SDPA on identical seeded Q/K/V, including
the optional pinned block-0 position tables. It uses rtol 0.008 and
atol 3e-5, not a bitwise SDPA contract. A no-bias control confirms that
the tested positional bias materially changes the output. This scalar
provider establishes numerical behavior, not CPU speed at full scale.

## Spatial window layout

The checked BF16 layout op maps raster rows to window-major, then
head-major, rows and can invert that mapping. It writes positive zero
to partial windows when packing and drops those positions on unpack.
An asymmetric asset-free generated graph runs raster Q/K/V, window
pack, relative terms, attention, and raster recovery. The packed
queries and restored output agree bitwise with NumPy. Masking padded
positions would change the answer in this fixture.

The raster Q/K/V fixture uses synthetic zero padding after projection.
The publisher instead pads hidden rows before its biased projection.
All 2,304 values of the real block-0 bias are nonzero; zero-padding Q/K/V
after projection is not equivalent.

## Generated padded QKV projection

A separate generated probe packs hidden rows before a checked BF16
biased projection, using the portable ordered reduction. The portable
fixture detects double rounding if bias is applied after the dot has
already been stored as BF16. The pinned case uses block-0 weights and
bias with synthetic 768-channel hidden rows. Its padded QKV rows equal
the publisher bias bitwise, and all 18x2304 outputs match the PyTorch
CPU comparator within the declared rtol 0.008 and atol 3e-5.

Set `CK_SAM_QKV` to the 3,543,552 byte inclusive range
5876231984-5879775535 of the same pinned shard to reproduce the
optionally asset-backed test. The probe validates SHA-256 and reads
bias then weight. The portable test has no checkpoint dependency.

## Connected block-0 attention

The generated SAM attention circuit starts with post-normalization
raster rows, pads before the biased QKV projection, splits its packed
output into window/head planes, applies relative-position attention,
restores raster order, and runs the output projection. Restoring raster
before the pointwise output projection avoids projecting discarded rows.
The asset-free test checks the exact split planes and final BF16 values
against NumPy, and verifies a rejected input leaves the prior final
output unchanged.

The pinned PyTorch 2.6.0 CPU math comparison uses the publisher's
block-0 attention weights and synthetic post-normalization rows
(9x15, padded to two 14x14 windows, 12 heads, head dimension 64).
Max absolute error was 0.0078125 and RMSE was 2.947013e-5, below
the exploratory caps 0.03125 and 0.00390625. This is neither a
bitwise contract nor a full-resolution or image-driven model result.
To reproduce with the existing QKV and relative-table assets, also set
`CK_SAM_OUTPUT_PROJ` to inclusive shard bytes 5875050800-5876231983
(bias followed by weight), then run
`python -m pytest -q -s tests/test_v8_sam_connected_attention.py`.

## Complete generated block 0

The block circuit adds both LayerNorms, the attention residual,
biased MLP projections with exact erf GELU, and the second residual
using existing checked providers. Explicit BF16-to-FP32 and FP32-to-BF16
operations surround the FP32 LayerNorm and GELU providers; storage policy
is declared by the source manifest. The asset-free test exercises
nonzero residual and MLP inputs and verifies that nonfinite input
does not replace the previous final output.

On the same synthetic 9x15 hidden grid with two 14x14 windows and the
publisher's full block-0 weights, the generated block reaches max
absolute error 0.015625 and RMSE 0.000364686 against PyTorch 2.6.0
CPU, within exploratory block caps of 0.125 and 0.015625. This is
a full block, not a full-resolution encoder comparison. Add
`CK_SAM_MLP_NORM` with inclusive shard bytes 5879782448-5889233455
to the other three pinned assets and run the same test command.

## Document pixels through block 0

The image circuit accepts prepared RGB8 HWC pixels. Generated C
normalizes to BF16, packs raster patches in channel/row/column order,
projects using the pinned 16x16 patch weights and bias, and adds the
learned absolute position tensor in BF16 before invoking block 0.
The oracle computes independently from its prepared pixels with
PyTorch BF16 normalization, Conv2d (stride 16), position addition, and
the block. Both resize lanes use Pillow bicubic: the CKE host assembles
resize and center padding explicitly, while the oracle uses ImageOps.pad.
This does not establish independent RGB decoding or resize-library parity.

The test derives portrait receipt and landscape cheque inputs from the
existing public synthetic fixtures by adding neutral margins. It does
not generate or score document text. It checks RGB pixels and normalized
patch samples exactly, then records max absolute error and RMSE at
projection, position addition, and the complete block output. The
asset-free generated test checks the same wiring at small geometry.
For the full 1024x1024 case, add `CK_SAM_PATCH_POS` with inclusive
bytes 6058716464-6066189103 (patch bias, patch weights, absolute
positions) from the pinned shard to the other assets.

Results on P3 with Pillow 13.0 and PyTorch 2.6.0 CPU, seeded fixtures
as described above. Each lane processed the full 1024x1024 image and
64x64 patch grid. RGB and BF16 patch operands were bitwise equal.

| Synthetic input | Projection max / RMSE | After position max / RMSE | Block 0 max / RMSE |
| --- | ---: | ---: | ---: |
| Portrait receipt | 0.00390625 / 3.76429e-6 | 0.0078125 / 5.22715e-6 | 0.0625 / 2.71212e-4 |
| Landscape cheque | 0.0078125 / 1.41160e-5 | 0.015625 / 1.61824e-5 | 0.0625 / 5.97385e-4 |

Both cases met the exploratory max/RMSE caps (0.03125 / 0.00390625
for projection and position addition, 0.25 / 0.03125 for block 0).
These are image-fed block-level results, not full encoder certification.

Next: repeat the image-fed check through a complete SAM encoder,
including global attention and the convolutional neck. CLIP, projector,
decoder, scoring, and serving are separate remaining gates.
