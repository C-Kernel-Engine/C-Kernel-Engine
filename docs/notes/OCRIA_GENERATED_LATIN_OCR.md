# OCRia Nano 1.0.0 upright Latin image OCR

The detector and Latin recognizer are compiled to two checked CKE entries. ONNX
parses the pinned model assets at build time only. The image runner uses Python,
Pillow, NumPy and SciPy for image decoding, geometry, connected components and
CTC string assembly. All learned operations, including the recognizer's affine
quantization boundaries and CTC top-1/confidence head, execute in generated C
and native kernel providers. The runner does not implement the model's
orientation/script router, other recognizers, document layout or PDF parsing.
Treat it as a bounded image lane, not as a replacement for the publisher's
whole application. Review the upstream model terms before using the assets.

```sh
python version/v8/scripts/run_ocria_generated_v8.py build "$ASSETS" "$NEW_BUNDLE" \
  --target-isa avx2_fma
taskset -c 0-7 python version/v8/scripts/run_ocria_generated_v8.py run "$NEW_BUNDLE" \
  tests/fixtures/nano_vl_ocr/receipt.png --threads 8 --repeats 9 \
  --fact 'NORTH MARKET' --fact 'TOTAL 13.39' --oracle "$ASSETS"
```

Use the portable build by omitting `--target-isa`, and select one hardware
thread per physical core appropriate to the host. Omit `--oracle` for a native
run with neither ONNX package nor the original model files. The default
bundle has a 512x512 detector and 512-wide Latin crops; the importer checks
geometry and the runner refuses inputs outside the built geometry. The
ONNX Runtime comparison uses the same crop padding and image-side code, a
separate detector heatmap and recognizer inference, and the CPU provider
with idle intra-op spinning disabled.
Each timing median is from nine warmed image-to-text executions; image I/O,
decode, preprocessing, detector, all crops, recognition and text assembly are
included. Build, library/session load and the first warm-up are excluded.

## Initial Ryzen comparison

| Physical cores | Receipt CKE / ORT (ms) | Cheque CKE / ORT (ms) |
| ---: | ---: | ---: |
| 1 | 201.88 / 20.97 | 131.42 / 14.59 |
| 4 | 159.09 / 12.22 | 104.10 / 8.88 |
| 8 | 152.33 / 10.88 | 98.65 / 8.02 |

At eight cores the recognizer took 139.29 ms for the receipt and 85.94 ms
for the cheque, versus 6.25 and 3.51 ms in ONNX Runtime 1.31.1. The
receipt used 16 crops and 412 CTC steps; the cheque used 9 crops and 378
steps. Both runtimes matched 8/8
receipt facts and 4/4 cheque facts and returned identical strings, matching
crop boxes and used CTC IDs. Both added an extra `:2` on the receipt date
line. Detector maximum error was below 8.7e-7; maximum CTC confidence
difference was 0.07030 on receipt and 5.97e-8 on cheque. These results are
not a claim of confidence parity or general OCR accuracy.

The generated sources total 52,858 bytes and the linked model libraries
79,112 bytes (only system C and math libraries are dynamically needed).
ONNX Runtime's standalone native library on that host was 29,352,200 bytes,
excluding its Python binding and other support files. The ONNX detector and
recognizer artifacts total 1,291,110 bytes including graph metadata. CKE
requires 3,520,420 bytes for packed weights, including padding: the current
import expands integer weights to FP32. Its two arena allocations reserve
128,384,220 bytes outside the weight spans; those are explicit arena sizes,
not RSS. ORT workspace and end-to-end process RSS were not measured.

The 512-wide recognizer calls 29 convolutions per crop. Its 16 pointwise
convolutions account for 139.5 million of the 146.0 million nominal MACs per
crop. This is a work count, not a measured cycle share. Profile those calls
and compare a packed quantized pointwise provider next, preserving the
existing accuracy fixtures. Review workspace liveness separately instead of
inferring memory savings from generated code size.

## AVX2 Q/DQ follow-up

On Ryzen, `perf record -e cycles:u` attributed 32.8% of baseline user
cycles to the scalar Q/DQ body, plus at least 7.7% to its clamp calls.
Pointwise GEMM was about 17.0%. Vectorizing Q/DQ reduced its share to
2.8% in the follow-up profile. Pointwise convolution then took 31.8%,
other grouped convolutions 20.4%, and worker loops 21.4%. These are
whole-process sampled shares, not a per-layer roofline.

Eight physical cores, 11 warm runs per process, baseline/candidate/
candidate/baseline ordering on the shared Ryzen host:

| Image | Baseline CKE median range | AVX2 Q/DQ median range | ORT in candidate processes |
| --- | ---: | ---: | ---: |
| Receipt | 159.0-206.2 ms | 56.8-61.8 ms | 11.0-12.2 ms |
| Cheque | 136.8-143.6 ms | 41.1-42.5 ms | 9.3-9.9 ms |

Separate `perf stat` receipt runs (35 measured iterations) had 11369 ms
process task-clock over 7.38 s baseline and 7068 ms over 2.55 s candidate,
averaging 1.54 and 2.77 busy core-equivalents. These include thread
waiting/spinning and process overhead; they do not establish useful
FMA utilization. Generic cache-miss counts did not consistently move the
same way across the two images. This is not an LLC or bandwidth finding.
The two builds matched heatmaps and used CTC confidences bitwise, as
well as boxes, IDs and text, on both fixtures.

The optional X-Ray adapter
`python version/v8/scripts/xray_onnx_qdq_v8.py PACKET/bundle.json`
executes an independent ONNX Q/DQ graph on verified packet operands,
reporting mismatches without graph rewrites. It is not a replacement
for the optimized connected ONNX oracle or a native replay-fidelity check.

There is no KV-cache region in either OCR arena. Named detector features
and input account for 109,969,408 bytes and Latin features/input account
for 17,686,528 bytes. An offline lifetime count, retaining external inputs
and final outputs, finds peaks of 15,728,640 and 1,638,400 bytes respectively
among declared graph buffers. Those are live-byte lower bounds, not
implemented allocation sizes. Reuse needs to follow resolved calls and
exclude any aliased, exported, or persistent operands that outlive a call.

## Matched physical-core sweep

Use the same `taskset` and `--threads` for both processes. Run native
without `--oracle`; add `--oracle "$ASSETS" --oracle-only` for a separate
ONNX Runtime process that does not load the generated libraries. Set
`OPENBLAS_NUM_THREADS=1` so the shared image host does not add BLAS workers.
`busy_core_equivalents` is warmed process CPU seconds divided by elapsed
seconds, including spins, not useful SIMD utilization.

Ryzen 9950X3D, one hardware thread per physical core, receipt image and
55 warm iterations per backend, pinned to CPU 0 through N-1:

| Cores allowed | CKE ms | ORT ms | CKE busy cores | ORT busy cores |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 86.14 | 20.88 | 1.00 | 1.00 |
| 4 | 44.36 | 11.56 | 2.65 | 2.27 |
| 8 | 38.52 | 11.03 | 4.31 | 3.25 |
| 16 | 50.41 | 21.96 | 7.59 | 4.63 |

The 16-core run spans both CCDs. The measurement does not separate
cross-CCD cost from additional dispatch and synchronization. At eight
cores, detector was 8.89 / 1.39 ms and recognition 25.60 / 6.28 ms
(CKE / ORT). The two stages acquire CPU time in separate worker pools,
but have the same eight physical CPUs available and run sequentially.
In separate 25-iteration receipt processes, `perf stat` counted
approximately 54.4 billion instructions for CKE versus 14.2 billion for
ORT at eight cores (including startup and host processing). At 16 cores,
CKE's context switches increased from 57,199 to 270,745 and its CPU
migrations from 31 to 2,339. Those are scheduling symptoms, not a
measurement of L3 misses or the cause of each switch.

A diagnostic static partition of equal-sized pointwise tiles was
effectively tied on eight cores (receipt 38.4-38.7 ms baseline, 38.5 ms
candidate). It regressed latency on both fixtures at 16 cores and was
not shipped. A separate diagnostic, keeping the detector at eight
threads but assigning up to eight simultaneous crops to single-threaded
recognizer instances, improved receipt from 38.35 to 27.97 ms and cheque
from 27.45 to 25.95 ms. Outputs remained bitwise equal at the used CTC
confidence boundary, with the same IDs and text. That prototype replicates
full recognizer arenas and weights; it is not a production mode.
Treat packed pointwise projection and workspace reuse as the next
steps, and retest crop scheduling once workspace per worker is bounded.

## One-core attribution

On the same Ryzen CPU 0, with an idle SMT sibling, one intra-op thread,
BLAS capped at one, and 60 warmed full receipt runs, CKE measured
86.15 ms (19.16 detector, 63.02 Latin) and ORT 20.76 ms (3.39 detector,
14.00 Latin). Each averaged one busy core and had no active worker
threads. `perf stat` recorded about 29.49B versus 7.57B user cycles and
124.15B versus 27.65B user instructions, including process startup.
CKE's cycle samples were 41.2% pointwise and 30.4% other grouped
convolutions. Annotating the hot pointwise loop showed YMM broadcasts,
loads, and `vfmadd231ps`: FP32 SIMD is active.

With ORT graph optimization disabled, the receipt took 47.07 ms instead
of 20.83 ms in a separate run. Used IDs and text agreed. That switch
changes multiple optimizations, not just quantization. The optimized
graph used 29 `QLinearConv` and 11 `QLinearAdd` nodes for Latin, and
blocked channel layouts in the detector. On a synthetic capturable
head fixture using its real 192-by-792 weights and 128 input positions,
isolated warm ORT `QLinearConv` took 37.33 us, versus 267.65 us for the
current CKE FP32 convolution alone. Requantizing CKE's output matched
all 101,376 output bytes for that fixture. Sampling the isolated ORT
node and disassembling its hot addresses confirmed ZMM `vpdpbusds` with
weight reuse across several input rows. This is a different arithmetic
path; the one fixture does not establish general exact equivalence.

CKE had about 4.81x as many demand-L2 data requests in a separate
counter pass, but a higher L2 hit ratio (97.5% vs 93.3%). These counters
include the whole pipeline and cannot isolate a kernel or prove
bandwidth saturation. Do not infer a prefetch deficiency or peak FMA
utilization from them. A proper roofline needs a per-operation
measurement against a bandwidth ceiling for the actual residency level
and separate FP32 and U8xI8 compute ceilings.

Next acceptance experiment: a packed U8xI8 pointwise provider with an
independent integer reference, identical logical operands, explicit
accumulation/requantization semantics and portable fallback. Compare
packing cost, cycles, cache traffic and output bytes independently
from the connected OCR task. Evaluate blocked FP32 detector convolution
separately.

The first private, fixed-shape VNNI prototype on that same synthetic
head fixture measured 53.46 us for the packed dot product plus native
requantization, versus 256.58 us for CKE's FP32 convolution alone and
37.35 us for ORT's quantized operator. Packing and session setup were
outside the timed region. All 101,376 accumulators matched an
independent int64 reference and all 101,376 U8 output bytes matched
ORT. The padded weight panel occupied 153,600 bytes versus 608,256
bytes for the FP32 weight matrix, before scales, bias and alignment.
This is evidence for the quantized provider design, not a shipped
provider or an end-to-end speedup.

## Generated packed pointwise lane

Build with `--packed-pointwise --target-isa avx512_vnni` to select all
16 eligible pointwise calls. The checked loader requires AVX2, FMA,
AVX-512F and VNNI before loading this target. The portable target
implements the same integer contract without VNNI. The FP32 path
remains the default; the other 13 recognizer convolutions and
the detector are unchanged at the graph level.

Packed model weights stay INT8. The provider quantizes the input into
planner-owned U8 scratch, performs zero-point-corrected INT32 dot
products, and applies per-output scales, nearest-even rounding, and
saturation. It emits the dequantized FP32 result for remaining mixed
precision consumers. This is not yet an all-INT8 graph. Only explicit
single-consumer affine output edges with compatible bias and scale
semantics are fused. No ONNX dependency is needed to run either image.

On Ryzen, warmed full image-to-text medians from 25 runs at fixed
512 recognizer width:

| Physical cores | Image | FP32 baseline | Packed VNNI | ORT |
| ---: | --- | ---: | ---: | ---: |
| 1 | Receipt | 86.07 ms | 70.18 ms | 21.02 ms |
| 1 | Cheque | 58.56 ms | 49.56 ms | 14.45 ms |
| 8 | Receipt | 38.31 ms | 35.65 ms | 11.10 ms |
| 8 | Cheque | 27.13 ms | 25.35 ms | 8.13 ms |

Both runtimes matched 8/8 and 4/4 expected facts, crop boxes, used CTC
IDs and raw text. ORT confidence differences remain; the maximum values
are unchanged from the FP32 baseline on both fixtures. The packed
recognizer's stored weights went from 3,191,136 to 877,824 bytes, and
non-weight arena space from 18,051,168 to 12,836,928 bytes.

An initial serial, dynamically indexed VNNI implementation regressed
latency. Fixed register tiling, vector input packing, removal of unused
FP32 Q/DQ results, and parallel output panels removed that regression.
The eight-core receipt profile puts mixed grouped FP32 convolution and
pool worker loops ahead of the packed dot product. A separate controlled
320-wide receipt run took 26.81 ms and retained ORT text and CTC-ID
agreement; it cannot accept the longest cheque crop. Do not generalize
that result to arbitrary crops. A width bucket needs a verified
right-context guard and a full-width fallback. Other next targets are
the remaining spatial/depthwise operators and the blocked FP32 detector.

## Byte-activation recognizer

`--byte-activations --target-isa avx512_vnni` builds a separate circuit
and native library. With `--target-isa portable` it uses scalar providers
for the same arithmetic. The original default and `--packed-pointwise`
remain available for A/B testing; the two opt-in modes are mutually
exclusive. ONNX is not loaded when executing a generated bundle.

The importer establishes matching affine scales and zero points before
connecting U8 ports. The planner reserves one byte per element. The
convolution maps resolve explicit INT32 reduction contracts and per-output
FP32 requantization. Packing at build time produces position-major byte
execution with 16 packed pointwise convolutions, 13 signed spatial or
depthwise convolutions, and 11 affine byte adds. Within the recognizer,
FP32 remains at normalized input and dequantized logits for CTC confidence.
The detector remains FP32, as in the pinned oracle. Recognizer model weights
occupy 838,144 bytes; its non-weight arena is 3,034,176 bytes, versus
12,836,928 bytes for the previous mixed path.

Eight physical Ryzen cores, 25 warmed full-image runs, same 512-wide
recognizer geometry:

| Image | Previous mixed path | Byte-activation path | ORT |
| --- | ---: | ---: | ---: |
| Receipt | 35.58 ms | 22.71 ms | 11.11 ms |
| Cheque | 25.55 ms | 17.97 ms | 8.13 ms |

Both images match ORT text, used CTC IDs and crop boxes; all 12
fixture facts pass. Receipt confidence maximum difference is 5.96e-8;
cheque is 0.01202. Comparing raw intermediate outputs against the
optimized ORT graph gave 640/640 exact crop-operator outputs for the
receipt and 302/360 for the cheque. The first cheque mismatch is one byte
at a residual-add midpoint (CKE 110, ORT 109). Neither dtype agreement
nor task agreement is a claim of universal bitwise parity. FMA
experiments did not produce a proven portable replacement contract.

The final detector is approximately 8.4 ms versus 1.45 ms in ORT,
representing the majority of the remaining end-to-end latency gap.
Detector-only perf samples put grouped FP32 convolution at 37%,
pointwise FP32 at 22%, and dispatch/worker loops at 25%. Optimize its
FP32 spatial execution and scheduling separately, rather
than quantizing it merely to match the recognizer's dtype.

## Detector row execution and guarded crop widths

The AVX-512 target now specializes eligible 3x3 FP32 one-input-per-group
convolutions. Each worker processes disjoint rows. The vector interior
avoids per-output geometry checks and the borders retain the original
padding and accumulation order. A separate experiment widening the
pointwise FP32 vectors did not materially improve full OCR and was not
retained.

Add `--latin-bucket-width 160 --latin-bucket-width 224 --latin-bucket-width 320`
to a byte-activation build to enable optional shorter recognizable crops.
The importer traces the local graph to determine the right-context
bound: one position per four pixels, with 79 pixels of maximum right
reach. The shortest compiled width that preserves every used position's
support is selected. Crops not admitted by a smaller bucket continue
through the full 512-wide entry; oversized crops are still rejected.
The ONNX comparison uses exactly the same crop widths. Extra resident
stages add 2.51 MB of weights and 4.76 MB of non-weight arena space in
this three-bucket configuration; that space is reported separately.

Eight physical Ryzen cores, 35 warmed runs on the final bucket build:

| Image | Previous fixed-width CKE | CKE row path + buckets | ORT, same buckets |
| --- | ---: | ---: | ---: |
| Receipt | 22.71 ms | 16.74 ms | 9.29 ms |
| Cheque | 17.97 ms | 15.30 ms | 7.51 ms |

The detector-only row change saved about 0.9 ms at fixed width in
alternating runs. Bucketed Latin time is 5.19 / 3.83 ms (receipt /
cheque), versus 4.51 / 2.87 ms in ORT. The longest cheque crop falls
back to width 512. The new path matched original fixed-width CKE
heatmaps and used CTC confidences byte-for-byte, with identical boxes,
IDs and text across receipt, cheque, then receipt again. The prior ORT
cheque confidence difference is unchanged.

The remaining dominant cost is detector execution: about 7.7 ms in
CKE versus 1.4 ms in ORT. The inspected optimized ORT detector uses 40
blocked NCHWc convolutions, with fused ReLU on 33 and sigmoid on one.
CKE currently runs planar convolutions and separate activation passes.
This evidence prioritizes blocked layout and fusion experiments over
another vector-width change; it does not attribute the entire gap to
any one operator.

## Channel-contiguous detector and fused activations

Add `--detector-channel-layout` to opt in. The graph keeps the planar
RGB-to-gray ingress, then uses FP32 position-major activations and
reduction-major packed weights. The 27 single-consumer convolution/ReLU
edges are fused without changing FMA order or negative-zero behavior.
Resize and concat use matching HWC maps. The generic checked add keeps
two-pass rejection-before-write and vectorizes both passes on AVX-512.
The original detector path remains buildable without the flag.

Eight physical Ryzen cores with 40 warmed runs per process, alternating
baseline and candidate, at matched recognition widths:

| Image | Planar CKE | HWC CKE + vector add | ORT |
| --- | ---: | ---: | ---: |
| Receipt | 16.75-16.77 ms | 11.86-11.87 ms | 9.26-9.42 ms |
| Cheque | 15.25-15.26 ms | 10.25-10.36 ms | 7.58-7.60 ms |

The HWC layout and ReLU fusion alone brought detector time from about
7.7 to 4.4 ms. Its follow-up sampled profile attributed 14.4% of cycles
to checked addition. Vectorizing residual adds reduced detector time
to 3.05-3.11 ms; the matched ORT detector remains around 1.4-1.5 ms.
Detector workspace fell from 110,333,052 to 79,645,820 bytes; stored
detector parameters stayed at 329,284 bytes. The final detector and used
CTC confidence tensors match the previous CKE build byte-for-byte, with
matching boxes, IDs and text in an A/B/A request sequence. Both engines
pass all 12 expected facts. Prior ORT confidence differences are unchanged.
These two fixtures meet a 1.5x latency target, not full timing parity
or general accuracy certification.

## ThinkStation P3: physical P and E cores

The Intel Core i7-14700T exposes AVX2/FMA and VEX AVX-VNNI on both core
types, but no AVX-512. The prior AVX2/FMA build still used scalar
fallbacks for HWC convolution and for the recognizer's INT8 dot
product. On eight P-cores that build took about 255 / 198 ms for
receipt / cheque, despite producing the same text as ORT.

Build with `--target-isa avx_vnni` on an admitted host, retaining
`--byte-activations --detector-channel-layout` and the width buckets.
The existing maps and accumulator contracts are unchanged. The new
target emits YMM VEX `vpdpbusd` for byte pointwise ops. The 256-bit
vector paths also cover affine byte operations, spatial convolution,
FP32 HWC convolution and checked residual add. No ISA assumption
about AVX-512 is made in the P3 build.

Warm full OCR medians, same physical CPU affinity, thread count,
images and crop widths in CKE and ORT 1.31.1. P-core tests pin one
hardware thread per physical core:

| Core set | Receipt CKE / ORT | Cheque CKE / ORT |
| --- | ---: | ---: |
| 1 P | 43.11 / 25.21 ms | 39.54 / 21.23 ms |
| 2 P | 35.64 / 20.77 ms | 30.48 / 17.68 ms |
| 2 E | 56.45 / 36.36 ms | 48.62 / 30.21 ms |
| 8 P | 25.11 / 18.61 ms | 21.18 / 13.92 ms |
| 4 P + 4 E | 26.05 / 20.45 ms | 22.09 / 15.24 ms |

A separate reversed-order check used one backend per process. Eight
P-cores reproduced 25.07 / 17.46 ms and 20.79 / 14.45 ms; 4P+4E
reproduced 26.16 / 19.38 ms and 21.93 / 15.20 ms. Eight P-cores are
faster in absolute terms even where adding E-cores lowers the ratio
relative to ORT. CKE's 8P detector remains roughly 6.8-7.0 ms vs
2.2-2.4 ms for ORT. The Ryzen ratio does not carry across unchanged in
the single- or dual-core cases. Both fixtures retained matching CTC
IDs and text across the sweep; the ORT confidence differences
are unchanged.
