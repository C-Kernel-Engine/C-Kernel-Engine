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
separate detector heatmap and recognizer inference, and the CPU provider.
Each timing median is from nine warmed image-to-text executions; image I/O,
decode, preprocessing, detector, all crops, recognition and text assembly are
included. Build, library/session load and the first warm-up are excluded.

## Initial Ryzen comparison

| Physical cores | Receipt CKE / ORT (ms) | Cheque CKE / ORT (ms) |
| ---: | ---: | ---: |
| 1 | 201.52 / 21.08 | 131.08 / 14.59 |
| 4 | 159.32 / 33.90 | 103.41 / 25.32 |
| 8 | 152.40 / 36.20 | 98.98 / 29.93 |

At eight cores the recognizer was 139.59 ms for the receipt and 86.41 ms
for the cheque, versus 22.58 and 17.32 ms in ONNX Runtime 1.31.1. The best
measured ORT latency for this configuration was at one thread. Do not infer
an ORT scaling limit from this two-image run. Both runtimes matched 8/8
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

Next, profile the Latin convolutions and compare a native quantized provider
with the same accuracy fixtures. That targets the measured recognition
bottleneck while addressing the current weight expansion. Review workspace
liveness separately instead of inferring memory savings from generated code
size.
