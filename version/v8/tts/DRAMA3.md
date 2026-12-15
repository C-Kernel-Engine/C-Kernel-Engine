# Drama 3 text to speech on CPU

Use a local fishaudio/drama-3 checkout at 78e5ab79e49aa9a25abe8799eff2c4d73a1c3216,
a matching converted BF16 weights directory and a v8 text bundle exposing
ck_model_decode_prepared_embedding. Set DRAMA, WEIGHTS and BUNDLE accordingly.
The Ryzen test used context 256, AVX-512, OpenMP oneDNN 3.7.1, SLEEF, MKL
and LP64 OpenBLAS. Point CK_SLEEF_LIBRARY, CK_MKL_LIBRARY and CK_BLAS_LIBRARY
at the corresponding shared files before launching. The generated 65 GiB
text backbone can use file-backed weights on Linux.

```bash
export CK_BUMP_FORCE_MIXED=1 CK_NUM_THREADS=8 OMP_NUM_THREADS=8
speech=(python -m version.v8.tts.drama3_native_harness --checkpoint "$DRAMA"
        --bundle "$BUNDLE" --weights "$WEIGHTS" --max-frames 96)
"${speech[@]}" --output speech-one --text 'The blue train leaves at noon.' --require-eos
"${speech[@]}" --output speech-many --repl --require-eos
"${speech[@]}" --output speech-host --serve 8082
```

Use fresh directories. Enter one utterance per line and :quit to end the REPL.
CLI and REPL write request-N.wav and request-N.json. The JSON contains
semantic IDs, codebooks, completion reason and timings. The server returns
a completed 44.1 kHz mono PCM16 WAV and rejects unfinished utterances.
It accepts one synthesis at a time, with the default voice and WAV format.
Allow several minutes per request. In another terminal run

```bash
curl -fsS localhost:8082/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"drama-3","input":"The blue train leaves at noon.","response_format":"wav"}' \
  -o speech.wav
cmp speech-one/request-1.wav speech.wav
```

Python schedules the generated text backbone, shared and residual codebook
tower, embedding feedback and codec. The audio MTP heads predict codes
within a frame. They do not accelerate text generation.

For the exact two-frame and recovery regression, configure the assets first.

```bash
python -c 'import json,sys; print(json.dumps(dict(zip(["checkpoint","bundle","weights"],sys.argv[1:]))))' \
  "$DRAMA" "$BUNDLE" "$WEIGHTS" > assets.json
CK_DRAMA3_NATIVE_ACCEPTANCE_JSON="$PWD/assets.json" python -m pytest -q tests/test_v8_drama3_native_harness.py
```
