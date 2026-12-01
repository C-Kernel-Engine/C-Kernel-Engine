# Speak one sentence from a Linux C application

Build this example on x86-64 Linux with a C compiler. The demo links to a small POSIX shared library that calls the native Kokoro frontend with an argument vector and waits for its exit. Inference runs in the child host linked to the matching generated model library. A caller needs the runtime bundle, lexicon, voice and system libraries on disk. The application can keep running after a request. This blocking example returns a WAV and leaves playback to the application.

From the CKE checkout, use a build-side Python environment with the [pinned exporter packages and platform](../../tts/reference/fixture_manifest.json). The relative repository path is `version/v8/tts/reference/fixture_manifest.json`. Set KOKORO_DIR to the [pinned Kokoro checkpoint](https://huggingface.co/hexgrad/Kokoro-82M/tree/e8a90b41091c3c5b70375c47cc959799920fa4d6) containing config.json, kokoro-v1_0.pth and voices/af_heart.pt. Set US_GOLD to the [pinned US gold lexicon](https://raw.githubusercontent.com/hexgrad/misaki/fba1236595f2d2bf21d414ba6e57d25256afada3/misaki/data/us_gold.json). Install a C compiler with OpenSSL development headers. The example selects the eight-worker AVX2/FMA provider. Choose a new output directory.

```sh
export OUT="$PWD/kokoro-build"
sh version/v8/examples/kokoro_linux/build-model.sh
app="$PWD/version/v8/examples/kokoro_linux"
sh "$app/build.sh"
"$app/say" "$OUT/frontend/native-kokoro-text" "$OUT/bundle" \
  "$OUT/frontend/us-gold.cklex" "$OUT/hello.wav" 'Hello there.'
aplay "$OUT/hello.wav"
```

For a runtime-only install, copy say, libreadback.so, native-kokoro-text and us-gold.cklex. Preserve bundle/native-kokoro-dispatch, bundle/af_heart.ckvoice, and bundle/64/{generated.so,native-kokoro-wav,request.cktts}. Use absolute paths and a fresh WAV filename. The bundled dispatcher verifies artifact hashes and accepted phoneme counts. The standalone lexicon has a bounded English vocabulary. Numeric handling and long-text segmentation in the Linux service are separate capabilities.

On an Intel i7-14700T, a fresh build spoke “Hello there.” with seed 42 and eight workers. The 36,000 PCM16 samples at 24 kHz matched the retained deployment WAV byte for byte. The process took 2.76 s and peaked at 2,449,708 KiB RSS on this run. generated.so was 163,616 bytes, request.cktts was 324,780,844 bytes. This demonstration covers x86-64 Linux. Mobile operating systems, bare metal and an in-process general-purpose speech API need separate ports and measurements.
