# Kokoro Linux reader checks

Run `build-model.sh` from the CKE root in the pinned upstream Kokoro and Misaki
environment. Set `KOKORO_DIR` to the checkpoint directory, `US_GOLD` to
Misaki's pinned US Gold JSON and `OUT` to a new absolute output directory.
Then run `sh version/v8/examples/kokoro_linux/build.sh`.

The example adds missing words from the hash-checked US Silver dictionary
installed with Misaki. Gold wins even when its entry lacks a default.
The exported file keeps its existing name `us-gold.cklex`. Check
`frontend/frontend_manifest.json` for both source digests and the number of
Silver entries. To reproduce the Gold-only frontend, run
`version/v8/tts/build_kokoro_lexicon_frontend.py` without `--include-us-silver`.
Keep the generated frontend and sidecar together.

The whole-text reader uses context-dependent pronunciation. Try
`--prefer-sentence-breaks` on `version/v8/tts/speak_kokoro_text.py` to allow
a new sentence to start with a connector such as “The” without a penalty.
Compare the chunk spans in the two JSON reports. This can change voice rows,
durations and audio. The default preserves existing chunk plans.

## Controlled comparison

Use the pinned capture procedure in `version/v8/tts/reference`. From the root,
with `CAPTURE` set to that capture directory, run

```sh
export CK_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m tests.diagnose_kokoro_source_waveform --model-dir "$KOKORO_DIR" --capture-dir "$CAPTURE" --thread-sweep
CKE_TTS_RUN_PARALLEL_SCALING=1 CKE_TTS_RUN_HW_FMA_REPLAY=1 python -m unittest -v tests.test_v8_kokoro_generated_waveform
```

The sweep compares each PyTorch run with a one-thread baseline and a repeat,
using the same captured draws. The generated graph consumes the harmonic
Gaussian. Midpoint downsampling discards the initial phase perturbation and
the extra source noise output is unused. Inspect the connected diagnostic
JSON even when unittest succeeds. Its absolute limit remains 0.0002.
Native seed-42 WAVs are a separate execution check.
