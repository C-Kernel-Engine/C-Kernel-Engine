#!/bin/sh
# Run from the CKE checkout with its exporter Python environment active.
set -eu
: "${KOKORO_DIR:?set to the pinned Kokoro model directory}"
: "${US_GOLD:?set to the pinned Misaki us_gold.json}"
: "${OUT:?set to an absolute work directory for the new bundle}"
mkdir -p "$OUT"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
t=version/v8/tts
python "$t/export_kokoro_bump.py" --model-dir "$KOKORO_DIR" --output-dir "$OUT/bump"
python "$t/export_kokoro_voice_bank.py" "$KOKORO_DIR/voices/af_heart.pt" "$OUT/af_heart.ckvoice"
python "$t/build_kokoro_dispatch_bundle.py" --bump-dir "$OUT/bump" \
    --voice-bank "$OUT/af_heart.ckvoice" --runtime-lengths --runtime-experimental-range \
    --conv-provider avx2_parallel --conv-workers 8 --output-dir "$OUT/bundle"
python "$t/build_kokoro_lexicon_frontend.py" --config "$KOKORO_DIR/config.json" \
    --misaki-us-gold "$US_GOLD" --include-us-silver --output-dir "$OUT/frontend"
