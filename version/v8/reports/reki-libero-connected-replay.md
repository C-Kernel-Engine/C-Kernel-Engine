# REKI recorded LIBERO action replay

Episode zero, frame zero goes through two generated vision calls, positioned decoder prefill, and the generated ten-step action schedule. The published CPU PyTorch replay independently uses the reference vision-language features. The connected regression compares each step over ten action rows and seven valid channels using the existing absolute tolerance of 0.01.

Use the fixture and checkpoint described in [the capture utility](../../../tests/capture_reki_libero_reference.py). Supply the CKE-converted released Libero text weights and a generated 256-by-256 vision bundle made from the corresponding folded patch weights. Build the positioned text decoder through ordinary v8 lowering.

```sh
python version/v8/scripts/build_reki_positioned_decoder_v8.py \
    --weights-dir "$REKI_TEXT_WEIGHTS" --context-len 192 \
    --output "$REKI_POSITIONED_BUNDLE"
```

Set `CK_REKI_POSITIONED_BUNDLE` to that output directory, `CK_REKI_VISION_BUNDLE` to the image encoder bundle, and the existing `CK_REKI_LIBERO_CHECKPOINT`, `CK_REKI_LIBERO_RECORDING`, and `CK_REKI_REFERENCE` variables as for the recorded action replay. On the tested CPU the projection and attention schedule needs the selected MKL and SLEEF provider libraries.

```sh
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CK_NUM_THREADS=4 \
    python -m pytest -q -s tests/test_v8_reki_conditioned_schedule.py -k connected
```

The text entry receives four section-major position rows after the embedding buffer has been populated. It returns all final normalized rows and resets the request cache before returning. The packet still fixes camera preparation, tokenizer output, rotary tables, normalized proprioception and initial noise. The retained measurements cover a single recorded request and component-level timing, with no matched end-to-end speed verdict. See [the replay results](reki-libero-connected-20261203.json).
