# Bison-1 choice scoring

Use baselabs/bison-1 revision bf8350b2c59eb6c36e95d02a2af870aec18724a7.
Set BISON to the local checkpoint directory. Use an AVX2 Linux host, the
CKE development environment with tokenizers, and an LP64 dgemm_ provider.
Allow over 60 GiB of free disk on the output volume for the temporary arena.
Each request verifies weights and builds a graph. Large checkpoints take minutes.

```bash
export CK_BLAS_LIBRARY="$(python -c "import torch; print(torch.__path__[0]+'/lib/libtorch_cpu.so')")"
export CK_NUM_THREADS=6 MKL_NUM_THREADS=6 OMP_NUM_THREADS=6
choices=(python -m version.v8.decision.render_bison_choices --checkpoint "$BISON"
         --input tests/fixtures/decision/bison_choices.json)
"${choices[@]}" --run --output case
"${choices[@]}" --repl --output cases
"${choices[@]}" --serve 8081 --output scratch
```

Edit the example state, question instructions and ordered criteria. Inputs
use the CKE rendering of the pinned two-question choice format. The packed
limit is 512 tokens. Each REPL line replaces the state. Exit with :quit.
The loopback service uses the questions in the local file, takes one request
at a time and removes temporary artifacts. The existing /evaluate protocol
for small packaged heads is separate. Use another terminal to submit a state.

```bash
curl -fsS 127.0.0.1:8081/v1/decisions -H 'Content-Type: application/json' \
  -d '{"state":"My app crashes at login. I am not asking for a refund, I just want to sign in."}'
```

For independent verification, leave the example at two questions and use
fresh output paths. Results are raw option logits and the highest scoring
label. Ties select the first listed label. No business action is taken.

```bash
"${choices[@]}" --output packed.json
args=(--checkpoint "$BISON" --request packed.json)
python -m version.v8.decision.capture_bison_block_oracle "${args[@]}" --out oracle.json --threads 6
python -m version.v8.decision.run_bison_backbone "${args[@]}" --output checked \
  --oracle oracle.json --max-abs 0.5 --max-rmse 0.25
CK_BISON_BF16_CHECKPOINT="$BISON" python -m pytest -q tests/test_v8_bison_choices.py
```

Inspect checked/report.json, checked/call.json, checked/layout.json and
checked/generated.c. Python renders and packs inputs and stages embeddings.
The native graph executes the transformer layers and readout. A match
on the retained fixture establishes the tokenization of that example only.
