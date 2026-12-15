# Nemotron 3.5 Lightning CPU decode and MTP verification

CKE generates four CPU entries for this BF16 checkpoint. They run a 52-layer
target step, verify a pair of tokens, propose one draft token and advance the
draft cache through a known token. A Python benchmark controls greedy token
delivery. The C entries execute every model layer and select the token IDs.
The independent prefix replay remains available for diagnosing draft math.

## What the checkpoint contains

The [publisher BF16 checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9)
has 6,513 indexed tensors. The base mapping resolves 6,243 names. The other
270 are the MTP module, including 269 BF16 tensors and an FP32 router
correction bias. The base has 23 Mamba layers, 23 MoE layers and six attention
layers. The auxiliary attention and MoE layers together form **one** draft step.
The draft reuses the target embedding and vocabulary projection weights.
The current replay copies them into its own arena.

The [NVFP4 release](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/tree/bee7596271d1495f6992ae224aefde4410e816b8)
has the same draft tensor signature. Its mixed-precision backbone still needs
explicit weight and scale mapping. The converter rejects that case.

## Reproduce the BF16 replay

Use an indexed local checkpoint and fresh output directories. The target
capture was tested with Transformers 5.13.0, PyTorch CPU and Safetensors.
The replay uses the v8 compiler and a local C toolchain.

```bash
python scripts/audit_mtp_sources.py --checkpoint "$CKPT" \
  --repo nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
python -m tests.capture_lightning_mtp --checkpoint "$CKPT" \
  --prompt 1 --output build/lightning-target
OMP_NUM_THREADS=4 python -m tests.replay_lightning_mtp --checkpoint "$CKPT" \
  --target build/lightning-target/target.npz --output build/lightning-draft --repeats 5
python scripts/nightly_runner.py --tests nemotron_lightning_mtp nemotron_lightning_decode \
  --require-executed --json build/lightning-nightly.json
python scripts/audit_kernel_oracles.py --report build/lightning-nightly.json
```

The test-only target uses the Transformers Nemotron-H blocks with FP32
arithmetic, loading each layer and only the routed experts it uses. It runs
the prompt and then the prompt plus its greedy next token. A prefix decision
change invalidates the capture. Supplying a longer prompt scores each position
independently against the target on the supplied prefix. These comparisons
do not measure acceptance of a recursively generated chain.

The checked circuit implements embedding lookup, separate RMS norms,
embedding-first concatenation, fusion, unrotated grouped-query attention,
residuals, sigmoid top-k routing, shared and selected ReLU-squared experts,
final normalization, vocabulary projection and argmax. The correction bias
only affects expert selection. The expert banks and dense projections use
BF16 weights. Each dense dot product uses eight independent FP64 accumulators,
then merges in lane order and stores FP32. The pair provider expands a weight
once for both rows. The router uses FP32 weights. Use `--fp32-dense` on the
replay command to compare with the original dense projection provider.
The PyTorch draft oracle requires identical expert and draft IDs, and compares
every logit with absolute tolerance 0.0002 and relative tolerance 0.0001.

## Run the complete model

Allow about 70 GB of temporary space in addition to the checkpoint. The
compiler streams one expert at a time into a temporary file. The ordinary
target and verifier map the same weights. The verifier uses copy-on-write
scratch space. The draft and its shorter cache entry have separate arenas.
Compilation and weight loading are excluded from all decode timings.

```bash
CK_NUM_THREADS=4 OMP_NUM_THREADS=4 python -m tests.bench_lightning_decode \
  --checkpoint "$CKPT" --output build/lightning-bench --tokens 8 --repeats 3 --oracle
```

The benchmark includes raw coding, arithmetic and conversational completions
with a BOS token. It warms both modes once, alternates their order, resets all
sessions between trials and rejects any token difference. The JSON report
retains prompt IDs, output IDs, proposal and target pairs, trial times and
medians. End-to-end time includes prompt processing. Decode throughput counts
tokens after the first one, since the final prompt step produces that token.
Acceptance counts distinct attempted proposals in a single deterministic
generation. Repeating a prompt does not increase the sample count.
With `--oracle`, a separate teacher-forced Transformers pass checks the target
at every prompt and continuation position and reports the maximum absolute
hidden-state and logit differences.

## Commit rules

1. Pair each target hidden row with the next known token. During prompt
   processing the short draft entry stops at the attention cache update.
2. Deliver the target's greedy token. Check the token budget, EOS and the
   optional host callback before proposing a continuation.
3. Run the target on that token and the proposal together. The two rows
   share projection weights. Each Mamba layer stores two separate convolution
   histories and recurrent states. Attention appends in causal order.
4. When the first row predicts the proposed token, commit both rows. Deliver
   the accepted token through the same stop checks before offering the bonus.
   Otherwise commit just the first row and continue with its prediction.
   A failed verifier never publishes either row. A single remaining token
   uses the ordinary target.
5. The explicit transaction API restores recurrent buffers and the logical
   KV length on rejection or exception. New appends overwrite stale KV rows.

Sessions are single-owner and fixed capacity. This benchmark covers greedy
generation. Sampling, continuous batching, long-context throughput and real
server tool parsers need separate validation. The verifier currently copies
the active KV prefix and recurrent states between arenas. This cost is part
of the timed run. Automatic serving acceleration remains disabled.
