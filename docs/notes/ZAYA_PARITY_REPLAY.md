# ZAYA BF16 parity replay

The released graph has an offline generated C token-to-logit path. The
acceptance case uses the published checkpoint, identical prompt tokens
and teacher-forced cached continuation. Keep full-model parity open
until the entire trajectory passes on more than one prompt.

## Capture and compare

Use the same machine and CPU affinity for both sides. Record checkpoint
revision, shard hashes, Transformers and PyTorch versions, CPU, thread
count, and the CKE revision. The commands below use a preinstalled local
checkpoint and Transformers 5.14.1.

```sh
taskset -c 0-7 python tests/capture_zaya_text_reference.py \
  --model "$model" --output "$reference" --threads 8 \
  --trace-layers --benchmark-repeats 3

CK_NUM_THREADS=8 taskset -c 0-7 python -m tests.replay_zaya_decoder_reference \
  --checkpoint "$model" --reference "$reference/reference.npz" \
  --output "$native" --steps 3 --trace-layers --benchmark-repeats 3
```

Use fresh output directories. Repeat with a different literal prompt, then
with `--chat --prompt 'Explain why a checksum changes when a file changes.'`.
The reference captures the exact rendered IDs. Store those IDs with the
logits so tokenizer changes remain visible. Keep the original capture
when evaluating an alternate provider.

The report records the oracle and generated-library hashes, raw argmax
IDs, the oracle's top-two margin, the number of logits outside the bound,
maximum absolute error, exact logit counts, BF16 ULP distance, and RMSE.
The current per-logit gate uses absolute
tolerance 0.02 and relative tolerance 0.02. Capture hashes bind the
evidence to the files used. The native trace reports which tensors
could be paired, which were missing from an older reference, the first
differing residual, and the first changed expert ID. A matching top
token or a missing trace cannot establish numerical parity.

## Locate and replay the first difference

1. Compare the connected residual and router traces from layer zero up.
   Find the first differing stored tensor and the first consequential
   change, such as an expert switch. Preserve the two competing scores
   and their margin at a routing switch.
2. Bind the publisher's hidden rows and prior router state to that generated
   layer. The isolated replay then tests arithmetic on the same inputs.
   For prefill, use the bounded single-layer replay to hold the inputs
   constant and compare with the connected state.

   ```sh
   CK_NUM_THREADS=8 taskset -c 0-7 python -m tests.replay_zaya_layer_reference \
     --checkpoint "$model" --reference "$reference/reference.npz" \
     --native-trace "$native/layers_0.npz" --layer 1 --output "$isolated"
   ```

   If the isolated layer agrees and the connected layer differs, follow
   the upstream state. Inspect the declared buffers and captured
   producer/consumer bytes before changing a provider.
3. Find the first isolated operation that differs. Capture its original
   BF16 operands, logical shapes and layout, both outputs, provider ID and
   native build digest. Reproduce the baseline using the X-Ray packet.
   For an unbiased BF16 projection, use the existing probe to compare
   packed reduction choices on the same data.

   ```sh
   python -m version.v8.scripts.replay_bf16_projection_bundle_v8 \
     "$packet/bundle.json" "$new_output" \
     --packed-chunk 128 --packed-chunk 256 --packed-chunk 512
   ```

   An unsupported ISA has its own verdict. A candidate is interpretable
   only after the baseline capture reproduces. Run it on a second shape
   or prompt so a reduction choice is defended by more than one coincidental
   match.
4. Change one declared provider or input contract at a time. Rerun the
   isolated boundary, the connected layer, then prefill and matched-cache
   continuation across all 40 layers. Include a negative control such as a
   wrong operand or a different reduction. Track changed expert selections,
   greedy tokens, and the existing numerical bounds. A smaller error at
   one layer or the right greedy token alone can coexist with worse model
   logits.
5. Rerun the affected generated consumers and DSL policy. Model geometry
   and edges belong in circuit declarations, arithmetic in checked
   providers, and packed bytes in weight preparation. Apply any production
   change through those interfaces.

## Measure the warmed runtime

Measure cold startup, compile/load, and repeated native prefill
independently. Compare steady prefill only after warm-up on the same
prompt, with the same thread count and CPU affinity. Retain major
page-fault counts and all samples. Disk-backed initialization and a
warmed prefill on one short prompt are insufficient for a decode
throughput claim. Report cached-step evidence separately.

## Retained ZAYA findings

On Ryzen, the baseline prefill chose 207071 versus PyTorch 142253.
The packed expert trial matched layer zero exactly and recovered
142253 while failing the logit bound. Adding packed router projections
also matched the first token and increased full-model RMSE.
The next isolated difference was at layer-one Q after exact
normalization. A packed reduction matched captured Q, K, and current
value projections on identical inputs. Applying the packed attention
and expert providers across all layers still failed. On prefill it chose
207071, with 92,885 logits outside the fixed bounds. RMSE improved from
0.4703 to 0.4379 on that run, illustrating why aggregate error alone
cannot determine whether to adopt a provider change. Teacher-forcing
the publisher's first token produced the correct cached argmax 1390,
while 188,384 logits exceeded the bound. That cached step remained a
failure.

The harness also found a long-position input difference. Computing
position divided by the frequency denominator changes BF16 table
entries compared with multiplying by the publisher's rounded FP32
reciprocal. The shared diagnostic table preparation now follows the
publisher order, with a regression at positions 241 and 594.

P3 holds the report and reproduction files under
`/data/cke/handoffs/zaya-78515d4/`. The working experimental variants
are outside the default model circuit.

## Layer-two grouped convolution

The Ryzen layer-two replay held the publisher residual and router
state fixed. Packed Q and K and the depthwise convolution agreed.
The grouped convolution then differed at two values, with maximum
absolute error 0.03125. Replaying exactly those operands through
tap-major packed BF16 accumulation reproduced PyTorch. The isolated
layer's final output also matched with the packed experimental path.

The reusable checked provider explicitly declares prepacked filter banks,
caller-owned workspace, the input-channel block and the pair reduction
size. A 16-channel block matched both released layer-1 and layer-2
captures. A whole-group tap order matched only layer 2. This second
fixture caught a reduction choice that would otherwise appear exact. The ordinary
portable convolution remains a separate provider. An experimental
40-layer run using the packed convolution still selected 207071 and
had 58,812 logits outside tolerance. Its first differing residual was
in layer 1 and the first changed expert was in layer 9. On this single
six-token prefill the no-major-fault samples were 187.3 and 210.4 ms.
Keep this prefill performance result scoped to the numerically failing
experimental graph.

## Layer-one probability × value reduction

After selecting the blocked convolution in the experimental composition,
the first layer-one context mismatch survived on identical input.
Rotated Q, K and V matched. BF16 scores and probabilities reproduced
bit for bit with either runtime's staged arithmetic. Swapping only
the probability × value accumulator from ordered FP64 to ordered FP32
removed the remaining BF16 output difference. The generated provider
checks the isolated context and an independent cancellation fixture.
The experimental layer output matched while the separate router-state
boundary still differed. Keep the default attention provider selected
until a connected A/B passes.

## Routed expert batch shapes

The FP32 context trial matched the first five residual checkpoints.
Layer 5 routed three of the six rows to the same expert. The isolated
gate/up and down projections disagreed because the one-row reduction
partition was also used for multirow groups. Sweep the route group
size before accepting a partition. Here the fixed 256-pair setting
missed 145 values over the tested shapes. Declaring 256 pairs for one
row and 512 for multiple rows matched all 48 captured projections from
four experts, two projections each, and group sizes one through six.
These are observed CPU-oracle partitions for this profile. Other
geometries and references still need a paired check.

The complete candidate is reproducible with checked provider maps and
the standard compiler. The explicit replay profile leaves router
projections, depthwise convolution and vocabulary readout on their
existing providers. Preparation packs projection, grouped-convolution
and expert tensors according to the selected nodes.

```sh
CK_NUM_THREADS=8 OMP_NUM_THREADS=8 taskset -c 0-7 \
  python -m tests.replay_zaya_decoder_reference \
  --checkpoint "$model" --reference "$reference/reference.npz" \
  --output "$packed_run" --packed --steps 1 --trace-layers --benchmark-repeats 3
```

For the publisher's corresponding warm decode, pass
`--benchmark-decode-repeats 4` to the capture command. It rebuilds the
same prefill history outside the measured call. CKE holds the generated
entry's input history fixed for its repeated calls. Compare only runs
with the same CPU affinity and zero major faults. Measure actual
multi-token throughput separately from these fixed-step timings.

The initial experimental 40-layer candidate matched every residual and
expert ID on the six-token prefill and met `atol=0.02, rtol=0.02` for all
262,272 logits. It selected token 142253, matching PyTorch. The
teacher-forced cached step selected 1390 on both sides, while all logits
were outside the bound. The first differing residual was layer 36.
Keep the row shape, cache operands, and contiguous expert grouping in
the X-Ray capture. Check the first differing arithmetic boundary on
identical operands before changing the policy or tolerance.

## Cached projection replay

Isolate layer 36 by replaying its prefill and first cached step with
the PyTorch residual and router state. Keep the published temporal
history and attention cache fixed. The connected mismatch reproduced
on the same cache. Input normalization matched; Q differed at two
values and K at one. The original 512-pair reduction was used for
the one-row projection. A 256-pair partition reproduced the five
captured projections on identical operands. It also reproduced all
25 captured layer boundaries in the generated replay, including its
FP32 residual. The packed circuit now declares the partition by
projection row count. Multirow prefill keeps its existing partition.

When reporting speed, retain individual measurements and record host
contention alongside page faults. A no-major-fault sample still reflects
competing work that ran on the same cores.

To replay that cached layer directly, set `CK_ZAYA_LAYER36_SHARD`,
`CK_ZAYA_LAYER36_CACHED_BOUNDARIES`, and `CK_ZAYA_CACHED_TEXT_REFERENCE`
to the layer shard, `layer36-before.npz`, and
`publisher-expert-trace.npz`. Run
`python -m pytest -q tests/test_v8_zaya_decoder_layer.py -k layer36`.
The test checks the generated residual against the published text
trajectory and verifies failed-call recovery on the same arena.

Use the same capture for a bounded replay when isolating a new cached
discrepancy. For example, run:

```sh
CK_NUM_THREADS=8 taskset -c 0-7 python -m tests.replay_zaya_layer_reference \
  --checkpoint "$model" --reference "$reference/reference.npz" \
  --native-trace "$native/layers_1.npz" --layer 36 --step 1 --packed \
  --prefix-cache "$packet/layer36-before.npz" --output "$isolated"
```

Both isolated cases receive the same cache, with only their incoming
residual and router state taken from different traces. The report
records the cache hash. Capture and compare connected cache values
separately when the fixed-cache replay cannot reproduce a connected
mismatch.

## Released six-token paired result

On Ryzen 9 9950X3D, with eight pinned physical cores, the corrected
mapped profile met the 0.02 absolute and 0.02 relative logit gate
on prefill and the first teacher-forced cached call. All 40 residual
checkpoints and 40 expert ID tensors matched exactly at each step.
The greedy IDs were 142253 and 1390. There were zero out-of-bound
logits at either step. Three prefill logits and two cached logits differed,
each by one BF16 ULP. The RMSE was 0.00169105 on prefill and
0.00050319 on the cached call. At prefill, 35 of 40 router state
tensors and 32 of 40 router logit tensors matched bitwise. All 200
captured layer fields matched bitwise on the first cached call.

The first mapped prefill after startup had two 189.4 ms runs and one
196.5 ms run without major page faults. The earlier Ryzen PyTorch
median on the same fixture and affinity was 193.9 ms. After adding the
single-row setting, the two clean prefill samples were 177.8 ms, and
the first fixed-history cached pair was 73.8 ms. A serial PyTorch pass
with seven measured calls per phase gave median times of 196.0 ms
for prefill and 89.0 ms for the first fixed-history cached token.
Earlier contended samples were discarded from that comparison. Rebuilding
and loading a shape-specific replay arena took minutes from disk.
These timings do not certify a continuously loaded server, other
prompt shapes, or the self-speculative diffusion path.

## Released 25-token chat counterexample

The chat-template fixture begins with “Explain why a checksum changes
when a file changes.” The mapped profile selected the expected IDs 107
and 818 at prefill and the first cached step. The unchanged logit gate
failed at both steps, with 33,064 and 20,512 logits out of bounds.
Prefill first diverged at layer 8. Cached decode first diverged at
layer 9, where the history already came from the failing prefill.
No prefill expert ID changed.

On the layer-8 replay with publisher inputs, attention and the
tensor entering the router were exact. The first router projection
differed at two values. The checked packed bias provider with 512
pairs reproduced those outputs and the next router state on identical
operands. However, the isolated layer continued to miss because the
GELU immediately after the first router MLP projection differed at
234 values despite exact inputs. Applying a packed provider to the
downstream projection left that mismatch. Keep the router provider
selection unchanged for the existing passing profile. Promote a
GELU arithmetic change only with an independent same-input fixture
and connected checks on both prompt shapes.

The PyTorch dispatch trace identified oneDNN 3.12's BF16 AVX-512
GELU. Disabling that backend changed the result on identical BF16
inputs across the tested PyTorch CPU capability settings. The
existing CKE FP64 GELU, scalar FP32 erf, and a vector erf using
SLEEF each differed on the retained router activation. A native C
experiment using the reference's piecewise polynomial matched all
6,400 released activation values and recovered the isolated layer
residual when combined with the packed router projection.
The experiment needs no oneDNN, PyTorch or SLEEF runtime linkage.
Keep this isolated result separate from the full model gate.
[oneDNN GELU implementation](https://github.com/uxlfoundation/oneDNN/blob/80afa71049cd69a3df32adcccb623b12cd7baa22/src/cpu/x64/injectors/jit_uni_eltwise_injector.cpp#L1290).

In the connected chat prefill the experimental GELU and packed router
trial moved the first residual mismatch from layer 8 to layer 14.
The greedy ID stayed correct and maximum logit error fell to 0.375.
The number of out-of-bound logits rose from 33,064 to 60,079. The
combined experiment therefore failed the release gate. That result
is a negative control for promoting a candidate based on the first
mismatch, maximum error, or greedy token alone.

## Sweep attention before staging another model replay

Once the first attention mismatch is isolated, rerun the arithmetic
against independent operands at every layer. This takes only the
attention and normalization weights for one layer at a time.

```sh
OMP_NUM_THREADS=8 taskset -c 0-7 python -m tests.replay_zaya_attention_reference \
  --checkpoint "$model" --reference "$chat_reference/reference.npz" \
  --output "$attention_sweep"
```

For the 25-token chat fixture, the staged FP64 denominator changed a
probability in layer 28. Sequential FP32 removed that error and changed
a probability in layer 16. The CPU reference's FP32 lane reduction and
rounded reciprocal reproduced the captured probabilities and contexts
in all 40 layers when composed with FP32 paired value accumulation.
Captured-context arithmetic remains an isolated result. The preceding
full paired-product trial passed the first 28 residual layers and
reduced the full logit miss count to 11,311.
[PyTorch softmax implementation](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/cpu/SoftMaxKernel.cpp#L56).

The separate reference-arithmetic profile declares the lane-based
softmax, paired BF16 value products, and direct piecewise GELU as
checked providers. Select it with both `--packed` and
`--reference-arithmetic`. Keep the established `--packed` baseline
available for A/B comparison. The piecewise GELU reduces through FP32
and flushes subnormal FP32 results before the declared BF16 cast.
The included minimax coefficients retain their oneDNN attribution and
Apache 2.0 license. Numerical runtime dependencies are unchanged.
[oneDNN GELU coefficient source](https://github.com/uxlfoundation/oneDNN/blob/80afa71049cd69a3df32adcccb623b12cd7baa22/src/cpu/x64/injectors/jit_uni_eltwise_injector.cpp#L2509).

Run `python -m pytest -q tests/test_v8_zaya_reference_arithmetic.py`
for generated provider and model declaration tests. Set
`CK_ZAYA_CHAT_GELU_CAPTURE` to `chat-layer8-piecewise.npz` and
`CK_ZAYA_CHAT_ATTENTION_CAPTURE` to `chat-layer28-inputs.npz` to
exercise the released same-input cases.

## Released mapped 25-token chat result

The checked reference-arithmetic profile reproduced the research
logits byte for byte. Prefill and the first teacher-forced cached step
selected 107 and 818, matching PyTorch. Both had zero logits outside
the existing gate, and all 40 residual and expert ID tensors matched
exactly at both steps. Fifteen prefill logits and eleven cached logits
differed. Maximum absolute errors were 0.125 and 0.0625 respectively.
All 200 traced tensors matched bitwise at the first cached step.

On the same eight Ryzen physical cores, the two clean native samples
had median times of 389.6 ms prefill and 77.9 ms cached. Seven serial
PyTorch samples per phase gave medians of 322.3 ms and 86.2 ms. The
longer prefill therefore remains about 21 percent slower. Rebuilding
and staging the file-backed arenas is still a separate startup cost.
The two released fixtures cover only prefill and one teacher-forced
cached call. Resident serving, additional continuation, and diffusion
require separate tests.

The generated library links only the system C library, math library,
and loader. Local DSL checks and all 26 affected consumer checks
passed with the mapped changes.
