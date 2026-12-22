# v8 Capability Cases

`capability_cases.json` records how a model capability reaches executable
evidence. The registration audit verifies that circuits, evidence files,
model catalog entries, Make targets, and required nightly routes remain
reachable. Registration alone does not claim that evidence passed.

The nightly runner maps the Make and Python entry points it actually executes
onto `cke.v8.capability_evidence_report`. Each current-run case is reported as
`pass`, `fail`, `error`, `timeout`, or `not_tested`. A skipped, unavailable, or
unselected case is always `not_tested`; historical evidence cannot satisfy a
current-commit result.

Existing X-Ray, vision, audio, and long-context runners continue to own their
specialized semantics. The shared envelope reports selection and outcome
without replacing their numerical acceptance criteria.

## Cross-modality component sweep

```sh
make test-v8-capability-cases
python scripts/nightly_runner.py --capability-components --json build/components.json
```

This selects all Python entries from the manifest. Each requires its exact
suite, arguments, and one passing pytest or unittest identity in the current
run. A skipped, absent or duplicated identity cannot pass. Inspect
`capability_evidence.cases` for the result and `results[].sub_tests` for
additional coverage gaps. Add `--require-executed` to fail on any skipped
sibling as well. The Make lanes are separate and remain untested in this run.

For programmatically generated circuits the circuit field points to the
Python authoring source. The oracle applies only to the named operation.
`pytorch_fixture` uses stored rounding vectors. Generated execution alone
provides no independent numerical comparison. These cases cover components,
including synthetic fixtures, and cannot certify a released checkpoint,
complete pipeline, serving harness or throughput.

## Generated C completion

Case results identify exactly what ran in a suite. A workstream record in
`execution/` describes the larger capability being claimed. Keep it partial
until the entire real request reaches the declared output. Include all
required stages up front. For example, an ASR pipeline may require feature
extraction, encoding, decoding and alignment. Training requires the loss,
reverse pass and optimizer as well as the forward pass. Verify export and
reload wherever the resulting model will be used.

Use the host for I/O, batch binding, scheduling generated entries and delivery
of committed results. Put model math and decisions in circuits with registered
operations. Run the reference independently. In particular, a reference
supplying logits or activations to the candidate during a full request makes
the claim partial. Test disagreement, native failure and state recovery
alongside successful comparisons.

For completion, commit the executable changes, run that revision, then commit
the record with `status` set to `generated-e2e`. Keep the original model,
capability and stages. Replace `remaining` with an `evidence` object.

| Field | Required evidence |
| --- | --- |
| `source_commit` | Full Git SHA of the tested source. Only the record and documentation can change afterward. |
| `artifact_kind`, `artifact_sha256`, `precision` | `real_model`, SHA-256 of the actual weights or their digest manifest, and tested precision |
| `oracle`, `oracle_only`, `output_boundary` | Independent reference and tolerance, true, and the final compared output |
| `compared`, `parity_passed` | Positive comparison count and true |
| `host_math`, `fallbacks`, `skipped_ops` | Three empty arrays |
| `reproduce` | Command to reproduce the run and capture its traces |
| `execution` | One object per declared stage, keyed by stage name |

Each stage records the native `entry`, `generated_c_sha256`, positive `calls`
and `failure_propagated` set to true after a forced error reaches the caller.
Include `planned` and `observed` maps from registry kernel IDs to positive
call counts for the exercised path. Derive the plan from lowered operations
and actual input lengths. Collect observed counts independently at runtime.
Copying planned counts into the observation invalidates the evidence.
For checked bundles also retain the loaded build identity and the output of
`version/v8/scripts/audit_checked_entry_v8.py` where applicable.

Link raw trace and oracle artifacts in the PR. The metadata check compares
the submitted records, Git revisions and provider registry. Reviewers must
check the stream selection, full stage list, trace provenance and oracle
independence. CI does not execute commands from a PR body or evidence record.
A passing metadata check alone cannot certify hardware execution.

### Circuit preflight

Run `make bringup-checklist ACTION=preflight MODEL=parakeet_tdt` before
building artifacts. Use `MODEL=all` for the full inventory with a nonzero
exit if any declaration is incomplete. Inspect the per-variant inputs,
reduction sites and provider errors in the JSON report. Pass
`BRINGUP_ARGS="--output /tmp/preflight.json"` to keep it separate from
execution evidence. Checklist generation runs this check automatically.
Existing templates can still carry tracked debt in the compiler. The
preflight action reports all outstanding sites, including legacy entries.

### Indra Tiny OCR footer

Run `python -m pytest -q tests/test_v8_indra_tiny.py` for the synthetic
projection and contract checks. A missing arithmetic declaration fails the
suite even if the generated projection is numerically close. Set
`CKE_INDRA_TINY` to the local pinned assets to compare all nine inputs
including the rotated receipt and PDF. The fixture requires the original
recognition IDs, sequence lengths and rendered Markdown for 4,196 frames.

### Nano checked sequence replay

Use only trusted local bundles. The worker probe starts native code. Record the
default run separately before trying a longer deadline on a cold machine.

```sh
python version/v8/scripts/bringup_checklist_v8.py verify --model nemochonk_nano \
  --nano-bundle "$BUNDLE" --nano-context 2048 --nano-worker --output worker.json
python version/v8/scripts/bringup_checklist_v8.py verify --model nemochonk_nano \
  --nano-bundle "$BUNDLE" --nano-context 2048 --nano-worker \
  --nano-worker-timeout 7200 --output retry.json
```

The integer deadline (1–7200 seconds, default 240) covers only worker replay.
Timeout fails that run and terminates the subprocess group. A successful probe
covers UTF-8 tokenization and prefix reuse. Inspect the separate profile gates
before making claims about activation parity.

For a provisioned PyTorch comparison, add `--capture-pytorch --artifacts "$OUT"`.
Create `$OUT/nemochonk_nano/capture.json` with absolute paths in `runtime`
(the same bundle or its base directory) and `checkpoint` (the pinned source
shards), plus `tokens` containing the saved CKE input ID array. Supply at
least 2048 IDs for both in-capacity comparisons. The adapter verifies the
build, call graph and packed weights. Each backend advances its own recurrent
state on the same prefix. Wide read/write outputs and vocabulary scores use
the final position of each requested prefix. This oracle checks the declared
BF16 execution path. Dynamic MXFP8 activation parity remains unverified.
Preserve the first storage difference and first tolerance failure separately.
Contexts exceeding the KV allocation remain blocked.

For the complete text sweep, build a fresh bundle with
`python -m version.v8.scripts.build_nano_v8 "$SHARDS" "$BUNDLE" --context 65536`.
Use local paths on the replay host and provide 65,536 CKE IDs. Run

```sh
python version/v8/scripts/bringup_checklist_v8.py verify --model nemochonk_nano \
  --nano-bundle "$BUNDLE" --nano-context 65536 --nano-worker \
  --capture-pytorch --artifacts "$OUT" --output "$OUT/report.json"
```

Check the worker and each of 1024, 2048, 4096, 8192, 10240, 32768 and 65536.
The generated base and draft tests exercise populated caches at these lengths
and at 2049. Only the sequential base replay verifies the actual prefix states.
Budget for a long CPU run and retain the reports even on failure.

Capture the requested boundaries in one forward traversal. Only the final vocabulary
projection can be omitted from intermediate reference rows. Router projections
always use independent scores. The ordered FP32 reference defaults to PyTorch
and NumPy. Optional verification-only acceleration with Numba uses
`CK_XRAY_COMPILE_ORACLE=1 NUMBA_NUM_THREADS=4`. Run the wide decoder tests
with and without this flag before collecting accelerated evidence.

For local Linux diagnostics, pass `--reuse-weights /path/to/old/bundle` to
`build_nano_v8.py` with a fresh destination. This compares packed tensors
against the source shards and links the base and draft arenas. New activation
pages are private. Keep the source files immutable for the duration of use.
Rebuild without the flag for a portable bundle.

See the [vision stitching review](https://c-kernel-engine.github.io/C-Kernel-Engine/xray.html#vision-stitching-review) for the Qwen3-VL and Gemma 4 evidence, existing coverage and proposed regression.

### First-token ranking on provisioned GGUFs

The case manifest records CKE prompt IDs and exact checkpoint digests. It
contains no expected logits. Build the native libraries and the pinned CPU
llama.cpp oracle, then run both schedules against the same arrays.

```sh
make build/libckernel_engine.so build/libckernel_tokenizer.so
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
cmake --build llama.cpp/build --target llama -j4
CK_NUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  CK_FIRST_TOKEN_GGUFS="$GGUF_DIR" python -m pytest -q tests/test_v8_provisioned_first_token.py
```

Compare each schedule against its own reference. The Phi and Llama fixtures require a matching winner, maximum absolute logit error at most 0.001 and RMSE at most 0.0001. Keep the original activation limits. Inspect query scaling, half-precision KV storage and projection reduction order before changing a provider.

The provisioned test fails when ranking or a requested layer boundary diverges.
Retain the report JSON in each test directory. Record the oracle revision,
compiler flags and ISA. For manual inspection use `--dump-pass prefill` for a
batched text prompt or `--sequential-text --dump-pass decode` to advance
one position per ID on both backends. A decode-filtered dump alone can split
a single prefill into rows. It cannot establish incremental execution.

### Checked vision arithmetic

Use Pixtral as an example of local numerical requirements. Before expanding
a checked graph, resolve all local aliases and reject shared-name collisions,
unused entries and provider overrides. Exercise the registered FP32 pairwise
rotary provider at width 128 with `tests/test_v8_rope_pairwise_rows.py` and run
`tests/test_v8_vision_declarations.py` to check the graph structure.

## Provider coverage by circuit

Run the following from the repository root to check the circuit snapshot and
join its provider IDs to the current test inventory.

```sh
python -m pytest -q tests/test_v8_numerical_contract_coverage.py tests/test_kernel_oracle_audit.py
python scripts/audit_kernel_oracles.py --out build/kernel-oracle-audit.json
```

Supply `--report build/nightly_report.json` for evidence from that run.
The audit rejects stale evidence. A Python route or a Make candidate means
the runner can reach a named test file. A file can cover several providers,
or skip comparisons when hardware or weights are unavailable. Only a reviewed
oracle registration and matching passed cases count toward parity.

`declared_circuit_providers` groups the distinct providers in
`tests/fixtures/v8_numerical_coverage.tsv` by circuit. Start with
`unresolved` for missing routes and `unreviewed` for missing oracle links.
The sets overlap. A provider can appear in several circuits.
`circuits_without_direct_contracts` includes composite declarations whose
component contracts must be checked separately. This inventory covers the
resolver snapshot. It cannot establish full graph execution or checkpoint
parity.

When a provider changes, verify the exact mapped function or the generated
call using an independent reference. Add the test path to the kernel map,
regenerate the registry with `make v8-regenerate-kernel-registry`, and check
that nightly runs the intended case. Use the exact case ID from the nightly
report in `kernel_oracles.json`. A required comparison must run on the
target runner, including any required ISA, library or fixture.

### Replay reviewed providers

From the repository root, use the same Python environment and native dependencies
as nightly, including the llama.cpp checkout and its built libraries. Build the
engine, tokenizer and CLI before replaying.

```sh
make build/libckernel_engine.so build/libckernel_tokenizer.so ck-cli-v8
python scripts/nightly_runner.py --reviewed-oracles --json build/reviewed.json
```

The runner reads `kernel_oracles.json`, selects each Python suite and Make
target once, and writes the normal execution report. It then runs the required
comparison audit and writes `build/reviewed.audit.json`. A suite may have
optional cases. Missing or skipped **required** comparisons fail the audit,
as do stale reports and ambiguous execution records. Review the per-provider
evidence and the separate packed adjoint results.

The registry test also requires a reachable test path for every map. A Make
candidate can be conditional on local dependencies. A route alone says nothing
about the outcome of a comparison. Reviewed coverage counts only registered
checks and excludes unreviewed implementations, even when their suite passed.

### Backward coverage

The audit groups maps with a backward mode or `backward` in the ID. This
includes helpers shared with the forward pass. Each requires a registered
comparison, and the replay checks the named cases. For example, indexed rows
check repeated IDs against PyTorch autograd and grouped attention checks all
three input gradients. Generated training tests also exercise connected
operators. One passing shape does not establish coverage of every shape,
precision, dispatch path or full training run.

Use `--kernel-map-tests` for a smaller run. The selector includes registered
Python unit files and the reviewed routes, including native Make targets. It
deduplicates suites across maps and never executes shell text from a map.

```sh
python scripts/nightly_runner.py --kernel-map-tests \
  version/v8/kernel_maps/gradient_scale_f32.json \
  version/v8/kernel_maps/indexed_rows_backward_train_f32.json \
  --json build/selected.json
```

Every map must select a registered execution, including when requested in
a batch. For maps without unit files the selector also recognizes registered
Python paths in parity commands. A `file.py::case` reference selects the file's
registered suites. The selector never runs the command text.

`scripts/kernel_map_tests.py` lists additional pytest files, standalone
scripts and files requiring a specific Make recipe. These narrow replays
are available on demand. Default nightly keeps its broader targets to avoid
running the same work twice. A selected suite can still skip on missing
hardware or assets. Use the audit report for provider-level evidence.

### GPT-OSS checked CPU text sessions

Use the revision and hashes in `version/v8/circuits/components/gpt_oss.json`.
Place the repository tokenizer.json and the contents of the publisher's
original directory (config.json and the single 20B or seven 120B safetensors
files) together under the weights path. Budget space for a second copy of
the checkpoint. Run from the repository root with the compiler dependencies
and Clang available.

```bash
python version/v8/scripts/bringup_checklist_v8.py preflight --model gpt_oss_20b
python -m version.v8.scripts.build_gpt_oss_v8 weights bundle --variant 20b --context 512
(cd bundle && ./ck-chat --raw --harness --tokens 5 'The capital of France is')
(cd bundle && ./ck-chat --tokens 128 'What is 2 + 3? Reply with one digit.')
(cd bundle && ./ck-chat --tokens 128)
python -m tests.replay_gpt_oss_session bundle
python -m server.checked_chat bundle --model gpt-oss --port 8080
```

Use a fresh destination for each build. For 120B substitute gpt_oss_120b and
120b. The generated object links into ck-chat. Its runtime files are
tokens.bin and base/arena.bin. Keep harmony.json for the loopback server.
The server accepts one user text message and greedy sampling. It returns
only final-channel text. The diagnostic harness emits raw token IDs, which
can include intermediate channels. Tool use and multi-turn chat are unsupported.
The compiled context ceiling is 4096. A successful build does not certify that length.

The nightly v8_gpt_oss suite compares a small generated model
against propagated PyTorch state across a sliding-window boundary. For a
provisioned CPU replay, choose a fresh artifact directory and a short raw
prompt. Every prefix is captured. Plan storage for all intermediate tensors.
Only use trusted local bundles and capture directories.

```sh
python -m tests.replay_checked_prefixes --model gpt_oss_20b --artifacts build/bringup/gpt_oss_20b capture bundle weights 'The capital of France is'
```

CKE supplies token IDs in `capture.json`. X-Ray checks the packed bytes
against the pinned shards and compares the generated execution with the
ordered reference. The command returns nonzero on incomplete evidence,
ranking disagreement or a stored tensor difference. It preserves a prior
capture by refusing to reuse its directory.

To check a separate upstream implementation, feed it those exact token IDs
in evaluation mode with teacher forcing. Export the scores after **each**
position before sampling. For example, in the independent validation process,
use the following with a NumPy array of scores and the actual input IDs.

```python
import numpy as np
np.savez("upstream.npz", model="gpt_oss_20b", source="OpenAI PyTorch CPU",
         tokens=np.asarray(input_ids, dtype=np.int64),
         logits=np.asarray(scores, dtype=np.float32))
```

```sh
python -m tests.replay_checked_prefixes --model gpt_oss_20b --artifacts build/bringup/gpt_oss_20b compare upstream.npz
```

The export must contain one vocabulary row per position. The comparison
rechecks the archived X-Ray manifests and reports the first upstream rank
difference, the top-two margin and logit errors. It exits nonzero on a
rank change. Equal rankings can still have different logits. The caller
is responsible for the provenance of the independent export. This test
is separate from the full context ladder in `make bringup-checklist`.

### Compare and time a trusted checked prefix

After the capture and upstream export above, run either command with a fresh
report path. Only run the timed mode on a trusted local bundle. It loads
the shared library named by the capture. Archive comparison alone does
not run the model. Use the original capture host and paths.

```sh
make xray-prefix MODEL=gpt_oss_20b ARTIFACTS=build/bringup/gpt_oss_20b \
    UPSTREAM=upstream.npz REPORT=ranking.json
make xray-prefix MODEL=gpt_oss_20b ARTIFACTS=build/bringup/gpt_oss_20b \
    UPSTREAM=upstream.npz ROUNDS=5 REPORT=profile.json
```

Both modes recheck ordered X-Ray evidence and upstream token alignment.
The margins describe the top two scores in each implementation. The gaps
compare the winners against each other in each implementation. A tie count
above one calls for inspecting tie breaking. A ranking difference returns
failure even if both ordered replays are exact. The source string is a
caller label. Keep the upstream revision, settings and script alongside it.

Timed mode additionally verifies the live circuit, build and packed weights.
It warms one complete prefix, clears mutable state between rounds and checks
the FP32 logit bytes at every step against the saved X-Ray tensor hash.
The report includes CPU affinity, individual rounds, per-position medians
and the median sum of generated entry times. The timer includes the ctypes
call. It excludes tokenization, file verification, state copies between calls,
hashing and sampling. Record host load and paging separately. This is neither
batched prefill throughput nor an application latency comparison.

| Model | First comparison to run | Performance follow-up after parity |
|---|---|---|
| GPT-OSS 20B and 120B | Verify MXFP4 layout, selected expert IDs and sink attention on the same token prefix | Separate resident expert reads from cold paging and extend past the sliding window |
| LFM2 | Check convolution history before and after three positions, then GQA cache updates | Time narrow projections separately from recurrent state copies |
| DeepSeek-V2-Lite | Compare MLA caches, top-six IDs and weights before expert mixing | Profile cache growth and routed projections independently |
| GLM-4.6V-Flash text | Check partial rotary pairs and the first changed hidden state when final ranking reverses | Keep ranking failures visible even when collecting diagnostic samples |

For GGUF, first compare identical packed weights and quantization blocks
against llama.cpp. Compare the original BF16 checkpoint separately to
estimate quantization drift. Never substitute the second comparison for
the first. Muse uses its own trajectory and channel verifier and is outside
this command's checked single-token interface.

### Native comparison boundaries

The SSM convolution test compares each output independently against scalar
separate multiply/add and fused multiply-add references. The ggml graph
identifies which arithmetic the installed build uses. Passing that graph
alone cannot certify both implementations.

FP32 GEMM uses the original floating-point fixtures for the ten ggml
projection shapes. The 18 biased tile and tail fixtures also check
serial, range and parallel results and verify that bias is added once
after the dot product. Those dimensions can select different reduction
orders in ggml. A second comparison uses binary fractions whose partial
sums are exactly representable, then adds the original bias to the ggml
result. It checks layout and bias without claiming bit equality on
arbitrary inputs at these dimensions.

### Mixed-prefix composition

`python scripts/nightly_runner.py --tests v8_block_compositions` exercises
all 16 ordered pairs drawn from the mixed-prefix notebook's four block types.
Four five-visit schedules cover every pair once. Each schedule runs with
distinct weights and with the first two visits sharing a weight slot.
The generated C, call arguments, arena offsets and intermediate values are
checked against the declaration and independent NumPy equations.

Training uses the tutorial's supported GQA, DeltaNet, window, full, full
schedule with a tied final block. PyTorch checks the first loss, scores and
all parameter gradients. The test also requires finite updates after one
epoch. This does not establish convergence or arbitrary backward scheduling.

The mixed-prefix declaration now names its checked linear reduction.
Recreate previously serialized graph declarations with `declare` before
using the exact graph validator. Weight shapes and initialization are unchanged.

### Composite circuits

The audit keeps the resolver's direct contracts in
`declared_circuit_providers`. Look under `composite_circuit_providers` for
component names, explicit bridge providers and their individual evidence.
The parent provider list is a deduplicated union of direct, inherited and
bridge candidates. The validator checks stitch interfaces, DeepStack
arithmetic and the verifier and committer bindings. A child or bridge test
cannot certify the parent's full execution, cache transitions or checkpoints.

Standalone BF16 probes may exit successfully when hardware or a library is
unavailable. The runner records explicit skip markers as incomplete suites.
A failing assertion still takes precedence. The reviewed BF16 cases require
individual error measurements and tolerances, including separate checks
for strided storage, rounding variants and the two LayerNorm providers.

BF16 GEMM tail cases report the largest absolute error divided by
`0.02 + 0.01 * abs(reference)` across the output. Values above one fail.
Storage cases check both maximum absolute error and RMSE. The shape-safe
workspace is exercised on short and aligned segments. A named optional
AMX check remains `not_tested` when AMX is unavailable, even if all
portable checks passed.

### Shared row and attention providers

The v8_circuit_providers suite compares LayerNorm dispatch (including cached
statistics), SwiGLU compaction, FP16 projection, flash decode and strided
FP16 prefill against PyTorch. The FP16 prefill case checks the rounded
workspace and every causal prefix. Projection inputs are representable in
FP16, so the case isolates row tails and bias handling. These tolerance
checks complement the separate llama.cpp exactness tests.

### Audio, normalization and RWKV evidence

Pinned PyTorch captures and independent NumPy calculations are separate
reference types in the provider audit. The parameterized LayerNorm case
calls both serial and pool entry points on low-variance rows with two
epsilon values. The RWKV key normalization comparison uses distinct
heads, including zero and below-floor norms, with and without aliasing.
The runner lists that case explicitly alongside the recurrent state checks.

The RWKV-7 provider suite checks all six shift outputs and the state carry,
key scaling, low-rank gates of different ranks, first-layer value creation,
later-layer mixing and both channel mixing weight types. Select the full
set with the following command.

```sh
python scripts/nightly_runner.py --kernel-map-tests version/v8/kernel_maps/rwkv7_*.json --json build/rwkv.json
```

## One-command coverage

Run `make coverage` from the root with the nightly Python environment,
native build toolchain and pinned reference libraries installed. The command
builds the engine, tokenizer and audio libraries, checks the kernel registry,
circuit resolver snapshot, serving and training inventories and capability
contracts, exercises generated block pairs and training, then runs the
reviewed numerical suites. The default gate requires all reviewed comparisons
and packed adjoints. A failing test or missing dependency can fail this command.

| Command | Purpose |
|---|---|
| `make coverage-inventory` | Inspect selection and contract gaps without running kernels. All execution counts start at zero. |
| `make coverage-report COVERAGE_REPORT=build/nightly_report.json` | Apply the same numerical audit to a runner report at this commit. |
| `make coverage COVERAGE_SCOPE=direct` | Also require evidence for every declared direct and bridge provider. |
| `make coverage COVERAGE_SCOPE=all` | Also require evidence for every kernel map. |

Strict scopes intentionally fail while their gaps remain. Find the latest
numerical results in `build/coverage/` and static results in its `inventory/`
subdirectory. Inspect `summary.json`, `maps.csv`, `gaps.csv`, `operations.csv`,
`circuits.csv` and the full `audit.json`. Gaps are ordered by the number of
direct circuits using each map. A reviewed contract is a registered independent
comparison. Only a matching passing report proves execution. Reports use Git
commit identity, so rerun after local edits. Circuit provider coverage and
serving declarations do not establish full checkpoint parity. The numerical
report excludes the separate Make prerequisite and composition test results.

Short FP16 cache append checks cover the automatic fallback and single range. Gemma tests select unit-scale regular decode and short prefill with and without a window.

The recurrent gate cases compare serial and parallel dispatch independently to PyTorch, including zero and low variance inputs. The GELU case exercises the large-input dispatch boundary.

Checked audio and decision evidence includes padded channel concatenation, convolution, transpose, activation, BF16 overlap-add order, token spans, grouped weighting, indexed cosine and bias-free projection.

Projection evidence covers the BF16 tile and dispatch boundaries. Qwen4 PLE tests compare both storage variants, internal stages, outputs and carried history to PyTorch.

Vision comparisons check distinct axis positions for grouped query and key heads. BF16 rotary storage and four tiled interpolation shapes require exact stored results.

### LFM2.5-1.2B-Instruct checked BF16 sessions

Use the config.json, model.safetensors and tokenizer.json files pinned in
`version/v8/circuits/components/lfm2.json` together in a local weights directory.
The builder checks circuit and provider declarations before emitting C. It checks
the generated entry and memory plan before packing weights. The convolution
uses its own three-row history and the attention cache advances on the same step.
The output projection shares the token embedding table.

```bash
python version/v8/scripts/bringup_checklist_v8.py preflight --model lfm2_5_1_2b
python -m version.v8.scripts.build_lfm2_v8 weights small --context 512
(cd small && ./ck-chat --tokens 32 'What is 2 + 3? Reply with one digit.')
(cd small && ./ck-chat --tokens 32)
python -m tests.replay_gpt_oss_session small
python -m server.checked_chat small --model lfm2 --port 8080
```

The shared replay checks the CLI, REPL and loopback API for the same answer.
Keep ck-chat, base/arena.bin, tokens.bin and chatml.json together.
The CKE BPE encoder reads the ordered merges and inserts ChatML control IDs
outside user input. This profile accepts a single user message. The compiled
limit is 4096 tokens. Use the checked prefix example above with model
`lfm2_5_1_2b`, bundle `small` and a fresh artifact directory.

Nightly suite `v8_lfm2` checks a generated convolution and attention pair
through a full history rollover, exact intermediate tensors, an invalid
arithmetic declaration and a byte-level BPE boundary fixture.

### DeepSeek-V2-Lite-Chat checked text session

Use the files named by `version/v8/circuits/components/deepseek_lite.json`
from the pinned revision in a local directory named `weights`.
The loader checks hashes and expert bank shapes. Allow space for both the
source checkpoint and a packed arena. The builder compiles one decode step
and verifies its calls and memory accesses before packing the weights.

```sh
python -m pytest -q tests/test_v8_deepseek_lite.py
python version/v8/scripts/bringup_checklist_v8.py inventory --model deepseek_v2_lite_chat --checked-context 256 --generate --artifacts build/bringup --output build/deepseek-inventory.json
python -m version.v8.scripts.build_deepseek_lite_v8 weights lite --context 256
(cd lite && ./ck-chat --raw --harness --tokens 1 'The capital of France is')
(cd lite && ./ck-chat --tokens 32 'What is 2 + 3? Reply with one digit.')
(cd lite && ./ck-chat --tokens 32)
python -m server.checked_chat lite --model deepseek-lite --port 8080
```

Use the prefix procedure above with `lite` and
`build/bringup/deepseek_v2_lite_chat`. Compare every position of the prompt.
This single-turn profile supports a compiled limit of 4096 tokens. A shorter
replay covers only the positions actually exercised. Nightly runs the
miniature decoder through four steps with a dense layer followed by a routed
layer, checking the cache and intermediate results against ordered PyTorch.

### Early checkpoint diagnostics

The checked GPT-OSS, LFM2.5, DeepSeek-V2-Lite and Nano builders inspect the
safetensors headers before compiling. Each split expert bank declares its
physical axes in `bank_views`. An axis such as `latent/32` represents one
stored scale for every 32 elements and requires exact divisibility.
A truncated shard can produce an extent error naming the first tensor beyond
the current end of file. Confirm that downloads have completed before retrying.
The builder still checks every pinned SHA-256 digest before packing, and X-Ray
checks the bytes of every packed weight against the source.

Run `python -m pytest -q tests/test_v8_wide_decoder.py -k checkpoint`
for the diagnostic fixtures. The existing nightly numerical contract suite
runs these tests.

### GLM-4.6V-Flash text branch

The `glm4v_flash_text` circuit covers the language layers of the pinned
checkpoint in `version/v8/circuits/components/glm4v.json`. The text path
uses a single position for all three rotary axes. It packs only language
weights. Image positions, the vision encoder, video and tools are outside
this profile. The native chat formatter uses one turn with thinking disabled.

```sh
python -m pytest -q tests/test_v8_glm4v.py
python version/v8/scripts/bringup_checklist_v8.py inventory --model glm4v_flash_text --checked-context 256 --generate --artifacts build/bringup --output build/glm4v-inventory.json
python -m version.v8.scripts.build_glm4v_v8 weights flash --context 256
(cd flash && ./ck-chat --raw --harness --tokens 1 'The capital of France is')
(cd flash && ./ck-chat --tokens 32 'What is 2 + 3? Reply with one digit.')
(cd flash && ./ck-chat --tokens 32)
python -m server.checked_chat flash --model glm4v_flash_text --port 8080
```

Use the checked prefix procedure with `flash` and
`build/bringup/glm4v_flash_text`. The nightly `v8_glm4v` suite checks
four synthetic positions, including cache state, partial rotary pairing
and BF16 gate order, and verifies a native prompt at its token limit.

### GLM-4.6V-Flash text publisher diagnostics

After checked prefix capture and independent BF16 eager export, use the
same PyTorch build, backend and thread count as the export. Use trusted
local artifacts. The capture plan supplies both checkpoint and CKE token IDs.

```sh
python -m tests.xray_glm4v_pytorch_v8 \
  --artifacts build/bringup/glm4v_flash_text --threads 4 \
  --upstream build/bringup/glm4v_flash_text/upstream.npz --output glm-trace.json
```

The adapter checks ordered replay, then requires the live full-prompt
publisher logits to equal the export. Read each prompt position's
`first_difference`, `exact_residuals` and `first_residual_difference` in
sequence. A local difference can disappear after rounding. Compare the
first position with `single` to isolate sensitivity to input shape.
The report includes 13 aligned boundaries per block plus final norm and
logits. Packed rotary and attention internals are outside this comparison.
The command writes a new report and exits nonzero on any upstream winner
disagreement. Matching winners alone do not certify numerical parity.
