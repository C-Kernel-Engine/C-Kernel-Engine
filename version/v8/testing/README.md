# v8 Capability Cases

`capability_cases.json` records how a model capability reaches executable
evidence. The registration audit verifies that circuits, evidence files,
model catalog entries, Make targets, and required nightly routes remain
reachable. Registration alone does not claim that evidence passed.
For Qwen3-VL GGUF vision, the MLP down projection keeps FP32 activations
with FP16 weights. Run the mixed projection test in
`tests/test_v8_circuit_providers.py` before comparing the full encoder.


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
provisioned CPU replay, replace the paths and request explicit prefix lengths.
This verifies packed bytes against the original checkpoint and checks ordered
expert selections at every step. PyTorch is used only for verification.

```python
from pathlib import Path
from server.checked_chat import Worker, dumps
from version.v8.scripts.bringup_checklist_v8 import capture_checked_prefixes
worker = Worker(Path("bundle"))
tokens = worker.encode("The capital of France is")
worker.close()
root = Path("build/bringup/gpt_oss_20b")
root.mkdir(parents=True, exist_ok=True)
(root / "capture.json").write_text(dumps(dict(
    runtime=str(Path("bundle").resolve()), checkpoint=str(Path("weights").resolve()), tokens=tokens)))
print(capture_checked_prefixes(root, root.name, [1, len(tokens)]))
```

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

## Replay a checked CPU projection

The pinned Kokoro source fixture supplies 61,800 nine-element FP32 rows,
one weight row and a bias. The benchmark builds two generated C entries
through the same circuit, kernel maps and checked compiler as the regression.
Each entry consumes precomputed harmonic values. Time covers the Python
call boundary, input validation, linear projection and activation. Compilation,
harmonic generation and the rest of the waveform are outside the measurement.

Run from the checkout with a free physical core. Choose an ISA supported by
the host and set CORE to an allowed logical CPU. The default target is portable.
PyTorch is optional and only used as an external reference.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/benchmark_checked_projection.py --out /tmp/portable.json
CORE=8
taskset -c "$CORE" python scripts/benchmark_checked_projection.py \
    --target-isa avx2_fma --torch --out /tmp/projection.json
python -m pytest -q tests/test_v8_audio_source_projection_generated.py \
    tests/test_v8_audio_tanh_checked_oracle.py tests/test_v8_linear_rows_oracle.py
```

Use PyTorch 2.8 CPU for the optional run. The JSON contains build identities,
an input hash, CPU affinity, output errors and individual round timings. The
benchmark warms each path 40 times and interleaves 31 rounds of 100 calls in
a seeded order. Compare medians within each run. Keep raw samples, record
other CPU activity and repeat on an idle host before generalizing. Timing is
diagnostic. Nightly checks the provider math and generated connections.

Both paths retain bias-first ordered FP64 accumulation and a float store.
The default activation uses the system tanhf contract. A circuit can explicitly
request `tanh_strided_poly9_f32_checked_small` and bind the registered
`tanh_strided_poly9_f32_checked` provider as in the generated test. This is
a distinct arithmetic choice with an absolute tolerance of 2e-7. Only contiguous
spans wholly within [-0.25, 0.25] use the degree-nine polynomial. All other
spans go through the original checked provider. Never substitute this contract
for a caller requiring the system result.

To diagnose a regression, hold the activation fixed and compare linear outputs
against an ordered independent replay. Then swap just the activation and check
the first differing output. Time the connected entry separately from isolated
providers and inspect assembly for actual packed operations. Test padded and
partial rows, late nonfinite values, overflow and unchanged output on rejection.
Use the full waveform and application checks before making deployment claims.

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

When MKL headers are detected, make coverage builds a separate MKL engine for vision rotary checks. Set COVERAGE_MKL=0 to disable it. Platform cases with an explicit named skip are unavailable in the default scope and cannot pass the direct or all scopes.

Build the engine against the pinned OpenMP oneDNN 3.7.1 for vision and legacy BRGEMM or 3.12.0 for workspace BRGEMM and ASR. Run v8_platform_oracles on each build. Short workspace checks run separately and never certify numerical output. The encoder case isolates residual biases and the decoder tests uniform cross attention.

Run make coverage COVERAGE_PRS=1 for the combined replay and GitHub audit or make coverage-prs alone with authenticated gh. Inspect build/coverage/pull-requests.json for head commits and job URLs. Failed checks and conflicts return nonzero. Pending, missing and excluded checks remain visible and require follow-up.

The Platform provider oracles workflow runs both pinned builds nightly and
publishes separate platform JSON reports. A wrong runtime fails its job.
Unsupported CPU instructions remain unavailable in the summary. Dispatch with
`require_complete` to require every comparison on the combined runners.

The full AMX attention kernel requires the PyTorch 2.8.0 CPU flash reference. If your main interpreter uses another release, set `CK_TORCH28_PYTHON` to a Python executable with that pinned CPU build and NumPy. Both jobs compare the same input tensors on the same host with zero tolerance.

On each compatible build run python scripts/nightly_runner.py --tests v8_platform_oracles --json platform.json. Copy the reports to distinct paths and use make coverage-report COVERAGE_SCOPE=direct COVERAGE_PLATFORM_REPORTS="avx.json onednn371.json onednn312.json" with the primary build/coverage/run.json. The same variable works with make coverage. Only explicit platform skips can be filled. Inspect platform_reports in summary.json for provenance.

Check the loaded library with ldd on build/libckernel_engine.so. Set LD_LIBRARY_PATH to the pinned lib directory first if another oneDNN installation overrides RUNPATH. On x64 these BF16 cases require AVX2 VNNI 2 or AVX-512 Core. AVX2 VNNI alone remains unavailable.

When a resolved circuit adds a provider, register an independent comparison in kernel_oracles.json. The provider audit reports missing cases by circuit. Run make coverage-inventory to inspect the current selection and make coverage for numerical evidence.

### Circuit stitching in the unified coverage run

`make coverage` includes `make coverage-stitching`. The latter runs existing
camera and OCR generated consumers, X-ray fault injection, vision and decoder
checks, saved backward activation checks and operation bundle tests. Without
a projector it explicitly reports the model replay as unverified.

With the nightly environment and matching llama.cpp headers and libraries,
include the real Qwen3-VL Q8 encoder in the same gate. Set `CK_LLAMA_CPP_ROOT`
to the pinned checkout containing `build/bin/libmtmd.so`.

```sh
make coverage COVERAGE_PRS=1 COVERAGE_VISION_GGUF=/path/to/mmproj-Q8_0.gguf \
    IMAGE=/path/to/form.ppm LAYER=0 CK_NUM_THREADS=4
```

For a focused rerun, use `coverage-stitching` with the same arguments.
Production flash mode is the default for this coverage fixture. Set
`XRAY_EXECUTION_MODE=strict` for the strict reference path. Keep raw captures
local. The existing report in `build/xray/qwen3vl_llamacpp/xray_summary.json`
(or `XRAY_OUTPUT_DIR`) separates three questions.

* `final_report` preserves the independent graph verdict and earliest observed drift.
* `qkv_replay.same_input_exact` checks the projection on each backend's LN1.
* `qkv_replay.input_edges` compares a completed CKE write with the actual
  FP32 operand before each selected consumer. It checks the patch sum before
  bias, the bias result before position addition and LN1 before packed QKV.
  Each entry records operation IDs, allocation, operand and the first changed
  coordinate. For in-place operations the second snapshot precedes the call,
  so the consumer's own write cannot obscure it.

Exact replay requires all three reads, the matched-input comparisons and
graph parity to pass. This covers adjacent contiguous reads on the selected
vision prefill. It does not certify packed Q8 blocks, arbitrary views or other
consumers. The bounded run also exercises the existing convolution operand
bundle tests and the synthetic GGML callback when MTMD is installed.

### Nightly map and circuit standards

Run `make coverage-standards` for the declaration stage of `make coverage`.
It needs Python and jsonschema, with no native build or model weights.
The independent nightly job publishes a GitHub summary and the
`v8-declaration-standards` artifact, including on gate failure.

| File under `build/coverage/standards/` | Contents |
|---|---|
| summary.md | Map counts and one row per built-in circuit |
| maps.csv | Every provider with source file, parameter count, execution modes, ABI ownership, interface, reduction and comparison registration |
| standards.json | Full map rows, selected providers, operation and phase bindings, missing ports, reduction sites and errors |

The scan compares the live registry against the maps, validates owned ABIs
with the compiler and schema, and checks declared interfaces against ABI ports.
A missing owned ABI may still use a fallback binding. The modes column
lists explicit inference, training and backward flags. A phase alone cannot
authorize checked replay. Generated attention tests also compile isolated
providers from their declared source lists and reject prefill calls in decode. A reduction outside
the tracked operation families remains unclassified. Only a declared
nonreducing contract is labelled `no_reduction`.

Circuit rows cover top-level v8 built-ins after inheritance and operation
expansion. Component providers and bridge providers count toward their
composite, so totals across circuits can count a provider multiple times.
The edge audit covers its defined critical ports. Neither explicit ports
nor production selection prove correct runtime wiring. Use `make coverage`
for executed comparisons and stitching, including the optional model replay.

The existing exact selection and reduction fixtures remain authoritative.
For other gaps, remove matching rows from `version/v8/contracts/declaration_gaps.tsv`
as they are repaired. New and stale entries fail by identity and multiplicity.
Review each baseline change alongside the underlying declaration or test.
Run `make coverage-standards STANDARDS_STRICT=1` to fail on all tracked
declaration gaps, bring-up selections and unreviewed maps, including known ones.

The Qwen3-VL GGUF parity harness regenerates conversion and call artifacts
for each run, even when an earlier report exists. For the dual patch frontend
with FP16 operands, both projections select the native llama-compatible GEMM.
The align-corners test checks exact FP32 contraction order on the 56 by 72
position grid. Inspect patch bias, position addition and the first divergent
layer checkpoint separately in the X-ray report.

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
limit is 4096 tokens. Use the checked prefix example above with runtime
`small`, artifact folder `build/bringup/lfm2_5_1_2b` and
`list(range(1, len(tokens) + 1))` to inspect every step of a short prompt.

Nightly suite `v8_lfm2` checks a generated convolution and attention pair
through a full history rollover, exact intermediate tensors, an invalid
arithmetic declaration and a byte-level BPE boundary fixture.
