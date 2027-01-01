# Contributing to CK-Engine

All serving changes belong in native C. Python serving is frozen for
decommissioning across the repository. Run `make server-discover` and
`make test-python-server-freeze` before submitting. See the
[serving policy](server/README.md) for scope and retirement instructions.

For numerical mismatches or slow generated code, follow the [oracle replay procedure for contributors and agents](docs/site/v8-runbook.html#oracle-replay).

For model changes, follow the [agent bring-up checklist](docs/site/v8-runbook.html#model-bringup) and record the evidence in your PR.

Run `make xray-discover` before adding a diagnostic. Search with
`make xray-discover XRAY_QUERY=pytorch` or use `XRAY_FORMAT=json` for agents.
The [X-Ray guide](docs/site/xray.html#discovery) explains coverage and evidence.

## Compiler ownership and differentiation

CKE is a declarative numerical compiler with backpropagation. Every new
computation starts as a circuit, authored directly or emitted by a generator.
Compose registered operations through explicit tensor edges. New primitives
belong in reusable kernel maps and shared lowering. Keep reference math in
independent tests.

A forward result establishes only forward behavior. Declare which inputs and
weights are differentiable, the saved operands, the gradient rule and its
backward providers. Explicitly identify frozen parameters and stop-gradient
boundaries. A frozen parameter can still lie on a differentiable path.

For new or changed numerical selections, register the exact generated test and
phase in `version/v8/regression/selection_replays.tsv`. For a new ready training
pair, register a test in `version/v8/regression/gradient_replays.tsv` that runs
both calls in one generated training library against an independent oracle.
All ready pairs require a passing replay. Partial work must keep unsupported
differentiation explicit. Removing a previously verified provider pair fails
the pull request gate.

The provider gate checks emitted calls, phase and the backward reference to
the forward call. The nightly standards report lists outstanding pairs.
Performance plans must preserve the verified numerical behavior of both
traversals. Keep operator comparisons, connected training checks and full
model certification separate.

## Git Workflow (v6.6+)

All code changes must go through branches and pass tests before merging to `main`.

### Branch Naming Convention

```
feature/  - New features (e.g., feature/fp16-kv-cache)
fix/      - Bug fixes (e.g., fix/q6k-avx2-symbol)
optimize/ - Performance improvements (e.g., optimize/q5_0-kernels)
refactor/ - Code restructuring (e.g., refactor/kernel-api)
docs/     - Documentation only (e.g., docs/mega-fusion)
```

### Development Workflow

```bash
# 1. Create a branch from main
git checkout main
git pull origin main
git checkout -b fix/my-fix-name

# 2. Make your changes
# ... edit files ...

# 3. Test your changes
make clean && make
make e2e                    # Must pass

# 4. Run pre-merge checks
./scripts/pre-merge-check.sh

# 5. Commit with descriptive message
git add <files>
git commit -m "Fix: description of what was fixed

- Detail 1
- Detail 2"

# 6. Push branch and create PR (or merge locally)
git push origin fix/my-fix-name

# 7. After review/CI passes, merge to main
git checkout main
git merge fix/my-fix-name
git push origin main
```

### Enable Git Hooks (Required)
This repo ships pre-push checks in `.githooks/pre-push`. Git does **not** enable repo hooks automatically on clone/pull.

Run once after cloning:

```bash
./scripts/setup-hooks.sh
```

Verify:

```bash
git config core.hooksPath
```

It should print `.githooks`. If not, pushes will **not** run the pre-checks/e2e.

### Kernel source and map coverage

The **Kernel sources, maps and circuit declarations** check runs on PRs and
merge groups independently of nightly. Register each new public kernel in a
v8 map with the exact `impl.function` and defining file in `impl.sources`.
Keep file-local helpers static. Regenerate the registry and provider inventories
with `make v8-regenerate-provider-inventories`. Declare modes, ABI, interface,
numerical contract and reviewed comparison. A PR cannot add its own exceptions
to `declaration_gaps.tsv`.

Run against a local merge result with the target commit as the first argument.
For a topic branch, compare against its merge base.

```sh
python3 scripts/check_kernel_representation.py "$(git merge-base origin/main HEAD)" HEAD --out build/coverage/standards
make coverage-standards
```

The artifact lists new, resolved and existing gaps. Source scanning covers
ordinary functions and local provider macros that build a function name from
their first argument. Use `kernel-symbols.json` to look up source signatures,
direct registry IDs and one possible shortest chain of callers back to a
mapped implementation. The chain is a source-level review aid. It cannot
resolve indirect calls or prove runtime reachability and gives no mapping
credit. Unmatched public definitions remain in the debt comparison even if
a registered kernel may call them. Complex macros and ISA-specific code need
compiled provider and ABI checks. A source match alone cannot prove parity.

#### Closing historical kernel coverage gaps

The v8 `kernel_maps/KERNEL_SOURCES.json` file pins one C prototype and one
compile target for legacy public definitions still missing a direct provider.
The separate `version/v8/contracts/backend_queries.json` table pins expected
portable labels for string-returning backend queries.
The target is a build witness, not a minimum ISA claim. These records confer
no execution eligibility. New unmatched public functions still fail the
base comparison even if they include a prototype here. Existing entries
can only be removed. Changing an outstanding ABI requires a direct map.

Run `python3 scripts/check_kernel_source_abi.py` from a clean checkout on
x86 Linux with GCC, Clang, binutils, Arm64 cross headers, the pinned llama.cpp
submodule and MKL headers. Use `--mkl-headers /path/to/include` for a custom
installation. CI installs only the headers from `mkl-include==2026.0.0`.

The check reads HEAD and the corresponding checkout. It compares every map
with its generated registry entry, resolves the defining source and emits a
typed C call for each binding. The compiler checks the declarations and
`nm` verifies linkage and detects unexpected exports. Only the portable
backend queries run. Cross-target objects are never executed.

The artifact `native-bindings.json` lists argument types, return type,
target, linkage and provider ID for each checked call. A null provider ID
means the symbol still needs numerical ownership. The PR summary reports
C binding coverage separately from direct provider coverage. Neither number
measures model parity.

For every new map, including aliases, and every newly covered public definition, the
PR gate requires at least one direct map with a C declaration, operation
interface, call ABI, registered oracle cases and a generated consumer.
The provider integration job executes the registered replays. A registration
on its own cannot establish numerical parity.

To close a gap, register the exact provider and its numerical comparison,
exercise a generated consumer and remove the matching source ABI entry in
the same change. For a private helper, first check headers, generated callers,
FFI and downstream users before changing linkage. CI rejects stale entries.
No source ABI test establishes parity or a correct call from a generated model.

### Generated C execution boundary

Finish the current model before starting another in the same workstream.
This applies to language, vision, robotics, ASR, TTS, training and other
model capabilities. Keep the same stream ID through partial PRs. Separate
streams are for independently scoped work. A component pass, synthetic
fixture or successful compile alone cannot establish model completion.

In the PR evidence section include one line such as the following.

```text
Execution: partial trained-mtp
```

Use `partial` while any required computation still runs outside the generated
path. Record the model, capability, required stages and remaining gap in
[`version/v8/testing/execution/<stream>.json`](version/v8/testing/execution/trained-mtp.json).
When a PR introduces several independent partial capabilities together, include
one `Execution: partial <stream>` line per new record. The set must match the
changed records exactly. Each must have a distinct capability and pass all
partial checks. Keep updates to existing records and completion claims separate.
Use `generated-e2e` with the same stream ID only when the
[completion evidence](version/v8/testing/README.md#generated-c-completion)
is present. For changes without a model capability, use
`Execution: infrastructure <reason>`. Changes to circuit or model map JSON
require a record. External dependencies in changed benchmark harnesses
also require partial tracking until candidate and oracle are separated.
Follow the [native execution gate](version/v8/testing/README.md#native-execution-gate)
before claiming completion. Documentation-only PRs may omit the line.

Run the same check locally against committed files.

```sh
python3 scripts/check_execution_boundary.py origin/main HEAD --body-file /path/to/pr-body.md
```

### Compiler graph and request ownership

For new families, declare topology in circuits and bindings in model maps.
When a primitive is missing, extend the shared lowering or register a provider
with a numerical contract and an independent oracle. Keep checkpoint import,
benchmark timing and reference comparisons separate from execution. Route
cache publication, token selection and feedback through the shared request
runtime. A generated single-step entry alone does not establish ownership of
the request.

Every execution record, including partial work, must include
a `"circuit"` string. Use the stem of a tracked v8 declaration (for example
`llama` or `vision/deit_tiny`) or a pinned builder name in
`version/v8/reports/diagnostic_circuit_exports.json`. List additional distinct circuit names in
`related_circuits` for composite or multi-model work. The primary link names a
specific inspectable graph. It may cover just one stage, such as the Indra
recognition footer. Keep missing stages and independent verification in
`remaining`. The gate checks the complete inventory even when only a circuit
changes. Infrastructure may add links to previously unbound partial records
once, preserving every existing field.

Follow the existing [`--output` convention](version/v8/circuits/README.md)
or pin an existing weight-free builder with its `entry` function, `kwargs`
and SHA-256 of the exported JSON. For example, inspect an actual bounded
decoder with `python3 version/v8/scripts/export_diagnostic_circuit_v8.py --name intellect4_iq2_xs`.
CI replays
each generator, compares the JSON hash, resolves explicit kernel IDs and
runs DSL reduction preflight. Generators may author graphs. They may not
take over execution. For genuinely new stitching, extend the shared
`version/v8/dsl_compiler` with positive and negative lowering tests.

The ownership job checks changed source files on every PR base, including
stacked branches. It reads committed blobs and checks whole files, so editing
a legacy private runner can require migrating it. Deleting one is allowed.
Neither `partial` nor `infrastructure` waives the check. Run locally with

```sh
python3 scripts/check_graph_ownership.py origin/main HEAD --body-file /path/to/pr-body.md
python3 scripts/replay_circuit_exports.py
python3 -m unittest discover -s tests -p test_graph_ownership.py
```

The check recognizes common graph writes, private host builds, cache copies
and token loops. Unit tests named `test_*.py` in the test trees may construct
graph fixtures. Static checks cannot establish complete execution provenance.
Review changes to the policy and workflow independently and require generated
execution evidence before making a completion claim.

### Reduction contracts for v8 callers

Run `make xray-discover XRAY_QUERY=geometry` before changing arithmetic.
Preserve a valid provider under its existing contract. If an oracle needs a
different order, register a distinct variant and test both on identical
rounding-sensitive inputs. Verify the resolver rejects incompatible substitutions.
For an actual defect, document the violated contract and add a failing regression.

Record the baseline and candidate with the same inputs, CPU affinity and build.
Vary outer and inner thread counts separately. Record observed backend dispatch
or mark it unknown. Compare against ordered replay and higher precision.
Only rank providers that satisfy the requested arithmetic and all applicable
gates. Passing a tolerance cannot replace an exact check.

Declare the numerical operation at each reduction site. Check the kernel map
and implementation for accumulator precision and summation order. For example,
use `linear_rows_no_bias_scalar_fp64` for the checked scalar FP64 projection
and `attention_packed_scalar_fp64` for scalar packed attention. Keep tree
reductions and quantized providers distinct. A kernel ID alone cannot specify
the required arithmetic.

Run `make test-v8-shared-reductions` before replaying affected consumers with
`scripts/check_provider_consumers.py`. When adding a shared requirement, migrate
every affected caller, including nested builders and training graphs. Verify
the graph diff before updating any pinned snapshot. Preserve enforcement in
both bring-up and production. Add a negative test that removes the declaration
or substitutes an incompatible provider.

### Pre-Merge Requirements

Before merging to `main`, ALL of these must pass:

| Check | Command | Required |
|-------|---------|----------|
| Build | `make` | Yes |
| E2E Inference | `make e2e` | Yes |
| Kernel Parity | `make test-parity` | Recommended |
| Pipeline Tests | `make test-pipeline-quick` | Recommended |

### Quick Check Commands

```bash
# Full pre-merge validation
./scripts/pre-merge-check.sh

# Quick check (skips slow tests)
./scripts/pre-merge-check.sh --quick

# Individual test suites
make e2e                    # End-to-end inference
make test-pipeline-quick    # 6-layer pipeline validation
make test-parity            # Kernel accuracy vs llama.cpp
```

### Performance planner

Run `make performance-planner-discovery` before profiling Q6 prefill. Agents can use
`make performance-planner-discovery PLAN_QUERY=cache PLAN_FORMAT=json` to find
calibration commands. Check [the guide](docs/site/q6-prefill-roofline.html#discovery)
for placement and evidence requirements. Keep existing reductions and parity gates.

### Test Pyramid (6 Layers)

When debugging failures, tests are ordered from low-level to high-level:

1. **Kernel Parity** - Do individual kernels match llama.cpp?
2. **Bump Conversion** - Are weights converted correctly?
3. **IR Validation** - Is the computation graph correct?
4. **Codegen** - Does generated C code compile?
5. **Tensor Flow** - Are dimensions correct throughout?
6. **E2E Inference** - Does it produce coherent output?

Run specific layers:
```bash
./scripts/test_full_pipeline.sh --layer 3  # Run only IR validation
```

## Code Style

- C code: Follow existing kernel style (see `src/kernels/`)
- Python: Black formatter, 100 char line width
- Commits: Imperative mood ("Fix bug" not "Fixed bug")
