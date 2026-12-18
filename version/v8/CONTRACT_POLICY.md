# v8 Contract Hard-Fail Policy

Numerical and execution contracts are release gates. A contract error means the
circuit requirement, canonical contract, or executable kernel map is incomplete
or incompatible.

## Required response to a contract failure

1. Identify the first invalid or unresolved operation.
2. Correct the circuit semantics, canonical contract, or kernel capability.
3. Add or update leaf, public-route, stitched, and E2E evidence.
4. Re-run `make test-numerical-contracts` and the affected model-family sweep.

## Forbidden responses

Agents and contributors must not:

- add a fallback provider;
- add a silent default;
- ignore an unknown schema field;
- relax a numerical tolerance;
- downgrade a hard fault to a warning;
- add an environment variable or CLI flag that bypasses resolution;
- restore a model-specific attention selection in codegen;
- claim a route is validated without named reference evidence.

Threading belongs in execution capabilities. If worker partitioning changes an
accumulation or merge order, the numerical contract must define that order too.
The compiler must bind the exact kernel ID and public function named by the
kernel map; it must not rank or guess functions from ISA, shape, or benchmark
data. Dimensions and thread counts are function inputs. A named public function
may dispatch internally only among implementations proven to satisfy its
numerical contract.

Quantized and reduced-precision linear kernels must name a scalar contract
oracle. The required evidence ladder is external backend versus scalar oracle,
optimized public function versus scalar oracle, and threadpool dispatch versus
scalar oracle. Independent-output partitioning must not change reduction order.
Split-K requires a distinct contract with partial dtype and merge order.
`make test-numerical-contracts` must execute representative kernel numerics for
declared reduction contracts; schema and resolver checks alone are insufficient.

The supported v8 text circuits and Qwen3-VL routes must resolve attention before
GraphIR construction. GraphIR records the required contract and resolved
provider. LoweredIR and call-ready IR may carry that decision but may not replace
or reinterpret it.

### DSL ad hoc code check

Every PR gets an ownership-area diff in its GitHub Actions job summary. Reproduce the
table with `python3 scripts/report_bringup_footprint.py origin/main HEAD`; add
`--json` to see individual paths. Review changes to compiler paths, model host
code, circuit declarations, kernels and tests alongside the generated entry and
its parity and performance evidence. Counts measure edited lines. Renames count
as a removal and addition. A low compiler count can still hide orchestration in
a model-specific host script.

The blocking check runs `version/v8/scripts/audit_dsl_policy_v8.py` on the
integrated PR tree. The standard nightly exercises the same policy through
`test-v8-dsl-policy`. Its configured compiler paths, literal limits, functions
and exceptions are in `version/v8/dsl_policy.json`. Review changes to that scope
when adding compiler modules or model aliases.

The same PR and nightly gates also compile the checked runtime-extent fixture
under its original identity, a known model name and an unlisted family name.
They compare call IR, memory layout and generated C, ignoring only the model
and architecture labels in the IR config. A C-only executable links the copied
library and checks a rejected request followed by successful expansion. An
injected family-dependent provider swap verifies the comparison can detect a
real change in lowering. This covers the exercised fixture; model-specific
host scheduling and unexercised compiler paths still require bring-up evidence.

## Independent deployment

Every model family must demonstrate independent deployment before claiming
it for a checkpoint, precision and interface. Keep untested combinations
unverified. A tokenizer test covers tokenization only. Test inference, MTP,
audio, image, training or serving with the actual entry point being claimed.
Keep numerical parity, memory planning and performance gates separate.

1. Build once. Record the compiler revision, target ISA, checkpoint digest,
   configuration and generated build identity. Reuse the selected providers
   and precision settings. The checked compiler can emit a relocatable object
   with `emit_object=True`. Use its recorded digest and embedded identity
   when linking the frontend. Do not silently fall back to dynamic loading.
2. Supply a trusted executable and only its data files. Keep the reference
   input and exact expected stdout outside the package. Use a reviewed
   reference from an independent oracle or a previously verified runtime.
   Exercise real input through the claimed output. Do not derive expected
   output from the binary being certified. For nondeterministic sampling,
   certify a deterministic mode and record its scope.
3. Run the gate below. It rejects dynamic ELF dependencies and starts two
   clean processes with fresh namespaces and an empty environment. Only
   declared files are mounted read-only under /bundle. The model has no
   external network, repository, Python, loader, system libraries, /proc or
   toolchain. The Linux kernel and matching CPU features are still required.
   This is a dependency check for trusted packages, not a security sandbox.
4. Save the JSON report and the fixture provenance with the release. Check
   both exit status and exact output. Re-run when any packaged file changes.
   A missing isolation tool, missing fixture or failed comparison blocks
   certification. CI runs a small generated circuit and negative controls
   with `make test-v8-independent-deployment` on PRs targeting main and nightly.

### Linux release check

The verifier needs Python 3.11+, binutils and bubblewrap with user namespaces.
The builder needs the static C and math archives and a GNU-compatible linker.
None of these tools ship in the deployment. Run from the repository root,
using a new report path. Repeat `--asset` for each flat data file.

```sh
python -m version.v8.scripts.certify_independent_deployment_v8 \
  build/package/run --asset build/package/weights.bin \
  --input fixtures/stdin --expected fixtures/stdout --report deployment.json
```

Use `version/v8/scripts/cks-v8-run discover deployment --json` to enumerate
targets across modalities without executing packages. The inventory combines
reader-facing rows, execution ownership, checked circuits, regression IDs,
model mappings, and candidate vision and MTP releases. Names can overlap.
Grouped entries do not confer support on other members. Keep separate
package and reference roots per checkpoint, precision, interface and mode.
Use `--model ID --verify PACKAGES REFERENCES` to test an entry. The output
records the current run only. Listing without evidence returns unverified.
Use the discovery ID as the directory name for this command.

The existing text interface sweep accepts `--deployment PACKAGES REFERENCES`.
For each selected family ID it requires `PACKAGES/ID/run`, optional flat data
files in `PACKAGES/ID/assets/`, and `REFERENCES/ID/{stdin,stdout}`. A failed
deployment gate fails the sweep. Running the ordinary interface checks
without these arguments gives no independent deployment certification.

### Decision and Lightning

Use a new output directory. With the pinned Decision checkpoint and a string
state, prepare the fixed schema offline and deploy only `ck-text-static` and
`arena.bin`. Run inside the package directory. The executable checks the
embedded graph identity and verifies the arena using Linux AF_ALG SHA-256.
A kernel without that support will reject loading. The HTTP host is separate.

```sh
make build/libckernel_tokenizer.so
python -m tests.package_nemotron_decision "$CK_NEMOTRON_DECISION" \
  tests/fixtures/nemotron_decision/request.json build/invoice --static
(cd build/invoice && ./ck-text-static "The customer reports two charges for the same invoice.")
```

Lightning's standalone plain prompt encoder requires no separate data file.
The following check uses two prompts from the independent token fixtures.

```sh
python -m version.v8.scripts.compile_native_bpe_v8 "$CKPT/tokenizer.json" build/lightning --static
printf '2 + 2 =\nHello, how are you\n' >build/lightning.in
printf '[1,1050,1867,1032,1050,1376]\n[1,22177,1044,2606,1584,1636]\n' >build/lightning.ref
python -m version.v8.scripts.certify_independent_deployment_v8 build/lightning/ck-text-static \
  --input build/lightning.in --expected build/lightning.ref --report build/lightning-report.json
```
