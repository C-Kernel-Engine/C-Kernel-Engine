<!--
PR metadata is validated by scripts/validate_change_metadata.py (Change Metadata workflow).
Keep every section below; empty or placeholder sections fail the gate.
Validate locally before opening or editing the PR:
  make validate-pr-metadata BODY=path/to/pr-body.md
-->

## Why

<!-- What problem or evidence gap required this change? -->

## What changed

<!-- Describe the implementation and ownership boundary. -->

<!-- Under Evidence, add exactly one line from the choices below. See CONTRIBUTING.md.
Execution: partial <workstream>
Execution: generated-e2e <workstream>
Execution: infrastructure <why this change introduces no model capability>
For partial work identify the last generated stage and remaining host work.
For completion link the execution record, native trace and oracle comparison. -->

## Evidence

<!-- Record measurements, numerical deltas, artifact paths, and the comparison baseline. -->

<!-- For model bring-up, including a new precision or execution path for an existing model:
1. What did the existing architecture cover? Identify the closest existing circuit and the kernels
   or providers reused. Describe the delta: a declaration, new kernel math, or new stitching.
   If the DSL changed, link a case it must accept and one it must reject.
2. What actually ran through generated C? Name the checkpoint or fixture, dtype, execution phase,
   and deepest verified boundary (operation, stitched block, or full request). Link the replay
   or X-ray evidence and identify its reference. State any boundary still untested.
3. Which precisions did you verify? For a quantized path, report CKE parity against a reference
   using the same packed weights and quantization rules. Report quality drift from the reference
   dtype separately. For a performance claim, give the workload, host, thread count and baseline.
   If only one precision was tested, say which one.
-->

## Validation

<!-- Exact commands and results. Do not describe unavailable hardware as passing. -->

## Regression coverage

<!-- State the unit, stitched, nightly, and end-to-end guards added or exercised. -->

## Documentation

<!-- Link updated documentation, or explain why documentation is unnecessary. -->

## Content handoff

<!--
This is a durable prompt for an Antsand/content agent scanning PRs and git history.
Provide enough evidence to explain the progression methodically:
problem -> diagnosis -> fix -> measured delta -> regression guard -> limitation -> next step.
Link detailed documentation and machine-readable artifacts instead of duplicating them here.
-->

- Audience: <!-- Who benefits from this evidence? -->
- Angle: <!-- What is the defensible engineering story? -->
- Claims: <!-- Which measured claims may be published? -->
- Caveats: <!-- Hardware, dataset, parity, or reproducibility limits. -->
- Sources: <!-- Commit, code, docs, logs, JSON/CSV, and profiler artifacts. -->

<!-- For non-publishable work, replace the five lines above with: -->
<!-- Not publishable: concrete reason this change has no useful external story -->

<!-- Introducing an external inference/training runtime, including a new use of
an existing library? Attach the measured native-versus-external evidence pack
described in [the external runtime dependency review](https://c-kernel-engine.github.io/C-Kernel-Engine/external-runtime-evidence.html). Disclose dependencies
selected indirectly through build scripts, Python adapters or binary wheels. -->
