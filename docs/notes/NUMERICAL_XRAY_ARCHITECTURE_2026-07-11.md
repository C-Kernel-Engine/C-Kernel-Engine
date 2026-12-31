# Numerical X-ray Architecture

## Status

The v8 numerical X-ray path now covers the diagnostic flow from a circuit semantic edge through backend tensor and ranking comparison:

1. The circuit declares versioned semantic checkpoints.
2. BuildIR binds each checkpoint to a generated operation, exact kernel ID, public function, phase, layer, layout and named axes.
3. GraphIR, LoweredIR and call IR retain the same metadata.
4. The checkpoint-manifest adapter takes tensor identity from call IR rather than backend-specific file names.
5. Backend profiles hold observed storage policy and dtype tolerances outside circuits.
6. The comparator validates metadata before loading tensor values.
7. Named axes canonicalize compatible physical layouts.
8. Sparse checkpoints identify a failing interval.
9. The planner requests only intermediate layers and then only internal edges of the first failing block.
10. Mixed-prefill, teacher-forced and persistent-versus-replay results use a shared ranking-report ABI.

This is approximately 90-95% coverage of ordinary model-integration failures. Compiler instruction scheduling and hardware-specific transcendental behavior still require isolated kernel instrumentation or hardware profiling after X-ray identifies the edge.

## Failure Classes

- `MISSING_CHECKPOINT`
- `CIRCUIT_PRODUCER_MISMATCH`
- `LAYOUT_MISMATCH`
- `STORAGE_CONTRACT_MISMATCH`
- `REDUCTION_CONTRACT_MISMATCH`
- `POSITION_CONTRACT_MISMATCH`
- `NUMERICAL_CONTRACT_MISMATCH`
- `KERNEL_BINDING_MISMATCH`
- `DIAGNOSTIC_EXPORT_MAPPING`
- `KERNEL_IMPLEMENTATION_DIVERGENCE`
- `NONFINITE_OUTPUT`
- `RANKING_DIVERGENCE`
- `STATE_CACHE_DIVERGENCE`
- `MISSING_TOLERANCE_PROFILE`

Every failure includes a recommended action. Metadata faults do not proceed to numerical metrics.

## Fix Ownership Policy

Treat X-ray as an attribution tool, not permission to hardcode the observed
answer into code generation. Every accepted parity fix must have one explicit
owner:

- **Circuit:** model topology, producer/consumer edges, operation order,
  position semantics, and required storage/rounding/reduction contracts.
- **Kernel map:** exact public function, supported numerical contract, ISA,
  shape eligibility, and threading/reduction capability.
- **Kernel:** identical inputs produce incorrect values. Reproduce this in an
  isolated scalar/reference test and run the applicable llama.cpp or PyTorch
  parity gate before promotion.
- **Reference adapter/profile:** backend tensor naming, logical-axis mapping,
  exported boundaries, and dtype-specific comparison tolerances.
- **Generic compiler hardening:** schema validation, fail-closed resolution,
  metadata propagation, deterministic emission, and removal of implicit
  assumptions.

The DSL/code generator must remain a deterministic consumer of circuit
requirements and resolved kernel-map decisions. Do not add model-name,
checkpoint-name, or one-off parity branches to DSL/codegen. If X-ray reports a
model-specific mismatch, fix its circuit requirement, kernel capability/map,
kernel arithmetic, or reference adapter. Change the compiler only when the
missing behavior is model-independent infrastructure.

Reports encode this rule in `first_divergence.fix_owner` and
`architecture_policy`, so agents receive it with the failure rather than only
in documentation.

## Lightweight Gate

```bash
make test-bf16-xray
```

This runs schema, resolver, canonicalization, classification, bisection and call-IR manifest tests. It also generates a dependency-free public 1152x896 synthetic form at:

```text
build/xray/public_form_1152x896.ppm
```

The gate is included in `make test-bf16` and the BF16 nightly category. It does not download model weights.

## Real BF16 Diagnosis

```bash
make xray-vision-parity \
  CHECKPOINT=/path/to/Qwen3-VL-safetensors \
  RUNTIME_DIR=/path/to/generated/vision-runtime \
  WEIGHTS_BUMP=/path/to/weights.bump \
  CALL_IR=/path/to/call.json \
  IMAGE=/path/to/public-form.ppm
```

The command first compares circuit storage requirements against the PyTorch backend profile. Contract mismatches stop before expensive model execution. When metadata contracts agree, it runs bounded tensor captures and drills down automatically.

Current local Qwen3-VL BF16 preflight:

```text
FAIL at: vision.frontend.position.output
CLASS: STORAGE_CONTRACT_MISMATCH
CK storage: fp32
PyTorch storage: bf16
ACTION: declare and implement the matched storage/rounding boundary through the circuit and kernel map
```

Report:

```text
build/xray/qwen3vl_bf16_real_preflight/xray_summary.json
```

This reproduces the previously measured diagnosis without a private image and without running unnecessary encoder passes.

## Ranking Integration

Normalize existing mixed-prefill or multitoken parity output:

```bash
python version/v8/scripts/normalize_xray_ranking_report_v8.py \
  --input build/parity.json \
  --kind teacher_forced \
  --output build/xray/ranking.json
```

Pass that report to `xray_qwen3vl_bf16_v8.py --ranking-report ...`. Ranking is evaluated only after tensor checkpoints pass. Persistent-versus-replay failures are classified separately from full-path arithmetic drift.

## Remaining Work

The X-ray architecture is operational. Qwen3-VL BF16 still needs the actual numerical fix:

1. Register the measured BF16 position storage/rounding contract.
2. Advertise one exact compatible kernel implementation.
3. Change the circuit checkpoint storage declaration through contract resolution rather than a model-name branch.
4. Rerun X-ray; it will advance to the next mismatching boundary.
5. Continue until mixed-prefill and teacher-forced ranking gates pass.

Do not relax the parity profile to hide a storage or reduction contract mismatch.

## Kernel map inventory and planner evidence

Run the following from a checkout to inspect one provider or omit the provider
filter to list every map. The X-Ray command reads the same SQLite path as the
performance planner. It does not create a database during inspection.

```sh
python3 version/v8/scripts/xray_kernel_ledger_v8.py --provider ssm_conv1d_backward_ref
```

Each map lists its numerical and attention contracts, including alternative
schedules, their validation status, and any logical-only sites. An empty history
means the database has no matching observations. An observed schedule and a
registered test alone do not establish parity.

Run the focused probes on each machine. Use a supported compiler target such
as portable, avx2_fma or avx512_vnni. The tests normally use temporary databases.
Set CK_XRAY_TEST_LEDGER explicitly to keep the rows.

```sh
export CK_PERFORMANCE_LEDGER="$PWD/build/host.sqlite3"
CK_XRAY_TEST_LEDGER="$CK_PERFORMANCE_LEDGER" CK_XRAY_TEST_ISA=avx2_fma \
  python3 -m pytest -q tests/test_v8_xray_kernel_ledger.py
python3 version/v8/scripts/xray_kernel_ledger_v8.py --provider ssm_conv1d_backward_ref \
  --ledger build/p3.sqlite3 --ledger build/ryzen.sqlite3
```

The last command assumes both host databases have been copied to the indicated
paths. Compare rows by revision, provider, contract, phase, output, operand
hashes and shape. Check compiler flags, CPU, oracle version and tolerance
before attributing differences to a kernel. A compiler target describes the
allowed instructions. It provides no proof that a vector instruction ran.

The kernel_oracles_v1 table currently accepts single-provider, serial checked
builds with a registered NumPy or CPU PyTorch oracle. Its thread count comes
from the serial implementation contract. Threaded dispatch requires separate
runtime instrumentation. Results are historical diagnostics and cannot
authorize planner dispatch or certify a model.
