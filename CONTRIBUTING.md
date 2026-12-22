# Contributing to CK-Engine

For model changes, follow the [agent bring-up checklist](docs/site/v8-runbook.html#model-bringup) and record the evidence in your PR.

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
Use `generated-e2e` with the same stream ID only when the
[completion evidence](version/v8/testing/README.md#generated-c-completion)
is present. For changes without a model capability, use
`Execution: infrastructure <reason>`. Changes to circuit or model map JSON
require a record. Documentation-only PRs may omit the line.

Run the same check locally against committed files.

```sh
python3 scripts/check_execution_boundary.py origin/main HEAD --body-file /path/to/pr-body.md
```

### Reduction contracts for v8 callers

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
