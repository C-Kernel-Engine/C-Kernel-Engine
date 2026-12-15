# Version 8

`version/v8` owns current inference and training development.
See the [Alpamayo 2 Edge offline replay](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-alpamayo2-edge.html) for the full FP32 camera-to-pose comparison.

See the [Qwen3.5 mixed recurrent projection guide](https://c-kernel-engine.github.io/C-Kernel-Engine/model-bringup-guide.html#qwen35-mixed-recurrent-weights) for the GGUF import and provider checks.

## Try a pinned checkpoint

On Linux x86-64 with Python 3.11+, venv, a C compiler, Make and Git, start
in a directory where you can clone the repository. Answer **y** when prompted
to create a local Python environment. The launcher downloads pinned weights
from Hugging Face. Sigma requires AVX2 and FMA, at least 8 GiB of disk for
weights, plus space for dependencies and enough RAM to prepare the model.

```bash
git clone --depth 1 https://github.com/C-Kernel-Engine/C-Kernel-Engine.git
C-Kernel-Engine/version/v8/scripts/cks-v8-run sigma --prompt 'The capital of France is'
```

Look for JSON with text starting with **Paris**. The eight-token DDPM example
uses seed 41, 16 steps, guidance 1 and portable time frequencies. The shortcut
uses scalar double exponentials rounded once to FP32. Direct harness runs
and chat keep the host Torch exponential unless explicitly configured. The
continuation can be incoherent.
Omit the prompt for line completion. For a question, use the chat template
with `version/v8/scripts/cks-v8-run sigma --chat --prompt 'What is the capital of France?'`.
Expect a reply naming Paris. Omit `--prompt` and its value for the chat REPL.
Repeat with `--offline` to require the cached weights. This still builds a new
session. Use `--checkpoint DIR` for your own copy of the same revision.

From the repository root, choose a workload below. Each `--check` checks
prerequisites before any weight download. Local checkpoint checks cover
required files. The hosts perform their own validation on load.

| Workload | Command | Expected result |
|---|---|---|
| ZAYA 1.5, AVX-512 BF16, 20 GiB free for weights plus room for the live model | `version/v8/scripts/cks-v8-run zaya --generate-visualizer --prompt 'What is the capital of Japan?'` | Tokyo and paths to decoder, Markov and prefill IR reports |
| Bison-1, AVX2, LP64 BLAS, 62 GiB for weights and another 62 GiB for working space | `version/v8/scripts/cks-v8-run bison` | The bundled login ticket scores refund **no** and team **technical** |
| DaisyRose BF16 CPU check only | `version/v8/scripts/cks-v8-run daisyrose --check` | Reports CPU flags or exits with a missing-feature message. It does not certify oneDNN. |

ZAYA opens chat when you omit the prompt. Bison accepts `--input ticket.json`
using the [bundled schema](../../tests/fixtures/decision/bison_choices.json).
Use `--repl` to replace the ticket text line by line. Bison recompiles each
request. The three launchers reuse Python hosts with generated C execution.

For HTTP, install the [text server requirements](../../server/requirements-text-serving.txt)
in the same environment. Start `version/v8/scripts/cks-v8-run zaya --serve --port 8080`
and run this from another terminal after startup.

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"zaya","temperature":0,"max_tokens":12,"messages":[{"role":"user","content":"What is the capital of Japan?"}]}'
```

Sigma chat uses the same route with model `sigma`. Bison uses
[`/v1/decisions`](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-runbook.html#bison-choices).
To check the launcher locally run `python scripts/nightly_runner.py --tests v8_first_run`.
Set `CK_SIGMA_BF16_CHECKPOINT` to include generation and exact token checks.

## Training compiler implementation

Training and inference share provider maps and numerical contracts. Training
adds a reverse pass, saved operands, gradient accumulation, optimizer state and
a dedicated C emitter. The shared implementation lives in `scripts/lower_ir2_backward_v8.py`,
`scripts/generate_train_layout_v8.py` and `scripts/codegen_train_runtime_v8.py`.
Run `make v8-training-certify-fp32` for gradient parity or
`make v8-training-matrix-fp32` for training, resume and inference export.

The v8 training path runs without the v7 source tree. Use `PYTHONPATH=version/v8`
for the Python authoring API. The training IR, shape rules, BPE codec and runtime builder live in `scripts/`.
The tiny-model initializer and PyTorch snapshot oracle live in the repository
`tests/` directory for training certification.
Training reads the v8 provider registry and `training/kernel_bindings.json`.
The latter records training call conventions separately from inference.

The v7 IR tags and generated artifact filenames remain stable for existing
checkpoints and visualizers. Only the legacy CLI entry points select the old
registry. Evaluation, parity, SVG reporting and debug tools now run from v8.

Current scope:
- keep the inference runner, visualizer, run hub, and regression surface versioned as `v8`
- isolate circuit and multimodal bridge evolution inside `version/v8`
- preserve stable operator contracts while new vision ops land
- expose a native `v8` operator surface for text and multimodal bring-up

## Training checks

Use `make regression-training-fast` for v8 generated FP32 gradients and
native optimizer, QK norm, RMSNorm, SwiGLU and GEMM parity. The full target
`make regression-training-full` adds the decoder matrix and authored GQA
composition. The `training-*` and `regression-backprop-*` aliases follow
these defaults. For the older family matrix use `make v7-regression-training-full`.

Pre-commit validates the staged v8 provider inventory and runs v8 fast regression.
Pre-push checks v8 visualizers, contracts, generated training and kernel parity.
The nightly runner uses v8 by default. Run
`python scripts/nightly_runner.py --profile legacy-v7` to exercise the
historical v7 gates, including long-epoch drift and stabilization.

The legacy profile requires the v7 directory. Changes to shared scripts,
templates and kernel maps there continue to trigger v8 regression.

## Runtime tools

The paths below are relative to `version/v8/`. The CLI remains
`scripts/build_ir_v8.py`. Follow circuit stitching in `dsl_compiler/circuits.py`,
provider selection in `providers.py`, graph assembly in `graph_ir.py` and
fusion in `fusion.py` in that package. Follow the numbered lowering stages
and `memory_layout.py` to the generated calls. See the
[layered checks](../../docs/LAYERED_TEST_STRATEGY.md) before adding a provider.

Current entry points and inputs:
- `scripts/ck_run_v8.py`
- `scripts/cks-v8-run`
- `scripts/build_ir_v8.py`
- `scripts/memory_planner_v8.py`
- `scripts/resolve_model_dir_v8.py`
- `tools/open_ir_visualizer_v8.py`
- `tools/open_ir_hub_v8.py`
- `tools/ir_visualizer.html`
- `circuits/*`
- `contracts/*`
- `schemas/*`
- `kernel_maps/*`

The active compiler input is:

```text
weights + circuits + kernel maps -> deterministic DSL lowering -> generated C
```

Circuits declare graph structure and required semantics. Kernel maps advertise
complete numerical and execution capabilities, including threadpool partition
policies. `build_ir_v8.py` resolves those requirements before GraphIR is built.
GraphIR, LoweredIR, and call-ready IR carry the same provider and contract IDs;
later stages hard-fail if they differ. See `CONTRACT_POLICY.md` before changing a
contract failure: fallbacks, silent defaults, tolerance relaxation, and bypass
flags are forbidden.

Every versioned kernel execution capability is also recorded as
`resolved_execution` in GraphIR and preserved through call-ready IR. This is
operator-generic: the current maps cover attention plus the hot Q4/Q6 GEMM and
GEMV routes, including threadpool runtime, partition, dispatch, and reduction-
order effects.

Q4_K/Q6_K linear maps additionally bind an exact public function, threadpool
entry point, scalar reference function, adapter, fixed comparison tolerance,
and external-oracle status. The compiler validates and carries these bindings;
it does not choose a different function from shape or performance heuristics.

Canonical text bring-up examples:
- `version/v8/scripts/cks-v8-run run hf://unsloth/gemma-3-270m-it-GGUF/gemma-3-270m-it-Q5_K_M.gguf --context-len 1024 --force-compile --force-convert --chat-template=auto --generate-visualizer`
- `version/v8/scripts/cks-v8-run run hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf --context-len 1024 --force-compile --force-convert --generate-visualizer`
- `version/v8/scripts/cks-v8-run run hf://Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf --context-len 1024 --force-compile --force-convert --generate-visualizer`
- `python3 version/v8/scripts/ck_run_v8.py run hf://unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q4_K_M.gguf --force-convert --force-compile --context-len 1034`
- `version/v8/scripts/cks-v8-run run hf://mradermacher/Nanbeige4.1-3B-GGUF/Nanbeige4.1-3B.Q4_K_M.gguf --context-len 1024 --force-compile --force-convert --chat-template auto --generate-visualizer`

The Nanbeige smoke report records stop and rendered-text integrity separately from answer heuristics. A token-limited thinking turn is `BUDGET_LIMITED`. Greeting keywords, brevity and repetition are model-quality diagnostics. Runtime, contract and output-integrity checks gate the family. This smoke test reports numerical parity as `NOT_TESTED`; parity needs matched reference inputs and intermediate tensors or logits.

Notes:
- `Gemma 3`: use `--chat-template auto` for the instruction/chat path. `--chat-template none` is raw continuation mode now and requires `--allow-raw-prompt` if you intentionally want it.
- `NaanBeige`: if the first reply echoes `<|im_start|>assistant` or starts with `<think>`, keep `--chat-template auto`, do not force `none`, and treat it as a prompt-wrapper/chat-contract symptom rather than a stable expected reply shape.

Canonical vision bring-up example:
- `version/v8/scripts/cks-v8-run run hf://Qwen/Qwen3-VL-8B-Instruct-GGUF/Qwen3VL-8B-Instruct-Q4_K_M.gguf --mmproj hf://Qwen/Qwen3-VL-8B-Instruct-GGUF/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf --image-path version/v8/test_assets/v8_vision_doc_card_72.ppm --prompt "Explain this image."`

Notes:
- For the validated Qwen3-VL 8B path, omitting `--mmproj` now auto-resolves the matching HF companion projector.
- The `.ppm` regression image is a Portable Pixmap file. CK uses it in CI because the format is simple enough to parse directly: a short header plus raw RGB pixels. That removes PNG/JPEG decoder dependency differences from the vision smoke. It is a test-fixture format, not a requirement for normal use; user-facing runs can still use PNG/JPEG when the local image stack is available.
- Qwen3-VL is an 8B multimodal lane. `make v8-regression-fast` stays text-family focused, while `make test-v8-qwen3vl-e2e-smoke` runs the cached vision E2E path when the decoder and mmproj artifacts are present.

Optional LIKWID profiling:

```text
make profile-v8-likwid \
  V8_MODEL="/path/to/model-or-run-dir" \
  V8_PERF_RUNTIME=cli \
  V8_LIKWID_GROUPS=auto \
  V8_LIKWID_THREADS=1
```

The target detects the counter groups supported by the current processor,
selects up to two portable groups by default, pins the workload to CPUs from the
current affinity set, preserves LIKWID CSV/stdout/stderr, and writes
`likwid_summary.json` for the IR visualizer Profile section. Override
`V8_LIKWID_GROUPS` with a comma-separated list, `V8_LIKWID_MAX_GROUPS` to run
more groups, or `V8_LIKWID_CPUS` with an explicit CPU list. Each group reruns the
workload, so keep the default small when profiling large models.

The wrapper records the CKE workload's exit status separately from LIKWID's
exit status and requires the CLI's model-loading and prefill output before it
reports `pass`. A missing status marker, failed workload, or usage-only CLI run
fails closed instead of accepting counters collected around startup or help.

The v8 IR Hub indexes the same summary and exposes its pass/skip/fail status,
selected groups, pinned CPUs, common normalized metrics, and links to the JSON
and preserved raw artifacts directly on each run card.

LIKWID is optional. If `likwid-perfctr` is unavailable, the Make target reports
`SKIP` and the normal build, runtime, and visualizer paths remain unchanged.
Wrapper measurements include all activity on the pinned CPUs; avoid noisy
neighboring workloads when collecting evidence. Marker API regions can be added
later without changing this artifact contract.

Install the current stable release on Ubuntu (recommended for Xeon 6, Zen 5,
and other recent processors):

```bash
sudo apt-get update
sudo apt-get install -y build-essential git perl gnuplot-nox
git clone --depth 1 --branch v5.5.1 https://github.com/RRZE-HPC/likwid.git
cd likwid
make -j"$(nproc)"
sudo make install
sudo ldconfig
```

The `gnuplot-nox` dependency enables headless SVG/PNG generation. The regular
`gnuplot` desktop package can be used instead when interactive windows are
wanted.

For a quick setup on an older supported processor, Ubuntu also packages LIKWID:

```bash
sudo apt-get update
sudo apt-get install -y likwid
```

Ubuntu LTS repositories may contain an older LIKWID release. If LIKWID does not
recognize the processor or exposes few useful groups, install the current source
release above. On CachyOS, Arch, EndeavourOS, or Manjaro, build the current AUR
package:

```bash
sudo pacman -S --needed base-devel git perl gnuplot
git clone https://aur.archlinux.org/likwid.git
cd likwid
makepkg -si
```

Verify access and discover the groups supported by the actual processor instead
of assuming that an event name exists:

```bash
likwid-perfctr -v
sudo modprobe msr
likwid-perfctr -i
likwid-perfctr -a
likwid-topology -c
```

`likwid-perfscope` is a live plotting frontend and does not automatically leave
a durable image for every run. Gnuplot/feedgnuplot can export SVG or PNG. Once a
plot has been exported, preserve and embed it in the generated IR report with:

```bash
make profile-v8-likwid \
  V8_MODEL="/path/to/model-or-run-dir" \
  V8_LIKWID_PLOT="/path/to/exported-likwid-plot.svg"
```

The profiling script also accepts repeatable `--plot-artifact` arguments when
called directly. SVG, PNG, JPEG, and WebP files are copied under the run's
`likwid/` directory, recorded in `likwid_summary.json`, and embedded in the
Profile page so the standalone report does not depend on the original path.

The Profile page visualizes the evidence flow from the CKE workload through its
pinned CPUs and dynamically selected groups to normalized metric cards. The
audit table and raw CSV/stdout/stderr links remain available beneath it. Metrics
with different units are deliberately not placed on one comparative bar chart.
Automated headless perfscope timeline export can be added later without changing
the normalized summary or plot-artifact contract.

That keeps `v8` small and honest: the version split now includes the inference runner, local kernel registry/maps, multimodal bridge entrypoint, and the `v8`-named operator tooling surface used by the visualizer, hub, and regression entrypoints.

### Pinned Bison BF16 decision replay

Use the checked-in packed two-question fixture and the pinned Bison safetensors.
The host validates the request, prepares the embedding rows and weights, and
loads one generated C entry. That entry executes the packed backbone and returns
raw option scores. The replay uses a temporary file-backed arena. Allow enough
free disk space for the reported bundle size in addition to the checkpoint.

```bash
request=tests/fixtures/decision/block_packed_bison_request.json
python -m version.v8.decision.capture_bison_block_oracle \
  --checkpoint "$checkpoint" --request "$request" --out "$oracle"
CK_BLAS_LIBRARY="$lp64_blas_library" MKL_NUM_THREADS=8 OMP_NUM_THREADS=8 \
  python -m version.v8.decision.run_bison_backbone \
  --checkpoint "$checkpoint" --request "$request" --output "$run" \
  --oracle "$oracle" --max-abs 0.5 --max-rmse 0.25
```

Use an LP64 BLAS library exporting `dgemm_`. `--scalar` selects the slower
ordered FP64 reference provider. `--layers 1` runs only the first layer and saves
its hidden output for diagnosis. `--keep-arena` retains the runtime arena for
replay. Use a fresh output path for each run. The comparison checks raw scores
and winner identities. The harness expects pretokenized requests.

The runner also accepts Groundhog-1 at the revision declared by
`tests/fixtures/decision/block_packed_groundhog_request.json`. Set `request`
to that fixture and `checkpoint` to the pinned Groundhog-1 checkpoint. The
generated graph includes both MLP branches and the routed GeGLU experts. For
diagnosis, the checked MoE fragment retains the router logits, selected IDs,
scaled routing weights and unweighted expert outputs in the replay report.
Equal-logit cutoff ties can select different experts in the publisher's
PyTorch implementation. Compare selected IDs together with weights and inspect
ties before attributing a residual mismatch to expert arithmetic.

For Groundhog's BF16 score comparison, add `--bf16-cblas --partition-topk`
to the replay command. This profile selects compact FP32-accumulating BF16
CBLAS for row projections and score-only partition routing for cutoff ties.
The LP64 library must export `cblas_gemm_bf16bf16f32`. Both dense and
expert projections use the selected compact BF16 CBLAS provider. The pinned acceptance gate uses the
same 0.5 maximum error, 0.25 RMSE and matching winners as Bison. The default
FP64 profile remains available for numerical diagnosis.

### Sigma BF16 denoiser block replay

The generated entry uses explicit positions and key ranges for a nonempty
block within the pinned 4096-token context. The block can read clean prefix
K/V as separate BF16 inputs. It combines them with the current block's K/V in
native code and leaves the prefix unchanged. The fixture compares its output
with a fresh run over the same prefix and block.

Set `CK_SIGMA_BF16_CHECKPOINT` to the pinned Sigma-3B safetensors and
`CK_BLAS_LIBRARY` to an LP64 BLAS library that exports `dgemm_`. Run
`python -m pytest -q tests/test_v8_sigma_bf16_block.py` on an AVX2 host for
the weight-backed comparison. The test verifies tensor hashes, compares
against PyTorch's math attention backend, and reports each checkpoint when
invoked with `-o junit_family=xunit1 --junitxml sigma-block.xml`.

Use the same checkpoint and BLAS settings with
`python -m pytest -q tests/test_v8_sigma_bf16_denoiser_stack.py` to compare
the full 26-layer denoiser and 131,072-token BF16 readout against PyTorch.
Allow about 12 GiB of additional available RAM for generating this replay
bundle. This fixture supplies the hidden input and mask directly. Guidance,
noise transitions, and token commit belong to the surrounding sampling path.

### Drama 3 BF16 shared codebook tower replay

The first layer accepts teacher-forced code rows, backbone hidden rows and the
prepared sum of codebook embeddings unseen by the backbone. The code row
equal to the vocabulary size addresses a zero row for non-semantic tokens.
The generated entry runs the embedding gather, zero-centered norm, mixing,
interleaved partial RoPE, causal gated attention, SwiGLU and final norm.
Checkpoint preparation splits the packed Q/gate/K/V weights by output row.

For the pinned weight replay, fetch the byte ranges from
`fishaudio/drama-3` at revision `78e5ab79e49aa9a25abe8799eff2c4d73a1c3216`. Use
`model-00014-of-00015.safetensors`, bytes `0-1048575` as `shard14.header` and
`382550624-546149983` as `shared0.bin`. The test verifies both SHA-256 hashes
before interpreting weights. Set `CK_DRAMA3_TOWER0_RANGE_DIR` to their directory,
provide an LP64 `CK_BLAS_LIBRARY`, and run
`python -m pytest -q tests/test_v8_drama3_bf16_tower.py`. Without the checkpoint
ranges the synthetic composition still runs and the pinned test reports SKIP.
The replay covers one layer with supplied inputs, before native prediction.

The complete teacher-forced ingress plus greedy codebook feedback replay uses
all four shared layers, nine residual layers, and nine heads. The request
supplies the first semantic code, a hidden row and the initial enrichment
sum. Subsequent code IDs are selected in generated C over the codec's 1,024
legal residual columns and consumed by the next layer. This describes one
isolated frame with no prior tower cache.

Set `CK_DRAMA3_TOWER_RANGES` to a directory containing the first 1 MiB of shards
14 and 15 (`shard14.header`, `shard15.header`), plus the following inclusive
byte ranges from the same pinned safetensors revision.

| Shard | Bytes | Filename |
| --- | --- | --- |
| 14 | 168607328–1036948063 | `tower-shard14.bin` |
| 15 | 15128–1409461015 | `tower-shard15.bin` |

Run `python -m pytest -q tests/test_v8_drama3_bf16_codebook_frame.py` with the
same BLAS settings. The test hashes both payloads, checks per-head logits and
greedy IDs against PyTorch, and records local and propagated layer error.
The pinned real-weight case currently misses the parity gate. The portable
synthetic pass covers feedback, A→B→A, and rejection/recovery.

### Sigma BF16 fixed-noise generation replay

Use the same checkpoint and LP64 BLAS configuration with
`python -m pytest -q tests/test_v8_sigma_native_step.py`. The replay executes
one generated clean-token prefill entry and one reusable generated denoising
entry. The native schedule driver accepts the prefilled clean K/V, a strictly
decreasing FP64 gamma schedule, initial FP64 latent, and one supplied FP64
noise row per update. It resets self-conditioning for each request. The
driver publishes conditional token IDs after the final evaluation and
preserves the caller's output on failure or cancellation.

The pinned replay uses the six prompt IDs for “The capital of France is,”
three generated positions, three DDPM transitions and one terminal
evaluation at guidance 1.75 and score temperature 1. The conditional branch
reads the prefix and feeds back its own mean. The unconditional branch sees
only the current block. Its mean contributes to the guided estimate. The
test records any unconditional argmax differences as diagnostics and checks
the logits and both means against the independent PyTorch calculation.
Conditional IDs must match along the trajectory.

This is a fixed-width, single-block scope with caller-supplied noise and
separate prepared prefill and step arenas. Progression to subsequent
generated blocks, RNG policy, and serving require additional runtime
contracts. The real fixture requires about 20 GiB available memory. To retain
the report, use `-o junit_family=xunit1 --junitxml sigma-native-step.xml`.

### Matrix optimizer

Set `ir2["config"]["muon_parameters"] = ["up"]` before layout and generation
to select the trainable matrix `weight.up`. Use exact parameter names without
the `weight.` prefix. The default is AdamW for every parameter. Keep embeddings,
readouts, biases and norm scales on AdamW. Unknown, frozen and vector targets
are rejected. The high-level FP32 decoder workflow still certifies AdamW.

The checked FP32 reference implementation follows the
[Muon algorithm](https://github.com/KellerJordan/Muon) with Nesterov momentum
0.95, five quintic Newton–Schulz steps, FP64 inner reductions and matrix
aspect scaling. It shares the learning rate and decoupled weight decay with
AdamW. Nonzero gradient clipping is unsupported in this opt-in path.
The first moment slot stores momentum and the second stays reserved.
The generated runtime identity includes the selected parameter list and
provider contract. Candidate arrays use at most 64 MiB of separate static
storage, reported as `muon_candidate_bytes`. The implementation targets small
matrices. Run `make v8-training-certify-fp32` for the synthetic mixed-optimizer
trajectory and the ordinary decoder certification.

### Native profiling

Run `make profile-v8-decode V8_MODEL=/path/to/model V8_FORCE_COMPILE=1`
to build an instrumented v8 runtime. Reuse it with
`make profile-v8-prefill V8_MODEL=/path/to/model V8_FORCE_COMPILE=0`.
The CLI saves separate CSV, JSON and log files for each run mode in the
model directory. The visualizer reads `profile_summary.json` from the last
successful capture. A decode run includes the initial prompt prefill.

### Optional training and evaluation tools

Run these checks from a source checkout. The PyTorch parity harnesses and
NumPy decoder diagnostics live in `tests/` alongside the training fixtures.
The Make targets and `version/v8/test/` commands use those helpers only for
testing. Generated models do not need the test tree.

Use `make v8-parity-1tok v8-train-parity-3 v8-train-parity-5` for the
PyTorch comparison and `make v8-train-parity-drift-smoke` for the bounded
AdamW run. The full sweep is `make v8-train-parity-long-horizon`.

Run `python version/v8/scripts/run_training_parity_regimen_v8.py --stage-profile strict`
for the combined gate. Supplying `--run-dir` selects weights for the kernel
harness and deterministic replay. Generated certification, resume and export
use separate dense FP32 fixtures. Hybrid recurrent models require
`--no-runtime-checks` and have no generated certification in this regimen.

For historical ledgers, preview checkpoint selection with
`python version/v8/scripts/eval_stage_v8.py --run DIR --all-stages --dry-run`.
For a generated decoder, run `python version/v8/test/ck_test_runner.py --model DIR --quick`.
The ASan training profiler builds a temporary instrumented generated runtime
and leaves the original training library intact. Its scope excludes the
separately built engine library.

## Alpamayo 2 Edge offline projections

The [Alpamayo 2 Edge circuit](scripts/build_alpamayo2_edge_v8.py) generates two
independent C entries for one sample with 64 waypoints. All four ports use
row-major BF16 storage.

| Entry | Input | Output |
| --- | --- | --- |
| `ck_alpamayo_encode` | `features` [64, 60] from the Fourier encoders for the two action channels and timestep | `embedding` [64, 512] |
| `ck_alpamayo_readout` | `hidden` [64, 512] from the final expert layer | `velocity` [64, 2] in flow space |

The 28-layer expert belongs between these entries. The replay supplies independent
hidden states. Flow velocity is an update to a latent action sample. Producing
poses still requires camera and ego-history conditioning, the reasoning backbone,
expert attention, flow integration and trajectory decoding.

Run the synthetic test from the repository root with NumPy, PyTorch and pytest.
The optional capture reads 12 tensors from the [pinned NVIDIA checkpoint](https://huggingface.co/nvidia/Alpamayo2-Edge/tree/b92b6aa326bd3e2235db28f248ad5a30b5890e64).
It verifies the layout and SHA-256 of the 1,119,236-byte tensor range and widens
the two LayerNorm parameters to FP32 for the checked provider. The output must
be a new file.

```sh
python -m pytest -q tests/test_v8_alpamayo2_edge.py
mkdir -p build/alpamayo2
python -m tests.capture_alpamayo2_edge_v8 build/alpamayo2/weights.npz
CK_ALPAMAYO2_WEIGHTS=build/alpamayo2/weights.npz python -m pytest -qs tests/test_v8_alpamayo2_edge.py
```

For a direct encoder comparison, also set `CK_ALPAMAYO2_ORACLE` to a trusted local
copy of NVIDIA's [action_in_proj.py](https://github.com/NVlabs/alpamayo2-edge/blob/02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e/src/alpamayo2_edge/models/action_in_proj.py).
The test executes that file and captures its Fourier features at the MLP input.
The relative L2 error limit is 0.01 per output. Both entries must reject a NaN
in the final input element without changing their previous output.

### Clef 2 decision head

The pinned [Cloudflare release](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df)
uses 2,048-channel inputs. The head reads supplied backbone states and compact
output embedding rows. CKE converts all 122 BF16 tensors to FP32, trains all
109,175,812 head parameters with AdamW and exports a generated inference
package. Dropout is off for deterministic parity. The backbone stays external.

To pass a loss gradient upstream, construct
`version.v8.decision.train_clef_head.Runtime` with `differentiate_hidden=True`
and `workspace_limit_bytes=4 * 1024**3` for this head. Call
`rt.step(arrays, lr)`, then `rt.hidden_gradient()` before another batch or
evaluation. It returns a copy of the FP32 derivative with shape `[T, 2048]`
computed before the head update. The caller handles the backbone backward
pass. The lexical rows stay frozen. The CLI keeps fixed features by default.

For the released-weight checks, set `CKE_CLEF2_HEAD_PATH` to
`joint_head.safetensors` and `CKE_CLEF2_REFERENCE_SOURCE` to
`joint_schema_model.py` from that revision. Only the independent tests load
publisher Python. Run from the repository root with PyTorch and safetensors installed.

```sh
make build/libckernel_engine.so
python -m pytest -q tests/test_v8_clef2_package.py tests/test_v8_clef_flash_complete_head.py -k clef2
python tests/run_clef_training_oracle.py --clef2 --report /tmp/clef2-parity.json
```

To prepare inference or training, use an FP32 `embedding.npy` with shape
`[compact_vocabulary, 2048]`. Remap token IDs into this same table for every
record. A feature NPZ contains FP32 `hidden[T,2048]` and int32 `input_ids[T]`,
`question_spans[Q,2]`, `option_spans[O,2]`, `global_span[1,2]` selecting the last
token, `option_counts[Q]` and `question_type_ids[Q]`. Spans are half-open.
Training also requires int32 `labels[Q]` with zero-based indices within each group.

```bash
head_args=(--clef2 --revision 0fe0dd34811ce7402715d7f37ea48ae3147394df
  --head "$CKE_CLEF2_HEAD_PATH" --head-sha256 c84e7552d1946746ccaa8ecffcaf481225f2708618fc4412b521d13319059b55
  --embedding embedding.npy --embedding-sha256 "$(sha256sum embedding.npy | cut -d' ' -f1)")
python -m version.v8.decision.package_clef_head "${head_args[@]}" --registrations registrations.json --output serving
python -m version.v8.decision.package_clef_head "${head_args[@]}" --training-data dataset.json --output dataset
python -m version.v8.decision.train_clef_head --package dataset/package.json \
  --package-sha256 "$(sha256sum dataset/package.json | cut -d' ' -f1)" \
  --workspace-mib 4096 --run-dir trained --json-out result.json
```

`registrations.json` is a list of objects with `id`, `npz`, `question_index`
and `candidate_ids`. For training, `dataset.json` contains `backbone_id`,
`backbone_revision`, `tokenizer_revision`, `geometry` (tokens, questions, options)
and `records`. Pin both revisions to 40–64 lowercase hexadecimal digits.
Each record needs a unique `id`, `split` (train or validation), `question_ids`,
nested `candidate_ids` and an `asset` object with local NPZ basename `file`
and `sha256`. Supply distinct records for both splits with identical geometry.
The 4 GiB budget covers the native training arena. Packaging, checkpoint
snapshots and the independent PyTorch comparison need additional memory.

### Clef 2 Qwen4 text checkpoint inspection

The v8 safetensors importer recognizes the released Qwen4 MoE topology and
checks the text layouts before conversion. It uses the existing experimental
Qwen4 circuit. To inspect a local checkpoint without writing the 111 GB payload,
set `CKE_CLEF2_CHECKPOINT` to its directory and run

```sh
python version/v8/scripts/convert_safetensors_to_bump_v8.py \
  --checkpoint "$CKE_CLEF2_CHECKPOINT" --dtype preserve --dry-run \
  --output /tmp/clef2.bump --config-out /tmp/clef2-config.json \
  --manifest-out /tmp/clef2-manifest.json
python -m pytest -q tests/test_v8_clef2_backbone.py
```

The pinned index has 1,102 text tensors, 333 vision tensors and 31 auxiliary
prediction tensors. Only the text tensors enter the 975 weight entries.
The 128 PLE parts are concatenated in numeric order. The native router test
compares FP32 top-eight selection, probabilities and gradients with PyTorch
using synthetic hidden states. Without the checkpoint it uses seeded router
weights and skips the five released conversion samples. These checks cover
import and routing. Full decoder execution and tokenizer integration remain open.

### Clef 2 compact lexical rows

For offline preparation, stack the original token IDs for all fixed-length
records, including validation, and build one shared compact vocabulary.

```python
from version.v8.decision.package_clef_head import compact_output_rows
import numpy as np

rows, local_ids = compact_output_rows(checkpoint_dir, original_ids)
np.save("embedding.npy", rows)
```

Store each row of `local_ids` as the corresponding feature NPZ's `input_ids`.
The backbone still uses the original IDs. The function checks the pinned
index and shard header and reads only selected BF16 rows from `lm_head.weight`.
It assumes a trusted local checkpoint and does not authenticate the entire
shard. The package SHA-256 binds the resulting FP32 embedding file.

With `CKE_CLEF2_CHECKPOINT` set, the released inference and training tests
use the first 16 rows and check their content hash. Without it they retain
the synthetic lexical fixture. Both modes use synthetic hidden states.

### Training a decoder with a Clef decision objective

Use `version.v8.decision.build_clef_training_ir` with a strict FP32 decoder IR1
from `build_ir1_train`. Supply a head trained or initialized for the decoder's
hidden width and representation. Matching width alone does not establish
semantic compatibility. The lexical table must use the same tokenizer.

```python
from version.v8.decision.build_clef_training_ir import build_training_ir, compile_clef_training

head, head_weights, _ = build_training_ir(
    raw, hidden_example, questions=2, options=3, heads=heads,
    feedforward=feedforward, differentiate_hidden=True,
)
source, summary = compile_clef_training(decoder_ir, head)
```

The example array sets the fixed token count and hidden width. The compiled
graph takes decoder token IDs and separate compact lexical IDs, reads final
normalized activations, and replaces the vocabulary projection with grouped
option loss. Pack decoder and head weights in `summary["init_weight_order"]`.
Frozen lexical rows remain outside AdamW. The compiler rejects unresolved
derivatives, skipped calls and missing parameter gradient writers.

Run `python -m pytest -q tests/test_v8_clef_joint_training.py` with the native
engine built. Two-layer Qwen3 and Gemma 3 fixtures each check directional
finite differences for 34 decoder tensors and one scorer tensor, plus AdamW
updates and frozen lexical rows. These use six tokens and a synthetic head.
The proof covers these template graphs only. It excludes long sliding windows,
multimodal inputs, quantized weights and released backbone checkpoints.

#### Decoder coverage for joint training

| Family | Local evidence | Open work |
| --- | --- | --- |
| Qwen3 | Two-layer FP32 joint step with 34 decoder tensors | Released checkpoint parity |
| Gemma 3 | Two-layer FP32 joint step with 34 decoder tensors and corrected GeGLU backward binding | Released checkpoint and sliding-window parity |
| Qwen3.5 | Four-layer hybrid with 51 retained decoder tensors and 3 DeltaNet state histories | Grouped recurrent heads and long contexts |
| Qwen3.6 and Qwen3.8 | No dedicated training template verified | Validate variant-specific topology and gradients |
| Qwen4 MoE | Released gate routing and decision head tested separately | Complete connected backbone |
| Gemma 2 and Gemma 4 | No dedicated training template verified | Validate variant-specific topology and gradients |

Counts include input embeddings and final normalization. They exclude the
replaced LM projection and the frozen compact lexical table. Run `make v8-training-gradient-gate` to check the
joint training graphs. The same target runs in pre-push and nightly FP32
certification. The four-layer hybrid fixture has three recurrent layers and
one gated attention layer. Its 51 retained decoder parameter tensors each
receive an AdamW update and a directional finite-difference check.

The gate also exercises the FP32 hyperconnection graph, decoder LoRA and
packed Q4_K and Q8_0 adapter fixtures. Open the JUnit file at
`$(V8_TRAIN_CERT_REPORT).gradients.xml` in the [runbook designer](../../docs/site/v8-runbook.html#training-designer)
to rank directional errors. A probe compares the gradient norm with the
loss derivative along the normalized gradient. This checks one direction
per tensor. It does not verify every element independently.

`scripts/gradient_gate_v8.json` lists required test IDs and tensor probes.
Review changes to these names alongside changes to the graph. A missing
probe, duplicate result, skip or tolerance violation fails certification.
The checker recomputes the absolute error and tolerance from the two
reported derivatives. Additional tests can run before joining the inventory.

### Forward and backward contracts

For a new training forward provider, declare a direct differentiation rule in
its kernel map or register a compiler-managed rule in
`scripts/grad_rules_v8.json`. Check the saved operands and test the generated
forward and backward calls together. The ledger checks provider declarations
and the strict lowerer checks each trainable use, including shared weights.
Some inference providers use a separate training implementation. Their
inference registration alone gives no training guarantee.

The inventory separates optimizer operations and integer indexing from
unsupported training providers. The latter include MLA, MoE, routing,
decoder feature extraction, im2patch and ReLU². Strict lowering rejects
differentiation through providers on that list. Remove an entry when its
derivative rule and numerical regressions land.

Open `layout_train.json` in the runbook's Activation lifetime X-ray to see the
forward producer, reverse consumers, last read, byte offset and size of each
retained activation. This is a logical inventory of the reverse pass. It
excludes recomputed caches, scratch, parameters, optimizer state and allocator
padding. Code generation validates the contiguous layout before emitting C.

The four-layer workflow records per-update, per-tensor gradient norms and
zero counts under `steps[].gradients.tensors[].gradient_health` in
`training_parity_latest.json`. Ratios below 0.01 or above 100 relative to
the PyTorch norm are diagnostic flags. Zero gradients are reported separately.
Numerical acceptance still uses the elementwise parity tolerances.

For each recurrent layer, v8 saves FP32 states of shape
`[tokens, heads, head_dim, head_dim]` and replays the one-token derivative in
reverse order. The terminal state gradient starts at zero only when there is
no state consumer. Cross-window carry, multiple simultaneous sequences and
unequal recurrent Q/K/V widths are unsupported. Tiny SSM decay starts at
−1, consistent with the converter's negative exponential transform.

The regression compares each state and the Q, K, V, gate and beta gradients
against independent PyTorch autograd. The layer number and port identify
the failing boundary. The finite-difference test bounds loss perturbations
on steep paths and uses Richardson extrapolation for recurrent fixtures.
