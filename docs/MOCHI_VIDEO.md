# Mochi 1 preview on a CPU

**Experimental.** External runtime review is pending. The larger clip
fails the full trajectory check described below.

This is a bounded text-to-video inference path for the Diffusers conversion
of [Genmo Mochi 1](https://www.genmo.ai/blog/mochi-1-a-new-sota-in-open-text-to-video).
Start with a short numerical check. Four flow steps and a 48 by 32 frame
exercise the model cheaply relative to the advertised video resolution.
These settings are too small to judge visual quality.

## Run a clip

Run from the CKE repository root on 64-bit Linux. Use a C compiler, Python
3.12 or newer, and an LP64 CBLAS implementation exporting `cblas_sgemm`.
The commands below use Debian's pthread OpenBLAS package on x86-64.
Set `CK_BLAS_LIBRARY` to your installation if different.
Allow 40 GB for the checkpoint and at least 45 GB of additional free
space for the temporary FP32 weight arena on the output filesystem.
Use a host with substantial RAM. A slower disk can dominate execution.

```sh
python3 -m venv .mochi
. .mochi/bin/activate
python -m pip install numpy safetensors ml_dtypes sentencepiece Pillow jsonschema jinja2 huggingface_hub
export CK_BLAS_LIBRARY=/usr/lib/x86_64-linux-gnu/libopenblas.so.0
export OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6
hf download feizhengcong/mochi-1-preview-diffusers \
  --revision f04b59fd8600940b5f6259d4cf41fa45a1d8ffee \
  --include 'model_index.json' 'text_encoder/*' 'tokenizer/*' 'transformer/*' 'scheduler/*' 'vae/*' \
  --local-dir checkpoints/mochi1
python -m version.v8.scripts.run_mochi_v8 checkpoints/mochi1 build/mochi-clip \
  --prompt 'A red ball rolls.' --frames 7 --height 32 --width 48 --steps 4 --guidance 4.5 --seed 27
```

The checkpoint is a [community conversion](https://huggingface.co/feizhengcong/mochi-1-preview-diffusers/tree/f04b59fd8600940b5f6259d4cf41fa45a1d8ffee).
The include list excludes the duplicate ZIP. Only load weights and BLAS
libraries you trust. Pick a new output directory for every run.

Open `build/mochi-clip/clip.png` in an animated PNG viewer. The harness
also saves the unclipped RGB tensor, exact input noise, tokenizer IDs,
text features, each Euler result, and stage timings including compilation.
Each compiled entry has its own `circuit.json`, `layout.json`, `call.json`,
`generated.c` and shared library. The libraries expect populated arenas.
The temporary weights are released between stages.

## Native video CLI and terminal loop

Use a trusted local checkpoint and a trusted package directory. Linux x86-64
requires the setup above, a C compiler, OpenSSL and zlib development files
(`libssl-dev zlib1g-dev` on Debian). Budget another 42 GB on disk for one
small native package. The model assets stay local. A package contains the
model parameters and is subject to the checkpoint's distribution terms.

From the repository root, with the Python build environment active, compile once.

```sh
make ck-cli-v8
python -m version.v8.scripts.package_mochi_v8 checkpoints/mochi1 build/ball \
  --prompt 'A red ball rolls.' --frames 7 --height 32 --width 48 \
  --steps 4 --guidance 4.5 --seed 27
```

Set the LP64 BLAS environment before running the model. Use the measured
MKL configuration below for closest reproduction. The following commands
only need native binaries and libraries. Each writes a new file. Use a
fresh output directory in the terminal loop.

```sh
build/ck-cli-v8 --video build/ball --prompt 'A red ball rolls.' --output red.png
mkdir clips
printf '%s\n' 'A blue ball rolls.' '/exit' | build/ck-cli-v8 --video build/ball --output-dir clips
```

`ck-host-v8` accepts the same terminal arguments. This release has no video
HTTP endpoint. Omit the pipe for the interactive prompt. Each request
starts the package executable and verifies its libraries and arena files.
The CLI executes the selected package's `ck-video` binary directly. Run
only packages you built or trust. The SHA-256 checks detect changes to
individual files and the generated entry must match its build identity.

To use the package on its own or retain the time-major, unclipped FP32
RGB tensor for comparison, use its binary directly.

```sh
build/ball/ck-video --tokens 'A red ball rolls.'
build/ball/ck-video 'A red ball rolls.' clip.png clip.rgb
```

The tokenizer should print `71 1131 1996 15246 5 1`. The example includes
EOS. CKE uses its native unigram tokenizer and verifies the original prompt
against SentencePiece at packaging. Check other prompts with `--tokens`.
The graph is specialized for the exact token count. Unexpected lengths
fail before loading weights. Recompile for a new length, geometry,
guidance, schedule or seed. The native package requires guidance above
one. Tokenization of arbitrary Unicode text is unverified.

The compiler prepares the noise, rotary tables, time features and scheduler
constants. At runtime the C host tokenizes new text, invokes both T5
entries, runs the two denoising entries per step and calls the decoder.
It writes an APNG at ten frames per second. The model computations live
in the generated libraries. The native executable uses the checked
compiler's resolved offsets and shares one arena across the two variants
of each stage. No Python, subprocess shell or PyTorch runs inside the package.

## Larger frames and compact storage

The diagnostic runner supports both compact storage and the existing
SGEMM attention provider. The two options are independent. With
`--compact`, transformer projection matrices stay in their original BF16
format. The compiler reserves scratch for exactly one expanded matrix
and the staged output per call. FP32 activation, bias and BLAS arithmetic
are unchanged. The text encoder uses the original FP32 weights.

| Seven-frame trajectory | Transformer arena, conditional branch |
| --- | ---: |
| 48 × 32 with expanded weights | 40,119,145,472 bytes |
| 48 × 32 with compact weights | 20,266,456,064 bytes |
| 320 × 192 with compact weights and SGEMM attention | 20,492,626,752 bytes |

These are planner sizes. Process RSS, on-disk package size and peak
storage across stages differ. At 320 × 192 the causal decoder alone needs
a 19,488,095,936-byte arena. Allow substantial extra space for temporary
files. The larger prompt takes much longer than the reference smoke run.

```sh
python -m version.v8.scripts.run_mochi_v8 checkpoints/mochi1 build/wider \
  --prompt 'Close-up of a bright red rubber ball rolling slowly from left to right across a clean white tabletop. Soft natural daylight, realistic photograph, fixed camera.' \
  --frames 7 --height 192 --width 320 --steps 24 --guidance 4.5 --seed 27 \
  --compact --fast-attention
```

SGEMM attention changes reduction order. Keep it opt-in for numerical
experiments. The original four-step oracle below uses the default attention
provider. The native compact smoke produced bit-identical raw RGB and
all seven displayed frames compared with that run. The measurement covers
one prompt, seed, shape and BLAS installation.

## Larger run and still image results

The 320 × 192 command above completed on a shared Intel i7-14700T with six
threads and MKL. The diagnostic Python host called generated C. Text took
76.7 seconds, denoising took 2,165.6 seconds and decoding plus output took
128.0 seconds. Total time was 39 minutes 30 seconds for 0.7 seconds of
animation. This is a single run. The smaller native CLI test used a
different shape and step count.

**The larger run fails strict numerical verification.** Run the verifier
below with `build/wider` as the output directory argument to reproduce
the comparison. The independent 12-thread CPU reference regenerated the
tokens, text features and noise. The first 19 updates passed. The 20th
(`step19`) crossed the 0.001 maximum absolute error limit at 0.001164.
The peak latent error was 0.02671. Final raw RGB differed by up to
0.006584, with 2,155 of 1,290,240 values over the limit. After display
conversion, 7,954 channels differed by one level and the rest matched.
All saved APNG frames matched CKE's own display conversion exactly.

Replaying updates 20 through 24 individually with CKE's saved incoming
latent and text features gave a worst single-update error of 0.0002642.
This is consistent with accumulated drift. The test does not establish
which operation first introduced the difference.

The decoder in isolation, given the same final CKE latent, passed with
maximum RGB error 0.00004852. Both independent trajectories lost the red
object in frames four and five. Counting pixels with red above 120 and
more than 80 above both other channels gave the same counts in every
frame across implementations. Neither produced the requested rolling
motion. Treat this run as an investigation fixture.

A separate one-frame run used the same video model. All four updates
and 12,288 raw RGB values passed the reference check with maximum RGB
error 0.00005007. The output is abstract. This tests the single-frame
shape only.

```sh
python -m version.v8.scripts.run_mochi_v8 checkpoints/mochi1 build/still \
  --prompt 'A blue ball rolls.' --frames 1 --height 64 --width 64 \
  --steps 4 --guidance 1 --seed 27 --compact --fast-attention
```

## Verify the result

Use a separate CPU PyTorch environment with Transformers, SentencePiece,
Safetensors, NumPy, Pillow and Diffusers 0.35.2. Set TMPDIR to a large writable
disk for the memory-mapped reference weights.

```sh
python -m version.v8.scripts.verify_mochi_v8 checkpoints/mochi1 build/mochi-clip
python scripts/nightly_runner.py --tests mochi_video --json build/mochi-nightly.json
python scripts/audit_kernel_oracles.py --report build/mochi-nightly.json --out build/mochi-oracles.json
```

The reference re-tokenizes the prompt and starts its own trajectory from
noise regenerated from the request seed. It checks the saved animation against
the quantized RGB frames. It compares token IDs exactly, then checks all text
features, latent elements at every step and pre-clipping RGB values against
an absolute error limit of 0.001. See `parity.json`. The small nightly uses
synthetic numerical examples for individual providers and their generated
calls. To run the asset-backed test too, use the reference environment
with BLAS configured and temporary disk space on the same scale as for generation.

```sh
CK_MOCHI_CHECKPOINT="$PWD/checkpoints/mochi1" python -m pytest -q -s \
  tests/test_v8_mochi.py::test_guided_checkpoint_trajectory
```

## Measured trajectory

On an Intel Core i7-14700T, the command above produced a seven-frame APNG
with the following maximum absolute differences from the independent CPU
trajectory. The prompt and empty prompt were unpadded. Every comparison
used the same seed and the verifier generated its own text and latent states.

| Compared values | Maximum absolute difference |
| --- | ---: |
| Both token sequences and initial noise | 0 |
| Prompt and empty T5 features | 4.18e-7 |
| Euler step 1 | 4.34e-6 |
| Euler step 2 | 5.49e-6 |
| Euler step 3 | 9.94e-5 |
| Euler step 4 | 7.44e-4 |
| All 32,256 decoded RGB values | 8.59e-4 |

Values are rounded up. The first attempt exceeded the 0.001 limit on
the final latent and RGB. Two changes brought this example within bounds.
The rotary grid uses FP32 endpoints with symmetric stepping. RMSNorm
uses the existing provider that sums FP32 squares in FP64. Grid correction
alone still exceeded the limit. Neither change alters the oracle.

For numerical reproduction the measured host used the following environment
in place of the OpenBLAS example. Inference used Python 3.14 and NumPy
2.5.5. Verification used NumPy 2.5.1, PyTorch 2.12.1+cpu, Transformers
5.13.0 and Diffusers 0.35.2.
Other BLAS implementations and input sizes require separate verification.

```sh
export CK_BLAS_LIBRARY=/opt/intel/oneapi/mkl/2026.0/lib/libmkl_rt.so
export MKL_THREADING_LAYER=GNU MKL_NUM_THREADS=6 OMP_NUM_THREADS=6
```

One shared-host run took 295.37 seconds including compilation and loading.
Text took 50.37 seconds, flow 237.98 and decoding with file output 7.02.
The short sample looks abstract. This test measures numerical execution
and cannot establish prompt fidelity, production resolution or throughput.

## Diagnostic runner execution boundary

SentencePiece tokenization, preparation of position and timestep constants,
checkpoint conversion, the host iteration loop and file output run in
Python. The diagnostic inference command does not import PyTorch or Diffusers.
The v8 compiler emits C for the following entries.

1. The 24-layer T5 encoder looks up tokens and relative attention biases.
   Unpadded inputs are limited to 256 tokens including EOS.
2. The 48-block asymmetric transformer joins text and video attention,
   applies learned rotary positions to video, and stops updating the text
   stream in the last block. Guidance above one uses an additional empty
   prompt and shared weight arenas. Generated C applies guidance and the
   Euler update.
3. The causal decoder expands temporal and spatial dimensions, discards
   the five leading warm-up frames and emits time-major RGB floats.

The frame count must equal 6n + 1. Both pixel dimensions must be
multiples of 16. The initial latent grid is bounded to 4,096 positions.
Convolution columns and attention grow rapidly. Start small. The model
uses FP32 arithmetic with expanded BF16 weights. Training, quantization,
HTTP serving and real-time performance are outside this validation.

[Genmo's Mochi 2 paper](https://www.genmo.ai/blog/mochi2/mochi2.pdf)
describes a sparse 45B model with attention causal across chunks, multiple
views, cached context and an inverse-dynamics action head. Reuse the video
layout, normalization, attention testing and flow infrastructure where the
contracts agree. The new architecture needs its own checkpoint mapping and
numerical evidence.
