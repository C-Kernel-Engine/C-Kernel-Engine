# Mochi 1 preview on a CPU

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

## Execution boundary

SentencePiece tokenization, preparation of position and timestep constants,
checkpoint conversion, the host iteration loop and file output run in
Python. The inference command does not import PyTorch or Diffusers.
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
