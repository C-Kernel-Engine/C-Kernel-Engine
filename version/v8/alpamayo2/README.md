# Alpamayo 2 Edge offline CPU replay

This is a batch-one, fixed-checkpoint experiment with a dedicated generator.
The [builder](generate.py) verifies both NVIDIA shard hashes and every logical
tensor shape, emits the layer calls into [the C template](replay.c.in), and
compiles the result with the providers named by the v8 FP32 linear kernel maps.
The replay has no server, vehicle interface or general `ck_run_v8` dispatch.

## Inference boundary

The input packet contains decoded RGB, an unfilled prompt token sequence,
image grid dimensions, 20 ego poses and one seeded Gaussian noise sample.
Python loads the packet, widens BF16 parameters to FP32 and packs output panels
before timing. It calls `ck_edge` once for a complete request.

1. C resizes 22 RGB frames with antialiased bicubic filtering, packs 16×16
   patches in 2×2 block order, normalizes the pixels, and interpolates the
   learned spatial grid. Each frame runs through all 27 vision layers and
   the patch merger. The 4,304-channel vision MLP has 16 zero-padded channels
   for the checked panel32 projection provider.
2. C replaces 57 history placeholders with quantized XYZ deltas. It combines
   the image features and token embeddings, constructs multimodal rotary
   positions, and runs 28 causal language layers. The generated loop masks
   the discrete trajectory vocabulary and text EOS and greedily decodes up to
   256 tokens. It caches the first future anchor or rejects the request.
3. Ten Euler steps each evaluate the Fourier action features, encoder,
   28 noncausal expert layers and velocity readout. The expert replaces its
   own 64-row KV suffix at each step and keeps the language prefix intact.
4. C estimates initial signed speed from the history, integrates normalized
   acceleration and curvature, and returns 64 positions and rotation matrices
   at 0.1-second intervals. The test harness also records the generated IDs and
   ten velocity predictions.

The native build uses CKE's worker pool for attention and panel projections.
The two-channel readout uses the checked row-major FP32 provider with FP64
accumulation. The end-to-end path uses FP32 activations. This experiment does
not measure BF16 execution, quantized inference, CUDA or DRIVE Thor.

## Reproduction

Run from the repository root on Linux with GCC, Python, NumPy and enough memory
for 10.6 GB of expanded parameters plus workspace and file mappings. The reference
also needs [NVIDIA's source](https://github.com/NVlabs/alpamayo2-edge/tree/02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e)
and its Python dependencies. The measured CPU setup used PyTorch 2.12.1+cpu,
torchvision 0.27.1+cpu, transformers 5.17.0, OmegaConf 2.3.0 and SciPy 1.18.1.
Use the [pinned checkpoint](https://huggingface.co/nvidia/Alpamayo2-Edge/tree/b92b6aa326bd3e2235db28f248ad5a30b5890e64)
and the [nuScenes mini dataset](https://www.nuscenes.org/nuscenes#download).
Keep weights and data outside source control.

```sh
d=build/alpamayo2
mkdir -p "$d"
git clone https://github.com/NVlabs/alpamayo2-edge "$d/upstream"
git -C "$d/upstream" checkout 02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e
hf download nvidia/Alpamayo2-Edge --revision b92b6aa326bd3e2235db28f248ad5a30b5890e64 --local-dir "$d/model"
# Set NUSCENES to the directory containing samples/, sweeps/ and v1.0-mini/.
export PYTHONPATH="$PWD/$d/upstream/src:$PYTHONPATH"
export CK_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
python -m tests.capture_alpamayo2_reference "$d/model" "$NUSCENES" "$d/run" --runs 3
python -m tests.replay_v8_alpamayo2 "$d/model" "$d/run" --runs 3
CK_EDGE_MODEL="$d/model" CK_EDGE_FIXTURE="$d/run" python -m pytest -q tests/test_v8_alpamayo2_replay.py
```

The reference uses the unmodified NVIDIA checkpoint loader and
`sample_trajectories_from_data` with SDPA, top-k 1, one sample and seed 713.
The native `infer(model, folder)` iterator in `tests/replay_v8_alpamayo2.py`
needs only `inputs.npz` and the local shards. The comparison CLI requires
`oracle.npz` from that same packet and verifies the input hash. A pass requires
exact token IDs including the anchor, finite values, at most 0.001 absolute
velocity error in each step, at most 0.001 m Euclidean error for every position,
and at most 0.0001 absolute error per rotation matrix element.

## What the comparison establishes

The fixture takes scene-0061 five seconds after its first sample and uses
“Continue straight” as a reproducible test instruction. It selects the latest
frame at or before each requested timestamp, interpolates recorded ego poses
at 10 Hz and expresses them in the final ego frame. The five physical views are
front left, front, front right, back left and back right. A center crop of the
front view fills the sixth, telephoto slot. The camera geometry and frame
cadence differ from PhysicalAI-AV. This checks implementation agreement on one
recording. It cannot establish navigation quality or safe driving behavior.

Both timings exclude checkpoint loading, dataset access and compilation.
The reference timer includes NVIDIA's prompt formatting, tokenization and image
preparation. The C timer starts with token IDs and original 1600×900 RGB frames.
See `oracle_preparation_seconds` for the full reference preparation cost.

## Original CPU measurements

Three consecutive requests per implementation used the same eight physical
performance cores on an Intel Core i7-14700T (Linux logical CPUs 0,2,4,6,8,10,12,14).
The host also ran unrelated regression builds during measurement. Treat these
results as indicative. See the [run report](../reports/alpamayo2-edge-cpu.json)
for all times, input and artifact hashes, generated IDs and per-step errors.

| Path | Run 1 (s) | Run 2 (s) | Run 3 (s) | Median (s) |
| --- | ---: | ---: | ---: | ---: |
| Generated C, eight CKE threads | 100.93 | 104.96 | 104.00 | 104.00 |
| NVIDIA PyTorch CPU, eight threads | 46.92 | 47.50 | 48.40 | 47.50 |

The native median was 2.19 times the reference latency. Median stage times
were 40.80 s for RGB and history, 45.21 s for language prefill, 2.57 s for
decode and 12.75 s for the expert loop and pose integration. Stage medians
need not sum to the median total. The vision stack and language prefill
accounted for about 85% of total runtime. These measurements cover a single
clip and do not establish real-time or GPU performance.

All three runs reproduced all 19 generated IDs. The largest absolute velocity
difference was 1.34e-5 across the ten steps, the largest Euclidean position
difference was 4.11e-5 m and the largest rotation entry difference was 2.15e-6.
The reference generated a left-turn explanation for a straight-ahead prompt.
Treat this as evidence of an implementation match only.

## Tiled CPU replay

On AVX2 with FMA, attention now packs each head into the idle projection
scratch buffer. Six queries share one 16-column tile for QK and for the
weighted values. Causal masking uses a different limit per row. Short queries
and other targets use the original loop. Changing dot product order can
change FP32 rounding. The oracle gates above are unchanged.

The shared checked projection processes 96-row windows, uses six AVX2 rows
per tile, and parallelizes large finite checks and copies. It still validates
the entire staged output before publication. Normalization, activation and
residual jobs also use the CKE worker pool.

[Updated report](../reports/alpamayo2-edge-tiled.json) on the same eight
performance cores and input SHA-256, using the commands above under
`taskset -c 0,2,4,6,8,10,12,14`. The reference was rerun before the native
trials. Other processes were active during the measurements.

| Path | Run 1 (s) | Run 2 (s) | Run 3 (s) | Median (s) |
| --- | ---: | ---: | ---: | ---: |
| Generated C | 56.33 | 56.73 | 59.85 | 56.73 |
| NVIDIA PyTorch CPU | 48.58 | 57.35 | 50.39 | 50.39 |

The native median was 12.6% above the refreshed reference. Stage medians were
27.57 s for vision and history, 23.13 s for prefill, 2.60 s for decoding and
4.41 s for expert and poses. All 19 IDs matched. Maximum position error was
0.0363 mm and maximum rotation element error was 1.79e-6. The 45.5% drop from
the historical 104.00 s is indicative. A separate profiled run of the
original build took 90.11 s, illustrating variation under shared host load.

## Offline trajectory diagnostics

After timing the native request and checking parity, the harness calls the
generated library's `ck_edge_metrics` on both sets of poses. See the
`trajectory` field in report.json. No metric changes inference or filters
the model output. The calculation assumes the fixed Edge planar ego frame
with zero initial position and heading and 64 future samples at 0.1 s.

The C routine sums chord lengths and computes peak vector norms of the first
three finite differences divided by the corresponding powers of 0.1 s. This
gives 64 speed, 63 acceleration and 62 jerk samples. Derivatives can amplify
FP32 pose rounding. Yaw uses the first rotation column and accumulates
wrapped increments. The course gap compares nontrivial displacement (at least
1 cm per sample) with the midpoint heading. It is zero if no segment
qualifies. Reverse motion can yield a gap near pi. Final left displacement is
the last ego-frame y coordinate.

For the exact instruction “Continue straight”, net heading changes beyond
15 degrees are flagged for manual review. That angle is an illustrative
reporting choice. A curved road can produce a flag even with correct routing.
The harness reports no verdict for other prompts. Neither parity nor this
heuristic establishes instruction compliance, safety or driving quality.

[Recorded diagnostics](../reports/alpamayo2-edge-trajectory.json) show both
paths changing heading by 62.68 degrees to the left and ending 12.02 m left
of the initial heading line. Both trigger the review flag despite close
numerical agreement. This is the same recording and seed as the timing run.
