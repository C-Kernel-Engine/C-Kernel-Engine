# Does contact ordering change Cosmos actions?

This is an offline sensitivity experiment inspired by [Physis-Lang](https://arxiv.org/abs/2609.40358).
We hold the generated graph, weights, prefix lengths (13 tokens per branch),
positions, synthetic initial noise, action domain (0), guidance (3) and schedule
fixed. Only the text IDs change. The control asks for a blue block pickup with
a generic video-quality negative. The treatments specify closing the gripper
before lifting, discourage motion before contact, or do both.

The pinned DROID model supplies all 28 understanding and 28 generator layers.
One native call embeds both prefixes and runs two guided UniPC steps with shift
5 on eight synthetic action rows of width 64. Torch is used for weight access
and initialization outside the timer. No VAE, camera, simulator or actuator is involved.

## Reproduce

Use Python with NumPy, pytest, safetensors, tokenizers, torch and the v8 build dependencies.
Place the two transformer shards, index and text tokenizer in a flat directory.

```sh
d=build/cosmos-physics
mkdir -p "$d"
url=https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID/resolve/a74e848cdfd222ec1ff80bd82d4b07eeb3c78d14
for file in text_tokenizer/tokenizer.json transformer/diffusion_pytorch_model.safetensors.index.json transformer/diffusion_pytorch_model-0000{1,2}-of-00002.safetensors
do
  curl -fL "$url/$file" -o "$d/${file##*/}"
done
CK_NUM_THREADS=8 taskset -c 16-23 python -m tests.benchmark_cosmos_physics "$d" "$d/run" --isa avx2_fma
CK_COSMOS_PHYSICS_DIR="$d" python -m pytest -q tests/test_v8_cosmos_physics.py
```

Choose local CPUs and omit the ISA option for portable builds. Use --depth 1
for a smoke test. The optional --pair JSON file supplies positive and negative
treatment strings. Each must differ from its control and preserve token count.

## Measured sensitivity

[Raw results](cosmos-physics-ab.json) include prompts, token IDs, output hashes
and individual times. Trials alternate forward and reverse order. Three calls
per condition produced identical outputs within that condition.

| Wording change | RMS latent difference from control | Maximum absolute difference | Median seconds |
| --- | ---: | ---: | ---: |
| None | 0 | 0 | 5.43 |
| Positive | 0.03273 | 0.08984 | 5.22 |
| Negative | 0.02196 | 0.07367 | 7.70 |
| Both | 0.04325 | 0.13060 | 8.86 |

The i7-14700T efficiency cores shared power and memory with other workloads.
The graphs have identical shapes and work counts. Timing variation cannot be
attributed to prompt quality. A latent change establishes sensitivity only.
There is no measured physical correctness gain or reproduction of the paper's
video benchmarks.
