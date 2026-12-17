"""Compare native packed weight arithmetic to independent FP32 reconstruction on pinned Lightning layers."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import torch

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.modelopt_projection_v8 import projection, relu2_expert

REVISION = "bee7596271d1495f6992ae224aefde4410e816b8"
URL = f"https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/resolve/{REVISION}/"
RANGES = {
    "backbone.layers.0.mixer.in_proj.input_scale": [1, 1488, 1492],
    "backbone.layers.0.mixer.in_proj.weight_scale": [1, 1492, 1496],
    "backbone.layers.0.mixer.in_proj.weight": [1, 704719968, 732417120],
    "backbone.layers.1.mixer.experts.0.down_proj.weight_scale_2": [2, 95984, 95988],
    "backbone.layers.1.mixer.experts.0.up_proj.weight_scale_2": [2, 95988, 95992],
    "backbone.layers.1.mixer.experts.0.down_proj.weight_scale": [2, 1479160, 1790968],
    "backbone.layers.1.mixer.experts.0.up_proj.weight_scale": [2, 1790968, 2102776],
    "backbone.layers.1.mixer.experts.0.down_proj.weight": [2, 82549240, 85043704],
    "backbone.layers.1.mixer.experts.0.up_proj.weight": [2, 85043704, 87538168]
}
HASHES = {
    "backbone.layers.0.mixer.in_proj.input_scale": "b8b18a500df59b72b17b659fcd85bd99544930e5c1adff9fe498d1aea2e65540",
    "backbone.layers.0.mixer.in_proj.weight": "d5aa7fad3eebfb73f7c951342c54406c37d27a5d149810cd5b91befe5aa5e92a",
    "backbone.layers.0.mixer.in_proj.weight_scale": "fe12c9a9c7298ae3dad864edcb5143ca48124bffff1bd71ab52c0522d763dcf6",
    "backbone.layers.1.mixer.experts.0.down_proj.weight": "18d99ed1085346f2a3a9f7c0d2efd8d2f5b8c794d84d1438ecbc9158784cf40e",
    "backbone.layers.1.mixer.experts.0.down_proj.weight_scale": "8852f6acb234e4eca6ace3bcc9bb9da29aa8b644e328c748d3f6ed721b4f5cc2",
    "backbone.layers.1.mixer.experts.0.down_proj.weight_scale_2": "6ff7e45f9bc4bf041e5e6f6021769c17a583954e5fa52ea2d050e536245bc568",
    "backbone.layers.1.mixer.experts.0.up_proj.weight": "e940dfa1020d892bf5baf55943e3e5a853827830277c44d5a716af0a1689f54a",
    "backbone.layers.1.mixer.experts.0.up_proj.weight_scale": "8a271d47ce18a1e8d65ca65f28f3fcaa782687cacb310d1e2697d57fb6378e6f",
    "backbone.layers.1.mixer.experts.0.up_proj.weight_scale_2": "f8c6418bc7d12436bd0833f951e027056c0f18c4a875772eca0ae48d668a68d4",
    "nvconfig.json": "f1d98b530846087dc08b574a219713a94f945bf6583dc7230a19ebf1e8c50933"
}


def read(root, key):
    path = root / key
    if path.exists():
        data = path.read_bytes()
    elif key == "nvconfig.json":
        with urlopen(URL + "config.json", timeout=60) as response:
            data = response.read(2**21)
    else:
        shard, start, stop = RANGES[key]
        request = Request(URL + f"model-{shard:05}-of-00052.safetensors",
                          headers={"Range": f"bytes={start}-{stop - 1}"})
        with urlopen(request, timeout=90) as response:
            if response.status != 206:
                raise ValueError("expected partial response")
            data = response.read(stop - start + 1)
    if hashlib.sha256(data).hexdigest() != HASHES[key]:
        raise ValueError("unexpected checkpoint data for " + key)
    if not path.exists():
        path.write_bytes(data)
    return data


def bind(root, weights, name, prefix, channels, width, quant):
    def field(suffix, dtype="u1"):
        return np.frombuffer(read(root, prefix + "." + suffix), dtype).copy()

    raw = field("weight").reshape(channels, -1)
    if quant["quant_algo"] == "FP8":
        scale = field("weight_scale", "<f4")
        reference = torch.from_numpy(raw).view(torch.float8_e4m3fn).float()
    else:
        blocks = field("weight_scale").reshape(channels, width // 16)
        scale = field("weight_scale_2", "<f4")
        codes = torch.from_numpy(raw)
        codes = torch.stack([codes % 16, codes // 16], dim=-1).reshape(channels, width)
        magnitudes = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])[codes.long() % 8]
        factors = torch.from_numpy(blocks).view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)
        reference = torch.where(codes < 8, magnitudes, -magnitudes) * (factors * scale.item())
        raw = np.concatenate((raw, blocks), axis=1)
    weights[name + ".weight"] = raw.reshape(-1).view("i1")
    weights[name + ".scale"] = scale
    return reference * scale.item() if quant["quant_algo"] == "FP8" else reference


def replay(root, output):
    root.mkdir(exist_ok=True)
    output.mkdir()
    layers = json.loads(read(root, "nvconfig.json"))["quantization_config"]["quantized_layers"]
    mamba = "backbone.layers.0.mixer.in_proj"
    expert = "backbone.layers.1.mixer.experts.0."
    up, down = expert + "up_proj", expert + "down_proj"
    torch.manual_seed(41)
    report = {"revision": REVISION, "scope": "packed weights, synthetic inputs rounded to static FP8 or BF16"}
    for case in ("mamba_input", "expert"):
        x = torch.randn(2, 2688)
        weights = {}
        if case == "mamba_input":
            g = projection(2, 2688, 10304, layers[mamba])
            w = bind(root, weights, "output", mamba, 10304, 2688, layers[mamba])
            scale = np.frombuffer(read(root, mamba + ".input_scale"), "<f4").item()
            weights["output.scale"] = np.array([weights["output.scale"].item(), scale], dtype="f4")
            rounded = (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
            expected = {"output": (rounded.double() @ w.double().T).float()}
        else:
            g = relu2_expert(2, 2688, 1856, layers[up], layers[down])
            a = bind(root, weights, "up", up, 1856, 2688, layers[up])
            b = bind(root, weights, "output", down, 2688, 1856, layers[down])
            y = (x.bfloat16().double() @ a.double().T).float()
            z = y.relu().square()
            expected = {"up": y, "activated": z, "output": (z.bfloat16().double() @ b.double().T).float()}
        folder = output / case
        folder.mkdir()
        fn, arena, view, _ = compile_checked_weight_graph(folder, g.circuit, weights, g.weights)
        view("input")[:] = x.numpy()
        if fn(arena, len(arena)):
            raise RuntimeError(case)
        errors = {}
        for key, ref in expected.items():
            actual = torch.from_numpy(view(key))
            torch.testing.assert_close(actual, ref, atol=1e-6, rtol=1e-6)
            errors[key] = float((actual - ref).abs().max())
        report[case] = {"max_abs": errors, "packed_bytes": sum(w.nbytes for w in weights.values())}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    replay(args.cache, args.output)
