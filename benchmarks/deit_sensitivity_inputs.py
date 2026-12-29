"""Prepare a deterministic Imagenette2-160 pilot and optionally check CKE with timm."""
import argparse
from pathlib import Path

import numpy as np

# Original ImageNet-1k indices. Never restrict logits to the ten sampled classes.
INDICES = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491,
           "n03028079": 497, "n03394916": 566, "n03417042": 569, "n03425413": 571,
           "n03445777": 574, "n03888257": 701}


def prepare(val, output):
    from PIL import Image

    images, labels, names = [], [], []
    files = {key: sorted((val / key).glob("*.JPEG")) for key in INDICES}
    if any(len(paths) < 12 for paths in files.values()):
        raise ValueError("expected Imagenette2-160 val directory with all ten classes")
    for i in range(12):
        for key, label in INDICES.items():
            path = files[key][i]
            with Image.open(path) as im:
                ratio = 248 / min(im.size)
                size = tuple(int(d * ratio) for d in im.size)
                rgb = im.convert("RGB").resize(size, Image.Resampling.BICUBIC)
                a, b = (round((d - 224) / 2) for d in size)
                images.append(np.asarray(rgb.crop((a, b, a + 224, b + 224))))
            labels.append(label)
            names.append(str(path.relative_to(val)))
    np.savez(output, images=np.stack(images), labels=np.array(labels, dtype=np.int64), names=names)


def verify(dataset, weights, results):
    import hashlib
    import json

    import timm
    import torch
    from safetensors.torch import load_file

    report = json.loads((results / "report.json").read_text())
    with np.load(dataset, allow_pickle=False) as data:
        images = data["images"]
        for field in ("labels", "images"):
            if hashlib.sha256(data[field].tobytes()).hexdigest() != report[field + "_sha256"]:
                raise ValueError("different evaluation data")
    if hashlib.sha256(weights.read_bytes()).hexdigest() != report["checkpoint_sha256"]:
        raise ValueError("different weights")
    net = timm.create_model("deit_tiny_patch16_224", pretrained=False)
    net.load_state_dict(load_file(str(weights)), strict=True)
    net.eval()
    with torch.inference_mode():
        x = torch.from_numpy(images[report["split"][1]:]).permute(0, 3, 1, 2).float() / 255
        x = (x - torch.tensor([.485, .456, .406])[None, :, None, None]) / torch.tensor(
            [.229, .224, .225])[None, :, None, None]
        expected = torch.cat([net(batch) for batch in x.split(8)]).numpy()
    with np.load(results / "logits.npz", allow_pickle=False) as data:
        actual = data["fp32"]
    print(json.dumps({"timm": timm.__version__, "torch": torch.__version__,
                      "max_abs_error": float(abs(actual - expected).max()),
                      "top1_matches": int((actual.argmax(1) == expected.argmax(1)).sum()),
                      "images": len(expected)}))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4, equal_nan=False)
    np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--val", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    if args.val and not (args.results or args.weights):
        prepare(args.val, args.dataset)
    elif args.results and args.weights and not args.val:
        verify(args.dataset, args.weights, args.results)
    else:
        parser.error("provide --val to prepare or --weights and --results to verify")
