"""Prepare one pinned Strands LoRA checkpoint for ordinary Qwen BF16 import."""

import argparse
import hashlib
import json
import mmap
from pathlib import Path
import shutil
import struct
import tempfile

import numpy as np


BASE_FILE = "model.safetensors-00001-of-00001.safetensors"
BASE_SHA256 = "928acbf11878c32185bbd863514d191769285065ab9ea14fbfe431303f5fdf2d"
ADAPTER_SHA256 = "ae1d0cd1ac3edec6df0a519a3ad18f1c382099032d493f8f98c96a80cfebb4c7"
CONFIG_SHA256 = "0ced130cefbad13b092425de87680347ce01d09c833cf8e3870e8156db18ffcc"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def merge_tensor(base_bits, factor_a, factor_b, *, scale):
    if (base_bits.ndim != 2 or base_bits.dtype != np.dtype("<u2") or not base_bits.size
            or factor_a.ndim != 2 or factor_b.ndim != 2 or not factor_a.size or not factor_b.size
            or factor_a.shape[0] != factor_b.shape[1] or base_bits.shape != (factor_b.shape[0], factor_a.shape[1])
            or factor_a.dtype != np.float32 or factor_b.dtype != np.float32):
        raise ValueError("incompatible dense LoRA factors")
    base = (base_bits.astype(np.uint32) << 16).view(np.float32)
    result = base + (factor_b @ factor_a) * np.float32(scale)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite merged weights")
    bits = result.view(np.uint32)
    rounded = ((bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) >> 16).astype("<u2")
    if np.any((rounded & 0x7f80) == 0x7f80):
        raise ValueError("merged weight exceeds finite BF16 range")
    return rounded


def prepare(base, checkpoint, output):
    from safetensors import safe_open

    base_file, lora = base / BASE_FILE, checkpoint / "lora"
    adapter, config = lora / "adapter_model.safetensors", lora / "adapter_config.json"
    for path, wanted in ((base_file, BASE_SHA256), (adapter, ADAPTER_SHA256), (config, CONFIG_SHA256)):
        if digest(path) != wanted:
            raise ValueError(f"unexpected pinned artifact {path.name}")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".strands-", dir=output.parent) as temporary:
        staging = Path(temporary) / "checkpoint"
        staging.mkdir()
        bundle = staging / BASE_FILE
        shutil.copyfile(base_file, bundle)
        for path in base.iterdir():
            if path.is_file() and path.name != BASE_FILE:
                shutil.copyfile(path, staging / path.name)
        with bundle.open("rb+") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_WRITE) as contents:
            header_length, = struct.unpack("<Q", contents[:8])
            table = json.loads(contents[8:8 + header_length])
            with safe_open(adapter, framework="numpy") as packed:
                keyset = set(packed.keys())
                keys = sorted(key for key in keyset if key.endswith(".lora_A.weight"))
                if len(keys) != 186 or len(keyset) != 2 * len(keys):
                    raise ValueError("expected all released Strands adapter pairs")
                for key in keys:
                    relative = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
                    source = table["model.language_model." + relative + ".weight"]
                    if source["dtype"] != "BF16":
                        raise ValueError(f"expected BF16 base for {relative}")
                    lo, hi = (8 + header_length + offset for offset in source["data_offsets"])
                    a = packed.get_tensor(key)
                    b = packed.get_tensor(key.replace(".lora_A.weight", ".lora_B.weight"))
                    if a.shape[0] != 48 or b.shape[1] != 48:
                        raise ValueError(f"unexpected rank for {relative}")
                    original = np.frombuffer(contents[lo:hi], dtype="<u2").reshape(source["shape"])
                    contents[lo:hi] = merge_tensor(original, a, b, scale=2.0).tobytes()
            contents.flush()
        result = {"base_sha256": BASE_SHA256, "adapter_sha256": ADAPTER_SHA256, "rank": 48,
                  "scale": 2.0, "projection_count": len(keys), "merged_sha256": digest(bundle)}
        (staging / "strands_merge.json").write_text(json.dumps(result, indent=2) + "\n")
        output.mkdir()
        try:
            staging.rename(output)
        except OSError:
            if output.is_dir() and not any(output.iterdir()):
                output.rmdir()
            raise
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "checkpoint", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.base, args.checkpoint, args.output)))


if __name__ == "__main__":
    main()
