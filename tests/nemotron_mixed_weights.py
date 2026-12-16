"""Weight-only expansion of the pinned ModelOpt mixed FP8 and NVFP4 checkpoint."""
import json
import math
import struct

import numpy as np

from version.v8.decision.run_bison_backbone import bf16_bits, file_sha256

REVISION = "ef1a265d1bb1cf78685ef48cf249a9e3e0b28535"
DIGEST = "a2da22b9a29275b583ada99ddbf7022c9d8c142c37a917c53ad1d7fb4db2c443"
F4 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)


def e4m3_table():
    bits = np.arange(256, dtype=np.int32)
    exponent = (bits >> 3) & 15
    fraction = (bits & 7) / 8
    values = np.ldexp(fraction + (exponent != 0), np.maximum(1, exponent) - 7)
    values[(bits & 127) == 127] = np.nan
    return np.where(bits < 128, values, -values).astype(np.float32)


F8 = e4m3_table()


def expand(packed, scale, blocks=None):
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid global scale")
    if blocks is None:
        values = F8[packed] * np.float32(scale)
    else:
        if packed.ndim != 2 or packed.shape[1] % 8 or blocks.shape != (len(packed), packed.shape[1] // 8):
            raise ValueError("expected one E4M3 scale per 16 E2M1 elements")
        scales = F8[blocks] * np.float32(scale)
        if (scales < 0).any():
            raise ValueError("negative block scale")
        values = np.empty((len(packed), packed.shape[1]*2), np.float32)
        values[:, 0::2] = F4[packed & 15]
        values[:, 1::2] = F4[packed >> 4]
        values.reshape(*blocks.shape, 16)[:] *= scales[..., None]
    if not np.isfinite(values).all():
        raise ValueError("nonfinite weight")
    return bf16_bits(values)


class MixedWeights:
    def __init__(self, root):
        self.path = root / "model.safetensors"
        if file_sha256(self.path) != DIGEST:
            raise ValueError("publisher weight digest mismatch")
        self.verified = {self.path.name: DIGEST}
        with self.path.open("rb") as stream:
            size, = struct.unpack("<Q", stream.read(8))
            self.header = json.loads(stream.read(size))
            self.base = 8 + size
        groups = json.loads((root / "config.json").read_text())["quantization_config"]["config_groups"]
        self.bits = {name: g["weights"]["num_bits"] for g in groups.values() for name in g["targets"]}

    def array(self, name, dtype, shape):
        spec = self.header[name]
        if spec["dtype"] != dtype or list(shape) != spec["shape"]:
            raise ValueError(f"unexpected tensor {name}")
        storage = {"BF16": "<u2", "U8": "u1", "F8_E4M3": "u1", "F32": "<f4"}[dtype]
        return np.memmap(self.path, dtype=storage, mode="r", shape=tuple(shape),
                         offset=self.base + spec["data_offsets"][0])

    def tensor(self, name, shape):
        base = name.removesuffix(".weight")
        bits = self.bits.get(base)
        if bits is None:
            return self.array(name, "BF16", shape)
        rows, width = shape
        if bits == 4:
            packed = self.array(name, "U8", (rows, width//2))
            blocks = self.array(base+".weight_scale", "F8_E4M3", (rows, width//16))
            scale = self.array(base+".weight_scale_2", "F32", ()).item()
        elif bits == 8:
            packed = self.array(name, "F8_E4M3", shape)
            blocks = None
            scale = self.array(base+".weight_scale", "F32", ()).item()
        else:
            raise ValueError("unsupported ModelOpt format")
        result = np.empty(shape, np.uint16)
        for i in range(0, rows, 128):
            result[i:i+128] = expand(packed[i:i+128], scale, None if blocks is None else blocks[i:i+128])
        return result

METADATA = {
    "config.json": "3ee129cde6d52b14ac8c2f6b24604cefa72b5d2d3932ffdf1bc59797e214d194",
    "decision.json": "8bc641b0cb55b7417fe3837bb5ac9d66b017bd8b58241c5bbcd7e8b0165a9bdc",
}
