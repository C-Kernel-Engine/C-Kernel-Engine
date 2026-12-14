"""Fetch only the contiguous BF16 action projection tensors from the pinned shard."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from version.v8.scripts.build_alpamayo2_edge_v8 import build_circuit
from version.v8.scripts.capture_cosmos_edge_weights_v8 import fetch_span

REVISION = "b92b6aa326bd3e2235db28f248ad5a30b5890e64"
URL = f"https://huggingface.co/nvidia/Alpamayo2-Edge/resolve/{REVISION}/00001.safetensors"


def capture(output):
    size, = struct.unpack("<Q", fetch_span(URL, 0, 8))
    if not 0 < size <= 1 << 20:
        raise ValueError("unexpected safetensors header length")
    base = size + 8
    header = json.loads(fetch_span(URL, 8, base))
    spans = {}
    end = 0
    schema = build_circuit()[2]
    for name, (shape, _) in sorted(schema.items()):
        desc = header.get(name, {})
        start = end
        end += 2 * int(np.prod(shape))
        if (desc.get("dtype") != "BF16" or desc.get("shape") != shape
                or desc.get("data_offsets") != [start, end]):
            raise ValueError(f"unexpected pinned checkpoint layout for {name}")
        spans[name] = (start, end, shape)
    data = fetch_span(URL, base, base + end)
    if hashlib.sha256(data).hexdigest() != "8c087ea9d14d5dbd75de4da9eb07596517ccb139a7e5bdb92aeff2209051bb60":
        raise ValueError("projection checksum mismatch")
    tensors = {name: np.frombuffer(data[a:b], dtype="<u2").reshape(shape)
               for name, (a, b, shape) in spans.items()}
    for name, (_, dtype) in schema.items():
        if dtype == "F32":
            tensors[name] = (tensors[name].astype(np.uint32) << 16).view(np.float32)
    with output.open("xb") as destination:
        np.savez(destination, **tensors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    capture(parser.parse_args().output)
