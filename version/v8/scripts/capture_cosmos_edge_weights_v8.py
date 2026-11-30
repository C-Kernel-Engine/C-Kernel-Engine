"""Extract pinned public Cosmos DROID tensors without downloading unrelated weights."""

import argparse
import json
from pathlib import Path
import re
import struct
from urllib.request import Request, urlopen

import numpy as np

from version.v8.scripts.build_cosmos_generator_block_v8 import PUBLISHED


REVISION = "a74e848cdfd222ec1ff80bd82d4b07eeb3c78d14"
ROOT = f"https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID/resolve/{REVISION}/transformer"
TENSORS = {
    "action": {"action_modality_embed",
               "action_proj_in.fc.weight", "action_proj_in.bias.weight",
               "action_proj_out.fc.weight", "action_proj_out.bias.weight"},
    "layer-zero": {"layers.0." + name for name in PUBLISHED.values()},
}


def fetch_span(url, start, stop):
    """Get an exact half-open byte span or reject it."""
    last = stop - 1
    request = Request(
        f"{url}?cke_span={start}-{last}",
        headers={"Range": f"bytes={start}-{last}", "Accept-Encoding": "identity"},
    )
    with urlopen(request, timeout=60) as response:
        span = re.fullmatch(r"bytes (\d+)-(\d+)/\d+", response.headers.get("Content-Range", ""))
        if response.status != 206 or not span or tuple(map(int, span.groups())) != (start, last):
            raise ValueError("checkpoint server returned an unexpected byte span")
        data = response.read(stop - start + 1)
    if len(data) != stop - start:
        raise ValueError("checkpoint span has the wrong length")
    return data


def capture(component, output):
    names = TENSORS[component]
    tensors = {}
    for shard in (1, 2):
        url = f"{ROOT}/diffusion_pytorch_model-{shard:05d}-of-00002.safetensors"
        size, = struct.unpack("<Q", fetch_span(url, 0, 8))
        if not 0 < size < 1 << 20:
            raise ValueError("unexpected checkpoint header extent")
        header = json.loads(fetch_span(url, 8, size + 8))
        for name in sorted(names.intersection(header)):
            descriptor = header[name]
            start, stop = descriptor["data_offsets"]
            if name in tensors or descriptor["dtype"] != "BF16" or not 0 < stop - start <= 40 << 20:
                raise ValueError(f"unexpected tensor extent or storage for {name}")
            data = fetch_span(url, size + 8 + start, size + 8 + stop)
            tensors[name] = np.frombuffer(data, dtype="<u2").reshape(descriptor["shape"])
    if tensors.keys() != names:
        raise ValueError("checkpoint is missing requested tensors")
    with output.open("xb") as destination:
        np.savez(destination, **tensors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=TENSORS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    capture(args.component, args.output)


if __name__ == "__main__":
    main()
