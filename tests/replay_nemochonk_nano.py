"""Replay the 28 backbone routers and one MTP router from the pinned public preview."""

import argparse
import collections
import hashlib
import json
from pathlib import Path
import struct
import subprocess

import numpy as np

from tests.nemochonk_oracle import compare_router
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.nemochonk_nano_v8 import router
from version.v8.scripts.validate_generated_entry_v8 import validate_entry, memory_html

LOCK = json.loads((Path(__file__).parent / "fixtures/nemochonk_nano_router.json").read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def checkpoint(folder, download=False):
    def fetch(name, start, length):
        check(0 < length <= 8 * 1024**2, "unexpected checkpoint range")
        end = start + length - 1
        url = f"https://huggingface.co/{LOCK['repo']}/resolve/{LOCK['revision']}/{name}?range={start}-{end}"
        data = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "90",
                "--max-filesize",
                str(length),
                "--range",
                f"{start}-{end}",
                url,
            ]
        )
        check(len(data) == length, "unexpected response length")
        return data

    def read(name, remote=None, start=0, length=None):
        path = folder / name
        if path.is_file():
            data = path.read_bytes()
        elif download:
            data = (
                fetch(remote or name, start, length)
                if length
                else subprocess.check_output(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "3",
                        "--max-time",
                        "90",
                        "--max-filesize",
                        str(8 * 1024**2),
                        f"https://huggingface.co/{LOCK['repo']}/resolve/{LOCK['revision']}/{name}",
                    ]
                )
            )
        else:
            raise FileNotFoundError(f"{path} missing, provision the replay with --download")
        check(hashlib.sha256(data).hexdigest() == LOCK["sha256"][name], f"checkpoint hash mismatch: {name}")
        if not path.exists():
            path.write_bytes(data)
        return data

    params = json.loads(read("params.json"))
    index = json.loads(read("consolidated.safetensors.index.json"))
    tensors = {}
    total = 0
    for shard in sorted(set(index["weight_map"].values())):
        header = shard + ".json"
        length = (folder / header).stat().st_size if (folder / header).exists() else None
        if not length and download:
            length = struct.unpack("<Q", fetch(shard, 0, 8))[0]
        doc = json.loads(read(header, shard, 8, length))
        for key, row in doc.items():
            if key == "__metadata__":
                continue
            check(key not in tensors and index["weight_map"].get(key) == shard, f"unexpected tensor {key}")
            start, end = row["data_offsets"]
            check(
                end - start
                == int(np.prod(row["shape"], dtype=object)) * {"U8": 1, "BF16": 2, "F32": 4}[row["dtype"]],
                f"size mismatch: {key}",
            )
            tensors[key] = (row, shard, 8 + length + start, end - start)
            total += end - start
    check(
        tensors.keys() == index["weight_map"].keys() and total == index["metadata"]["total_size"],
        "incomplete checkpoint",
    )
    routing = {
        "num_experts": 512,
        "num_experts_per_tok": 10,
        "num_expert_groups": 1,
        "num_expert_groups_per_tok": 1,
        "routed_scale": 3.16,
        "router_bias_space": "score",
        "use_load_balancing_bias": True,
        "renorm_strategy": "NORMALIZED_SIGMOID",
    }
    check(
        params["dim"] == 3072 and all(params["moe"][k] == v for k, v in routing.items()),
        "checkpoint routing semantics differ from the circuit",
    )
    pattern = params["hybrid_layer_pattern"]
    prefixes = [f"layers.{i - 1}" for i, kind in enumerate(pattern) if kind == "E"] + ["mtp_layers.0"]
    check(
        len(prefixes) == 29
        and {k.removesuffix(".gate.weight") for k in tensors if k.endswith(".gate.weight")} == set(prefixes),
        "router inventory mismatch",
    )

    def weights(prefix):
        output = {}
        for role, dtype, shape in [("gate.weight", "BF16", [512, 3072]), ("router_biases", "F32", [512])]:
            key = f"{prefix}.{role}"
            row, f, a, n = tensors[key]
            check(row["shape"] == shape and row["dtype"] == dtype, key)
            data = read(key + ".bin", f, a, n)
            # Exact BF16 widening at the checkpoint boundary.
            x = (
                (np.frombuffer(data, "<u2").astype("<u4") << 16).view("<f4")
                if dtype == "BF16"
                else np.frombuffer(data, "<f4").copy()
            )
            output[role] = x.reshape(shape)
        return output

    return (
        prefixes,
        weights,
        dict(
            revision=LOCK["revision"],
            tensor_count=len(tensors),
            bytes=total,
            pattern=dict(collections.Counter(pattern)),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=True)
    prefixes, weights, metadata = checkpoint(folder, args.download)
    report = {"checkpoint": metadata, "scope": "post-normalization routing only", "cases": {}}
    for rows in (1, 8):
        out = folder / f"rows-{rows}"
        out.mkdir(exist_ok=True)
        graph, config, declarations = router(rows)
        runtime = compile_checked_weight_graph(
            out, graph, weights(prefixes[0]), declarations, source_config=config
        )
        validation = validate_entry(graph, out)
        (out / "verification.json").write_text(json.dumps(validation, indent=2) + "\n")
        (out / "verification.html").write_text(memory_html(validation))
        memory = json.loads((out / "layout.json").read_text())["memory"]
        for prefix in prefixes:
            current = weights(prefix)
            for item in memory["weights"]["entries"]:
                array = current[item["name"]]
                np.ndarray(array.shape, array.dtype, buffer=runtime[1], offset=item["abs_offset"])[:] = array
            report["cases"][f"{prefix}/{rows}"] = compare_router(runtime, current, rows)
    (folder / "router-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                checkpoint=metadata,
                cases=len(report["cases"]),
                matching_ids=sum(x["matching_ids"] for x in report["cases"].values()),
                max_abs={
                    k: max(x[k]["max_abs"] for x in report["cases"].values())
                    for k in ("logits", "route_weights")
                },
            )
        )
    )


if __name__ == "__main__":
    main()
