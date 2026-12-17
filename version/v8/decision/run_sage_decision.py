"""Run the generated Sage-Decision 0.8B candidate head on prepared BF16 inputs."""

import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from version.v8.decision.build_packed_option_readout import option_readout_graph

CHECKPOINTS = json.loads(Path(__file__).with_name("sage_checkpoints.json").read_text())
GEOMETRY = {"0.8B": (1024, 24), "2B": (2048, 24), "4B": (2560, 32), "9B": (4096, 32)}


REPO = "internlm/Sage-Decision-1.5-0.8B"
REVISION = "b4a3e6d39d7f358b1f589fad653d6f7b3d0f07a5"


def readout(
    folder, hidden, weights, positions, counts, *, temperature=None, packed=None
):
    from version.v8.scripts.compile_checked_bundle_v8 import (
        compile_checked_weight_graph,
    )

    hidden, weights = memoryview(hidden), memoryview(weights)
    if any(
        t.ndim != 2 or t.format != "H" or not t.c_contiguous for t in (hidden, weights)
    ):
        raise ValueError("expected contiguous BF16 bit matrices")
    rows, width = hidden.shape
    labels = weights.shape[0]
    q = len(positions)
    if (
        weights.shape != (labels, width)
        or not 2 <= rows <= 32768
        or not 1 <= width <= 4096
        or not 1 <= labels <= 1203
        or not q
        or len(counts) != q
        or any(type(n) is not int or not 1 <= n <= labels for n in counts)
        or any(type(i) is not int or not 0 <= i < rows - 1 for i in positions)
        or sorted(set(positions)) != positions
    ):
        raise ValueError("invalid Sage candidate or marker contract")
    graph = option_readout_graph(rows, q, width, labels)
    for key, shape in (
        ("logits", [q, labels]),
        ("counts", [q]),
        ("probs", [q, labels]),
    ):
        graph["activation_buffers"][key] = {"shape": shape}
        graph["activation_bindings"][key] = key
    block = graph["block_types"]["block"]
    block["footer"] = [
        {
            "id": "cast",
            "op": "cast_bf16_f32_checked",
            "kernel": "cast_bf16_f32_checked",
            "returns_status": True,
            "graph_slots": {
                "inputs": {"input": "scores"},
                "outputs": {"output": "logits"},
            },
            "params": {"N": q * labels, "call_constants": {"count": q * labels}},
        },
        {
            "id": "normalize",
            "op": "prefix_softmax_rows_checked",
            "kernel": "prefix_softmax_rows_checked_f32",
            "returns_status": True,
            "graph_slots": {
                "inputs": {"logits": "logits", "counts": "external:counts"},
                "outputs": {"output": "probs"},
            },
            "params": {
                "R": q,
                "C": labels,
                "call_constants": {
                    "logits_elements": q * labels,
                    "count_elements": q,
                    "output_elements": q * labels,
                    "rows": q,
                    "columns": labels,
                },
            },
        },
    ]
    if temperature is not None:
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("invalid calibration temperature")
        graph["activation_buffers"]["temperatures"] = {"shape": [q]}
        graph["activation_bindings"]["temperatures"] = "temperatures"
        op = block["footer"][-1]
        op["op"] = "calibrated_prefix_softmax_rows_checked"
        op["kernel"] = op["op"] + "_f32"
        op["graph_slots"]["inputs"]["temperatures"] = "external:temperatures"
        op["params"]["call_constants"]["temperature_elements"] = q
    config = {
        "num_layers": 1,
        "embed_dim": width,
        "num_heads": 1,
        "num_kv_heads": 1,
        "head_dim": width,
        "intermediate_size": width,
        "context_length": rows,
        "max_seq_len": rows,
        "activation_buffer_dtypes": {
            "hidden": "bf16",
            "selected": "bf16",
            "answer_rows": "i32",
            "scores": "bf16",
            "counts": "i32",
        },
    }
    precision = "BF16"
    if packed is not None:
        from version.v8.scripts.packed_draft_projection_v8 import packed_draft_ops

        precision, weights = packed

        def buffer(name, shape, dtype="bf16"):
            graph["activation_buffers"][name] = {"shape": shape}
            graph["activation_bindings"][name] = name
            config["activation_buffer_dtypes"][name] = dtype
            return name

        block["body"]["ops"][1:] = packed_draft_ops(
            q, width, labels, precision, "selected", "option.weight", "scores", buffer
        )
    invoke, arena, view, _lib = compile_checked_weight_graph(
        folder,
        graph,
        {"option.weight": weights},
        {"option.weight": ([labels, width], precision)},
        source_config=config,
        preserve_activations=["logits"],
    )
    view("hidden", "uint16")[:] = hidden
    view("answer_rows", "int32")[:] = positions
    view("counts", "int32")[:] = counts
    if temperature is not None:
        view("temperatures")[:] = temperature
    if invoke(arena, len(arena)):
        raise RuntimeError("generated Sage readout failed")
    return view("logits").copy(), view("probs").copy()


def load_inputs(directory):
    """Validate the pinned readout dimensions and bytes before compiling."""
    if sys.byteorder != "little":
        raise ValueError("Sage packets require a little-endian host")
    with (directory / "readout.json").open("rb") as stream:
        raw = stream.read(1_048_577)
    if len(raw) > 1_048_576:
        raise ValueError("oversized Sage metadata")
    data = json.loads(raw)
    if (
        not isinstance(data, dict)
        or data.get("model") != REPO
        or data.get("revision") != REVISION
        or data.get("format") != "sage-bf16-v1"
    ):
        raise ValueError("unexpected Sage readout identity")
    rows, labels = data["rows"], data["labels"]
    if (
        type(rows) is not int
        or not 2 <= rows <= 32768
        or type(labels) is not int
        or not 1 <= labels <= 1203
        or not isinstance(data["positions"], list)
        or not isinstance(data["counts"], list)
    ):
        raise ValueError("invalid Sage packet dimensions")

    def matrix(name, n):
        size = n * 1024 * 2
        with (directory / name).open("rb") as stream:
            blob = stream.read(size + 1)
        if (
            len(blob) != size
            or hashlib.sha256(blob).hexdigest() != data["sha256"][name]
        ):
            raise ValueError(f"invalid Sage tensor: {name}")
        return memoryview(blob).cast("H", (n, 1024))

    return (
        matrix("hidden.bf16", rows),
        matrix("weights.bf16", labels),
        data["positions"],
        data["counts"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "packets",
        type=Path,
        nargs="+",
        help="directories with readout.json and BF16 tensors",
    )
    args = parser.parse_args()
    for packet in args.packets:
        try:
            hidden, weights, positions, counts = load_inputs(packet)
            with tempfile.TemporaryDirectory() as folder:
                scores, probs = readout(
                    Path(folder), hidden, weights, positions, counts
                )
            fields = [
                {
                    "position": pos,
                    "logits": scores[i, :n].tolist(),
                    "probabilities": probs[i, :n].tolist(),
                }
                for i, (pos, n) in enumerate(zip(positions, counts, strict=True))
            ]
            print(
                json.dumps(
                    {
                        "model": REPO,
                        "revision": REVISION,
                        "fields": fields,
                        "calibrated": False,
                    },
                    allow_nan=False,
                ),
                flush=True,
            )
        except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
            parser.exit(1, f"{packet}: {exc}\n")


if __name__ == "__main__":
    main()
