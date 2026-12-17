"""Sage-Decision 1.5 publisher backbone with a generated CKE candidate readout."""

import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from version.v8.decision.build_packed_option_readout import option_readout_graph

CHECKPOINTS = json.loads(Path(__file__).with_name("sage_checkpoints.json").read_text())
GEOMETRY = {"0.8B": (1024, 24), "2B": (2048, 24), "4B": (2560, 32), "9B": (4096, 32)}


def publisher(folder, *, frontend_only=False):
    config = folder / "config.json"
    digest = (
        hashlib.sha256(config.read_bytes()).hexdigest() if config.is_file() else None
    )
    size = next(
        (k for k, v in CHECKPOINTS.items() if v["hashes"]["config.json"] == digest),
        None,
    )
    if size is None:
        raise ValueError("unexpected checkpoint config")
    pin = CHECKPOINTS[size]
    for name, expected in pin["hashes"].items():
        with (folder / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"unexpected checkpoint file: {name}")
    cfg = json.loads((folder / "config.json").read_text())
    policy = cfg["sage_decision_attention"]
    kinds = cfg["text_config"]["layer_types"]
    if policy["mode"] != "noncausal_full_attention" or kinds != (
        ["linear_attention"] * 3 + ["full_attention"]
    ) * (GEOMETRY[size][1] // 4):
        raise ValueError("Sage hybrid attention policy mismatch")
    # Load the reviewed publisher harness only from the pinned source bytes.
    source = (folder / "inference.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != pin["hashes"]["inference.py"]:
        raise ValueError("publisher source mismatch")
    if frontend_only:
        # Use only the reviewed pure request compiler. The heavy imports and
        # model implementation are reserved for the independent oracle.
        source = (
            source.split(b"import torch", 1)[0]
            + b"MODEL_NAME ="
            + source.split(b"MODEL_NAME =", 1)[1].split(
                b"def validate_temperature(", 1
            )[0]
        )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "inference.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location(
            "sage_15_frontend" if frontend_only else "sage_15_reference", path
        )
        api = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = api
        spec.loader.exec_module(api)
    api.revision = pin["revision"]
    api.size = size
    return api


def readout(
    folder, hidden, weights, positions, counts, *, temperature=None, packed=None
):
    from version.v8.scripts.compile_checked_bundle_v8 import (
        compile_checked_weight_graph,
    )

    rows, width = hidden.shape
    labels = weights.shape[0]
    q = len(positions)
    if (
        weights.shape != (labels, width)
        or weights.dtype != np.uint16
        or hidden.dtype != np.uint16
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
        if not np.isfinite(temperature) or temperature <= 0:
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
    view("hidden", np.uint16)[:] = hidden
    view("answer_rows", np.int32)[:] = positions
    view("counts", np.int32)[:] = counts
    if temperature is not None:
        view("temperatures")[:] = temperature
    if invoke(arena, len(arena)):
        raise RuntimeError("generated Sage readout failed")
    return view("logits").copy(), view("probs").copy()


def predict(api, engine, request, folder, verify):
    import torch

    backend = engine.backend
    if (
        backend.attention_mode != "noncausal_full_attention"
        or backend.noncausal_layers != GEOMETRY[api.size][1] // 4
    ):
        raise ValueError("noncausal full attention required")
    row = api.validate_request(request, capacity=len(backend.symbols))
    compiled, batch, positions = backend.encode(row)
    if tuple(compiled.fields) != tuple(row["questions"]):
        raise ValueError("question order changed")
    expected_positions = [
        i - 1
        for i, token in enumerate(batch["input_ids"][0].tolist())
        if token == backend.marker_id
    ]
    if positions.tolist() != expected_positions or len(positions) != len(
        compiled.fields
    ):
        raise ValueError("invalid marker predecessor rows")
    counts = [len(compiled.symbols[key]) for key in compiled.fields]
    for key, n in zip(compiled.fields, counts, strict=True):
        if tuple(compiled.symbols[key]) != tuple(backend.symbols[:n]):
            raise ValueError("unexpected answer codebook order")
    ids = list(backend.code_ids[: max(counts)])
    with torch.inference_mode():
        hidden = backend.model.model(**batch, use_cache=False).last_hidden_state[0]
        weights = backend.model.get_output_embeddings().weight[ids]
        if hidden.dtype != torch.bfloat16 or weights.dtype != torch.bfloat16:
            raise ValueError("expected BF16")
        scores, probs = readout(
            folder,
            hidden.view(torch.uint16).numpy(),
            weights.view(torch.uint16).numpy(),
            positions.tolist(),
            counts,
        )
    answers = {}
    for i, key in enumerate(compiled.fields):
        question = row["questions"][key]
        options = api._options(question)
        answer = {
            "type": question["type"],
            "source": "local",
            "probabilities": dict(
                zip(
                    (k for k, _ in options), probs[i, : counts[i]].tolist(), strict=True
                )
            ),
        }
        if question["type"] == "score":
            answer["legend"] = dict(options)
        answers[key] = answer
    result = api.scale_result({"answers": answers}, engine.temperature)
    for answer in result["answers"].values():
        answer["decision"] = api.argmax(answer["probabilities"])
    result.update(
        model="internlm/" + api.MODEL_NAME,
        revision=api.revision,
        backend="publisher-bf16+cke-readout",
        input_tokens=len(hidden),
        positions=positions.tolist(),
        attention_mode=backend.attention_mode,
    )
    if verify:
        reference = backend.score(row)
        expected = engine._format_result(row, reference)["answers"]
        errors = []
        for i, key in enumerate(compiled.fields):
            oracle = reference[1][i, ids[: counts[i]]].float().tolist()
            np.testing.assert_array_equal(scores[i, : counts[i]], oracle)
            actual = result["answers"][key]
            if actual["decision"] != expected[key]["decision"]:
                raise ValueError(f"decision mismatch for {key}")
            for metric in ("confidence", "score", "noul"):
                if metric in expected[key]:
                    np.testing.assert_allclose(
                        actual[metric], expected[key][metric], atol=1e-6, rtol=1e-6
                    )
            for k, v in actual["probabilities"].items():
                errors.append(abs(v - expected[key]["probabilities"][k]))
        if max(errors) > 1e-6:
            raise ValueError("calibrated distribution mismatch")
        result["verification"] = {
            "exact_candidate_logits": True,
            "max_probability_error": max(errors),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("requests", type=Path, nargs="+")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    api = publisher(args.checkpoint)
    engine = api.DecisionEngine(checkpoint=args.checkpoint, device="cpu")
    for path in args.requests:
        with tempfile.TemporaryDirectory() as folder:
            result = predict(
                api, engine, json.loads(path.read_text()), Path(folder), args.verify
            )
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
