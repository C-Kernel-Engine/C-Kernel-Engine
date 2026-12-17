"""Sage-Decision 1.5 0.8B publisher backbone with a generated CKE candidate readout."""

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

REPO = "internlm/Sage-Decision-1.5-0.8B"
REVISION = "b4a3e6d39d7f358b1f589fad653d6f7b3d0f07a5"
HASHES = {
    "chat_template.jinja": "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
    "config.json": "db02e813706061667dd9a68b11dbbd2baa0acac165b3637ba62e76683dfad521",
    "inference.py": "c8cf07d4e8532a6a3e40becd48189dace70980b67f51248fce304118fd1961b3",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "model-language-0001-save_rank0.safetensors": "3028ea7e8073dcee511b4b8a269768217721089bca7f613dd43c6c7ce0f5436a",
    "model-projector-0001-save_rank0.safetensors": "52e764804f04eaa35576d21e9b815567314402b86371d54a5bfb27b43e710d8f",
    "model-vision-0001-save_rank0.safetensors": "bf8e03e3be40018e51037b46bb8ebe0471e2aceb394ad988632cce2c87d2e177",
    "model.safetensors.index.json": "f71a08fca77f74382c1b358bbf958bdbc9f82008c1bd7e9a842fc412eeec3ba9",
    "preprocessor_config.json": "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516",
    "tokenizer.json": "43d60aa08045cab4d8165c8d104ea2badefa956be2750be0dcb0daa86dc9786e",
    "tokenizer_config.json": "5ce7343f1e37a556bd0839385c2a1447292a77bb11229d7d17fd1dc26ffa5d5c",
    "video_preprocessor_config.json": "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
}


def publisher(folder):
    for name, expected in HASHES.items():
        with (folder / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"unexpected checkpoint file: {name}")
    cfg = json.loads((folder / "config.json").read_text())
    policy = cfg["sage_decision_attention"]
    kinds = cfg["text_config"]["layer_types"]
    if (
        policy["mode"] != "noncausal_full_attention"
        or kinds.count("full_attention") != 6
        or kinds.count("linear_attention") != 18
    ):
        raise ValueError("Sage hybrid attention policy mismatch")
    # Load the reviewed publisher harness only from the pinned source bytes.
    source = (folder / "inference.py").read_bytes()
    if hashlib.sha256(source).hexdigest() != HASHES["inference.py"]:
        raise ValueError("publisher source mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "inference.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("sage_15_reference", path)
        api = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = api
        spec.loader.exec_module(api)
    return api


def readout(folder, hidden, weights, positions, counts):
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
    invoke, arena, view, _lib = compile_checked_weight_graph(
        folder,
        graph,
        {"option.weight": weights},
        {"option.weight": ([labels, width], "BF16")},
        source_config=config,
        preserve_activations=["logits"],
    )
    view("hidden", np.uint16)[:] = hidden
    view("answer_rows", np.int32)[:] = positions
    view("counts", np.int32)[:] = counts
    if invoke(arena, len(arena)):
        raise RuntimeError("generated Sage readout failed")
    return view("logits").copy(), view("probs").copy()


def predict(api, engine, request, folder, verify):
    import torch

    backend = engine.backend
    if (
        backend.attention_mode != "noncausal_full_attention"
        or backend.noncausal_layers != 6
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
        model=REPO,
        revision=REVISION,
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
