"""Compare generated Sage candidate scores with the pinned publisher CPU model."""

import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from version.v8.decision.run_sage_decision import (
    CHECKPOINTS,
    GEOMETRY,
    REPO,
    REVISION,
    readout,
)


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


def export_inputs(directory, hidden, weights, positions, counts):
    directory.mkdir()
    data = {
        "model": REPO,
        "revision": REVISION,
        "format": "sage-bf16-v1",
        "rows": len(hidden),
        "labels": len(weights),
        "positions": positions,
        "counts": counts,
        "sha256": {},
    }
    for name, tensor in (("hidden.bf16", hidden), ("weights.bf16", weights)):
        blob = tensor.astype("<u2", copy=False).tobytes()
        (directory / name).write_bytes(blob)
        data["sha256"][name] = hashlib.sha256(blob).hexdigest()
    (directory / "readout.json").write_text(json.dumps(data, indent=2) + "\n")


def predict(api, engine, request, folder, verify, *, export=None):
    import torch

    if export is not None and api.size != "0.8B":
        raise ValueError("only 0.8B packets can be exported")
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
    if export is not None:
        export_inputs(
            export,
            hidden.view(torch.uint16).numpy(),
            weights.view(torch.uint16).numpy(),
            positions.tolist(),
            counts,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("requests", type=Path, nargs="+")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--export", type=Path, help="new folder for one CKE readout packet"
    )
    args = parser.parse_args()
    if args.export and (
        len(args.requests) != 1 or args.export.exists() or not args.verify
    ):
        parser.error("--export requires --verify, one request and a new directory")
    api = publisher(args.checkpoint)
    engine = api.DecisionEngine(checkpoint=args.checkpoint, device="cpu")
    for path in args.requests:
        with tempfile.TemporaryDirectory() as folder:
            result = predict(
                api,
                engine,
                json.loads(path.read_text()),
                Path(folder),
                args.verify,
                export=args.export,
            )
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
