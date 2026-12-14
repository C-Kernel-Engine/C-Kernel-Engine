"""Matched text-conditioning experiments on the generated DROID action subgraph."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from tests.test_v8_cosmos_generator_block import bits
from tests.test_v8_cosmos_native_timestep import load_timestep_weights
from tests.test_v8_cosmos_und_prefix import released_weights
from version.v8.scripts.build_cosmos_native_timestep_v8 import timestep_artifact
from version.v8.scripts.build_cosmos_und_prefix_v8 import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

POSITIVE = (
    "Pick up the blue block with the gripper.",
    "Close the gripper before lifting the blue block.",
)
NEGATIVE = (
    "The video is blurry and out of focus.",
    "The block moves before the gripper touches it.",
)
CASES = {"control": (0, 0), "positive": (1, 0), "negative": (0, 1), "both": (1, 1)}


def encode(tokenizer, prompts):
    sequences = [
        [
            tokenizer.token_to_id("<s>"),
            *tokenizer.encode(text, add_special_tokens=False).ids,
            tokenizer.token_to_id("<|im_end|>"),
            tokenizer.token_to_id("<|vision_start|>"),
        ]
        for text in prompts
    ]
    if len({len(s) for s in sequences}) != 1 or sequences[0] == sequences[1]:
        raise ValueError("need distinct prompts of equal token length")
    return sequences


def compare(call, runs):
    if runs < 1:
        raise ValueError("positive run count required")
    samples = {key: [] for key in CASES}
    outputs = {}
    for trial in range(runs):
        for key in CASES if trial % 2 == 0 else reversed(CASES):
            output, duration = call(*CASES[key])
            if not np.isfinite(output).all():
                raise ValueError("nonfinite action")
            if key in outputs:
                np.testing.assert_array_equal(output, outputs[key])
            outputs[key] = output.copy()
            samples[key].append(duration)
    result = {}
    for key, output in outputs.items():
        delta = output.astype(np.float64) - outputs["control"]
        result[key] = dict(
            seconds=samples[key],
            median_s=float(np.median(samples[key])),
            rms_change=float(np.sqrt(np.mean(delta**2))),
            max_abs_change=float(np.max(np.abs(delta))),
            sha256=hashlib.sha256(output.tobytes()).hexdigest(),
        )
    return result


def experiment(directory, folder, depth, runs, isa, pair=None):
    import torch
    from tokenizers import Tokenizer

    if not __debug__:
        raise RuntimeError("checkpoint verification requires Python assertions")
    tokenizer_file = directory / "tokenizer.json"
    if (
        hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()
        != "4dc692a99dca6d92a44e9529ffb53541eb79bb260eec7281bc51268c05d7311c"
    ):
        raise ValueError("unexpected DROID tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    positive, negative = POSITIVE, NEGATIVE
    if pair is not None:
        if not isinstance(pair, dict) or not all(
            isinstance(pair.get(k), str) and pair[k].strip() for k in ("positive", "negative")
        ):
            raise ValueError("expected a positive and negative text pair")
        positive = POSITIVE[0], pair["positive"]
        negative = NEGATIVE[0], pair["negative"]
    pos, neg = encode(tokenizer, positive), encode(tokenizer, negative)
    rows, steps = 8, 2
    graph, config, schema, times = build_circuit(
        depth,
        len(pos[0]),
        rows,
        steps,
        5.0,
        vocabulary=tokenizer.get_vocab_size(),
        native_unconditional=True,
        unconditional_prefix_rows=len(neg[0]),
    )
    weights = released_weights(torch, directory, depth, schema)
    raw = {name: bits(torch, tensor) for name, tensor in weights.items()}
    raw.update(timestep_artifact(times, 128, load_timestep_weights(directory)))
    raw["inv_freq"] = (
        1 / 100000000.0 ** (torch.arange(0, 128, 2).float() / 128)
    ).numpy()
    folder.mkdir(parents=True, exist_ok=True)
    run, arena, view, _ = compile_checked_weight_graph(
        folder,
        graph,
        {k: raw[k] for k in schema},
        schema,
        source_config=config,
        target_isa=isa,
        file_backed=True,
    )
    del weights, raw
    for scope, count in (("", len(pos[0])), ("unconditional.", len(neg[0]))):
        view(scope + "und.positions", np.int32)[:] = np.arange(count)[:, None]
        for i in range(count):
            view(scope + "und.ranges", np.int32)[i] = [0, i + 1, i + 1, i + 1]
        view(scope + "positions", np.int32)[:] = np.arange(count, count + rows)[:, None]
        view(scope + "ranges", np.int32)[:] = [
            0,
            count + rows,
            count + rows,
            count + rows,
        ]
    view("initial")[:] = np.random.default_rng(434).standard_normal(
        (rows, 64), dtype=np.float32
    )
    view("domains", np.int32)[:] = 0
    view("guidance_scale")[:] = 3.0

    def call(p, n):
        view("und.token_ids", np.int32)[:] = pos[p]
        view("unconditional.und.token_ids", np.int32)[:] = neg[n]
        start = perf_counter()
        status = run(arena, len(arena))
        duration = perf_counter() - start
        if status != 0:
            raise RuntimeError(f"native status {status}")
        print(p, n, duration, flush=True)
        return view("step_1_next_latent"), duration

    result = compare(call, runs)
    if any(result[key]["rms_change"] == 0 for key in ("positive", "negative", "both")):
        raise ValueError("conditioning failed to change actions")
    return dict(
        positive=positive,
        negative=negative,
        positive_ids=pos,
        negative_ids=neg,
        layers=depth,
        steps=steps,
        rows=rows,
        seed=434,
        guidance=3.0,
        isa=isa,
        scope="Text to synthetic action latents, no camera or task success measurement",
        results=result,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--depth", type=int, choices=[1, 28], default=28)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--isa", default="portable")
    parser.add_argument("--pair", type=Path, help="JSON containing positive and negative strings")
    args = parser.parse_args()
    pair = json.loads(args.pair.read_text()) if args.pair else None
    report = experiment(args.weights, args.output, args.depth, args.runs, args.isa, pair)
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
