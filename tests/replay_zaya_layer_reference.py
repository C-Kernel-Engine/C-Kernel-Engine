"""Replay one generated ZAYA layer on captured publisher or connected inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from tests.replay_zaya_decoder_reference import compare_trace, decoder_geometry, load_weights
from tests.test_v8_zaya_decoder_layer import run_layer
from version.v8.scripts.build_zaya_decoder_layer_v8 import build_layer
from version.v8.scripts.xray_operation_bundle_v8 import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="Publisher trace with prefill tensors")
    parser.add_argument("--native-trace", type=Path, help="Also replay with the preceding layer's native state")
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = decoder_geometry(json.loads((args.checkpoint / "config.json").read_text()))
    layer_count = config.pop("layers")
    config.pop("vocab")
    width = config.pop("width")
    layer = args.layer
    if layer < 0 or layer >= layer_count or (layer == 0 and args.native_trace is not None):
        parser.error("layer outside checkpoint or no preceding native state for layer zero")

    scope = f"layer_{layer}"
    prior_scope = f"layer_{layer - 1}"
    with np.load(args.reference, allow_pickle=False) as reference:
        if layer == 0:
            hidden = torch.from_numpy(reference["layer0_prefill_bf16"][0].copy()).view(torch.bfloat16).float()
            prior = None
        else:
            hidden = torch.from_numpy(reference[prior_scope + "_output_step_0"][0].copy())
            prior = torch.from_numpy(reference[prior_scope + "_router_state_step_0"][0].copy()).bfloat16()
        oracle = {key: reference[key].copy() for key in reference.files if key.startswith(scope + "_")}
    for field in ("output", "router_state"):
        if f"{scope}_{field}_step_0" not in oracle:
            raise ValueError(f"reference has no layer {layer} prefill {field}")

    _, _, schema = build_layer(hidden.shape[0], width=width, use_prior_state=layer > 0, **config)
    prefix = f"model.layers.{layer}."
    payload = load_weights(args.checkpoint, {prefix + name: spec for name, spec in schema.items()})
    weights = {}
    for name, (_, dtype) in schema.items():
        view = torch.from_numpy(payload[prefix + name])
        weights[name] = view.view(torch.bfloat16) if dtype == "BF16" else view

    cases = [("publisher_inputs", hidden, prior)]
    if args.native_trace is not None:
        with np.load(args.native_trace, allow_pickle=False) as native:
            cases.append(("native_inputs", torch.from_numpy(native[prior_scope + "_output"].copy()),
                          torch.from_numpy(native[prior_scope + "_router_state"].copy()).bfloat16()))

    args.output.mkdir(parents=True)
    report = {"layer": layer, "reference_sha256": sha256(args.reference), "cases": {}}
    if args.native_trace is not None:
        report["native_trace_sha256"] = sha256(args.native_trace)
    for case, inputs, state in cases:
        results = run_layer(args.output / case, torch, config, weights, inputs, state)
        checkpoints = {
            scope + "_output": results["output"],
            scope + "_router_state": torch.from_numpy(results["router_state"]).view(torch.bfloat16).float().numpy(),
            scope + "_expert_ids": results["expert"],
        }
        np.savez(args.output / f"{case}.npz", **checkpoints)
        report["cases"][case] = compare_trace(checkpoints, oracle, 0)
        report["cases"][case]["runtime_sha256"] = sha256(args.output / case / "generated.so")
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
