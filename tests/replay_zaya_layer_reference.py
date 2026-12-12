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
    parser.add_argument("--reference", type=Path, required=True, help="Publisher trace with the requested layer tensors")
    parser.add_argument("--native-trace", type=Path, help="Also replay with the preceding layer's native state")
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--step", type=int, default=0, choices=range(4))
    parser.add_argument("--prefix-cache", type=Path, help="Fixed publisher history for a cached layer replay")
    parser.add_argument("--packed", action="store_true", help="Replay with the packed BF16 circuit profile")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.step) != bool(args.prefix_cache):
        parser.error("cached steps require --prefix-cache; prefill uses an empty history")
    torch.set_num_threads(1)
    config = decoder_geometry(json.loads((args.checkpoint / "config.json").read_text()))
    layer_count = config.pop("layers")
    config.pop("vocab")
    width = config.pop("width")
    layer, step = args.layer, args.step
    config["packed"] = args.packed
    if layer < 0 or layer >= layer_count or (layer == 0 and args.native_trace is not None):
        parser.error("layer outside checkpoint or no preceding native state for layer zero")

    scope = f"layer_{layer}"
    prior_scope = f"layer_{layer - 1}"
    with np.load(args.reference, allow_pickle=False) as reference:
        prefix_rows = reference["prompt_ids"].shape[1] + step - 1 if step else 0
        if layer == 0:
            bits = (reference["layer0_continuation_bf16"][0, step - 1:step] if step
                    else reference["layer0_prefill_bf16"][0])
            hidden = torch.from_numpy(bits.copy()).view(torch.bfloat16).float()
            prior = None
        else:
            hidden = torch.from_numpy(reference[f"{prior_scope}_output_step_{step}"][0].copy())
            prior = torch.from_numpy(reference[f"{prior_scope}_router_state_step_{step}"][0].copy()).bfloat16()
        oracle = {key: reference[key].copy() for key in reference.files if key.startswith(scope + "_")}
    for field in ("output", "router_state"):
        if f"{scope}_{field}_step_{step}" not in oracle:
            raise ValueError(f"reference has no layer {layer} step {step} {field}")

    history = None
    if args.prefix_cache is not None:
        with np.load(args.prefix_cache, allow_pickle=False) as capture:
            history = {name: capture[name].copy() for name in (
                "key_rotary", "v_mixed", "qk_next_history", "v_next_history",
            )}
        kv_width = config["kv_heads"] * config["head_dim"]
        shapes = {"key_rotary": (prefix_rows, kv_width), "v_mixed": (prefix_rows, kv_width),
                  "qk_next_history": (2, config["heads"] * config["head_dim"] + kv_width),
                  "v_next_history": (1, kv_width // 2)}
        if not prefix_rows or any(history[key].shape != dims or history[key].dtype != np.uint16
                                  for key, dims in shapes.items()):
            raise ValueError("invalid BF16 prefix-cache buffer shape or dtype")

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
    report = {"layer": layer, "step": step, "packed": args.packed,
              "reference_sha256": sha256(args.reference), "cases": {}}
    if args.prefix_cache is not None:
        report["prefix_cache_sha256"] = sha256(args.prefix_cache)
    if args.native_trace is not None:
        report["native_trace_sha256"] = sha256(args.native_trace)
    for case, inputs, state in cases:
        results = run_layer(args.output / case, torch, config, weights, inputs, state, prefix=history)
        checkpoints = {
            scope + "_output": results["output"],
            scope + "_router_state": torch.from_numpy(results["router_state"]).view(torch.bfloat16).float().numpy(),
            scope + "_expert_ids": results["expert"],
        }
        np.savez(args.output / f"{case}.npz", **checkpoints)
        report["cases"][case] = compare_trace(checkpoints, oracle, step)
        report["cases"][case]["runtime_sha256"] = sha256(args.output / case / "generated.so")
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
