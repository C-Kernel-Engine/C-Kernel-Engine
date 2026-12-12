"""Run the released ZAYA BF16 native graph on a pinned publisher trajectory."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from tests.test_v8_zaya_decoder import run_decoder
from version.v8.scripts.build_zaya_decoder_v8 import build_decoder
from version.v8.scripts.xray_operation_bundle_v8 import sha256


def load_weights(checkpoint, schema):
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    shards = defaultdict(list)
    for key in schema:
        shards[index[key]].append(key)
    weights = {}
    for file, keys in shards.items():
        with safe_open(checkpoint / file, framework="pt", device="cpu") as source:
            for key in keys:
                value = source.get_tensor(key)
                weights[key] = value.view(torch.uint16).numpy() if value.dtype == torch.bfloat16 else value.numpy()
    return weights



def compare_trace(native, oracle, step):
    result = {"paired_tensors": 0, "exact_tensors": 0}
    unmatched = []
    for name, observed in native.items():
        ref_name = f"{name}_step_{step}"
        if ref_name not in oracle:
            unmatched.append(name)
            continue
        expected = oracle[ref_name]
        if (expected.shape != (1, *observed.shape) or expected.dtype != observed.dtype
                or not np.isfinite(expected).all() or not np.isfinite(observed).all()):
            raise ValueError(f"invalid or incompatible tensor capture {ref_name}")
        expected = expected[0]
        result["paired_tensors"] += 1
        changed = observed != expected
        if not changed.any():
            result["exact_tensors"] += 1
            continue
        if name.endswith("_expert_ids"):
            if "first_expert_switch" not in result:
                row, slot = (int(i) for i in np.argwhere(changed)[0])
                result["first_expert_switch"] = {
                    "tensor": name, "row": row, "slot": slot,
                    "native_id": int(observed[row, slot]), "expected_id": int(expected[row, slot]),
                }
        elif name.endswith("_output") and "first_layer_difference" not in result:
            result["first_layer_difference"] = {
                "tensor": name, "max_abs": float(np.max(np.abs(observed - expected))),
            }
    result["unpaired_tensors"] = unmatched
    return result


def bf16_ulp_distance(native, oracle):
    """Measure distance only on exact BF16 values widened to FP32."""
    coordinates = []
    for values in (native, oracle):
        if values.dtype != np.float32 or not np.isfinite(values).all():
            return None
        fp32_bits = values.view(np.uint32)
        if np.any(fp32_bits & 0xFFFF):
            return None
        bits = (fp32_bits >> 16).astype(np.int32)
        coordinates.append(np.where(bits < 0x8000, 0x8000 + bits, 0x10000 - bits))
    return int(np.max(np.abs(coordinates[0] - coordinates[1])))


def decoder_geometry(config):
    if (config["model_type"] != "zaya" or config["num_experts_per_tok"] != 1 or
            set(config["layer_types"]) != {"hybrid"} or not config["tie_word_embeddings"] or
            config["attention_bias"] or config["lm_head_bias"] or
            config["rope_parameters"]["hybrid"]["rope_theta"] != 5000000 or
            config["rope_parameters"]["hybrid"]["rope_type"] != "default"):
        raise ValueError("checkpoint does not match the supported replay graph")
    return dict(
        width=config["hidden_size"], layers=config["num_hidden_layers"], vocab=config["vocab_size"],
        heads=config["num_attention_heads"], kv_heads=config["num_key_value_heads"], head_dim=config["head_dim"],
        rotary_dim=int(config["head_dim"] * config["partial_rotary_factor"]), router_width=config["router_hidden_size"],
        experts=config["num_experts"], expert_inner=config["moe_intermediate_size"], epsilon=config["rms_norm_eps"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="Publisher reference.npz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3, choices=range(4))
    parser.add_argument("--packed", action="store_true", help="Explicitly select the experimental AVX-512 BF16 profile")
    parser.add_argument("--reference-arithmetic", action="store_true",
                        help="Select the optional staged router GELU and attention contracts with --packed")
    parser.add_argument("--trace-layers", action="store_true", help="Write and compare native layer checkpoints")
    parser.add_argument("--benchmark-repeats", type=int, default=0, choices=range(11),
                        help="Time repeated calls on each step’s compiled arena with its input history held fixed")
    args = parser.parse_args()
    if args.reference_arithmetic and not args.packed:
        parser.error("--reference-arithmetic requires --packed")
    torch.set_num_threads(1)
    config = json.loads((args.checkpoint / "config.json").read_text())
    geometry = decoder_geometry(config)
    geometry.update(packed=args.packed, reference_arithmetic=args.reference_arithmetic)
    with np.load(args.reference, allow_pickle=False) as fixture:
        ids, expected_ids, expected_logits = (fixture[key].copy() for key in ("prompt_ids", "expected_ids", "logits"))
        oracle_trace = {key: fixture[key].copy() for key in fixture.files
                        if args.trace_layers and key.startswith("layer_")}
    if (ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1] or expected_ids.ndim != 1
            or expected_logits.shape != (len(expected_ids), geometry["vocab"])
            or args.steps >= len(expected_ids)
            or any(x.dtype.kind not in "iu" or np.any(x < 0) or np.any(x >= geometry["vocab"])
                   for x in (ids, expected_ids))):
        raise ValueError("reference dimensions or token IDs do not cover the requested trajectory")
    if not np.isfinite(expected_logits).all() or not np.array_equal(expected_logits.argmax(axis=1), expected_ids):
        raise ValueError("publisher reference logits are nonfinite or inconsistent with their selected IDs")
    reference_sha256 = sha256(args.reference)
    _, _, schema = build_decoder(ids.shape[1], **geometry)
    weights = load_weights(args.checkpoint, schema)
    args.output.mkdir(parents=True)
    cache, reports = None, []
    for step in range(args.steps + 1):
        current = ids[0] if step == 0 else expected_ids[step - 1:step]
        timings = {}
        trace = {} if args.trace_layers else None
        native, cache = run_decoder(args.output / f"step_{step}", torch, current.astype(np.int32),
                                    geometry, weights, history=cache, file_backed=True, timings=timings, trace=trace,
                                    repeats=args.benchmark_repeats)
        logits = native.numpy()[0]
        if not np.isfinite(logits).all():
            raise RuntimeError(f"native step {step} returned nonfinite logits")
        ref = expected_logits[step]
        error = np.abs(logits - ref)
        limit = 0.02 + 0.02 * np.abs(ref)
        report = {
            "step": step, "input_ids": current.tolist(), "packed": args.packed,
            "reference_arithmetic": args.reference_arithmetic,
            "native_argmax": int(logits.argmax()),
            "expected_argmax": int(expected_ids[step]), "max_abs": float(error.max()),
            "rmse": float(np.sqrt(np.mean(error ** 2))), "over_bound": int(np.count_nonzero(error > limit)),
            "different_logits": int(np.count_nonzero(error)), "bf16_max_ulp": bf16_ulp_distance(logits, ref),
            "logit_atol": 0.02, "logit_rtol": 0.02, **timings,
        }
        if ref.size >= 2:
            largest_two = np.partition(ref, -2)[-2:]
            report["oracle_top_two_margin"] = float(largest_two.max() - largest_two.min())
        report["reference_sha256"] = reference_sha256
        report["runtime_sha256"] = sha256(args.output / f"step_{step}" / "generated.so")
        if trace is not None:
            np.savez(args.output / f"layers_{step}.npz", **trace)
            report.update(compare_trace(trace, oracle_trace, step))
        reports.append(report)
        print(json.dumps(report), flush=True)
        np.save(args.output / f"logits_{step}.npy", logits)
        (args.output / "report.json").write_text(json.dumps(reports, indent=2) + "\n")
    return int(any(r["over_bound"] or r["native_argmax"] != r["expected_argmax"] for r in reports))


if __name__ == "__main__":
    raise SystemExit(main())
