"""Replay a Lightning BF16 MTP prefix with supplied target states or a seeded synthetic fixture."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tests.lightning_decode import compile_draft, load_weights
from version.v8.scripts.lightning_mtp_v8 import build_mtp
from version.v8.scripts.strict_json_v8 import load_unique_json


def reference(c, weights, ids, hidden):
    """Independent PyTorch math for the checked providers' precision boundaries."""
    w = {
        key: torch.from_numpy(value).view(torch.bfloat16)
        if value.dtype == np.uint16
        else torch.from_numpy(value)
        for key, value in weights.items()
    }
    a, m = "mtp.layers.0.", "mtp.layers.1."
    h, d, heads, kv = (
        c[k] for k in ("hidden_size", "head_dim", "num_attention_heads", "num_key_value_heads")
    )

    def norm(x, key):
        return torch.nn.functional.rms_norm(x, (h,), w[key], c["layer_norm_epsilon"])

    def project(x, key):
        return torch.cat([(x.double() @ part.double().T).float() for part in w[key].split(4096)], dim=1)

    embedding = w["backbone.embeddings.weight"][ids].float()
    joined = torch.cat([norm(embedding, a + "enorm.weight"), norm(hidden, a + "hnorm.weight")], dim=1)
    fused = project(joined, a + "eh_proj.weight")
    x = norm(fused, a + "norm.weight")
    q, k, v = [
        project(x, a + "mixer." + key + "_proj.weight").reshape(len(ids), -1, d).transpose(0, 1)
        for key in "qkv"
    ]
    context = (
        torch.nn.functional.scaled_dot_product_attention(
            q,
            k.repeat_interleave(heads // kv, dim=0),
            v.repeat_interleave(heads // kv, dim=0),
            is_causal=True,
        )
        .transpose(0, 1)
        .reshape(len(ids), -1)
    )
    residual = fused + project(context, a + "mixer.o_proj.weight")
    x = norm(residual, m + "norm.weight")
    scores = (x @ w[m + "mixer.gate.weight"].T).sigmoid()
    ranked = scores + w[m + "mixer.gate.e_score_correction_bias"]
    indices = ranked.argsort(dim=1, descending=True, stable=True)[:, : c["num_experts_per_tok"]]
    chosen = scores.gather(1, indices)
    routes = chosen / chosen.sum(dim=1, keepdim=True) * c["routed_scaling_factor"]
    routed = torch.zeros_like(x)
    for row, experts in enumerate(indices):
        for j, expert in enumerate(experts):
            y = (w["expert_up"][expert].double() @ x[row].double()).float().relu().square()
            routed[row] += routes[row, j] * (w["expert_down"][expert].double() @ y.double()).float()
    up = project(x, m + "mixer.shared_experts.up_proj.weight")
    shared = project(up.relu().square(), m + "mixer.shared_experts.down_proj.weight")
    out = norm(residual + (routed + shared), m + "final_layernorm.weight")
    logits = project(out, "lm_head.weight")
    return {
        "fused": fused,
        "context": context,
        "attn_residual": residual,
        "indices": indices,
        "route_weights": routes,
        "routed": routed,
        "shared": shared,
        "draft_hidden": out,
        "draft_logits": logits,
    }


def replay(folder, c, weights, ids, hidden, *, repeats=0, source="fixture", target_logits=None):
    propose, view = compile_draft(folder, c, len(ids), weights)
    proposal = propose(ids, hidden.numpy())
    seconds = []
    for _ in range(repeats):
        start = perf_counter()
        repeated = propose(ids, hidden.numpy())
        seconds.append(perf_counter() - start)
        if repeated != proposal:
            raise AssertionError("proposal changed on identical input")
    expected = reference(c, weights, ids, hidden)
    errors = {}
    for key, ref in expected.items():
        actual = torch.from_numpy(view(key, np.int32 if key == "indices" else np.float32))
        errors[key] = float((actual - ref).abs().max())
    report = {
        "ids": ids,
        "max_abs": errors,
        "proposal": proposal,
        "expected": int(expected["draft_logits"][-1].argmax()),
    }
    report["hidden_source"] = source
    if seconds:
        report["draft_seconds"] = seconds
        report["median_draft_seconds"] = float(np.median(seconds))
    for key, ref in expected.items():
        actual = torch.from_numpy(view(key, np.int32 if key == "indices" else np.float32))
        if key == "indices":
            torch.testing.assert_close(actual.long(), ref, atol=0, rtol=0)
        else:
            torch.testing.assert_close(actual, ref, atol=2e-4, rtol=1e-4)
    draft_ids = view("draft_logits").argmax(axis=1)
    if proposal != report["expected"] or not np.array_equal(
        draft_ids, expected["draft_logits"].argmax(dim=1).numpy()
    ):
        raise AssertionError("generated token disagrees with PyTorch")
    if target_logits is not None:
        if (
            target_logits.shape != (len(ids), c["vocab_size"])
            or target_logits.dtype != np.float32
            or not np.isfinite(target_logits).all()
        ):
            raise ValueError("expected a finite target verification row for every draft")
        # Earlier positions follow the supplied prompt, so score each prefix independently.
        targets = target_logits.argmax(axis=1)
        report["prefix_checks"] = [
            {"proposal": int(draft), "target_id": int(target), "accepted": bool(draft == target)}
            for draft, target in zip(draft_ids, targets)
        ]
    (folder / "replay.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target", type=Path, help="target.npz from tests.capture_lightning_mtp")
    parser.add_argument("--repeats", type=int, default=0, help="Time warm draft calls only")
    parser.add_argument(
        "--fp32-dense",
        action="store_true",
        help="Widen dense BF16 projections to benchmark the FP32 provider",
    )
    args = parser.parse_args()
    if args.repeats < 0:
        parser.error("--repeats must be nonnegative")
    torch.set_num_threads(4)
    config = load_unique_json(args.checkpoint / "config.json")
    target_logits = None
    if args.target:
        with np.load(args.target, allow_pickle=False) as data:
            ids = data["ids"].tolist()
            states = torch.from_numpy(data["hidden"])
            target_logits = data["target_logits"]
    else:
        ids = [1, 42, 713]
        states = torch.randn(
            (len(ids), config["hidden_size"]), generator=torch.Generator().manual_seed(1636)
        )
    _, _, schema = build_mtp(config, len(ids), packed=not args.fp32_dense)
    args.output.mkdir(parents=True, exist_ok=False)
    replay(
        args.output,
        config,
        load_weights(args.checkpoint, schema),
        ids,
        states,
        repeats=args.repeats,
        source=str(args.target or "synthetic"),
        target_logits=target_logits,
    )
