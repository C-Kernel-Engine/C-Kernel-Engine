"""Sweep the released ZAYA prefill attention arithmetic on identical operands."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import transformers
from safetensors import safe_open
from transformers.models.zaya import modeling_zaya as zaya
from transformers.models.zaya.configuration_zaya import ZayaConfig

from version.v8.scripts.xray_operation_bundle_v8 import sha256


def bf16(values):
    fp32 = np.ascontiguousarray(values, dtype=np.float32)
    return torch.from_numpy(fp32).bfloat16().float().numpy()


def sum_vector_lanes(values):
    """Replay the pinned CPU oracle's sixteen-lane FP32 sum and short tail."""
    count = values.shape[-1]
    if count < 16:
        return np.cumsum(values, dtype=np.float32, axis=-1)[..., -1:]
    lanes = np.zeros(values.shape[:-1] + (16,), dtype=np.float32)
    for index in range(count):
        lanes[..., index % 16] += values[..., index]
    for stride in (8, 4, 2, 1):
        lanes[..., :stride] += lanes[..., stride:2 * stride]
    return lanes[..., :1]


def compare_attention(packet):
    query, key, value, reference_prob, reference_context = packet
    rows, width = query.shape[1:]
    groups = query.shape[0] // key.shape[0]
    keys = key.astype(np.float64).repeat(groups, axis=0)
    dots = np.matmul(query.astype(np.float64), keys.transpose(0, 2, 1))
    scores = bf16(bf16(dots) * np.float32(width ** -0.5))
    mask = np.triu(np.ones((rows, rows), dtype=bool), k=1)
    scores = np.where(mask, -np.inf, scores)
    exponentials = np.exp(scores.astype(np.float64) - scores.max(axis=-1, keepdims=True)).astype(np.float32)
    fp64_sum = exponentials.sum(axis=-1, keepdims=True, dtype=np.float64)
    fp32_sum = np.cumsum(exponentials, dtype=np.float32, axis=-1)[..., -1:]
    lane_sum = sum_vector_lanes(exponentials)
    probability_variants = {
        "publisher_probabilities": reference_prob,
        "fp64_sum": bf16(exponentials / fp64_sum),
        "fp32_sequential": bf16(exponentials / fp32_sum),
        "fp32_lanes_reciprocal": bf16(exponentials * (np.float32(1) / lane_sum)),
    }
    values = value.repeat(groups, axis=0)
    results = {}
    for name, probabilities in probability_variants.items():
        products = probabilities[..., None] * values[:, None, :, :]
        context = np.zeros_like(reference_context)
        for index in range(0, rows - 1, 2):
            context += products[:, :, index + 1, :]
            context += products[:, :, index, :]
        if rows % 2:
            context += products[:, :, -1, :]
        results[name] = {
            "probability_mismatches": int(np.count_nonzero(probabilities != reference_prob)),
            "context_mismatches": int(np.count_nonzero(bf16(context) != reference_context)),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config = ZayaConfig.from_pretrained(args.checkpoint, local_files_only=True)
    config._attn_implementation = "eager"
    checkpoint_index = args.checkpoint / "model.safetensors.index.json"
    index = json.loads(checkpoint_index.read_text())["weight_map"]
    packet = []

    eager = zaya.eager_attention_forward

    def capture(module, query, key, value, *args, **kwargs):
        context, scores = eager(module, query, key, value, *args, **kwargs)
        packet[:] = [query[0].float().numpy(), key[0].float().numpy(), value[0].float().numpy(),
                     scores[0].float().numpy(), context[0].float().numpy().transpose(1, 0, 2)]
        return context, scores

    with np.load(args.reference, allow_pickle=False) as reference, torch.inference_mode():
        first = torch.from_numpy(reference["layer0_prefill_bf16"].copy()).view(torch.bfloat16)
        rows = first.shape[1]
        mask = torch.full((1, 1, rows, rows), -torch.inf, dtype=torch.bfloat16).triu(1)
        rope = zaya.ZayaRotaryEmbedding(config)
        position = rope(first, torch.arange(rows)[None], layer_type="hybrid")
        reports = []
        zaya.eager_attention_forward = capture
        try:
            for layer in range(config.num_hidden_layers):
                scope = f"model.layers.{layer}."
                attention = zaya.ZayaAttention(config, layer_idx=layer).bfloat16().eval()
                norm = zaya.ZayaRMSNorm(config.hidden_size, eps=config.rms_norm_eps).bfloat16().eval()
                attention_keys = {key: scope + "self_attn." + key for key in attention.state_dict()}
                norm_key = scope + "input_layernorm.weight"
                with safe_open(args.checkpoint / index[norm_key], framework="pt", device="cpu") as shard:
                    norm.load_state_dict({"weight": shard.get_tensor(norm_key)})
                    attention.load_state_dict({key: shard.get_tensor(name) for key, name in attention_keys.items()})
                hidden = (torch.from_numpy(reference[f"layer_{layer - 1}_output_step_0"].copy()).bfloat16()
                          if layer else first)
                attention(norm(hidden), {"causal": mask}, position_embeddings=position)
                reports.append({"layer": layer, **compare_attention(packet)})
        finally:
            zaya.eager_attention_forward = eager

    report = {
        "reference_sha256": sha256(args.reference),
        "checkpoint_index_sha256": sha256(checkpoint_index),
        "rows": rows,
        "threads": args.threads,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "layers": reports,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for mode in sorted(reports[0].keys() - {"layer"}):
        failures = [row["layer"] for row in reports if any(row[mode].values())]
        print(mode, failures)


if __name__ == "__main__":
    main()
