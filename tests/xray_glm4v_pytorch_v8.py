"""Locate GLM-4.6V-Flash text drift against PyTorch eager at each checked prefix.

Use python -m tests.xray_glm4v_pytorch_v8. This diagnostic
compares aligned edges only. Packed RoPE and attention internals are excluded.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from version.v8.scripts.xray_numerical_parity_v8 import _load_tensor, sha256_file

# Ordered semantic boundaries. A leading '<' captures the module input.
BLOCK = (
    ("rms_then_scale_norm", "input_layernorm"),
    ("bf16_affine_q", "self_attn.q_proj"),
    ("bf16_affine_k", "self_attn.k_proj"),
    ("bf16_affine_v", "self_attn.v_proj"),
    ("partial_interleaved_rope_packed", None),
    ("bf16_matvec_out", "self_attn.o_proj"),
    ("rms_then_scale_delta", "post_self_attn_layernorm"),
    ("residual_add_bf16_x", "<post_attention_layernorm"),
    ("rms_then_scale_ff", "post_attention_layernorm"),
    ("bf16_matvec_pair", "mlp.gate_up_proj"),
    ("packed_swiglu_activation", "<mlp.down_proj"),
    ("bf16_matvec_down", "mlp.down_proj"),
    ("rms_then_scale_update", "post_mlp_layernorm"),
    ("residual_add_bf16_x", ""),
)


def bindings(items, layers):
    expected = [(suffix, None if op is None else
                 ('<' if op.startswith('<') else '') + f'layers.{i}' +
                 ('.' + op.lstrip('<') if op else ''))
                for i in range(layers) for suffix, op in BLOCK]
    expected.extend([("rms_then_scale_hidden", "norm"), ("bf16_matvec_predictions", "logits")])
    result = {}
    previous = -1
    for item, (suffix, edge) in zip(items, expected, strict=True):
        key = item["checkpoint_id"]
        step, _, actual = key.partition("_")
        if not step.startswith("step") or int(step[4:]) <= previous or actual != suffix:
            raise ValueError(f"unexpected checkpoint {key}, expected {suffix}")
        previous = int(step[4:])
        if edge:
            result[key] = edge
    return result


def trace(model, ids, edges):
    import torch

    modules = dict(model.model.language_model.named_modules())
    values = {}
    handles = []

    def hook(edge):
        def record(module, inputs, output):
            if edge in values:
                raise ValueError(f"repeated edge {edge}")
            value = inputs[0] if edge.startswith('<') else output
            if isinstance(value, tuple):
                value = value[0]
            values[edge] = value[0].detach().float().numpy().copy()
        return record

    try:
        for edge in edges:
            if edge != "logits":
                handles.append(modules[edge.lstrip('<')].register_forward_hook(hook(edge)))
        with torch.inference_mode():
            out = model(input_ids=torch.tensor([ids]), use_cache=False)
            values["logits"] = out.logits[0].float().numpy()
    finally:
        for handle in handles:
            handle.remove()
    if set(values) != set(edges):
        raise ValueError("incomplete PyTorch trace")
    return values


def diagnose(items, mapping, values, position):
    rows = []
    for item in items:
        key = item["checkpoint_id"]
        if key not in mapping:
            continue
        edge = mapping[key]
        if sha256_file(Path(item["tensor_path"])) != item["sha256"]:
            raise ValueError(f"checksum mismatch at {key}")
        native = _load_tensor(item)
        ref = values[edge][position - 1]
        if (native.shape != ref.shape or not native.size or
                not np.isfinite(native).all() or not np.isfinite(ref).all()):
            raise ValueError(f"invalid tensors at {key}")
        rows.append(dict(checkpoint=key, edge=edge, size=native.size,
                         different=int(np.count_nonzero(native != ref)),
                         max_abs=float(np.max(np.abs(native.astype(np.float64) - ref)))))
    if len(rows) != len(mapping) or not rows:
        raise ValueError("incomplete edge comparison")
    residuals = [r for r in rows if r["checkpoint"].endswith("_residual_add_bf16_x")]
    return dict(position=position, edges=rows,
                first_difference=next((r for r in rows if r["different"]), None),
                first_residual_difference=next((r for r in residuals if r["different"]), None),
                exact_residuals=[r["checkpoint"] for r in residuals if not r["different"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    from tests.replay_checked_prefixes import compare
    import torch
    import transformers

    root = args.artifacts
    report = compare(root, "glm4v_flash_text", args.upstream)
    plan = json.loads((root / "capture.json").read_text())
    ids = plan["tokens"]
    torch.set_num_threads(args.threads)
    model = transformers.Glm4vForConditionalGeneration.from_pretrained(
        plan["checkpoint"], dtype=torch.bfloat16, local_files_only=True,
        attn_implementation="eager").eval()
    layers = len(model.model.language_model.layers)

    def manifest(n):
        return json.loads((root / "pytorch" / str(n) / "subject.json").read_text())["checkpoints"]

    mapping = bindings(manifest(1), layers)
    full = trace(model, ids, mapping.values())
    with np.load(args.upstream, allow_pickle=False) as data:
        if not np.array_equal(data["logits"], full["logits"]):
            raise ValueError("live publisher logits differ from upstream archive")
    report.update(torch=str(torch.__version__), transformers=transformers.__version__,
                  threads=torch.get_num_threads(), cpu=torch.backends.cpu.get_cpu_capability(),
                  scope="BF16 eager text, aligned edges only, excluding packed RoPE and attention internals",
                  prompt=[])
    for n in range(1, len(ids) + 1):
        items = manifest(n)
        if bindings(items, layers) != mapping:
            raise ValueError(f"changed bindings at prefix {n}")
        report["prompt"].append(diagnose(items, mapping, full, n))
    single = trace(model, ids[:1], mapping.values())
    report["single"] = diagnose(manifest(1), mapping, single, 1)
    report["single"]["winner"] = int(single["logits"][0].argmax())
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
    return int(report["first_rank_difference"] is not None)


if __name__ == "__main__":
    raise SystemExit(main())
