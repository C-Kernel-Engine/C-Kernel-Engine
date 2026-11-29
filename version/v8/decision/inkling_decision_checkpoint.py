"""Map the standalone Inkling-2-Mini Decision release to checked circuit weights."""

import re

from version.v8.decision.build_inkling_decision_bf16_ingress import WEIGHT_NAMES


_LAYER_FIELDS = {
    **{key: value.removeprefix("layers.0.") for key, value in WEIGHT_NAMES.items() if value.startswith("layers.0.")},
    "q_clip.weight": "attn.q_l2_clip.scale",
    "relative_clip.weight": "attn.rel_l2_clip.scale",
    "relative_bank.weight": "attn.rel_logits_proj.proj",
    "k_conv.weight": "attn.k_sconv.weight",
    "v_conv.weight": "attn.v_sconv.weight",
    "k_dynamic.weight": "attn.k_sconv.weight_proj",
    "v_dynamic.weight": "attn.v_sconv.weight_proj",
    "gate_proj.weight": "attn.gate_attn.weight",
    "out_proj.weight": "attn.wo_ud.weight",
    "attn_sconv.weight": "attn_sconv.weight",
    "ffn_norm.weight": "mlp_norm.weight",
    "router.weight": "mlp.gate.weight",
    "router.bias": "mlp.gate.bias",
    "experts.gate_up": "mlp.experts.w13_weight",
    "experts.down": "mlp.experts.w2_weight",
    "mlp_sconv.weight": "mlp_sconv.weight",
}


def source_binding(name, *, full_layers, core_start=6):
    """Return the original tensor name, optional query row, and storage transform."""
    if name in ("embed.weight", "embed_norm.weight"):
        return name, None, None
    if name == "final.query":
        return "attn_res.output_query", None, None
    if name == "final.norm":
        return "norm.weight", None, None

    query = re.fullmatch(r"blk\.(\d+)\.loop_msg_query\.(q|k|v|ffn)", name)
    if query:
        layer, branch = int(query[1]), query[2]
        source = "middle_cycle_cross_pass_kv_queries" if branch in ("k", "v") else "middle_cycle_cross_pass_queries"
        row = 2 * (layer - core_start) + int(branch in ("v", "ffn"))
        if row < 0:
            raise ValueError("message query precedes core")
        return source, row, None
    controller = re.fullmatch(r"blk\.(\d+)\.loop_(q|k|v|ffn)_ctrl_(down|forget|gain)\.weight", name)
    if controller:
        layer, branch, part = controller.groups()
        branch = {"q": "attn", "ffn": "mlp"}.get(branch, branch)
        return f"layers.{layer}.controllers.{branch}.{part}_weight", None, None

    layer = 0
    match = re.fullmatch(r"layer(\d+)\.(.+)", name)
    if match:
        layer, name = int(match[1]), match[2]
    if name == "ffn_res_query.weight":
        return f"attn_res.mlp_queries.{layer}", None, None
    if name.startswith("attn_res_query"):
        if layer == 0:
            raise ValueError("layer zero has no attention residual query")
        branch = name.removesuffix(".weight").removeprefix("attn_res_query").removeprefix("_")
        row = ("q", "k", "v").index(branch) if layer in full_layers else None
        return f"attn_res.attn_queries.{layer - 1}", row, None
    if name.startswith("input_layernorm_"):
        branch = name.removeprefix("input_layernorm_").removesuffix(".weight")
        return f"layers.{layer}.{branch}_input_norm.weight", None, None

    field = _LAYER_FIELDS[name]
    transform = None
    if name == "experts.gate_up":
        transform = "deinterleave"
    elif name == "relative_bank.weight":
        transform = "transpose"
    elif name in ("k_conv.weight", "v_conv.weight") and layer in full_layers:
        field = field.removesuffix(".weight") + ".static_w"
        transform = "lag_to_convolution"
    elif "sconv" in field and field.endswith(".weight"):
        transform = "squeeze_channel"
    return f"layers.{layer}.{field}", None, transform


def prepare_tensor(tensor, *, row=None, transform=None):
    if row is not None:
        tensor = tensor[row]
    if transform == "deinterleave":
        experts, paired_rows, width = tensor.shape
        return tensor.reshape(experts, paired_rows // 2, 2, width).transpose(1, 2).reshape(tensor.shape)
    if transform == "transpose":
        return tensor.T.contiguous()
    if transform == "lag_to_convolution":
        return tensor.T.flip(-1).contiguous()
    if transform == "squeeze_channel":
        return tensor.squeeze(1)
    return tensor


def checkpoint_arrays(root, declarations, model, *, extra_arrays=None):
    """Lazily prepare each checked tensor, keeping at most one deinterleaved bank alive."""
    import json
    from collections.abc import Mapping

    import torch
    from safetensors import safe_open

    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    full_layers = set(range(model["num_hidden_layers"])) - set(model["local_layer_ids"])
    start = model["loop_config"]["core_start"]
    extra_arrays = {} if extra_arrays is None else extra_arrays
    if set(extra_arrays) - declarations.keys():
        raise ValueError("unknown extra weights")
    bindings = {name: source_binding(name, full_layers=full_layers, core_start=start)
                for name in declarations if name not in extra_arrays}
    shards = {source: index[source] for source, _, _ in bindings.values()}
    for shard in shards.values():
        if not re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", shard):
            raise ValueError("unexpected shard name")

    class Arrays(Mapping):
        def __len__(self):
            return len(declarations)

        def __iter__(self):
            return iter(declarations)

        def __getitem__(self, name):
            if name in extra_arrays:
                return extra_arrays[name]
            source, row, transform = bindings[name]
            with safe_open(root / shards[source], framework="pt", device="cpu") as store:
                tensor = prepare_tensor(store.get_tensor(source), row=row, transform=transform)
                if declarations[name][1] == "BF16":
                    if tensor.dtype != torch.bfloat16:
                        raise ValueError(f"expected BF16 source for {source}")
                    return tensor.contiguous().view(torch.uint16).numpy()
                if tensor.dtype not in (torch.float32, torch.bfloat16):
                    raise ValueError(f"expected floating source for {source}")
                return tensor.float().contiguous().numpy()

    return Arrays()


def scratchpad_arrays(root, declarations):
    """Prepare the immutable per-pass affine coefficients and BF16 weight arrays."""
    import hashlib

    import torch
    import torch.nn.functional as F

    path = root / "scratchpad.pt"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != (
                "68811e6d93fb62dd67ea49d0b7c7188b85b9c5ad7ffce03b4c3243eca3d1d586"):
            raise ValueError("unsupported scratchpad identity")
    store = torch.load(path, weights_only=True, map_location="cpu")
    output, coefficients = {}, {}
    for name, (shape, dtype) in declarations.items():
        if not name.startswith("scratchpad."):
            continue
        source = name.removeprefix("scratchpad.")
        layer, field = source.split(".", 1)
        if field.startswith("pass"):
            pass_field, component = field.split(".")
            pass_index = int(pass_field.removeprefix("pass"))
            key = layer, pass_index
            if key not in coefficients:
                embedding = store[layer + ".loop_emb.weight"][pass_index]
                affine = F.linear(embedding, store[layer + ".ada_proj.weight"], store[layer + ".ada_proj.bias"])
                scale, shift, gain = affine.chunk(3)
                coefficients[key] = {"scale": 1.0 + scale, "shift": shift, "gain": 1.0 + gain}
            tensor = coefficients[key][component]
            if component == "shift":
                tensor = tensor.expand(shape).contiguous()
        else:
            tensor = store[source]
        if dtype != "BF16" or tensor.dtype != torch.bfloat16 or list(tensor.shape) != shape:
            raise ValueError(f"scratchpad payload disagrees with schema: {name}")
        output[name] = tensor.contiguous().view(torch.uint16).numpy()
    return output
