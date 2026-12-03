"""Map Unlimited-OCR publisher tensors onto the generated stage weight ports."""

import numpy as np


def fp32(value):
    return (np.asarray(value, dtype=np.uint32) << 16).view(np.float32)


def block_weights(tensor, index):
    root = f"blocks.{index}."
    return {
        key: tensor(root + value) for key, value in {
            "qkv.weight": "attn.qkv.weight", "qkv.bias": "attn.qkv.bias",
            "proj.weight": "attn.proj.weight", "proj.bias": "attn.proj.bias",
            "rel.h": "attn.rel_pos_h", "rel.w": "attn.rel_pos_w",
            "norm1.weight": "norm1.weight", "norm1.bias": "norm1.bias",
            "norm2.weight": "norm2.weight", "norm2.bias": "norm2.bias",
            "mlp_up.weight": "mlp.lin1.weight", "mlp_up.bias": "mlp.lin1.bias",
            "mlp_down.weight": "mlp.lin2.weight", "mlp_down.bias": "mlp.lin2.bias",
        }.items()
    }


def neck_weights(tensor):
    return {name: tensor(name) for name in ("neck.0.weight", "neck.1.weight", "neck.1.bias",
                                           "neck.2.weight", "neck.3.weight", "neck.3.bias",
                                           "net_2.weight", "net_3.weight")}


def neck_native(weights):
    return {name: value.reshape(value.shape[0],-1) if value.ndim == 4 else value
            for name, value in weights.items()}


def clip_weights(tensor, layers):
    weights = {"class_embedding": tensor("embeddings.class_embedding"),
               "position_embedding": tensor("embeddings.position_embedding.weight").reshape(-1)}
    for ext in ("weight", "bias"):
        weights["pre_layrnorm."+ext] = fp32(tensor("pre_layrnorm."+ext))
    for layer in range(layers):
        dst, src = f"layers.{layer}.", f"transformer.layers.{layer}."
        for ext in ("weight", "bias"):
            for norm in ("layer_norm1", "layer_norm2"):
                weights[dst+norm+"."+ext] = fp32(tensor(src+norm+"."+ext))
            packed = tensor(src+"self_attn.qkv_proj."+ext)
            for port, array in zip(("query", "key", "value"), np.split(packed, 3, axis=0)):
                weights[dst+"self_attn."+port+"."+ext] = array
            for proj in ("self_attn.out_proj", "mlp.fc1", "mlp.fc2"):
                weights[dst+proj+"."+ext] = tensor(src+proj+"."+ext)
    return weights


def decoder_layer(entries, tensor, index):
    prefix = f"model.layers.{index}."
    tensors = {name.removeprefix(prefix): tensor(name) for name in entries
               if name.startswith(prefix) and not name.startswith(prefix+"mlp.experts.")}
    if index:
        tensors["mlp.gate.weight"] = fp32(tensors["mlp.gate.weight"])
        shape = tensors["mlp.shared_experts.gate_proj.weight"].shape
        width = shape[1]
        inner = shape[0]//2
        gate_up = np.empty((64,2*inner,width),dtype=np.uint16)
        down = np.empty((64,width,inner),dtype=np.uint16)
        for expert in range(64):
            base = prefix+f"mlp.experts.{expert}."
            gate_up[expert,:inner] = tensor(base+"gate_proj.weight")
            gate_up[expert,inner:] = tensor(base+"up_proj.weight")
            down[expert] = tensor(base+"down_proj.weight")
        tensors.update({"mlp.experts.gate_up": gate_up, "mlp.experts.down": down})
    return tensors
