"""Record same-operand BF16 checkpoints from a checked Cosmos action entry."""

import argparse
import json
from pathlib import Path

import numpy as np

from version.v8.scripts.build_sigma_bf16_block_v8 import build_circuit as sigma_block
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.replay_bf16_projection_bundle_v8 import CONTRACT, PROVIDER, projection_graph, replay
from version.v8.scripts.xray_operation_bundle_v8 import BundleError, load_bundle, replay_verdict, write_bundle


ATTENTION_PROVIDER = "attention_ranges_checked_bf16_math"
ATTENTION_CONTRACT = "attention.two_ranges.token_major.gqa.bf16_math.checked.v1"


def replay_attention(packet, directory):
    """Recompile just the checked full-range BF16 attention call in an X-Ray packet."""
    manifest, values = load_bundle(packet)
    expected = {"query": ("bf16_bits", ["token", "head", "feature"]),
                "key": ("bf16_bits", ["token", "head", "feature"]),
                "value": ("bf16_bits", ["token", "head", "feature"]),
                "cke": ("fp32", ["token", "channel"]),
                "oracle": ("fp32", ["token", "channel"])}
    if "ranges" in values:
        expected["ranges"] = ("i32", ["token", "bound"])
    if (manifest["operation"] != "attention_ranges_checked" or manifest["provider"] != ATTENTION_PROVIDER
            or manifest["contract"] != ATTENTION_CONTRACT or set(values) != set(expected)):
        raise BundleError("expected a full-range BF16 attention packet")
    for name, (dtype, axes) in expected.items():
        metadata = manifest["tensors"][name]
        if metadata["dtype"] != dtype or metadata["axes"] != axes:
            raise BundleError(f"{name} storage or layout disagrees with the attention ABI")
    q, k, v = (values[name] for name in ("query", "key", "value"))
    rows, heads, dim = q.shape
    memory, kv_heads, key_dim = k.shape
    if (k.shape != v.shape or dim != key_dim or kv_heads == 0 or heads % kv_heads or memory < rows
            or max(rows, memory) > 4096 or rows * heads * memory * dim > 1 << 27
            or any(values[name].shape != (rows, heads * dim) for name in ("cke", "oracle"))):
        raise BundleError("attention packet is outside the replay geometry")
    full_range = np.broadcast_to(np.array([0, memory, memory, memory], dtype=np.int32), (rows, 4))
    if "ranges" in values and not np.array_equal(values["ranges"], full_range):
        raise BundleError("capture is outside the full-range oracle contract")
    full, _, _ = sigma_block(rows, width=heads * dim, heads=heads, kv_heads=kv_heads,
                             dim=dim, inner=4, prefix_rows=memory - rows)
    context = next(op for op in full["block_types"]["block"]["body"]["ops"] if op["id"] == "context")
    context["graph_slots"]["inputs"] = {key: "external:" + key for key in ("query", "key", "value", "ranges")}
    graph = projection_graph(rows, heads * dim, heads * dim)
    graph["name"] = "xray_attention_full"
    graph["native_entry"]["function"] = "ck_xray_attention_full"
    graph["block_types"]["block"]["body"]["ops"] = [context]
    shapes = {"query": [rows, heads * dim], "key": [memory, kv_heads * dim],
              "value": [memory, kv_heads * dim], "ranges": [rows, 4], "context": [rows, heads * dim]}
    graph["activation_buffers"] = {key: {"shape": shape} for key, shape in shapes.items()}
    graph["activation_bindings"] = {key: key for key in shapes}
    dtypes = dict.fromkeys(shapes, "bf16")
    dtypes["ranges"] = "i32"
    config = dict(num_layers=1, embed_dim=heads * dim, num_heads=heads, num_kv_heads=kv_heads,
                  head_dim=dim, intermediate_size=heads * dim, context_length=memory,
                  max_seq_len=memory, activation_buffer_dtypes=dtypes)
    directory.mkdir(parents=True)
    run, arena, view, _ = compile_checked_weight_graph(directory, graph, {}, {}, source_config=config)
    for name in ("query", "key", "value"):
        view(name, np.uint16)[:] = values[name].reshape(shapes[name])
    view("ranges", np.int32)[:] = values.get("ranges", full_range)
    if run(arena, len(arena)):
        raise RuntimeError("generated attention replay failed")
    output = (view("context", np.uint16).astype(np.uint32) << 16).view(np.float32)
    return {"capture_reproduced": bool(np.array_equal(output.view(np.uint32), values["cke"].view(np.uint32))),
            "oracle_max_abs": float(np.abs(output - values["oracle"]).max())}


def diagnose_attention(packet, directory, connected=None):
    """Attribute bit differences under the captured full-range math-SDPA contract."""
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    native = replay_attention(packet, directory)
    manifest, values = load_bundle(packet)
    result = dict(native, verdict="insufficient_capture", oracle_backend="torch.math_sdpa",
                  torch_version=str(torch.__version__), torch_threads=torch.get_num_threads())
    if not native["capture_reproduced"] or "ranges" not in values or connected is None:
        return result
    other_manifest, other = load_bundle(connected)
    for field in ("operation", "provider", "contract", "runtime", "context"):
        if manifest[field] != other_manifest[field]:
            raise BundleError(f"connected packet has different {field}")
    ports = ("query", "key", "value")
    if set(other) != {*ports, "oracle"}:
        raise BundleError("missing connected oracle operands")
    for name in other:
        for field in ("shape", "axes", "dtype"):
            if manifest["tensors"][name][field] != other_manifest["tensors"][name][field]:
                raise BundleError(f"connected {name} has different {field}")

    def oracle(data):
        q, k, v = (torch.from_numpy(data[name]).view(torch.bfloat16) for name in ports)
        repeat = q.shape[1] // k.shape[1]
        with sdpa_kernel(SDPBackend.MATH):
            out = F.scaled_dot_product_attention(q.transpose(0, 1),
                k.repeat_interleave(repeat, 1).transpose(0, 1),
                v.repeat_interleave(repeat, 1).transpose(0, 1))
        return out.transpose(0, 1).reshape(data["oracle"].shape).float().numpy()

    def exact(a, b):
        return np.array_equal(a.view(np.uint32), b.view(np.uint32))

    shared, own = oracle(values), oracle(other)
    result["oracle_capture_reproduced"] = exact(own, other["oracle"])
    result["shared_oracle_reproduced"] = exact(shared, values["oracle"])
    if not result["oracle_capture_reproduced"] or not result["shared_oracle_reproduced"]:
        return result
    changed = [name for name in ports if not np.array_equal(values[name], other[name])]
    local = not exact(values["cke"], shared)
    connected_diff = not exact(values["cke"], other["oracle"])
    result.update(differing_operands=changed, local_difference=local, connected_difference=connected_diff)
    result["verdict"] = replay_verdict(local, connected_diff, changed)
    return result


def metrics(actual, expected):
    actual = actual.contiguous()
    expected = expected.contiguous()
    a, b = actual.float().numpy(), expected.float().numpy()
    error = np.abs(a - b)
    if not np.isfinite(error).all():
        raise ValueError("X-Ray checkpoint contains nonfinite error")
    return {"different": int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32))), "elements": int(a.size),
            "max_abs": float(error.max())}


def trace(torch, view, weights, geometry, *, depth, runtime, directory,
          generator_input="denoise_0.conditioned_actions"):
    """Trace step zero of GEN and the UND prefix path on the captured arena."""
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    runtime = Path(runtime)
    calls = json.loads(runtime.with_name("call.json").read_text())["operations"]
    providers = {op["template_op_id"]: op["call_abi"]["kernel_id"] for op in calls}
    heads, kv_heads, dim = (geometry[key] for key in ("heads", "kv_heads", "dim"))
    comparisons = {}
    first_projection = first_mismatch = None

    def tensor(name):
        return torch.from_numpy(view(name, np.uint16).copy()).view(torch.bfloat16)

    def norm(x, gamma):
        x = x.float()
        return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * gamma.float()).bfloat16()

    def add_cmp(name, actual, oracle):
        result = metrics(actual, oracle)
        comparisons[name] = result
        return result

    # Both block paths use the same checked projections but different key routing.
    for path in ("und.", "denoise_0."):
        for layer in range(depth):
            prefix = f"layer_{layer}." if depth > 1 else ""
            scope = path + prefix
            parameter = ("und." if path == "und." else "") + prefix
            if layer:
                incoming = path + f"layer_{layer - 1}.output"
            else:
                incoming = "und.input" if path == "und." else generator_input
            normalized = tensor(scope + "normalized")
            add_cmp(scope + "normalized", normalized, norm(tensor(incoming), weights[parameter + "input_layernorm.weight"]))
            for port in ("q", "k", "v"):
                w = weights[parameter + port + "_proj.weight"]
                native = tensor(scope + port)
                torch_result = F.linear(normalized, w)
                result = add_cmp(scope + port + ".same_input_torch", native, torch_result)
                name = scope + port
                candidate = (name, normalized, w, native, torch_result)
                if providers.get(name) != PROVIDER:
                    raise ValueError(f"{name} uses an unsupported projection provider")
                if first_projection is None:
                    first_projection = candidate
                if result["different"] and first_mismatch is None:
                    first_mismatch = candidate
            raw_key = tensor(scope + "k").reshape(-1, kv_heads, dim)
            add_cmp(scope + "k_norm", tensor(scope + "k_norm"), norm(
                raw_key, weights[parameter + "k_norm.weight"]).reshape(raw_key.shape[0], -1))

    cache_edges = {}
    first_attention = attention_mismatch = None
    for layer in range(depth):
        prefix = f"layer_{layer}." if depth > 1 else ""
        und, gen = "und." + prefix, "denoise_0." + prefix
        keys = tensor(gen + "combined_key").reshape(-1, kv_heads, dim)
        vals = tensor(gen + "combined_value").reshape(-1, kv_heads, dim)
        ranges = view("ranges", np.int32)
        if not np.all(ranges == [0, keys.shape[0], keys.shape[0], keys.shape[0]]):
            raise ValueError("Cosmos X-Ray attention replay requires the fixture's complete key range")
        key_edge = torch.cat((tensor(und + "cross_key"), tensor(gen + "k_rotary")))
        value_edge = torch.cat((tensor(und + "v"), tensor(gen + "v")))
        cache_edges[prefix.rstrip(".") or "layer_0"] = {
            "key": metrics(keys.reshape(key_edge.shape), key_edge),
            "value": metrics(vals.reshape(value_edge.shape), value_edge),
        }
        query = tensor(gen + "q_rotary").reshape(-1, heads, dim)
        with sdpa_kernel(SDPBackend.MATH):
            expected = F.scaled_dot_product_attention(
                query.transpose(0, 1), keys.repeat_interleave(heads // kv_heads, 1).transpose(0, 1),
                vals.repeat_interleave(heads // kv_heads, 1).transpose(0, 1),
            )
        native = tensor(gen + "context")
        oracle = expected.transpose(0, 1).reshape(native.shape)
        name = gen + "context"
        result = add_cmp(name + ".same_qkv", native, oracle)
        if providers.get(name) != ATTENTION_PROVIDER:
            raise ValueError(f"{name} uses an unsupported attention provider")
        candidate = (name, query, keys, vals, native, oracle)
        if first_attention is None:
            first_attention = candidate
        if result["different"] and attention_mismatch is None:
            attention_mismatch = candidate

    report = {"comparisons": comparisons, "cache_edges": cache_edges, "first_projection_replay": None}
    capture = first_mismatch or first_projection
    if capture is not None:
        name, x, w, native, oracle = capture
        exact = F.linear(x.double(), w.double()).float().bfloat16()
        same_fp64 = metrics(native, exact)
        fp32 = metrics(native, F.linear(x.float(), w.float()).bfloat16())
        without_onednn = None
        if first_mismatch is not None and torch.backends.mkldnn.is_available():
            with torch.backends.mkldnn.flags(enabled=False):
                without_onednn = metrics(native, F.linear(x, w))
        packet = write_bundle(
            directory / "projection", operation=PROVIDER, provider=PROVIDER, contract=CONTRACT,
            runtime=runtime, context={"checkpoint": name, "depth": depth},
            tensors={
                "activation": (x.view(torch.uint16).numpy(), "bf16_bits", ("token", "feature")),
                "weight": (w.contiguous().view(torch.uint16).numpy(), "bf16_bits", ("channel", "feature")),
                "cke": (native.float().numpy(), "fp32", ("token", "channel")),
                "oracle": (oracle.float().numpy(), "fp32", ("token", "channel")),
            },
            embed_runtime=True,
        )
        replayed = replay(packet, directory / "regenerated")
        report["first_projection_replay"] = {
            "checkpoint": name, "same_fp64": same_fp64, "torch_fp32_then_bf16": fp32,
            "torch_bf16_without_onednn": without_onednn, **replayed,
        }
    name, q, k, v, native, oracle = attention_mismatch or first_attention
    packed_k = k.repeat_interleave(heads // kv_heads, 1).transpose(0, 1).double()
    packed_v = v.repeat_interleave(heads // kv_heads, 1).transpose(0, 1).double()
    scale = float(np.float32(dim ** -0.5))
    logits = (q.transpose(0, 1).double() @ packed_k.transpose(-2, -1) * scale).float().double()
    exp = (logits - logits.amax(dim=-1, keepdim=True)).exp().float().double()
    ordered = ((exp @ packed_v) / exp.sum(dim=-1, keepdim=True)).transpose(0, 1)
    exact_attention = metrics(native, ordered.reshape(native.shape).float().bfloat16())
    # Replay the math-SDPA operand scaling and FP32 reductions on the same Q/K/V.
    split = dim ** -0.25
    q_scaled = q.transpose(0, 1).float() * split
    k_scaled = packed_k.transpose(-2, -1).float() * split
    fp32_context = ((q_scaled @ k_scaled).softmax(dim=-1) @ packed_v.float()).transpose(0, 1)
    split_scaled_attention = metrics(oracle, fp32_context.reshape(oracle.shape).bfloat16())
    packet = write_bundle(
        directory / "attention", operation="attention_ranges_checked", provider=ATTENTION_PROVIDER,
        contract=ATTENTION_CONTRACT, runtime=runtime, context={"checkpoint": name, "depth": depth},
        tensors={
            "ranges": (view("ranges", np.int32).copy(), "i32", ("token", "bound")),
            "query": (q.contiguous().view(torch.uint16).numpy(), "bf16_bits", ("token", "head", "feature")),
            "key": (k.contiguous().view(torch.uint16).numpy(), "bf16_bits", ("token", "head", "feature")),
            "value": (v.contiguous().view(torch.uint16).numpy(), "bf16_bits", ("token", "head", "feature")),
            "cke": (native.float().numpy(), "fp32", ("token", "channel")),
            "oracle": (oracle.float().numpy(), "fp32", ("token", "channel")),
        },
        embed_runtime=True,
    )
    report["first_attention_replay"] = {
        "checkpoint": name, "same_declared_arithmetic": exact_attention,
        "oracle_split_scaled_fp32": split_scaled_attention,
        **replay_attention(packet, directory / "regenerated_attention"),
    }
    (directory / "trace.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

def main():
    parser = argparse.ArgumentParser(description="Regenerate an isolated Cosmos X-Ray attention call")
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--connected-oracle", type=Path)
    args = parser.parse_args()
    result = (diagnose_attention(args.packet, args.output, args.connected_oracle)
              if args.connected_oracle else replay_attention(args.packet, args.output))
    print(json.dumps(result, indent=2))
    return 0 if result["capture_reproduced"] and result.get("verdict") != "insufficient_capture" else 3


if __name__ == "__main__":
    raise SystemExit(main())
