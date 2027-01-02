"""Fixed-prefix Muse Glimmer GGUF graph, including the final greedy choice."""
import math

from version.v8.scripts.attention_positions_v8 import visibility_ranges
from version.v8.scripts.checked_circuit_authoring_v8 import Graph
from version.v8.scripts.checked_token_readout_v8 import greedy_readout
from version.v8.scripts.convert_gguf_to_bump_v8 import GGML_TYPE_Q4_K, ggml_row_bytes


def prefill(meta, vocab, tokens):
    """Declare the Q4_K matrix, FP32 norm and Q8_K activation storage contract."""
    c, i, h, k, d, layers, window, capacity = [meta[key] for key in (
        "embedding_length", "feed_forward_length", "attention.head_count",
        "attention.head_count_kv", "attention.key_length", "block_count",
        "attention.sliding_window", "context_length")]
    pattern = meta["attention.sliding_window_pattern"]
    if (any(type(x) is not int or x <= 0 for x in (tokens, c, i, h, k, d, layers, window, capacity, vocab))
            or tokens > capacity or h % k or d % 2 or meta["attention.value_length"] != d
            or any(n % 256 for n in (c, i, h*d))
            or not isinstance(pattern, (list, tuple)) or len(pattern) != layers or any(type(v) is not bool for v in pattern)):
        raise ValueError("unsupported Muse prefill geometry")
    eps, base, gain, cap = [meta[key] for key in (
        "attention.layer_norm_rms_epsilon", "rope.freq_base", "logit_scale", "final_logit_softcapping")]
    if any(type(n) not in (int, float) or not math.isfinite(n) or n <= 0 for n in (eps, base, gain, cap)):
        raise ValueError("invalid Muse prefill constants")
    t = tokens
    g = Graph("muse_gguf_prefill", t, c, h, i)
    g.circuit["contract"]["runtime_invariants"].update(
        sliding_window=window, rope_base=base, logit_scale=gain, kv_heads=k, head_dim=d, vocab=vocab)
    g.buffers.clear()
    g.buffers.update(ids=dict(shape=[t]), gain=dict(shape=[1]))
    constants = {"gain": [gain]}
    integer = {"ids", "next_token"}
    for sliding in set(pattern):
        key = "window" if sliding else "causal"
        constants[key] = visibility_ranges(t, left=window-1 if sliding else None, right=0)
        integer.add(key)
        g.buffers[key] = dict(shape=[t, 4])
    if any(pattern):
        for name, fn in (("cosine", math.cos), ("sine", math.sin)):
            g.buffers[name] = dict(shape=[t, d//2])
            constants[name] = [[fn(pos * base**(-j/d)) for j in range(0, d, 2)] for pos in range(t)]

    def project(name, x, key, width, channels, rows=t):
        # Staged FP32 output plus the packed activation expressed in FP32 slots.
        work = rows * (channels + width//256 * (292//4))
        g.weights[key] = ([channels, width], "Q4_K")
        g.op(name, "linear_rows_q4_k_q8_k_checked", "linear_rows_q4_k_q8_k_checked_f32",
             {"input": x}, channels, dict(rows=rows, width=width, channels=channels,
             input_elements=rows*width, weight_bytes=channels*ggml_row_bytes(GGML_TYPE_Q4_K, width),
             output_elements=rows*channels, work_elements=work), refs={"weight": key},
             M=rows, K=width, N=channels, W=work, weight_storage={"weight": "Q4_K"})
        g.buffers[name]["shape"] = [rows, channels]
        return name

    def norm(name, x, key, width=c, heads=1, epsilon=eps):
        n = t*heads*width
        g.op(name, "rmsnorm_f32_square_f64_sum_rows_checked", "rmsnorm_f32_square_f64_sum_rows_checked", {"input": x}, width*heads,
             dict(rows=t*heads, width=width, gamma_elements=width, input_elements=n, input_stride=width,
                  output_elements=n, output_stride=width), R=t*heads, C=width, eps=epsilon,
             refs={"gamma": g.weight(key, width)})
        return name

    def rotate(name, x, heads):
        n = t*heads*d
        g.op(name, "rope_pairwise_rows_checked", "rope_pairwise_rows_f32_checked",
             dict(input=x, cosine="external:cosine", sine="external:sine"), heads*d,
             dict(rotation_input_elements=n, rotation_output_elements=n, rotation_tokens=t,
                  rotation_heads=heads, rotation_head_dim=d, rotation_table_elements=t*d//2),
             T=t, H=heads, D=d)
        return name

    g.weights["token_embd.weight"] = ([vocab, c], "Q4_K")
    g.op("lookup", "embedding_lookup_q4_k_checked", "embedding_lookup_q4_k_checked_f32",
         {"ids": "external:ids"}, c, dict(ids_elements=t, tokens=t, vocabulary=vocab, width=c,
         output_elements=t*c, table_bytes=vocab*ggml_row_bytes(GGML_TYPE_Q4_K, c)),
         refs={"table": "token_embd.weight"}, T=t, V=vocab, C=c, weight_storage={"table": "Q4_K"})
    x = norm("embedded", "lookup", "unit.weight")
    for layer, sliding in enumerate(pattern):
        p, w = f"layer_{layer}_", f"blk.{layer}."
        a = norm(p+"norm", x, w+"attn_norm.weight")
        q, key, v, gate = [project(p+r, a, w+"attn_"+r+".weight", c, n*d)
                           for r, n in (("q", h), ("k", k), ("v", k), ("gate", h))]
        q = norm(p+"q_norm", q, w+"attn_q_norm.weight", d, h)
        key = norm(p+"k_norm", key, w+"attn_k_norm.weight", d, k)
        if sliding:
            q = rotate(p+"q_rot", q, h)
            key = rotate(p+"k_rot", key, k)
        n = t*h*d
        g.op(p+"attention", "attention_ranges_checked", "attention_ranges_checked_f32",
             dict(query=q, key=key, value=v, ranges="external:window" if sliding else "external:causal"),
             h*d, dict(query_elements=n, key_elements=t*k*d, value_elements=t*k*d, output_elements=n,
                       range_elements=4*t, scratch_elements=n+t, query_tokens=t, memory_tokens=t,
                       heads=h, kv_heads=k, head_dim=d), Q=t, S=t, H=h, G=k, D=d, X=n+t, scale=d**-.5)
        g.op(p+"gated", "sigmoid_gate_rows_checked", "sigmoid_gate_rows_checked_f32",
             dict(input=p+"attention", gate=gate), h*d,
             dict(input_elements=n, gate_elements=n, output_elements=n, elements=n), N=n)
        a = project(p+"out", p+"gated", w+"attn_output.weight", h*d, c)
        a = norm(p+"post_attention", a, w+"post_attention_norm.weight", epsilon=1e-8)
        g.add(p+"skip", x, a, c)
        a = norm(p+"ffn_norm", p+"skip", w+"ffn_norm.weight")
        gate, up = [project(p+"ffn_"+r, a, w+"ffn_"+r+".weight", c, i) for r in ("gate", "up")]
        g.op(p+"swiglu", "silu_mul_rows_checked", "silu_mul_rows_checked_f32", dict(gate=gate, up=up),
             i, dict(gate_elements=t*i, up_elements=t*i, output_elements=t*i, elements=t*i), N=t*i)
        a = project(p+"down", p+"swiglu", w+"ffn_down.weight", i, c)
        a = norm(p+"post_ffn", a, w+"post_ffw_norm.weight", epsilon=1e-8)
        x = p+"residual"
        g.add(x, p+"skip", a, c)

    norm("final", x, "output_norm.weight")
    g.op("last", "copy_last_row_checked", "copy_last_row_checked_f32", {"input": "final"}, c,
         dict(rows=t, width=c, input_elements=t*c, output_elements=c), R=t, C=c)
    g.buffers["last"]["shape"] = [1, c]
    project("raw", "last", "output.weight", c, vocab, rows=1)
    g.op("scaled", "scale_vector_checked", "scale_vector_checked_f32",
         dict(input="raw", gain="external:gain"), vocab, dict(rows=vocab, input_elements=vocab,
              gain_elements=1, output_elements=vocab, scratch_elements=vocab), R=vocab, X=vocab)
    g.op("logits", "softcap_logits_checked", "softcap_logits_checked_f32", dict(input="scaled"),
         vocab, dict(elements=vocab, input_elements=vocab, output_elements=vocab), N=vocab, cap=cap)
    for name in ("scaled", "logits"):
        g.buffers[name]["shape"] = [1, vocab]
    greedy_readout(g, vocab)
    source = dict(model=g.circuit["name"], arch=g.circuit["name"], num_layers=1, embed_dim=c,
                  num_heads=h, num_kv_heads=k, head_dim=d, intermediate_size=i, context_length=t,
                  max_seq_len=t, vocab_size=vocab, activation_buffer_dtypes={key: "i32" for key in sorted(integer)})
    return g.finish(), source, constants


def compile_gguf(folder, reader, tokens, **build_policy):
    """Bind GGUF weights and fixed tables. The checked call consumes only IDs."""
    from array import array
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph

    if reader.fields["general.architecture"].contents() != "muse-glimmer":
        raise ValueError("expected muse-glimmer GGUF")
    meta = {k.removeprefix("muse-glimmer."): v.contents() for k, v in reader.fields.items()
            if k.startswith("muse-glimmer.")}
    tensors = {t.name: t for t in reader.tensors}
    if len(tensors) != len(reader.tensors):
        raise ValueError("duplicate GGUF tensor name")
    table = tensors.get("token_embd.weight")
    if table is None or len(table.shape) < 2:
        raise ValueError("expected embedding table")
    vocab = int(table.shape[1])
    graph, source, constants = prefill(meta, vocab, tokens)
    # GGUF input normalization is unweighted and per-layer gammas are already centered.
    weights = {"unit.weight": memoryview(array("f", [1.0]) * meta["embedding_length"])}
    for key, (shape, dtype) in graph.weights.items():
        if key == "unit.weight":
            continue
        tensor = tensors.get(key)
        if tensor is None or tensor.tensor_type.name != dtype:
            raise ValueError(f"expected {dtype} for {key}")
        dims = list(map(int, tensor.shape))
        if dims[:len(shape)] != shape[::-1] or any(n != 1 for n in dims[len(shape):]):
            raise ValueError(f"unexpected dimensions for {key}")
        weights[key] = tensor.data.reshape(-1)
    result = compile_checked_weight_graph(folder, graph.circuit, weights, graph.weights,
                                          source_config=source, file_backed=True, **build_policy)
    _, _, view, _ = result
    for key, data in constants.items():
        dtype = "int32" if key in source["activation_buffer_dtypes"] else "float32"
        view(key, dtype)[:] = data
    return result
