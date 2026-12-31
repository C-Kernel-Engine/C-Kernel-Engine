"""Author a tied, single-group Mamba2 token circuit with sequence-owned state.

The model's external inputs are a token ID and a state bank for each block.
Zero all banks before a new sequence. Discard the whole state on a failed call.
"""
import math
from functools import partial

from jsonschema import Draft202012Validator

from version.v8.scripts.checked_circuit_authoring_v8 import Graph, linear
from version.v8.scripts.checked_token_readout_v8 import greedy_readout
from version.v8.scripts.lightning_mtp_v8 import _append_layer, _mamba
from version.v8.scripts.strict_json_v8 import load_unique_json


CONFIG = Draft202012Validator({
    "type": "object",
    "required": ["model_type", "tie_word_embeddings", "use_bias", "use_conv_bias",
                 "rms_norm", "hidden_act"],
    "properties": {
        "model_type": {"const": "mamba2"},
        "tie_word_embeddings": {"const": True},
        "use_bias": {"const": False},
        "use_conv_bias": {"const": True},
        "rms_norm": {"const": True},
        "hidden_act": {"const": "silu"},
    },
})


def _project(graph, name, source, weight, width, channels):
    node = linear(name, source, name, width, channels, 1, weight.removesuffix(".weight"))
    node.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32",
                weight_refs={"weight": graph.weight(weight, channels, width)})
    del node["params"]["call_constants"]["linear_bias_elements"]
    graph.buffers[name] = {"shape": [1, channels]}
    graph.ops.append(node)


def _normalize(graph, name, source, weight, width, eps):
    graph.op(name, "rmsnorm_f32_square_f64_sum_rows_checked", None, {"input": source}, width,
             dict(rows=1, width=width, input_elements=width, input_stride=width,
                  gamma_elements=width, output_elements=width, output_stride=width),
             refs={"gamma": graph.weight(weight, width)}, R=1, C=width, eps=eps)


def decoder(config):
    """Translate publisher geometry into the shared Mamba2 residual block."""
    if not CONFIG.is_valid(config):
        raise ValueError("expected tied Mamba2 with biasless projections and gated RMSNorm")
    width, vocab, layers, heads, dim, groups, rank, kernel, expand = (
        config.get(key) for key in ("hidden_size", "vocab_size", "num_hidden_layers", "num_heads",
                                    "head_dim", "n_groups", "state_size", "conv_kernel", "expand"))
    eps = config.get("layer_norm_epsilon")
    if (any(type(n) is not int or not 1 <= n < 2**31 for n in
            (width, vocab, layers, heads, dim, groups, rank, kernel, expand))
            or layers > 512 or width * expand != heads * dim or groups != 1
            or type(eps) not in (float, int) or not math.isfinite(eps) or eps <= 0):
        raise ValueError("invalid single-group Mamba2 geometry or epsilon")
    # time_step_min is an initialization parameter. Only time_step_limit
    # clamps dt during inference. Transformers serializes infinity both ways.
    limit = config.get("time_step_limit", [0., math.inf])
    if (not isinstance(limit, (list, tuple)) or len(limit) != 2
            or limit[1] not in (math.inf, {"__float__": "Infinity"})
            or type(limit[0]) not in (float, int) or not math.isfinite(limit[0]) or limit[0] < 0):
        raise ValueError("expected nonnegative time step floor and unbounded ceiling")

    block_config = dict(hidden_size=width, mamba_num_heads=heads, mamba_head_dim=dim,
                        n_groups=groups, ssm_state_size=rank, conv_kernel=kernel,
                        use_conv_bias=True, mamba_proj_bias=False, mamba_hidden_act="silu",
                        time_step_min=float(limit[0]), layer_norm_epsilon=eps)
    graph = Graph("mamba2_decode", 1, width, heads, heads * dim)
    graph.buffers.clear()
    graph.buffers["token"] = {"shape": [1]}
    table = "backbone.embeddings.weight"
    block = graph.circuit["block_types"]["block"]
    graph.ops = block["header"]
    graph.op("embedding", "embedding_lookup_token_major_checked", "audio_text_embedding_token_major_f32",
             {"ids": "external:token"}, width,
             dict(id_elements=1, table_elements=vocab*width, vocabulary=vocab, channels=width,
                  table_stride=width, output_elements=width, tokens=1, output_stride=width),
             refs={"table": graph.weight(table, vocab, width)}, T=1, V=vocab, C=width)
    graph.ops = block["body"]["ops"]
    source = "embedding"
    for i in range(layers):
        prefix = f"backbone.layers.{i}."
        layer = Graph("block", 1, width, heads, heads * dim)
        layer.buffers.clear()
        _normalize(layer, "pre_scan", "stream", prefix+"norm.weight", width, eps)
        _mamba(layer, block_config, prefix, partial(_project, layer), 1)
        source = _append_layer(graph, layer, source, i, "out")
    graph.ops = block["footer"]
    _normalize(graph, "final", source, "backbone.norm_f.weight", width, eps)
    _project(graph, "logits", "final", table, width, vocab)
    greedy_readout(graph, vocab)
    # The circuit unrolls the complete stack. One call consumes one token.
    settings = dict(num_layers=1, embed_dim=width, num_heads=heads, num_kv_heads=heads,
                    head_dim=dim, intermediate_size=heads*dim, context_length=1, max_seq_len=1,
                    vocab_size=vocab, activation_buffer_dtypes={"token": "i32", "next_token": "i32"})
    return graph.finish(), settings


def compile_checkpoint(folder, checkpoint, **policy):
    """Stream FP32 SafeTensors into a checked graph, packing static scan parameters once."""
    from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
    from version.v8.scripts.convert_safetensors_to_bump_v8 import _load_safetensors_headers, bf16_row_reader

    config = load_unique_json(checkpoint / "config.json")
    graph, settings = decoder(config)
    heads, inner = config["num_heads"], settings["intermediate_size"]
    channels = inner + 2 * config["state_size"]
    parts = (("conv1d.weight", [channels, 1, config["conv_kernel"]]),
             ("conv1d.bias", [channels]), ("dt_bias", [heads]), ("A_log", [heads]),
             ("D", [heads]), ("norm.weight", [inner]))
    expected = {}
    for key, (shape, _) in graph.weights.items():
        if key.endswith("mixer.params"):
            for suffix, dims in parts:
                expected[key.removesuffix("params")+suffix] = dims
        else:
            expected[key] = shape
    headers = _load_safetensors_headers(checkpoint)
    if headers.keys() != expected.keys():
        raise ValueError("expected a complete tied Mamba2 checkpoint")
    for key, shape in expected.items():
        if headers[key].shape != shape or headers[key].dtype != "F32":
            raise ValueError(f"unexpected FP32 tensor layout for {key}")
    read = bf16_row_reader(checkpoint, fp32_suffixes=tuple(expected))

    def load(key):
        if not key.endswith("mixer.params"):
            yield from read(key, expected[key])
            return
        for suffix, dims in parts:
            for rows in read(key.removesuffix("params")+suffix, dims):
                if suffix == "A_log":
                    # The kernel consumes one negative decay rate per head.
                    # Materialize these constants once, without editing the source map.
                    rows = rows.copy()
                    for index, value in enumerate(rows):
                        if not math.isfinite(value) or value > math.log(float.fromhex("0x1.fffffep127")):
                            raise ValueError("invalid log decay parameter")
                        rows[index] = -math.exp(value)
                yield rows.reshape(-1)

    return compile_checked_weight_graph(folder, graph.circuit, None, graph.weights,
                                        source_config=settings, weight_loader=load, **policy)
