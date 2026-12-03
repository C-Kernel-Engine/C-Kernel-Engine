"""Declare the Microduck observation standardization and ELU MLP."""

from version.v8.scripts.checked_circuit_authoring_v8 import linear, select_contiguous_panel32
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def prepare_weights(tensors, schema):
    """Pack immutable projection matrices for the providers selected by this circuit."""
    import numpy as np

    result = dict(tensors)
    for name, (shape, _) in schema.items():
        if len(shape) == 4:
            panels, halves, inputs, lanes = shape
            matrix = np.asarray(tensors[name])
            if matrix.shape != (panels * halves * lanes, inputs) or matrix.dtype != np.float32:
                raise ValueError(f"{name}: expected the logical FP32 projection matrix")
            result[name] = matrix.reshape(panels, halves, lanes, inputs).transpose(0, 1, 3, 2).copy()
    return result


def build_circuit(widths=(61, 512, 256, 128, 14), *, panel32=False):
    if len(widths) != 5 or any(type(width) is not int or not 1 <= width <= 4096 for width in widths):
        raise ValueError("expected five positive Microduck widths")
    columns = widths[0]
    graph = projection_graph(1, columns, widths[-1])
    graph["name"] = "microduck_velstand"
    graph["native_entry"]["function"] = "ck_microduck_velstand"
    shapes = {"obs": [1, columns], "normalized": [1, columns]}
    weights = {"obs.mean": ([columns], "F32"), "obs.scale": ([columns], "F32")}
    normalize = "standardize_vector_f32_checked"
    ops = [{
        "id": "normalized", "op": normalize, "kernel": normalize, "returns_status": True,
        "graph_slots": {"inputs": {"input": "external:obs"}, "outputs": {"out": "normalized"}},
        "weight_refs": {"mean": "obs.mean", "scale": "obs.scale"},
        "params": {"N": columns, "call_constants": {"elements": columns}},
    }]
    source = "normalized"
    for layer, (n_in, n_out) in enumerate(zip(widths, widths[1:])):
        weight_prefix = f"mlp.{2 * layer}"
        output = "actions" if layer == 3 else f"linear_{layer}"
        weights[weight_prefix + ".weight"] = ([n_out, n_in], "F32")
        weights[weight_prefix + ".bias"] = ([n_out], "F32")
        shapes[output] = [1, n_out]
        projection = linear(output, source, output, n_in, n_out, 1, weight_prefix)
        if panel32 and n_out % 32 == 0:
            select_contiguous_panel32(projection)
            weights[weight_prefix + ".weight"] = ([n_out // 32, 2, n_in, 16], "F32")
        ops.append(projection)
        if layer != 3:
            source = f"elu_{layer}"
            shapes[source] = [1, n_out]
            ops.append({
                "id": source, "op": "elu_strided_checked", "kernel": "elu_strided_f32_checked", "returns_status": True,
                "graph_slots": {"inputs": {"input": output}, "outputs": {"output": source}},
                "params": {"R": 1, "C": n_out, "call_constants": {
                    "elu_input_elements": n_out, "elu_input_stride": n_out, "elu_output_elements": n_out,
                    "elu_output_stride": n_out, "elu_rows": 1, "elu_columns": n_out,
                }},
            })
    graph["activation_buffers"] = {name: {"shape": shape} for name, shape in shapes.items()}
    graph["activation_bindings"] = {name: name for name in shapes}
    graph["block_types"]["block"]["body"]["ops"] = ops
    config = dict(num_layers=1, embed_dim=columns, num_heads=1, num_kv_heads=1, head_dim=columns,
                  intermediate_size=max(widths), context_length=1, max_seq_len=1,
                  activation_buffer_dtypes=dict.fromkeys(shapes, "fp32"))
    return graph, config, weights
