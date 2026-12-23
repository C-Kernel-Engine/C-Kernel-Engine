"""Checked ModelOpt projection contracts with static FP8 or BF16 input rounding."""

from version.v8.scripts.checked_circuit_authoring_v8 import Graph


def append_projection(g, name, source, width, channels, quant):
    """Select physical row storage from the per-layer publisher quantization record."""
    rows = g.rows
    if any(type(x) is not int or x < 1 for x in (rows, width, channels)):
        raise ValueError("invalid projection dimensions")
    if quant == {"quant_algo": "FP8"}:
        kind, stride = "e4m3fn", width
    elif quant == {"quant_algo": "W4A16_NVFP4", "group_size": 16} and width % 16 == 0:
        kind, stride = "nvfp4", width // 16 * 9
    else:
        raise ValueError("unsupported ModelOpt projection format or block width")
    count, size = rows * channels, channels * stride
    scales = 2 if kind == "e4m3fn" else 1
    scratch = count + rows * width
    weight = name + ".weight"
    g.weights[weight] = ([size], "I8")
    g.op(name, f"linear_modelopt_{kind}_fp64", f"linear_rows_modelopt_{kind}_checked_f32",
         {"input": source}, channels,
         {"rows": rows, "width": width, "channels": channels, "weight_bytes": size, "scale_elements": scales,
          "input_elements": rows * width, "output_elements": count, "work_elements": scratch},
         refs={"weight": weight, "scale": g.weight(name + ".scale", scales)},
         M=rows, K=width, N=channels, B=size, W=scratch)


def projection(rows, width, channels, quant):
    g = Graph("modelopt_projection", rows, width, 1, channels)
    append_projection(g, "output", "external:input", width, channels, quant)
    return g.finish()


def relu2_expert(rows, width, inner, up_quant, down_quant):
    """One expert with independent input and output projection storage."""
    g = Graph("modelopt_relu2_expert", rows, width, 1, inner)
    append_projection(g, "up", "external:input", width, inner, up_quant)
    g.op("activated", "relu2_rows_checked", "relu2_rows_checked_f32", {"input": "up"}, inner,
         {"rows": rows, "width": inner, "input_elements": rows * inner,
          "output_elements": rows * inner}, R=rows, C=inner)
    append_projection(g, "output", "activated", inner, width, down_quant)
    return g.finish()
