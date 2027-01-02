"""Checked packed projections and row normalizations for GGUF attention inputs."""
from version.v8.scripts.checked_circuit_authoring_v8 import Graph
from version.v8.scripts.convert_gguf_to_bump_v8 import (
    GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS, GGML_TYPE_Q8_0, ggml_row_bytes,
)

TYPES = {"IQ1_S": GGML_TYPE_IQ1_S, "IQ2_XXS": GGML_TYPE_IQ2_XXS, "Q8_0": GGML_TYPE_Q8_0}


class PackedGraph(Graph):
    def normalize(self, name, source, weight, width, eps):
        n = self.rows * width
        self.op(name, "rmsnorm_f32_square_f64_sum_rows_checked", None, {"input": source}, width,
                dict(rows=self.rows, width=width, input_elements=n, input_stride=width,
                     gamma_elements=width, output_elements=n, output_stride=width),
                refs={"gamma": self.weight(weight, width)}, R=self.rows, C=width, eps=eps)

    def packed(self, name, source, weight, width, channels, dtype):
        op = f"linear_rows_{dtype.lower()}_checked"
        self.weights[weight] = ([channels, width], dtype)
        self.op(name, op, op + "_f32", {"input": source}, channels,
                dict(input_elements=self.rows * width, output_elements=self.rows * channels,
                     weight_bytes=channels * ggml_row_bytes(TYPES[dtype], width),
                     rows=self.rows, width=width, channels=channels),
                refs={"weight": weight}, M=self.rows, K=width, N=channels)


def kimi_vl_kv_a(rows, dtype):
    """Kimi-VL A3B layer 0. Normalize only the compressed branch before KV expansion."""
    if dtype not in ("IQ1_S", "IQ2_XXS") or type(rows) is not int or not 1 <= rows <= 4096:
        raise ValueError("unsupported packed KV-A input")
    width, latent, rotary, eps = 2048, 512, 64, 1e-5
    total = latent + rotary
    g = PackedGraph("kimi_vl_kv_a", rows, width, 16, total)
    g.normalize("normalized", "external:input", "blk.0.attn_norm.weight", width, eps)
    g.packed("kv_a", "normalized", "blk.0.attn_kv_a_mqa.weight", width, total, dtype)
    for name, start, channels in (("compressed", 0, latent), ("rotary_key", latent, rotary)):
        g.op(name, "column_slice_f32_checked", "column_slice_f32_checked",
             {"input": "kv_a"}, channels,
             dict(input_elements=rows * total, output_elements=rows * channels,
                  r=rows, c=total, n=channels, start=start),
             R=rows, C=total, N=channels, START=start)
    g.normalize("latent_kv", "compressed", "blk.0.attn_kv_a_norm.weight", latent, eps)
    return g.finish()
