"""Author declarations for existing checked operation interfaces.

These helpers construct circuit data only. Provider resolution, validation,
lowering, memory planning and code generation remain in the ordinary compiler.
They contain no model-family dispatch and execute no neural computation.
"""

import copy


# Kernel maps share their operation ABI and BF16 storage, but not their sums.
_BF16_PROJECTIONS = {
    "linear_rows_bf16_checked": ("linear_rows_bf16_tree64_checked", ("K",)),
    "routed_swiglu_fp32_route_sum_bf16_checked": (
        "routed_swiglu_tree64_fp32_route_sum_bf16_checked", ("H", "I")),
}
BF16_PROJECTION_REDUCTIONS = ("fp64", "tree64")


def select_bf16_projection_reduction(ops, reduction):
    """Bind checked dense and routed projections before lowering a fresh circuit."""
    if reduction not in BF16_PROJECTION_REDUCTIONS:
        raise ValueError(f"unsupported BF16 projection reduction: {reduction!r}")
    if reduction == "fp64":
        return
    for op in ops:
        spec = _BF16_PROJECTIONS.get(op.get("kernel"))
        if spec is None:
            continue
        kernel, dims = spec
        if any(op["params"][dim] % 64 for dim in dims):
            raise ValueError(f"{op['id']}: tree64 requires multiples of 64 for projection inputs")
        op["kernel"] = kernel


def select_ordered_bf16_avx2_panel(op):
    """Select the AVX2 biased projection; the normal compiler validates the ABI and spans."""
    if op.get("kernel") != "linear_rows_bias_bf16_checked":
        raise ValueError("expected the checked biased BF16 projection")
    result = copy.deepcopy(op)
    result["kernel"] = "linear_rows_bias_bf16_avx2_panel_checked"
    params = result["params"]
    packed = (params["N"]+15)//16*16*params["K"]
    params["P"] = packed
    params["call_constants"]["packed_elements"] = packed
    del params["call_constants"]["staged_elements"]
    return result

def linear_fp64_contract() -> dict:
    """Explicit contract for graphs retaining the scalar biased linear provider."""
    return {
        "op": "linear_rows_checked",
        "template_ops": [
            "linear_rows_checked"
        ],
        "phases": {
            "prefill": {
                "contract_id": "linear_rows_checked_f32_scalar_fp64_accumulation",
                "validation": "validated",
                "evidence": "tests/test_v8_linear_rows_oracle.py"
            }
        },
        "checkpoint": {
            "id": "checked.linear_rows_checked",
            "producer": "linear_rows_checked",
            "logical_layout": "token_major",
            "axis_names": [
                "token",
                "channel"
            ]
        },
        "operation_interface": "linear.row_major.checked.fp32.v1"
    }


def linear(name: str, source: str, output: str, input_width: int,
           output_width: int, rows: int, prefix: str) -> dict:
    return {
        "id": name, "op": "linear_rows_checked",
        "kernel": "linear_rows_checked_f32", "returns_status": True,
        "weight_refs": {"weight": f"{prefix}.weight", "bias": f"{prefix}.bias"},
        "graph_slots": {"inputs": {"input": source},
                        "outputs": {"output": output}},
        "params": {"M": rows, "K": input_width, "N": output_width,
                   "call_constants": {
                       "linear_input_elements": rows * input_width,
                       "linear_input_stride": input_width,
                       "linear_weight_elements": input_width * output_width,
                       "linear_weight_stride": input_width,
                       "linear_bias_elements": output_width,
                       "linear_output_elements": rows * output_width,
                       "linear_output_stride": output_width,
                       "linear_rows": rows,
                       "linear_input_channels": input_width,
                       "linear_output_channels": output_width}}}


def sigmoid_router_graph(name, rows, width, experts, top_k, scale, gate_weight, correction_bias):
    """Declare single-group routing: correction bias affects selection, not mixing."""
    shapes = {"hidden": [rows, width], "logits": [rows, experts],
              "indices": [rows, top_k], "route_weights": [rows, top_k]}
    gate = linear("logits", "external:hidden", "logits", width, experts, rows, "router")
    gate.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32",
                weight_refs={"weight": gate_weight})
    del gate["params"]["call_constants"]["linear_bias_elements"]
    route = {
        "id": "routes", "op": "sigmoid_topk_router_checked",
        "kernel": "sigmoid_topk_router_weight_bias_checked_f32", "returns_status": True,
        "graph_slots": {"inputs": {"logits": "logits"},
                        "outputs": {"indices": "indices", "weights": "route_weights"}},
        "weight_refs": {"bias": correction_bias},
        "params": {"R": rows, "E": experts, "K": top_k, "route_scale": scale, "call_constants": {
            "logits_elements": rows * experts, "bias_elements": experts, "indices_elements": rows * top_k,
            "weights_elements": rows * top_k, "rows": rows, "experts": experts, "top_k": top_k,
        }},
    }
    graph = {
        "version": 3, "name": name, "family": "bounded_graph", "checked_native_entry": True,
        "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": {key: {"shape": shape} for key, shape in shapes.items()},
        "activation_bindings": {key: key for key in shapes},
        "native_entry": {
            "function": f"ck_{name}",
            "params": [{"c_type": "uint8_t *", "name": "arena"},
                       {"c_type": "size_t", "name": "arena_bytes"}],
            "arena": {"pointer": "arena", "bytes": "arena_bytes"},
        },
        "sequence": ["block"],
        "block_types": {"block": {
            "sequence": ["header", "body", "footer"], "header": [], "footer": [],
            "body": {"type": "dense", "ops": [gate, route]},
        }},
    }
    config = dict(num_layers=1, embed_dim=width, num_heads=1, num_kv_heads=1, head_dim=width,
                  intermediate_size=experts, context_length=rows, max_seq_len=rows,
                  activation_buffer_dtypes={**dict.fromkeys(shapes, "fp32"), "indices": "i32"})
    weights = {gate_weight: ([experts, width], "F32"), correction_bias: ([experts], "F32")}
    return graph, config, weights



def slice_bf16(name, source, total, offset, elements):
    provider = "slice_bf16_checked"
    return {"id": name, "op": provider, "kernel": provider, "returns_status": True,
            "graph_slots": {"inputs": {"input": source}, "outputs": {"out": name}},
            "params": {"S": total, "N": elements, "call_constants": {
                "input_elements": total, "offset": offset, "elements": elements,
            }}}


def concat_bf16(name, left, right, left_width, right_width, *, rows=1):
    provider = "concat_features_bf16_checked"
    total = left_width + right_width
    return {"id": name, "op": provider, "kernel": provider, "returns_status": True,
            "graph_slots": {"inputs": {"left": left, "right": right}, "outputs": {"out": name}},
            "params": {"R": rows, "A": left_width, "B": right_width, "C": total, "call_constants": {
                "rows": rows, "left_width": left_width, "right_width": right_width, "out_width": total,
                "left_elements": rows * left_width, "right_elements": rows * right_width,
                "out_elements": rows * total,
            }}}


def bind_runtime_scalars(op: dict, **bindings: str) -> None:
    op["consumes_runtime_lengths"] = sorted(set(bindings.values()))
    op["runtime_scalar_bindings"] = bindings
    constants = op["params"]["call_constants"]
    for argument in bindings:
        if argument not in constants:
            raise ValueError(f"{op['id']} has no scalar ABI argument {argument}")
        del constants[argument]


def runtime_extent(op_id: str, kind: str, source: str, target: str,
            output: str, *, offset: int = 0, factor: int = 1,
            capacity: int) -> dict:
    if kind == "runtime_extent_sum":
        return {
            "id": op_id, "op": kind, "kernel": "runtime_extent_sum_i32",
            "returns_status": True,
            "produces_runtime_lengths": {target: "valid_extent"},
            "graph_slots": {"inputs": {"values": "external:" + source},
                            "outputs": {"valid_extent": output}},
        }
    if kind not in ("runtime_extent_affine", "runtime_extent_scale"):
        raise ValueError("unsupported extent derivation")
    argument = ("extent_affine_source" if kind == "runtime_extent_affine"
                else "extent_scale_source")
    constants = ({"extent_affine_factor": factor,
                  "extent_affine_offset": offset,
                  "extent_affine_capacity": capacity} if kind == "runtime_extent_affine"
                 else {"extent_scale_factor": factor,
                       "extent_scale_capacity": capacity})
    return {
        "id": op_id, "op": kind, "kernel": kind + "_i32",
        "returns_status": True,
        "consumes_runtime_lengths": [source],
        "produces_runtime_lengths": {target: "valid_extent"},
        "runtime_scalar_bindings": {argument: source},
        "params": {"call_constants": constants},
        "graph_slots": {"inputs": {}, "outputs": {"valid_extent": output}},
    }



def declared_f32_weight_shapes(graph):
    """Shapes for the supported checked table, row and positional interfaces.

    This is an explicit bounded authoring adapter, not shape inference for all
    kernel maps. Unknown weight ports and inconsistent shared weights reject.
    """
    shapes={}
    for block in graph['block_types'].values():
        for op in block.get('body',{}).get('ops',[]):
            for port,name in op.get('weight_refs',{}).items():
                p=op['params']
                if port=='table':shape=[p['V'],p['C']]
                elif port in ('gamma','frequencies'):shape=[p['C']]
                elif port=='positions':shape=[p['R']]
                elif port=='bias':shape=[p['N']]
                elif port=='weight':shape=[p['N'],p['K']]
                else:raise ValueError('unsupported declared weight port: '+port)
                if any(type(n) is not int or n<1 for n in shape):raise ValueError('invalid declared weight shape')
                if name in shapes and shapes[name]!=shape:raise ValueError('conflicting shapes for shared weight '+name)
                shapes[name]=shape
    return shapes


def execution_port(graph,buffer,*,leading_slice=None):
    """Declare a named port; the compiler independently validates its shape/ABI."""
    shape=list(graph['activation_buffers'][buffer]['shape'])
    result={'buffer':buffer,'shape':shape}
    if leading_slice is not None:
        start,length=leading_slice
        result['slice']={'axis':0,'start':start,'length':length};shape[0]=length
    return result


def indexed_scaled_dot(name, left, right, indices, output, *, groups, rows, channels, scale):
    """Declare scaled scores against a per-row owner in a checked left matrix."""
    kind = "indexed_scaled_dot_rows_checked"
    return {
        "id": name, "op": kind, "kernel": kind + "_f32", "returns_status": True,
        "graph_slots": {"inputs": {"left": left, "right": right, "indices": indices},
                        "outputs": {"output": output}},
        "params": {"G": groups, "R": rows, "C": channels, "X": rows,
                   "scale": scale, "call_constants": {
                       "left_elements": groups * channels, "right_elements": rows * channels,
                       "indices_elements": rows, "output_elements": rows, "scratch_elements": rows,
                       "groups": groups, "rows": rows, "channels": channels,
                   }},
    }


class Graph:
    def __init__(self, name, rows, width, heads, inner):
        self.rows = rows
        self.weights = {}
        self.buffers = {"input": {"shape": [rows, width]}}
        self.ops = []
        self.circuit = {
            "version": 3, "name": name, "family": "bounded_graph", "checked_native_entry": True,
            "contract": {"runtime_invariants": {
                "inference_only": True, "tokens": rows, "width": width, "heads": heads, "inner": inner,
                "mult": 1,
            }},
            "activation_buffers": self.buffers,
            "sequence": ["block"],
            "block_types": {"block": {
                "sequence": ["header", "body", "footer"], "header": [], "footer": [],
                "body": {"type": "dense", "ops": self.ops},
            }},
            "native_entry": {"function": "ck_" + name, "params": [
                {"c_type": "uint8_t *", "name": "arena"}, {"c_type": "size_t", "name": "arena_bytes"}],
                "arena": {"pointer": "arena", "bytes": "arena_bytes"}},
        }

    def op(self, name, operation, kernel, sources, width, scalars, *, refs=None, **params):
        self.buffers[name] = {"shape": [self.rows, width]}
        node = {"id": name, "op": operation, "kernel": kernel, "returns_status": True,
                "graph_slots": {"inputs": sources, "outputs": {"output": name}},
                "params": {**params, "call_constants": scalars}}
        if kernel is None:
            del node["kernel"]
        if refs:
            node["weight_refs"] = refs
        self.ops.append(node)

    def weight(self, name, *shape):
        self.weights[name] = (list(shape), "F32")
        return name

    def project(self, name, source, k, n, key, *, rows=None):
        rows = self.rows if rows is None else rows
        self.weight(key + ".weight", n, k)
        self.weight(key + ".bias", n)
        self.buffers[name] = {"shape": [rows, n]}
        self.ops.append(linear(name, source, name, k, n, rows, key))

    def project_bf16_weight(self, name, source, k, n, key):
        """BF16 matrix, FP32 bias and activations, with explicit provider scratch."""
        t = self.rows
        stage = (k + t) * n
        self.weights[key + ".weight"] = ([n, k], "BF16")
        self.op(name, "linear_rows_checked", "linear_rows_bf16_weight_checked_f32",
                {"input": source}, n,
                dict(linear_rows=t, linear_input_channels=k, linear_output_channels=n,
                     linear_input_elements=t*k, linear_weight_elements=k*n,
                     linear_bias_elements=n, linear_output_elements=t*n, stage_elements=stage),
                refs={"weight": key + ".weight", "bias": self.weight(key + ".bias", n)},
                M=t, K=k, N=n, X=stage)

    def norm(self, name, source, width, key, *, epsilon=1e-5):
        count, scratch = self.rows * width, self.rows * (width + 2)
        self.op(name, "layernorm_rows_param_checked", "layernorm_rows_checked_param_epsilon_f32",
                {"input": source}, width, {
                    "norm_input_elements": count, "norm_input_stride": width,
                    "norm_gamma_elements": width, "norm_beta_elements": width,
                    "norm_output_elements": count, "norm_output_stride": width,
                    "norm_scratch_elements": scratch, "norm_rows": self.rows, "norm_channels": width,
                }, refs={"gamma": self.weight(key + ".weight", width),
                         "beta": self.weight(key + ".bias", width)},
                M=self.rows, C=width, Q=scratch, epsilon=epsilon)

    def add(self, name, left, right, width):
        count = self.rows * width
        self.op(name, "add_rows_checked", "add_rows_checked_f32", {"left": left, "right": right},
                width, {"left_elements": count, "right_elements": count, "output_elements": count,
                        "elements": count}, N=count)

    def finish(self):
        self.circuit["activation_bindings"] = {key: key for key in self.buffers}
        return self


def select_contiguous_sgemm(op):
    """Select LP64 SGEMM only for a checked, tightly packed FP32 projection."""
    _select_contiguous_f32_linear(op, "linear_rows_sgemm_checked_f32")


def select_contiguous_panel32(op):
    """Select the ordered FP32 panel provider for complete output tiles."""
    if op["params"]["N"] % 32:
        raise ValueError("panel32 requires complete output tiles")
    _select_contiguous_f32_linear(op, "linear_rows_panel32_checked_f32")


def _select_contiguous_f32_linear(op, provider):
    params = op["params"]
    constants = params["call_constants"]
    if op.get("kernel") != "linear_rows_checked_f32" or any(
        constants[f"linear_{role}_stride"] != params[dimension]
        for role, dimension in (("input", "K"), ("weight", "K"), ("output", "N"))
    ):
        raise ValueError("projection provider requires contiguous FP32 rows")
    op["kernel"] = provider
    for role in ("input", "weight", "output"):
        del constants[f"linear_{role}_stride"]
    constants["stage_elements"] = constants["linear_output_elements"]


def normalized_pair(g, width, epsilon, norm_keys):
    """Start a draft graph with independent RMS norms and an embedding-first join."""
    import math

    if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("invalid normalization epsilon")
    rows = g.rows
    del g.buffers["input"]
    elements = rows * width
    for source, role in (("embedding", "enorm"), ("hidden", "hnorm")):
        g.buffers[source] = {"shape": [rows, width]}
        g.op(
            role,
            "rmsnorm_rows_checked",
            None,
            {"input": "external:" + source},
            width,
            {
                "input_elements": elements,
                "input_stride": width,
                "gamma_elements": width,
                "output_elements": elements,
                "output_stride": width,
                "rows": rows,
                "width": width,
            },
            refs={"gamma": g.weight(norm_keys[role], width)},
            R=rows,
            C=width,
            eps=epsilon,
        )
    g.op(
        "joined",
        "concat_feature_rows_checked",
        "concat_feature_rows_checked_f32",
        {"left": "enorm", "right": "hnorm"},
        2 * width,
        {
            "left_elements": elements,
            "right_elements": elements,
            "output_elements": 2 * elements,
            "rows": rows,
            "left_width": width,
            "right_width": width,
            "width": 2 * width,
        },
        R=rows,
        L=width,
        C=width,
        J=2 * width,
    )


def nextn_f32_ingress(rows, width, epsilon, prefix):
    """Consume selected, position-masked embeddings and previous hidden rows."""
    if type(rows) is not int or rows < 1 or type(width) is not int or width < 1:
        raise ValueError("invalid draft dimensions")
    g = Graph("nextn_f32_ingress", rows, width, 1, 2 * width)
    block = g.circuit["block_types"]["block"]
    g.ops = block["header"]
    normalized_pair(g, width, epsilon, {k: prefix + k + ".weight" for k in ("enorm", "hnorm")})
    g.ops = block["body"]["ops"]
    g.buffers["projected"] = {"shape": [rows, width]}
    op = linear("projected", "joined", "projected", 2 * width, width, rows, "eh_proj")
    op.update(op="linear_rows_no_bias_scalar_fp64", kernel="linear_rows_checked_no_bias_f32",
              weight_refs={"weight": g.weight(prefix + "eh_proj.weight", width, 2 * width)})
    del op["params"]["call_constants"]["linear_bias_elements"]
    g.ops.append(op)
    return g.finish()
