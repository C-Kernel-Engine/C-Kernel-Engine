"""Optional weight-only packing for checked token graphs. All arithmetic at replay is native."""
import copy

from version.v8.scripts.convert_safetensors_to_bump_v8 import packed_weight_bytes


def packed_graph(graph, *, q8_activations=False, q8_experts=False):
    found_experts = False
    g = copy.deepcopy(graph)
    block = g.circuit["block_types"]["block"]
    nodes = block["header"] + block["body"]["ops"] + block["footer"]
    routing = {op["graph_slots"]["inputs"]["logits"] for op in nodes
               if op["op"] in ("sigmoid_topk_router_checked", "grouped_sigmoid_router_checked")}
    for node in nodes:
        if node["id"] in routing:
            continue
        p = node["params"]
        refs = node.get("weight_refs", {})

        def bind(port, dtype="Q8_0"):
            key = refs[port]
            shape, old = g.weights[key]
            if old != "F32":
                raise ValueError("expected unique FP32 source for " + key)
            g.weights[key] = (shape, dtype)
            return packed_weight_bytes(shape, dtype)

        if node.get("kernel") == "audio_text_embedding_token_major_f32":
            node.update(op="embedding_lookup_q8_0_checked", kernel="embedding_lookup_q8_0_checked_f32")
            p["call_constants"] = dict(ids_elements=p["T"], table_bytes=bind("table"),
                                       output_elements=p["T"]*p["C"], tokens=p["T"],
                                       vocabulary=p["V"], width=p["C"])
        elif node.get("kernel") == "linear_rows_checked_no_bias_f32":
            node.update(op="linear_rows_q8_0_checked", kernel="linear_rows_q8_0_checked_f32")
            p["call_constants"] = dict(rows=p["M"], width=p["K"], channels=p["N"],
                                       input_elements=p["M"]*p["K"], output_elements=p["M"]*p["N"],
                                       weight_bytes=bind("weight"))
            if q8_activations:
                node["kernel"] = "linear_rows_q8_0_checked_q8_activation"
                p["call_constants"]["activation_bytes"] = p["M"] * (p["K"] // 32 * 34 + p["N"] * 4)
        elif node.get("kernel") == "routed_swiglu_experts_checked_f32":
            node["kernel"] = "routed_swiglu_experts_checked_q4_k_q8_0"
            found_experts = True
            if q8_experts:
                node["kernel"] += "_q8_activation"
                c = p["call_constants"]
                hidden = packed_weight_bytes([c["hidden_dim"]], "Q8_K")
                down = packed_weight_bytes([c["inner"]], "Q8_0")
                p["W"] += c["top_k"] * ((hidden + down + 3) // 4)
                c["work_elements"] = p["W"]
            size = bind("gate", "Q4_K")
            if bind("up", "Q4_K") != size:
                raise ValueError("inconsistent expert banks")
            p["call_constants"].update(matrix_bytes=size, down_matrix_bytes=bind("down"))
    if q8_experts and not found_experts:
        raise ValueError("Q8 experts require routed SwiGLU")
    return g
