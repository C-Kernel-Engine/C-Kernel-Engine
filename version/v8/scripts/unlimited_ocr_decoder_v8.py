"""Bounded Unlimited-OCR prefill blocks; no decode cache."""

from version.v8.scripts.checked_circuit_authoring_v8 import linear
from version.v8.scripts.sam_attention_circuit_v8 import _op, _projection


def unlimited_ocr_dense_prefill_circuit(rows, width=1280, heads=10, inner=6848):
    return _prefill_block(rows,width,heads,inner)


def unlimited_ocr_routed_prefill_circuit(rows, width=1280, heads=10, inner=896,
                                        experts=64, top_k=6, shared=2):
    if (any(type(n) is not int or n < 1 for n in (experts,top_k,shared))
            or experts > 64 or top_k > experts or shared > 2):
        raise ValueError("unsupported routed prefill geometry")
    return _prefill_block(rows,width,heads,inner,(experts,top_k,shared))


def _prefill_block(rows, width, heads, inner, routing=None):
    if (any(type(n) is not int or n < 1 for n in (rows, width, heads, inner))
            or rows > 512 or width > 1280 or heads > 32 or inner > 6848
            or width % heads or (width // heads) % 2):
        raise ValueError("unsupported dense prefill geometry")
    dim = width // heads
    elements = rows * width
    shapes = {"hidden": [rows,width], "cosine": [rows,dim//2],
              "sine": [rows,dim//2], "ranges": [rows,4]}
    ops = []

    def emit(kind, name, inputs, dims, constants, *, cols=width, out="out", **refs):
        shapes[name] = [rows,cols]
        ops.append(_op(kind,name,inputs,{out: name},dims,constants,**refs))
        return name

    def norm(name, src):
        return emit("rmsnorm_rows_bf16_checked",name,{"input": src},
                    {"M": rows,"K": width,"epsilon": 1e-6},
                    {"input_elements": elements,"gamma_elements": width,"output_elements": elements,
                     "work_elements": elements+width,"rows": rows,"width": width},
                    out="output",gamma=name+".weight")

    def project(name, src, cin, cout, weight):
        shapes[name] = [rows,cout]
        ops.append(_projection(src,name,rows,cin,cout,weight,bias=False))
        return name

    def rotate(name, src):
        return emit("rope_split_tables_bf16_checked",name,
                    {"input": src,"cosine": "external:cosine","sine": "external:sine"},
                    {"T": rows,"H": heads,"D": dim,"U": dim},
                    {"tokens": rows,"heads": heads,"dim": dim,"rotary_dim": dim,
                     "elements": elements,"table_elements": rows*(dim//2)})

    def add(name, left, right):
        return emit("add_bf16_checked",name,{"left": left,"right": right},
                    {"N": elements},{"elements": elements})

    hidden = "external:hidden"
    normalized = norm("input_layernorm",hidden)
    q,k,v = (project(role,normalized,width,width,"self_attn."+role+"_proj") for role in ("q","k","v"))
    q,k = rotate("positioned_q",q),rotate("positioned_k",k)
    scratch = rows + elements
    context = emit("attention_ranges_checked","context",
                   {"query": q,"key": k,"value": v,"ranges": "external:ranges"},
                   {"Q": rows,"S": rows,"H": heads,"G": heads,"D": dim,"X": scratch,"scale": dim**-0.5},
                   {"query_elements": elements,"key_elements": elements,"value_elements": elements,
                    "output_elements": elements,"scratch_elements": scratch,"range_elements": rows*4,
                    "query_tokens": rows,"memory_tokens": rows,"heads": heads,"kv_heads": heads,"head_dim": dim},
                   out="output",kernel="attention_ranges_checked_bf16")
    projected = project("attn_projected",context,width,width,"self_attn.o_proj")
    residual = add("post_attention",hidden,projected)
    normalized = norm("post_attention_layernorm",residual)
    def mlp(stem, size):
        gate = project("gate",normalized,width,size,stem+".gate_proj")
        up = project("up",normalized,width,size,stem+".up_proj")
        gated = emit("swiglu_bf16_checked","gated",{"gate": gate,"up": up},
                     {"N": rows*size},{"elements": rows*size},cols=size)
        return project("down",gated,size,width,stem+".down_proj")

    name = "unlimited_ocr_dense_prefill"
    if routing:
        name = "unlimited_ocr_routed_prefill"
        experts, top_k, shared = routing
        logits_in = emit("widen_bf16_checked","router_input",{"input": normalized},
                         {"N": elements},{"elements": elements})
        shapes.update(router_logits=[rows,experts], ids=[rows,top_k], scores=[rows,top_k],
                      routed=[rows,width], routes=[rows,top_k,width])
        logits = linear("router_logits",logits_in,"router_logits",width,experts,rows,"mlp.gate")
        logits.update(op="linear_rows_checked_no_bias",kernel="linear_rows_checked_no_bias_f32")
        del logits["weight_refs"]["bias"]
        del logits["params"]["call_constants"]["linear_bias_elements"]
        ops.append(logits)
        kind = "full_softmax_topk_unrenormalized_f32_checked"
        ops.append(_op(kind,"route",{"logits": "router_logits"},{"ids": "ids","scores": "scores"},
                       {"R": rows,"E": experts,"K": top_k},
                       {"rows": rows,"experts": experts,"top_k": top_k,
                        "logits_elements": rows*experts,"route_elements": rows*top_k}))
        kind = "routed_swiglu_fp32_route_sum_bf16_checked"
        ops.append(_op(kind,"routed_experts",{"input": normalized,"ids": "ids","scores": "scores"},
                       {"out": "routed","routes": "routes"},
                       {"R": rows,"E": experts,"K": top_k,"H": width,"I": inner},
                       {"rows": rows,"experts": experts,"top_k": top_k,"width": width,"inner": inner,
                        "hidden_elements": elements,"selected_elements": rows*top_k,
                        "route_elements": rows*top_k*width,"gate_elements": experts*2*inner*width,
                        "down_elements": experts*width*inner},
                       gate_up="mlp.experts.gate_up",down="mlp.experts.down"))
        down = add("ffn","routed",mlp("mlp.shared_experts",inner*shared))
    else:
        down = mlp("mlp",inner)
    add("output",residual,down)
    return {
        "version": 3, "name": name, "family": "bounded_graph",
        "checked_native_entry": True, "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": {name: {"shape": shape} for name,shape in shapes.items()},
        "activation_bindings": {name: name for name in shapes},
        "native_entry": {"function": "ck_"+name,
                         "params": [{"c_type": "uint8_t *","name": "arena"},
                                    {"c_type": "size_t","name": "arena_bytes"}],
                         "arena": {"pointer": "arena","bytes": "arena_bytes"}},
        "sequence": ["block"],
        "block_types": {"block": {"sequence": ["header","body","footer"], "header": [],
                                  "body": {"type": "dense","ops": ops},"footer": []}},
    }
