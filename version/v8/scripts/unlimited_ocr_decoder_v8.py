"""Bounded Unlimited-OCR dense prefill block; no decode cache or MoE."""

from version.v8.scripts.sam_attention_circuit_v8 import _op, _projection


def unlimited_ocr_dense_prefill_circuit(rows, width=1280, heads=10, inner=6848):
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
    gate = project("gate",normalized,width,inner,"mlp.gate_proj")
    up = project("up",normalized,width,inner,"mlp.up_proj")
    gated = emit("swiglu_bf16_checked","gated",{"gate": gate,"up": up},
                 {"N": rows*inner},{"elements": rows*inner},cols=inner)
    down = project("down",gated,inner,width,"mlp.down_proj")
    add("output",residual,down)
    return {
        "version": 3, "name": "unlimited_ocr_dense_prefill", "family": "bounded_graph",
        "checked_native_entry": True, "contract": {"runtime_invariants": {"inference_only": True}},
        "activation_buffers": {name: {"shape": shape} for name,shape in shapes.items()},
        "activation_bindings": {name: name for name in shapes},
        "native_entry": {"function": "ck_unlimited_ocr_dense_prefill",
                         "params": [{"c_type": "uint8_t *","name": "arena"},
                                    {"c_type": "size_t","name": "arena_bytes"}],
                         "arena": {"pointer": "arena","bytes": "arena_bytes"}},
        "sequence": ["block"],
        "block_types": {"block": {"sequence": ["header","body","footer"], "header": [],
                                  "body": {"type": "dense","ops": ops},"footer": []}},
    }
