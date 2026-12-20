"""Bounded Unlimited-OCR prefill and single-token cached decoder circuits."""

from version.v8.scripts.checked_circuit_authoring_v8 import linear, select_bf16_projection_reduction
from version.v8.scripts.sam_attention_circuit_v8 import _op, _projection


def unlimited_ocr_dense_prefill_circuit(rows, width=1280, heads=10, inner=6848):
    return _prefill_block(rows,width,heads,inner)


def unlimited_ocr_routed_prefill_circuit(rows, width=1280, heads=10, inner=896,
                                        experts=64, top_k=6, shared=2):
    if (any(type(n) is not int or n < 1 for n in (experts,top_k,shared))
            or experts > 64 or top_k > experts or shared > 2):
        raise ValueError("unsupported routed prefill geometry")
    return _prefill_block(rows,width,heads,inner,(experts,top_k,shared))


def _prefill_block(rows, width, heads, inner, routing=None, *, past_rows=0, ring=False):
    if (any(type(n) is not int or n < 1 for n in (rows, width, heads, inner))
            or rows > 1060 or width > 1280 or heads > 32 or inner > 6848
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
    memory = past_rows + rows
    if past_rows:
        def append(kind, current):
            past, target = "past_"+kind, "attention_"+kind
            old, total = past_rows*width,memory*width
            shapes[past],shapes[target] = [past_rows,width],[memory,width]
            op = "concat_features_bf16_checked"
            ops.append(_op(op,target,{"left": "external:"+past,"right": current},{"out": target},
                           {"R": 1,"A": old,"B": elements,"C": total},
                           {"rows": 1,"left_width": old,"right_width": elements,"out_width": total,
                            "left_elements": old,"right_elements": elements,"out_elements": total}))
            if not ring:
                return target
            ordered = target+"_ordered"
            shapes["cache_indices"],shapes[ordered] = [past_rows],[past_rows,width]
            op = "gather_rows_bf16_checked"
            ops.append(_op(op,ordered,{"input": target,"indices": "external:cache_indices"},{"output": ordered},
                           {"R": memory,"S": past_rows,"D": width},
                           {"input_rows": memory,"output_rows": past_rows,"width": width,
                            "input_elements": total,"index_elements": past_rows,"output_elements": old}))
            return ordered

        k,v = append("key",k),append("value",v)
        if ring:
            memory = past_rows
    scratch = memory + elements
    context = emit("attention_packed_scalar_fp64","context",
                   {"query": q,"key": k,"value": v,"ranges": "external:ranges"},
                   {"Q": rows,"S": memory,"H": heads,"G": heads,"D": dim,"X": scratch,"scale": dim**-0.5},
                   {"query_elements": elements,"key_elements": memory*width,"value_elements": memory*width,
                    "output_elements": elements,"scratch_elements": scratch,"range_elements": rows*4,
                    "query_tokens": rows,"memory_tokens": memory,"heads": heads,"kv_heads": heads,"head_dim": dim},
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
        logits.update(op="linear_rows_no_bias_scalar_fp64",kernel="linear_rows_checked_no_bias_f32")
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


def unlimited_ocr_prefill_logits_circuit(rows, width=1280, heads=10, dense_inner=6848,
                                        inner=896, experts=64, top_k=6, layers=12, vocab=129280,
                                        *, retain_kv=False, projection_reduction="fp64"):
    """Generate last-position prefill logits and optionally retain each layer's K/V."""
    return _decoder_logits(rows,width,heads,dense_inner,inner,experts,top_k,layers,vocab,
                           retain_kv=retain_kv,past_rows=0,projection_reduction=projection_reduction)


def unlimited_ocr_cached_logits_circuit(past_rows, width=1280, heads=10, dense_inner=6848,
                                        inner=896, experts=64, top_k=6, layers=12, vocab=129280, *, tree64=False):
    """Consume explicit fixed-length BF16 K/V for one token. Ranges select live history and the appended row."""
    if type(past_rows) is not int or not 1 <= past_rows < 32768:
        raise ValueError("unsupported past K/V extent")
    graph = _decoder_logits(1,width,heads,dense_inner,inner,experts,top_k,layers,vocab,
                           retain_kv=True,past_rows=past_rows,projection_reduction="tree64" if tree64 else "fp64")
    if tree64:
        if (width // heads) % 64:
            raise ValueError("tree64 requires multiples of 64 for heads")
        providers = {
            "attention_ranges_checked_bf16": "attention_ranges_checked_bf16_tree64",
            "linear_rows_checked_no_bias_f32": "linear_rows_checked_no_bias_lanes8_f32",
            "full_softmax_topk_unrenormalized_f32_checked": "full_softmax_topk_unrenormalized_lanes8_f32_checked",
        }
        for op in graph["block_types"]["block"]["body"]["ops"]:
            if op["kernel"] in providers:
                if op["kernel"] == "attention_ranges_checked_bf16":
                    op["op"] = "attention_packed_tree64"
                elif op["kernel"] == "linear_rows_checked_no_bias_f32":
                    op["op"] = "linear_rows_no_bias_fma_lanes8"
                op["kernel"] = providers[op["kernel"]]
    return graph


def unlimited_ocr_ring_logits_circuit(prompt_rows, window=128, **geometry):
    """Build one-token continuation with fixed prompt and generated-tail storage."""
    ring_tail_layout(prompt_rows,window,0)
    fields = {"width": 1280,"heads": 10,"dense_inner": 6848,"inner": 896,
              "experts": 64,"top_k": 6,"layers": 12,"vocab": 129280}
    if geometry.keys() - fields.keys():
        raise ValueError("unknown ring decoder geometry")
    return _decoder_logits(1,**(fields | geometry),retain_kv=True,past_rows=prompt_rows+window,ring=True)


def ring_tail_layout(prompt_rows, window, generated):
    """Return physical gather indices, visible rows, and the next tail slot."""
    if (any(type(n) is not int for n in (prompt_rows,window,generated))
            or prompt_rows < 1 or window < 1 or prompt_rows+window > 4096 or generated < 0):
        raise ValueError("unsupported ring cache geometry")
    capacity = prompt_rows+window
    slot = prompt_rows + generated % window
    indices = list(range(capacity))
    indices[slot] = capacity
    return indices,prompt_rows+min(generated+1,window),slot


def _decoder_logits(rows,width,heads,dense_inner,inner,experts,top_k,layers,vocab,*,retain_kv,past_rows,ring=False,
                    projection_reduction="fp64"):
    if (type(layers) is not int or not 2 <= layers <= 12
            or type(vocab) is not int or not 1 <= vocab <= 129280):
        raise ValueError("unsupported prefill readout geometry")
    if (any(type(n) is not int or n < 1 for n in (experts,top_k))
            or experts > 64 or top_k > experts):
        raise ValueError("unsupported routed prefill geometry")
    graph = _prefill_block(rows,width,heads,dense_inner,past_rows=past_rows,ring=ring)
    routed = _prefill_block(rows,width,heads,inner,(experts,top_k,2),past_rows=past_rows,ring=ring)
    kind = "ring" if ring else "cached" if past_rows else "prefill"
    graph.update(name=f"unlimited_ocr_{kind}_logits")
    graph["native_entry"]["function"] = "ck_"+graph["name"]
    shapes,bindings = graph["activation_buffers"],graph["activation_bindings"]
    ops = graph["block_types"]["block"]["body"]["ops"]
    for op in ops:
        if "weight_refs" in op:
            op["weight_refs"] = {port: "layers.0."+name for port,name in op["weight_refs"].items()}

    previous = "output"
    external = {"cosine","sine","ranges"}
    if ring:
        external.add("cache_indices")
    kv = {"positioned_k","v"} if retain_kv else set()
    past = {"past_key","past_value"} if past_rows else set()
    for layer in range(1,layers):
        scope = f"layer_{layer}__"
        for name,shape in routed["activation_buffers"].items():
            if name not in external | {"hidden"}:
                storage = scope+name if name in kv | past else "moe_"+name
                shapes.setdefault(storage,shape)
                bindings[scope+name] = storage

        def source(name):
            if name == "external:hidden":
                return previous
            if name.removeprefix("external:") in past and name.startswith("external:"):
                return "external:"+scope+name.removeprefix("external:")
            return name if name.startswith("external:") else scope+name

        for op in routed["block_types"]["block"]["body"]["ops"]:
            slots = op["graph_slots"]
            wiring = {"inputs": {port: source(name) for port,name in slots["inputs"].items()},
                      "outputs": {port: scope+name for port,name in slots["outputs"].items()}}
            node = {**op,"id": scope+op["id"],"graph_slots": wiring}
            if "weight_refs" in op:
                node["weight_refs"] = {port: f"layers.{layer}."+name for port,name in op["weight_refs"].items()}
            ops.append(node)
        previous = scope+"output"

    for name,n in (("last_hidden",width),("final_norm",width),("vocab_bf16",vocab),("logits",vocab)):
        shapes[name] = {"shape": [1,n]}
        bindings[name] = name
    ops.extend((
        _op("slice_bf16_checked","last_hidden",{"input": previous},{"out": "last_hidden"},
            {"S": rows*width,"N": width},{"input_elements": rows*width,"offset": (rows-1)*width,"elements": width}),
        _op("rmsnorm_rows_bf16_checked","final_norm",{"input": "last_hidden"},{"output": "final_norm"},
            {"M": 1,"K": width,"epsilon": 1e-6},
            {"input_elements": width,"gamma_elements": width,"output_elements": width,
             "work_elements": 2*width,"rows": 1,"width": width},gamma="norm.weight"),
        _projection("final_norm","vocab_bf16",1,width,vocab,"lm_head",bias=False),
        _op("widen_bf16_checked","logits",{"input": "vocab_bf16"},{"out": "logits"},
            {"N": vocab},{"elements": vocab}),
    ))
    select_bf16_projection_reduction(ops, projection_reduction)
    return graph


def prefill_logits_dtypes(graph):
    dtypes = dict.fromkeys(graph["activation_buffers"],"bf16")
    dtypes.update(ranges="i32",moe_ids="i32",moe_scores="fp32",moe_router_logits="fp32",
                  moe_router_input="fp32",logits="fp32")
    if "cache_indices" in dtypes:
        dtypes["cache_indices"] = "i32"
    return dtypes
