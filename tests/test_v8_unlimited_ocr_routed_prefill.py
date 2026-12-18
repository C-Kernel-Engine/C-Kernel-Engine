"""Generated routed prefill with full-softmax weights and BF16 expert staging."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_unlimited_ocr_clip import bits, fp32
from tests.test_v8_unlimited_ocr_dense_prefill import (
    build as build_dense, checked, oracle_block, prefill_ranges, released_weights,
)
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.unlimited_ocr_decoder_v8 import unlimited_ocr_routed_prefill_circuit


def build(folder, rows, width, heads, inner, experts, top_k, weights):
    graph = unlimited_ocr_routed_prefill_circuit(rows,width,heads,inner,experts,top_k)
    dtypes = dict.fromkeys(graph["activation_buffers"],"bf16")
    dtypes.update(ranges="i32",ids="i32",scores="fp32",router_logits="fp32",router_input="fp32")
    return compile_checked_weight_graph(
        folder,graph,weights,{name: (list(value.shape),"F32" if name == "mlp.gate.weight" else "BF16")
                             for name,value in weights.items()},
        source_config={"num_layers": 1,"embed_dim": width,"head_dim": width//heads,
                       "intermediate_size": inner,"num_heads": heads,"num_kv_heads": heads,
                       "context_length": rows,"max_seq_len": rows,"activation_buffer_dtypes": dtypes},
    )


def set_inputs(view, hidden, cosine, sine):
    view("hidden",np.uint16)[:] = hidden
    view("ranges",np.int32)[:] = prefill_ranges(len(hidden))
    view("cosine",np.uint16)[:] = cosine
    view("sine",np.uint16)[:] = sine


def test_generated_routes_keep_full_softmax_mass_and_sum_once(tmp_path):
    rows,width,heads,inner,experts,top_k = 3,4,1,2,4,2
    rng = np.random.default_rng(1361)
    weights = {
        **{name+".weight": bits(np.ones(width)) for name in ("input_layernorm","post_attention_layernorm")},
        **{"self_attn."+role+"_proj.weight": bits(np.zeros((width,width))) for role in ("q","k","v","o")},
        "mlp.gate.weight": np.array([[0.125,0,0,0],[0,0.25,0,0],[0,0,0.5,0],[0,0,0,1]],np.float32),
        "mlp.experts.gate_up": bits(rng.normal(0,0.5,(experts,2*inner,width))),
        "mlp.experts.down": bits(rng.normal(0,0.5,(experts,width,inner))),
        **{"mlp.shared_experts."+role+"_proj.weight": bits(rng.normal(0,0.25,(width,width)))
           for role in ("gate","up","down")},
    }
    hidden = bits([[1,2,3,4],[-1,-2,3,0],[0,-1,2,-3]])
    fn,arena,view,_ = build(tmp_path,rows,width,heads,inner,experts,top_k,weights)
    set_inputs(view,hidden,bits(np.ones((rows,width//2))),bits(np.zeros((rows,width//2))))
    assert fn(arena,len(arena)) == 0
    norm = fp32(view("post_attention_layernorm",np.uint16))
    logits = norm @ weights["mlp.gate.weight"].T
    exp = np.exp(logits-logits.max(1,keepdims=True))
    probabilities = exp / exp.sum(1,keepdims=True)
    ids = np.argsort(-probabilities,axis=1,kind="stable")[:,:top_k]
    mass = np.take_along_axis(probabilities,ids,axis=1)
    np.testing.assert_array_equal(view("ids",np.int32),ids)
    np.testing.assert_allclose(view("scores",np.float32),mass,atol=1e-7,rtol=0)
    assert np.all(mass.sum(1) < 0.99)

    def project(x,w):
        return fp32(bits(x.astype(np.float64) @ fp32(w).T.astype(np.float64)))

    def activate(gate,up):
        silu = fp32(bits(gate/(1+np.exp(-gate))))
        return fp32(bits(silu*up))

    unweighted = []
    for row, selected in enumerate(ids):
        values = []
        for i in selected:
            gate,up = np.split(project(norm[row],weights["mlp.experts.gate_up"][i]),2)
            values.append(project(activate(gate,up),weights["mlp.experts.down"][i]))
        unweighted.append(values)
    unweighted = np.asarray(unweighted)
    np.testing.assert_array_equal(view("routes",np.uint16),bits(unweighted))
    routed = bits((unweighted*mass[:,:,None]).sum(1))
    np.testing.assert_array_equal(view("routed",np.uint16),routed)
    assert not np.array_equal(routed,bits((unweighted*(mass/mass.sum(1,keepdims=True))[:,:,None]).sum(1)))
    gate,up,down = (weights["mlp.shared_experts."+role+"_proj.weight"] for role in ("gate","up","down"))
    shared = project(activate(project(norm,gate),project(norm,up)),down)
    expected = bits(fp32(hidden)+fp32(bits(fp32(routed)+shared)))
    np.testing.assert_array_equal(view("output",np.uint16),expected)


def weights_layer1(root):
    header = checked(root/"unlimited-ocr-sam-full"/"header.json",
                     "734fc1d13a67e9db0da68614c8f8c58d8bdde098404cdda6face2c50129c21a5")
    file = checked(root/"unlimited-ocr-decoder-block1.bf16",
                   "0d7a1f300d7c218ba4595ba60a4c2b1eb815ff19188f974690eca1701dd24f8c")
    entries = json.loads(header.read_bytes())
    raw = np.memmap(file,dtype="<u2",mode="r")

    def tensor(name):
        entry = entries["model.layers.1."+name]
        start,end = [offset+334640-727955760 for offset in entry["data_offsets"]]
        if entry["dtype"] != "BF16" or not 0 <= start < end <= raw.nbytes or (start | end) & 1:
            raise ValueError(f"invalid pinned layer 1 tensor: {name}")
        return raw[start//2:end//2].astype(np.uint16).reshape(entry["shape"])

    names = [n.removeprefix("model.layers.1.") for n in entries
             if n.startswith("model.layers.1.") and not n.startswith("model.layers.1.mlp.experts.")]
    weights = {name: tensor(name) for name in names}
    weights["mlp.gate.weight"] = fp32(weights["mlp.gate.weight"])
    weights["mlp.experts.gate_up"] = np.stack([
        np.concatenate([tensor(f"mlp.experts.{i}.{role}_proj.weight") for role in ("gate","up")])
        for i in range(64)])
    weights["mlp.experts.down"] = np.stack([tensor(f"mlp.experts.{i}.down_proj.weight") for i in range(64)])
    return weights


def oracle_moe(torch, x, weights, *, router_projection=None):
    def bf(name):
        return torch.from_numpy(weights[name]).view(torch.bfloat16)

    gate_weight = torch.from_numpy(weights["mlp.gate.weight"])
    logits = (torch.nn.functional.linear(x.float(), gate_weight) if router_projection is None
              else router_projection(torch, x, gate_weight))
    scores,ids = torch.topk(logits.softmax(-1),6,sorted=False)
    packed,down = bf("mlp.experts.gate_up"),bf("mlp.experts.down")
    routes = x.new_empty((x.shape[0],6,1280))
    for expert in ids.unique().tolist():
        row,slot = torch.where(ids == expert)
        gate,up = torch.nn.functional.linear(x[row],packed[expert]).chunk(2,dim=-1)
        routes[row,slot] = torch.nn.functional.linear(torch.nn.functional.silu(gate)*up,down[expert])
    routed = (routes.float()*scores[...,None]).sum(1).bfloat16()
    shared = [torch.nn.functional.linear(x,bf(f"mlp.shared_experts.{role}_proj.weight")) for role in ("gate","up")]
    out = routed + torch.nn.functional.linear(torch.nn.functional.silu(shared[0])*shared[1],
                                               bf("mlp.shared_experts.down_proj.weight"))
    return out,ids,scores,routes


def test_pinned_routed_prefill_on_generated_receipt_hidden(tmp_path):
    directory = os.getenv("CK_UNLIMITED_OCR_ROUTED_FIXTURES")
    if not directory:
        pytest.skip("optional pinned routed layer and receipt inputs not configured")
    import torch

    root = Path(directory)
    archive = checked(root/"unlimited-ocr-projection-perf"/"receipt-independent-visual-prefix.npz",
                      "31a3b7a413859b8ecbe9a7891b48badc33776da3cb651d3d1ff0ef3251f3f9c6")
    bos = checked(root/"unlimited-ocr-bos.bf16",
                  "05b319432f4bf3eaf19238624be97c9bb89391ec0865d6ee0581de5c08bc6a92")
    # Keep the full contiguous causal prefix geometry and all 64 experts.
    with np.load(archive,allow_pickle=False) as data:
        image = np.concatenate((np.fromfile(bos,dtype="<u2").reshape(1,1280),data["cke"])).astype(np.uint16)
    rows = len(image)
    positions = torch.arange(rows,dtype=torch.float32)
    dense_weights, routed_weights = released_weights(root), weights_layer1(root)
    dense_dir,routed_dir = tmp_path/"dense",tmp_path/"routed"
    dense_dir.mkdir()
    routed_dir.mkdir()
    with torch.inference_mode():
        _,cos,sin = oracle_block(torch,torch.from_numpy(image).view(torch.bfloat16),dense_weights,positions)
    cos,sin = (x.view(torch.uint16).numpy() for x in (cos,sin))
    fn,arena,view,_ = build_dense(dense_dir,rows,1280,10,6848,dense_weights)
    set_inputs(view,image,cos,sin)
    assert fn(arena,len(arena)) == 0
    hidden = view("output",np.uint16).copy()
    del fn,arena,view
    fn,arena,view,_ = build(routed_dir,rows,1280,10,896,64,6,routed_weights)
    set_inputs(view,hidden,cos,sin)
    assert fn(arena,len(arena)) == 0

    captured_norm = view("post_attention_layernorm",np.uint16).copy()
    with torch.inference_mode():
        expected,ref_ids,ref_scores,ref_routes = oracle_moe(
            torch,torch.from_numpy(captured_norm).view(torch.bfloat16),routed_weights)
        connected,*_ = oracle_block(torch,torch.from_numpy(hidden).view(torch.bfloat16),routed_weights,
                                    positions,ffn=lambda x: oracle_moe(torch,x,routed_weights)[0])
    native_ids = view("ids",np.int32)
    order = np.argsort(native_ids,axis=1)
    ref_order = ref_ids.argsort(dim=1)
    np.testing.assert_array_equal(np.take_along_axis(native_ids,order,axis=1),ref_ids.gather(1,ref_order).numpy())
    np.testing.assert_allclose(np.take_along_axis(view("scores",np.float32),order,axis=1),
                               ref_scores.gather(1,ref_order).numpy(),atol=1e-6,rtol=1e-5)
    routes = fp32(np.take_along_axis(view("routes",np.uint16),order[:,:,None],axis=1))
    ref = ref_routes.gather(1,ref_order[...,None].expand_as(ref_routes)).float().numpy()
    for label,native,oracle in (("identical-input routes",routes,ref),
                                ("identical-input MoE",fp32(view("ffn",np.uint16)),expected.float().numpy()),
                                ("connected layer 1",fp32(view("output",np.uint16)),connected.float().numpy())):
        delta = native.astype(np.float64)-oracle
        maximum,rmse = np.abs(delta).max(),np.sqrt(np.mean(delta**2))
        print(f"{label}: max_abs={maximum:.9g} rmse={rmse:.9g}")
        assert maximum <= 0.0625 and rmse <= 0.004
