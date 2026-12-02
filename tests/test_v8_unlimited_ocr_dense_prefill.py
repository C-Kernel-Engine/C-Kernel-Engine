import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.test_v8_unlimited_ocr_clip import bits, fp32
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.unlimited_ocr_decoder_v8 import unlimited_ocr_dense_prefill_circuit


def build(folder, rows, width, heads, inner, weights):
    graph = unlimited_ocr_dense_prefill_circuit(rows,width,heads,inner)
    dtypes = dict.fromkeys(graph["activation_buffers"],"bf16")
    dtypes["ranges"] = "i32"
    return compile_checked_weight_graph(
        folder,graph,weights,{name: (list(value.shape),"BF16") for name,value in weights.items()},
        source_config={"num_layers": 1, "embed_dim": width,"head_dim": width//heads,
                       "intermediate_size": inner,"num_heads": heads,"num_kv_heads": heads,
                       "context_length": rows,"max_seq_len": rows,"activation_buffer_dtypes": dtypes},
    )


def prefill_ranges(rows):
    return np.column_stack((np.zeros(rows,dtype=np.int32),np.arange(1,rows+1,dtype=np.int32),
                            np.full(rows,rows,dtype=np.int32),np.full(rows,rows,dtype=np.int32)))


def test_generated_dense_prefill_is_causal_and_rejects_bad_ranges(tmp_path):
    rows,width,heads,inner = 5,8,2,12
    rng = np.random.default_rng(1357)
    weights = {name+".weight": bits(np.ones(width)) for name in ("input_layernorm","post_attention_layernorm")}
    for role in ("q","k","v","o"):
        weights["self_attn."+role+"_proj.weight"] = bits(rng.normal(0,0.25,(width,width)))
    for role,shape in (("gate",(inner,width)),("up",(inner,width)),("down",(width,inner))):
        weights["mlp."+role+"_proj.weight"] = bits(rng.normal(0,0.125,shape))
    fn,arena,view,_ = build(tmp_path,rows,width,heads,inner,weights)
    view("ranges",np.int32)[:] = prefill_ranges(rows)
    view("hidden",np.uint16)[:] = bits(rng.normal(size=(rows,width)))
    view("cosine",np.uint16).fill(bits(1).item())
    view("sine",np.uint16).fill(0)
    assert fn(arena,len(arena)) == 0
    original = view("output",np.uint16).copy()
    assert not np.array_equal(original,view("hidden",np.uint16))
    view("hidden",np.uint16)[-1] = bits(rng.normal(size=width))
    assert fn(arena,len(arena)) == 0
    changed = view("output",np.uint16).copy()
    np.testing.assert_array_equal(changed[:-1],original[:-1])
    assert not np.array_equal(changed[-1],original[-1])
    view("ranges",np.int32)[0,1] = rows+1
    assert fn(arena,len(arena)) != 0
    np.testing.assert_array_equal(view("output",np.uint16),changed)


def checked(path,digest):
    with path.open("rb") as source:
        if hashlib.file_digest(source,"sha256").hexdigest() != digest:
            raise ValueError(f"unexpected pinned input: {path.name}")
    return path


def released_weights(root):
    header = checked(root/"unlimited-ocr-sam-full"/"header.json",
                     "734fc1d13a67e9db0da68614c8f8c58d8bdde098404cdda6face2c50129c21a5")
    file = checked(root/"unlimited-ocr-decoder-block0.bf16",
                   "d50b61c5f1190892e1c9ae777f854c72dbd9b859fb5b3c2bd6dfb71ad59d70ba")
    entries = json.loads(header.read_bytes())
    raw = np.memmap(file,dtype="<u2",mode="r")
    prefix = "model.layers.0."
    result = {}
    for name,entry in entries.items():
        if name.startswith(prefix):
            start,end = [offset+334640-662250800 for offset in entry["data_offsets"]]
            if entry["dtype"] != "BF16" or not 0 <= start < end <= raw.nbytes or (start | end) & 1:
                raise ValueError(f"invalid pinned decoder tensor: {name}")
            result[name.removeprefix(prefix)] = raw[start//2:end//2].astype(np.uint16).reshape(entry["shape"])
    return result


def oracle_block(torch, hidden, weights, positions, *, ffn=None, cache=None, ring=None):
    # Source: publisher DeepseekV2DecoderLayer and SlidingWindowLlamaAttention.
    def bf(value):
        return torch.from_numpy(value).view(torch.bfloat16)

    def norm(x,name):
        v = x.float()
        return bf(weights[name+".weight"])*(v*torch.rsqrt(v.square().mean(-1,keepdim=True)+1e-6)).bfloat16()

    def project(x,name):
        return torch.nn.functional.linear(x,bf(weights[name+".weight"]))

    phase = positions[:,None]*torch.pow(10000.0,-torch.arange(0,128,2,dtype=torch.float32)/128)[None,:]
    cosine,sine = phase.cos().bfloat16(),phase.sin().bfloat16()

    def rotate(x):
        a,b = x.chunk(2,dim=-1)
        return torch.cat((a*cosine-b*sine,b*cosine+a*sine),dim=-1)

    x = norm(hidden,"input_layernorm")
    q,k,v = (project(x,"self_attn."+role+"_proj").reshape(-1,10,128).transpose(0,1)
             for role in ("q","k","v"))
    q,k = rotate(q),rotate(k)
    if cache is not None:
        if cache:
            prompt,window,step = ring
            old_k,old_v = cache
            if step < window:
                k,v = torch.cat((old_k,k),dim=1),torch.cat((old_v,v),dim=1)
            else:
                slot = prompt + (step % window)
                old_k[:,slot:slot+1] = k
                old_v[:,slot:slot+1] = v
                k,v = old_k,old_v
        cache[:] = [k,v]
    scores = (q @ k.transpose(-2,-1))/128**0.5
    if q.shape[1] != 1:
        causal = torch.ones(scores.shape[-2:],dtype=torch.bool).tril()
        scores = scores.masked_fill(~causal,-torch.inf)
    probs = torch.softmax(scores,dim=-1,dtype=torch.float32).bfloat16()
    context = (probs @ v).transpose(0,1).reshape(-1,1280)
    residual = hidden+project(context,"self_attn.o_proj")
    x = norm(residual,"post_attention_layernorm")
    if ffn is not None:
        return residual+ffn(x),cosine,sine
    gate = torch.nn.functional.silu(project(x,"mlp.gate_proj"))
    out = residual+project(gate*project(x,"mlp.up_proj"),"mlp.down_proj")
    return out,cosine,sine


def test_pinned_receipt_prefix_dense_prefill(tmp_path):
    directory = os.getenv("CK_UNLIMITED_OCR_DECODER_FIXTURES")
    if not directory:
        pytest.skip("optional pinned decoder and receipt prefixes not configured")
    import torch

    root = Path(directory)
    weights = released_weights(root)
    asset = checked(root/"unlimited-ocr-projection-perf"/"receipt-independent-visual-prefix.npz",
                    "31a3b7a413859b8ecbe9a7891b48badc33776da3cb651d3d1ff0ef3251f3f9c6")
    bos = checked(root/"unlimited-ocr-bos.bf16",
                  "05b319432f4bf3eaf19238624be97c9bb89391ec0865d6ee0581de5c08bc6a92")
    bos_row = np.fromfile(bos,dtype="<u2").astype(np.uint16).reshape(1,1280)
    with np.load(asset,allow_pickle=False) as prefixes:
        cke,publisher = [np.concatenate((bos_row,prefixes[key]),axis=0) for key in ("cke","pytorch")]
    rows = 274
    assert cke.shape == publisher.shape == (rows,1280)
    positions = torch.arange(rows,dtype=torch.float32)
    with torch.inference_mode():
        refs = [oracle_block(torch,torch.from_numpy(x).view(torch.bfloat16),weights,positions)
                for x in (cke,publisher)]
    fn,arena,view,_ = build(tmp_path,rows,1280,10,6848,weights)
    view("hidden",np.uint16)[:] = cke
    view("ranges",np.int32)[:] = prefill_ranges(rows)
    for name,value in zip(("cosine","sine"),refs[0][1:]):
        view(name,np.uint16)[:] = value.view(torch.uint16).numpy()
    assert fn(arena,len(arena)) == 0
    output = fp32(view("output",np.uint16)).astype(np.float64)
    for label,(expected,_,_) in zip(("shared-prefix","independent-prefix"),refs):
        delta = output-expected.float().numpy()
        max_abs,rmse = np.abs(delta).max(),np.sqrt(np.mean(delta**2))
        print(f"{label} block-0: max_abs={max_abs:.9g} rmse={rmse:.9g}")
        assert np.isfinite(delta).all()
        if label == "shared-prefix":
            assert max_abs <= 0.5 and rmse <= 0.01
