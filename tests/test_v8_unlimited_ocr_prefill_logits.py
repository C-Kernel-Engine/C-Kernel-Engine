"""Execute the generated decoder stack through its last-position logits."""

import json
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pytest

from tests.test_v8_unlimited_ocr_clip import bits, fp32
from tests.test_v8_unlimited_ocr_dense_prefill import build as build_dense, checked, oracle_block, prefill_ranges
from tests.test_v8_unlimited_ocr_routed_prefill import build as build_routed, oracle_moe, set_inputs
from version.v8.scripts.unlimited_ocr_weights_v8 import decoder_layer
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.unlimited_ocr_decoder_v8 import (
    prefill_logits_dtypes, ring_tail_layout, unlimited_ocr_cached_logits_circuit,
    unlimited_ocr_prefill_logits_circuit, unlimited_ocr_ring_logits_circuit,
)


def build(folder,graph,weights,rows,width,heads,inner):
    return compile_checked_weight_graph(
        folder,graph,weights,{name: (list(v.shape),"F32" if v.dtype == np.float32 else "BF16")
                             for name,v in weights.items()},
        source_config={"num_layers": 1,"embed_dim": width,"head_dim": width//heads,
                       "intermediate_size": inner,"num_heads": heads,"num_kv_heads": heads,
                       "context_length": rows,"max_seq_len": rows,
                       "activation_buffer_dtypes": prefill_logits_dtypes(graph)},
    )


def cached_inputs(view, state, token, cosine, sine):
    keys, values = state
    view("hidden",np.uint16)[:] = token
    view("cosine",np.uint16)[:] = cosine
    view("sine",np.uint16)[:] = sine
    extent = len(keys[0])+1
    view("ranges",np.int32)[:] = [[0,extent,extent,extent]]
    for i,(key,value) in enumerate(zip(keys,values)):
        scope = f"layer_{i}__" if i else ""
        view(scope+"past_key",np.uint16)[:] = key
        view(scope+"past_value",np.uint16)[:] = value


def read_cache(view, layers, origin=0):
    def collect(name):
        return [view(name if i == 0 else f"layer_{i}__"+name,np.uint16)[origin:].copy()
                for i in range(layers)]
    return collect("positioned_k"),collect("v")


def ring_inputs(view, state, token, cosine, sine, prompt_rows, window, step):
    cached_inputs(view,state,token,cosine,sine)
    indices,visible,slot = ring_tail_layout(prompt_rows,window,step)
    view("cache_indices",np.int32)[:] = indices
    capacity = prompt_rows+window
    view("ranges",np.int32)[:] = [[0,visible,capacity,capacity]]
    return slot


def pad_cache(state, window):
    return tuple([np.pad(x,((0,window),(0,0))) for x in plane] for plane in state)


def assert_receipt_fields(answer, expected):
    merchant = re.search(r"^title \[[^\n\]]*\]\s*([^\n]+)$", answer, re.MULTILINE)
    date = re.search(r"^text \[[^\n\]]*\]\s*DATE (\d{4}-\d{2}-\d{2})$", answer, re.MULTILINE)
    assert merchant and merchant[1].strip() == expected["merchant"]
    assert date and date[1] == expected["date"]
    table = re.search(r"<table>([^<]*)</table>", answer)
    assert table, "receipt output did not contain a completed table"
    pairs = re.findall(r"([A-Z][A-Z ]*)\s*(\d+\.\d{2})(?!\d)", table[1])
    amounts = {**expected["items"], **{key.upper(): expected[key] for key in ("subtotal","tax","total")}}
    assert len(pairs) == len(amounts) and dict(pairs) == amounts


def test_receipt_field_gate_rejects_amount_on_wrong_row():
    answer = (
        "title [1, 2, 3, 4]NORTH MARKET\ntext [1, 5, 3, 6]DATE 2026-11-28\n"
        "<table>OAT MILK4.25SUBTOTAL4.25TAX0.64TOTAL4.89</table>"
    )
    expected = {
        "merchant": "NORTH MARKET", "date": "2026-11-28",
        "items": {"OAT MILK": "4.25"}, "subtotal": "4.25", "tax": "0.64", "total": "4.89",
    }
    assert_receipt_fields(answer,expected)
    with pytest.raises(AssertionError):
        assert_receipt_fields(answer.replace("TAX0.64TOTAL4.89","TAX4.89TOTAL0.64"),expected)


def test_generated_stack_consumes_each_layer_and_reads_last_row(tmp_path):
    rows,width,heads,dense_inner,inner,experts,top_k,layers,vocab = 3,4,1,6,2,4,2,3,7
    rng = np.random.default_rng(1364)

    def matrix(shape):
        return bits(rng.normal(0,0.35,shape))

    def layer_weights(i):
        result = {name+".weight": bits(np.ones(width)) for name in ("input_layernorm","post_attention_layernorm")}
        result.update({"self_attn."+r+"_proj.weight": matrix((width,width)) for r in ("q","k","v","o")})
        if i:
            result.update({"mlp.gate.weight": rng.normal(0,0.25,(experts,width)).astype(np.float32),
                           "mlp.experts.gate_up": matrix((experts,2*inner,width)),
                           "mlp.experts.down": matrix((experts,width,inner))})
        mid = 2*inner if i else dense_inner
        stem = "mlp.shared_experts." if i else "mlp."
        for role,shape in (("gate",(mid,width)),("up",(mid,width)),("down",(width,mid))):
            result[stem+role+"_proj.weight"] = matrix(shape)
        return result

    layers_weights = [layer_weights(i) for i in range(layers)]
    weights = {f"layers.{i}."+name: v for i,lw in enumerate(layers_weights) for name,v in lw.items()}
    weights.update({"norm.weight": bits([1,0.5,0.25,2]), "lm_head.weight": matrix((vocab,width))})
    geometry = width,heads,dense_inner,inner,experts,top_k,layers,vocab
    graph = unlimited_ocr_prefill_logits_circuit(rows,*geometry,retain_kv=True)
    assert graph["activation_bindings"]["layer_1__routes"] == graph["activation_bindings"]["layer_2__routes"]
    hidden = matrix((rows,width))
    cos,sin = bits(np.ones((rows,width//2))),bits(np.zeros((rows,width//2)))
    previous = hidden
    for i,lw in enumerate(layers_weights):
        folder = tmp_path/str(i)
        folder.mkdir()
        if i:
            fn,arena,view,_ = build_routed(folder,rows,width,heads,inner,experts,top_k,lw)
        else:
            fn,arena,view,_ = build_dense(folder,rows,width,heads,dense_inner,lw)
        set_inputs(view,previous,cos,sin)
        assert fn(arena,len(arena)) == 0
        previous = view("output",np.uint16).copy()

    fn,arena,view,_ = build(tmp_path,graph,weights,rows,width,heads,dense_inner)
    set_inputs(view,hidden,cos,sin)
    assert fn(arena,len(arena)) == 0
    np.testing.assert_array_equal(view("last_hidden",np.uint16),previous[-1:])
    last = fp32(previous[-1:])
    normalized = fp32(bits(fp32(bits(last / np.sqrt((last*last).mean(-1,keepdims=True)+1e-6)))
                            * fp32(weights["norm.weight"])))
    expected = fp32(bits(normalized.astype(np.float64) @ fp32(weights["lm_head.weight"]).T.astype(np.float64)))
    np.testing.assert_array_equal(view("logits",np.float32),expected)
    full_cache = read_cache(view,layers)
    prefill_dir,cached_dir = tmp_path/"prefix",tmp_path/"cached"
    prefill_dir.mkdir()
    cached_dir.mkdir()
    graph = unlimited_ocr_prefill_logits_circuit(rows-1,*geometry,retain_kv=True)
    fn,arena,view,_ = build(prefill_dir,graph,weights,rows-1,width,heads,dense_inner)
    set_inputs(view,hidden[:-1],cos[:-1],sin[:-1])
    assert fn(arena,len(arena)) == 0
    cache = read_cache(view,layers)
    for old,item in zip(cache[0]+cache[1],full_cache[0]+full_cache[1]):
        np.testing.assert_array_equal(old,item[:-1])
    assert not np.array_equal(cache[0][0],cache[0][-1])
    graph = unlimited_ocr_cached_logits_circuit(rows-1,*geometry)
    fn,arena,view,_ = build(cached_dir,graph,weights,1,width,heads,dense_inner)
    cached_inputs(view,cache,hidden[-1:],cos[-1:],sin[-1:])
    assert fn(arena,len(arena)) == 0
    np.testing.assert_array_equal(view("logits",np.float32),expected)
    decoded = read_cache(view,layers)
    for new,item in zip(decoded[0]+decoded[1],full_cache[0]+full_cache[1]):
        np.testing.assert_array_equal(new,item[-1:])
    cached_inputs(view,(cache[1],cache[0]),hidden[-1:],cos[-1:],sin[-1:])
    assert fn(arena,len(arena)) == 0
    assert not np.array_equal(view("logits",np.float32),expected)

    # Keep the fresh token at the end of a long allocation and deliberately
    # poison the invisible, finite gap. Only live rows may affect attention.
    capacity = 1060 + 8192
    padded_dir = tmp_path / "padded"
    padded_dir.mkdir()
    graph = unlimited_ocr_cached_logits_circuit(capacity, *geometry)
    fn, arena, view, _ = build(padded_dir, graph, weights, 1, width, heads, dense_inner)
    padded = pad_cache(cache, capacity - (rows - 1))
    for planes in padded:
        for plane in planes:
            plane[rows-1:] = bits([32.0])[0]
    cached_inputs(view, padded, hidden[-1:], cos[-1:], sin[-1:])
    view("ranges", np.int32)[:] = [[0, rows-1, capacity, capacity+1]]
    assert fn(arena, len(arena)) == 0
    np.testing.assert_array_equal(view("logits", np.float32), expected)
    for new, item in zip(sum(read_cache(view, layers), []), full_cache[0]+full_cache[1]):
        np.testing.assert_array_equal(new, item[-1:])

    prompt,window = rows-1,2
    ring_dir = tmp_path/"ring"
    ring_dir.mkdir()
    graph = unlimited_ocr_ring_logits_circuit(prompt,window,width=width,heads=heads,
        dense_inner=dense_inner,inner=inner,experts=experts,top_k=top_k,layers=layers,vocab=vocab)
    fn,arena,view,_ = build(ring_dir,graph,weights,1,width,heads,dense_inner)
    state = pad_cache(cache,window)
    assert [ring_tail_layout(prompt,window,i)[2] for i in range(5)] == [2,3,2,3,2]
    for step in range(5):
        token = hidden[-1:] if step == 0 else matrix((1,width))
        slot = ring_inputs(view,state,token,cos[-1:],sin[-1:],prompt,window,step)
        assert fn(arena,len(arena)) == 0
        if step == 0:
            np.testing.assert_array_equal(view("logits",np.float32),expected)
        for label,current,planes,initial in zip(("key","value"),read_cache(view,layers),state,cache):
            for i, (fresh,plane,original) in enumerate(zip(current,planes,initial)):
                plane[slot] = fresh[0]
                buffer = ("moe_" if i else "")+"attention_"+label+"_ordered"
                if i in (0,layers-1):
                    np.testing.assert_array_equal(view(buffer,np.uint16),plane)
                np.testing.assert_array_equal(plane[:prompt],original)
    prior = view("logits",np.float32).copy()
    view("cache_indices",np.int32)[-1] = prompt+window+1
    assert fn(arena,len(arena)) != 0
    np.testing.assert_array_equal(view("logits",np.float32),prior)


def load_decoder(root):
    header = checked(root/"unlimited-ocr-sam-full"/"header.json",
                     "734fc1d13a67e9db0da68614c8f8c58d8bdde098404cdda6face2c50129c21a5")
    entries = json.loads(header.read_bytes())
    file = checked(root/"unlimited-ocr-decoder-full.bf16",
                   "4ed99d40d38489b3dd782675d29fae36db36e1d2c2ff226e72a159a0395ccd1e")
    if file.stat().st_size != 5874716160:
        raise ValueError("unexpected decoder byte range length")
    raw = np.memmap(file,dtype="<u2",mode="r")

    def tensor(name):
        entry = entries[name]
        start,end = entry["data_offsets"]
        if entry["dtype"] != "BF16" or not 0 <= start < end <= raw.nbytes or (start | end) & 1:
            raise ValueError(f"invalid pinned decoder tensor: {name}")
        return np.asarray(raw[start//2:end//2],dtype=np.uint16).reshape(entry["shape"])

    def layer(index):
        return decoder_layer(entries, tensor, index)

    return tensor,layer


def test_pinned_receipt_full_prefill_logits(tmp_path):
    directory = os.getenv("CK_UNLIMITED_OCR_FULL_DECODER_FIXTURES")
    if not directory:
        pytest.skip("optional full decoder and receipt prefix not configured")
    import torch
    from version.v8.scripts.unlimited_ocr_reader_v8 import load_tokenizer

    root = Path(directory)
    tensor,layer = load_decoder(root)
    tokenizer_file = checked(root/"unlimited-ocr-tokenizer-8249d20.json",
                             "a02f8fd5228c90256bb4f6554c34a579d48f909e5beb232dc4afad870b55a8b4")
    tokenizer = load_tokenizer(tokenizer_file)
    prompt = "\nFree OCR. "
    text_ids = tokenizer.encode(prompt,add_special_tokens=False).ids
    embedding = tensor("model.embed_tokens.weight")
    archive = checked(root/"unlimited-ocr-projection-perf"/"receipt-independent-visual-prefix.npz",
                      "31a3b7a413859b8ecbe9a7891b48badc33776da3cb651d3d1ff0ef3251f3f9c6")
    with np.load(archive,allow_pickle=False) as data:
        rows_in = [np.concatenate((embedding[:1],data[name],embedding[text_ids]))
                   for name in ("cke","pytorch")]
    steps = int(os.getenv("CK_UNLIMITED_OCR_GREEDY_STEPS","1"))
    ring_steps = int(os.getenv("CK_UNLIMITED_OCR_RING_STEPS","0"))
    if not 1 <= steps <= 12:
        raise ValueError("bounded greedy comparison supports 1 to 12 steps")
    if not 0 <= ring_steps <= 160 or (ring_steps and steps != 1):
        raise ValueError("ring comparison is a separate lane with at most 160 tokens")
    rows = len(rows_in[0])+steps-1
    layers = [layer(i) for i in range(12)]
    weights = {f"layers.{i}."+name: value for i,lw in enumerate(layers) for name,value in lw.items()}
    weights.update({"norm.weight": tensor("model.norm.weight"),"lm_head.weight": tensor("lm_head.weight")})
    check_cache = steps == 2
    graph = unlimited_ocr_prefill_logits_circuit(rows,retain_kv=check_cache or bool(ring_steps))
    print(f"compiling prefill: {rows} rows, text IDs {text_ids}",flush=True)
    fn,arena,view,_ = build(tmp_path,graph,weights,rows,1280,10,6848)
    positions = torch.arange(rows,dtype=torch.float32)
    phase = positions[:,None]*torch.pow(10000.0,-torch.arange(0,128,2,dtype=torch.float32)/128)[None,:]
    cos,sin = (x.bfloat16().view(torch.uint16).numpy() for x in (phase.cos(),phase.sin()))

    def native_logits(sequence):
        # Remaining capacity precedes the real sequence and is invisible to it.
        origin = rows-len(sequence)
        for name in ("hidden","cosine","sine"):
            view(name,np.uint16).fill(0)
        view("hidden",np.uint16)[origin:] = sequence
        view("cosine",np.uint16)[origin:] = cos[:len(sequence)]
        view("sine",np.uint16)[origin:] = sin[:len(sequence)]
        ranges = prefill_ranges(rows)
        ranges[:origin,0] = np.arange(origin,dtype=np.int32)
        ranges[origin:,0] = origin
        view("ranges",np.int32)[:] = ranges
        assert fn(arena,len(arena)) == 0
        return view("logits",np.float32).copy()

    start = perf_counter()
    output = native_logits(rows_in[0])
    if check_cache:
        past = read_cache(view,12,origin=1)
    elif ring_steps:
        past = pad_cache(read_cache(view,12),128)
    print(f"generated 12-layer prefill {perf_counter()-start:.3f}s",flush=True)
    norms = torch.from_numpy(weights["norm.weight"].copy()).view(torch.bfloat16)
    head = torch.from_numpy(weights["lm_head.weight"].copy()).view(torch.bfloat16)
    native_id = int(np.argmax(output))
    def oracle_logits(input_bits, *, token_positions=None, state=None, ring=None):
        x = torch.from_numpy(input_bits).view(torch.bfloat16)
        token_positions = positions[:len(input_bits)] if token_positions is None else token_positions
        with torch.inference_mode():
            for i,lw in enumerate(layers):
                x,*_ = oracle_block(torch,x,lw,token_positions,
                                    ffn=(lambda x: oracle_moe(torch,x,lw)[0]) if i else None,
                                    cache=state[i] if state is not None else None,ring=ring)
            y = x[-1:].float()
            y = (y*torch.rsqrt(y.square().mean(-1,keepdim=True)+1e-6)).bfloat16()*norms
            return torch.nn.functional.linear(y,head).float().numpy()

    torch_cache = [[] for _ in layers] if ring_steps else None
    for label,input_bits in zip(("shared","independent"),rows_in):
        begin = perf_counter()
        logits = oracle_logits(input_bits,state=torch_cache if label == "independent" else None)
        if label == "independent" and ring_steps:
            print(f"PyTorch independent 12-layer prefill {perf_counter()-begin:.3f}s",flush=True)
        delta = output.astype(np.float64)-logits
        reference = int(np.argmax(logits))
        margin = np.diff(np.partition(logits.ravel(),-2)[-2:])[0]
        print(f"{label} prefix: max_abs={np.abs(delta).max():.9g} rmse={np.sqrt(np.mean(delta**2)):.9g} "
              f"CKE={native_id} {tokenizer.decode([native_id])!r}, oracle={reference} {tokenizer.decode([reference])!r}, "
              f"oracle top-two margin={margin:.9g}",flush=True)
        assert np.isfinite(delta).all()
        # The published receipt control selected 939 on both prefix paths (#1364).
        assert native_id == reference == 939, f"{label} prefix changed the first receipt token"

    if steps > 1:
        def generate(sequence, first, evaluate):
            tokens = []
            for step in range(steps):
                logits = first if step == 0 else evaluate(sequence)
                token = int(np.argmax(logits))
                tokens.append(token)
                if token == 1:
                    break
                sequence = np.concatenate((sequence,embedding[token:token+1]))
            return tokens

        for label,sequence,first,execute in (("CKE",rows_in[0],output,native_logits),
                                             ("PyTorch",rows_in[1],logits,oracle_logits)):
            tokens = generate(sequence,first,execute)
            # Bound this regression to the eight previously reproduced positions.
            control = [939, 18, 201, 128818, 10212, 764, 16879, 14]
            assert tokens[:8] == control[:steps], f"{label} receipt continuation drifted"
            reason = "eos" if tokens[-1] == 1 else "budget"
            print(f"{label} generated IDs {tokens}, stop={reason}, text={tokenizer.decode(tokens)!r}",flush=True)

    if check_cache:
        if native_id == 1:
            raise AssertionError("receipt fixture ended before cached continuation")
        recomputed = view("logits",np.float32).copy()
        del fn,arena,view
        folder = tmp_path/"cached"
        folder.mkdir()
        graph = unlimited_ocr_cached_logits_circuit(rows-1)
        fn,arena,view,_ = build(folder,graph,weights,1,1280,10,6848)
        cached_inputs(view,past,embedding[native_id:native_id+1],cos[-1:],sin[-1:])
        begin = perf_counter()
        assert fn(arena,len(arena)) == 0
        print(f"generated cached token {perf_counter()-begin:.3f}s",flush=True)
        np.testing.assert_array_equal(view("logits",np.float32),recomputed)

    if ring_steps:
        del fn,arena,view
        folder = tmp_path/"ring"
        folder.mkdir()
        graph = unlimited_ocr_ring_logits_circuit(rows)
        fn,arena,view,_ = build(folder,graph,weights,1,1280,10,6848)
        decode_positions = torch.arange(rows,rows+ring_steps,dtype=torch.float32)
        phase = decode_positions[:,None]*torch.pow(10000.0,-torch.arange(0,128,2,dtype=torch.float32)/128)[None,:]
        dc,ds = (x.bfloat16().view(torch.uint16).numpy() for x in (phase.cos(),phase.sin()))

        def native_step(token,step):
            slot = ring_inputs(view,past,token,dc[step:step+1],ds[step:step+1],rows,128,step)
            assert fn(arena,len(arena)) == 0
            for current,planes in zip(read_cache(view,12),past):
                for fresh,plane in zip(current,planes):
                    plane[slot] = fresh[0]
            return view("logits",np.float32).copy()

        def oracle_step(token,step):
            return oracle_logits(token,token_positions=decode_positions[step:step+1],
                                 state=torch_cache,ring=(rows,128,step))

        results, answers = [], []
        for label,first,execute in (("CKE",output,native_step),("PyTorch",logits,oracle_step)):
            begin = perf_counter()
            tokens = [int(np.argmax(first))]
            while len(tokens) < ring_steps and tokens[-1] != 1:
                token = embedding[tokens[-1]:tokens[-1]+1].copy()
                tokens.append(int(np.argmax(execute(token,len(tokens)-1))))
            seconds = perf_counter()-begin
            stop = "eos" if tokens[-1] == 1 else "budget"
            answer = tokenizer.decode(tokens)
            print(f"{label} ring: {seconds:.3f}s for {len(tokens)-1} continuations, "
                  f"stop={stop}, IDs={tokens}, text={answer!r}",flush=True)
            results.append(tokens)
            answers.append(answer)
        divergence = next((i for i,(a,b) in enumerate(zip(*results)) if a != b),
                          min(map(len,results)) if len(results[0]) != len(results[1]) else None)
        print(f"first free-running token divergence (zero-based): {divergence}",flush=True)
        if ring_steps == 160:
            fixtures = Path(__file__).parent / "fixtures"
            # CKE control from 44ca44b91, with the checked weights, tokenizer and prefixes above.
            baseline = json.loads((fixtures/"v8/unlimited_ocr_receipt_cke_tokens.json").read_text())
            np.testing.assert_array_equal(results[0],baseline,err_msg="pinned CKE receipt trajectory changed")
            assert all(tokens[-1] == 1 for tokens in results), "receipt reached the budget without EOS"
            cases = json.loads((fixtures/"nano_vl_ocr/cases.json").read_text())
            expected = next(case["expected"] for case in cases if case["name"] == "receipt")
            for answer in answers:
                assert_receipt_fields(answer,expected)


def test_reader_reuses_loaded_stages_across_documents(tmp_path):
    """Run the public command on pixels; golden fields stay outside the reader."""
    import subprocess
    import sys

    checkpoint = os.environ.get("CK_UNLIMITED_OCR_READER_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set CK_UNLIMITED_OCR_READER_CHECKPOINT for full image-to-text replay")
    fixtures = Path(__file__).parent / "fixtures"
    images = fixtures / "nano_vl_ocr"
    receipt, cheque = images / "receipt.png", images / "cheque.png"
    cases = {case["name"]: case for case in json.loads((images/"cases.json").read_text())}
    for name, image in (("receipt", receipt), ("cheque", cheque)):
        checked(image, cases[name]["image_sha256"])
    command = [sys.executable, "-m", "version.v8.scripts.unlimited_ocr_reader_v8",
               "--audit-edges", "--checkpoint", checkpoint, "--work-dir", str(tmp_path), "--vertical-border", "128",
               str(receipt), str(cheque), str(receipt)]
    output = subprocess.check_output(command, text=True, cwd=fixtures.parents[1])
    first, other, again = [json.loads(line) for line in output.splitlines()]
    expected = json.loads((fixtures/"v8/unlimited_ocr_receipt_cke_tokens.json").read_text())
    assert first["cache_write_sha256"] == again["cache_write_sha256"]
    assert first["cache_write_sha256"] != other["cache_write_sha256"]
    for report in (first, other, again):
        assert report["cache_writes_checked"] == 24 * (report["token_count"] - 1)
    assert first["edge_hashes"] == again["edge_hashes"]
    assert first["edge_hashes"]["bridge_to_prefill"] != other["edge_hashes"]["bridge_to_prefill"]
    assert len(first["edge_hashes"]) == 1 + 2 * 12 * 2
    for result in (first, again):
        assert result["stop"] == "eos"
        assert result["token_count"] == len(expected)
        assert result["token_ids"] == expected
        assert_receipt_fields(result["text"], cases["receipt"]["expected"])
    assert other["stop"] == "eos"
    for field in ("payee", "number", "amount", "date"):
        assert cases["cheque"]["expected"][field] in other["text"]
    assert "NORTH MARKET" not in other["text"]


def test_ocr_long_page_wraps_history(tmp_path):
    checkpoint = os.getenv("CK_UNLIMITED_OCR_READER_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set CK_UNLIMITED_OCR_READER_CHECKPOINT for long document replay")
    import subprocess
    import sys
    import cairosvg

    lines = "".join(f'<text x="24" y="{40+i*40}">Record {1000+i}   Batch {200+i}   '
                    f'Total {3000+7*i}</text>' for i in range(22))
    page = ('<svg xmlns="http://www.w3.org/2000/svg" width="680" height="920">'
            '<rect width="100%" height="100%" fill="white"/>'
            f'<g font-family="DejaVu Sans Mono" font-size="26">{lines}</g></svg>')
    image = tmp_path / "records.png"
    cairosvg.svg2png(bytestring=page.encode(), write_to=str(image))
    command = [sys.executable, "-m", "version.v8.scripts.unlimited_ocr_reader_v8",
               "--checkpoint", str(Path(checkpoint).resolve()), "--work-dir", str(tmp_path),
               "--audit-edges", "--document-parsing", "--max-tokens", "1024", str(image)]
    report = json.loads(subprocess.check_output(command, text=True, cwd=Path(__file__).resolve().parents[1]))
    check_long_page(report)


def check_long_page(report):
    assert report["stop"] == "eos"
    assert 512 < report["token_count"] <= 1024
    rows = [line.split("]", 1)[-1].strip() for line in report["text"].splitlines() if line.strip()]
    assert rows == [f"Record {1000+i} Batch {200+i} Total {3000+7*i}" for i in range(22)]
    assert report["cache_writes_checked"] == 24 * (report["token_count"] - 1)
    assert len(report["cache_write_sha256"]) == 64
