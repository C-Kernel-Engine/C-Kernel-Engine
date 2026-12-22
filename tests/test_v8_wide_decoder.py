from version.v8.scripts.nemochonk_nano_v8 import decoder


def test_checkpoint_schedule():
    sequence = decoder()
    assert len(sequence.states) == 32 * 4 + 8
    assert len(decoder(draft=True).states) == 1


import ctypes
import json
import numpy as np
import pytest
from version.v8.scripts.checked_sequence_v8 import V8, read, compile_sequence
from version.v8.scripts.validate_generated_entry_v8 import validate_entry, sanitize_entry


def miniature(draft=False, context=4):
    spec = read(V8 / "circuits/components/nemochonk_nano.json")
    spec["pattern"] = "M-*E"
    spec["dimensions"].update(
        width=32,
        vocab=64,
        delta_heads=2,
        key_width=8,
        value_width=8,
        updates=6,
        gate_width=16,
        state_rows=16,
        q_width=16,
        k_width=48,
        v_width=48,
        heads=2,
        head_width=16,
        cache_width=32,
        mix_width=32,
        latent=32,
        experts=12,
        top_k=3,
        expert_bytes=512,
        scale_bytes=32,
        dense_width=64,
        pair_width=64,
    )
    return decoder(template=spec, context=context, draft=draft)


def fill_miniature(memory, arena):
    rng = np.random.default_rng(200)
    for item in memory["weights"]["entries"]:
        arr = np.ndarray((item["size"],), np.uint8, buffer=arena, offset=item["abs_offset"])
        if item["dtype"] == "I8":
            arr[:] = 123 if "scale" in item["name"] else rng.integers(0, 256, len(arr), dtype=np.uint8)
        else:
            target = arr.view(np.float32 if item["dtype"] == "F32" else np.uint16)
            x = rng.normal(1 if "norm" in item["name"] else 0, 0.1, target.shape).astype(np.float32)
            target[:] = x if target.dtype == np.float32 else x.view("I") >> 16


@pytest.mark.parametrize("draft", [False, True])
def test_native_step(tmp_path, draft):
    seq = miniature(draft)
    layout, _, _, lib, fn = compile_sequence(tmp_path, seq)
    validate_entry(seq.graph.circuit, tmp_path)
    from copy import deepcopy

    broken = deepcopy(seq.graph.circuit)
    broken["state_transitions"][next(iter(seq.states))] = seq.values["hidden"]
    with pytest.raises(ValueError, match="state:"):
        validate_entry(broken, tmp_path)
    memory = layout["memory"]
    size = memory["arena"]["total_size"]
    raw = ctypes.create_string_buffer(size + 64)
    arena = (ctypes.c_ubyte * size).from_buffer(raw, (-ctypes.addressof(raw)) % 64)
    fill_miniature(memory, arena)

    def view(name):
        item = next(i for i in memory["activations"]["buffers"] if i["name"] == name)
        return np.ndarray(
            (item["size"] // 4,),
            np.int32 if item["dtype"] == "i32" else np.float32,
            buffer=arena,
            offset=item["abs_offset"],
        )

    view("token")[0] = 7
    first = bytes(arena)
    assert fn(arena, size) == 0
    expected = view(seq.values["predictions"]).copy()
    from tests.wide_decoder_reference import compare

    report = compare(seq, memory, arena)
    assert max(r["max_abs"] for r in report.values()) < 0.01, sorted(
        ((v["max_abs"], k) for k, v in report.items()), reverse=True
    )[:4]
    assert np.isfinite(expected).all() and expected.std() > 0
    assert sanitize_entry(seq.graph.circuit, tmp_path, first) == bytes(arena)
    for old, new in seq.states.items():
        view(old)[:] = view(new)
    view("token")[0] = 9
    view("position")[0] = 1
    assert fn(arena, size) == 0
    cached = view(seq.values["predictions"]).copy()
    for name in seq.states:
        view(name).fill(0)
    view("position")[0] = 0
    assert fn(arena, size) == 0
    assert not np.array_equal(view(seq.values["predictions"]), cached)
    view("token")[0] = 7
    assert fn(arena, size) == 0
    np.testing.assert_array_equal(view(seq.values["predictions"]), expected)
    view("position")[0] = 4
    assert fn(arena, size) != 0
    view("position")[0] = 0
    view("token")[0] = 64
    assert fn(arena, size) != 0


def test_checked_sequence_persistent_capture(tmp_path, monkeypatch):
    from version.v8.scripts.xray_checked_sequence_v8 import inspect_sequence, capture
    from version.v8.scripts.bringup_checklist_v8 import xray, capture_pytorch, NANO

    bundle = tmp_path / "base"
    layout, *_ = compile_sequence(bundle, miniature())
    seq, ir, identity = inspect_sequence(bundle, lambda context: miniature())
    arena = bytearray(layout["memory"]["arena"]["total_size"])
    fill_miniature(layout["memory"], arena)
    (bundle / "arena.bin").write_bytes(arena)
    folder = tmp_path / "pytorch" / "2"
    result = capture(bundle, seq, ir, identity, [7, 9], folder, "miniature")
    for key, data in result.items():
        (folder / (key + ".json")).write_text(json.dumps(data))
    assert (bundle / "arena.bin").read_bytes() == arena
    assert result["ranking"]["top1_match"]
    route, = result["routing"].values()
    assert route["positions"] == 2
    assert sum(route["counts"].values()) == 6
    row = xray(tmp_path, "miniature", "pytorch", 2)
    assert row["checkpoints"] > 2 and not row["unresolved"]
    assert row["status"] == "pass", row
    assert row["bit_exact"]
    assert len(row["build_identity_sha256"]) == 64
    assert result["subject"]["checkpoints"][-1]["checkpoint_id"] == seq.values["predictions"]
    # Alter the saved scores without touching the earlier boundaries.
    last = result["subject"]["checkpoints"][-1]
    from pathlib import Path
    import hashlib
    path = Path(last["tensor_path"])
    values = np.fromfile(path, dtype=np.float32)
    values[0] += 1
    values.tofile(path)
    last["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / "subject.json").write_text(json.dumps(result["subject"]))
    bad = xray(tmp_path, "miniature", "pytorch", 2)
    assert bad["status"] == "fail"
    assert bad["first_divergence"]["checkpoint_id"] == seq.values["predictions"]
    with pytest.raises(ValueError, match="invalid capture token"):
        capture(bundle, seq, ir, identity, [seq.d["vocab"]], folder, "miniature")

    # Exercise the public adapter on a real miniature call IR. Its synthetic
    # single-row dimensions cannot describe cache capacity or vocabulary.
    from version.v8.scripts import nemochonk_nano_v8, build_nano_v8

    def sequence(context):
        assert context == 4
        return miniature()

    def synthetic_index(checkpoint, spec):
        assert checkpoint == tmp_path
        tensors = {}
        for region in layout["memory"]["weights"]["entries"]:
            key = region["name"]
            pattern = seq.names[key]
            count = seq.graph.weights[key][0][0] if "*" in pattern else 1
            size = region["size"] // count
            for index in range(count):
                tensors[pattern.replace("*", str(index))] = (
                    checkpoint / "fixture.bin", region["abs_offset"] + size * index, size)
        return tensors

    monkeypatch.setattr(nemochonk_nano_v8, "decoder", sequence)
    monkeypatch.setattr(build_nano_v8, "index", synthetic_index)
    (tmp_path / "fixture.bin").write_bytes(arena)
    plan = dict(runtime=str(tmp_path), checkpoint=str(tmp_path), tokens=[7, 9])
    (tmp_path / "capture.json").write_text(json.dumps(plan))
    assert capture_pytorch(tmp_path, NANO, 5)["status"] == "blocked"
    assert capture_pytorch(tmp_path, NANO, 2)["bit_exact"]
    arena[layout["memory"]["weights"]["entries"][0]["abs_offset"]] ^= 1
    (bundle / "arena.bin").write_bytes(arena)
    with pytest.raises(ValueError, match="weight mismatch"):
        capture_pytorch(tmp_path, NANO, 2)


def test_prefix_capture_never_reads_native_router_scores(tmp_path, monkeypatch):
    """The router uses the same projection kind as the terminal vocabulary."""
    from tests import wide_decoder_reference as ref
    from version.v8.scripts.xray_checked_sequence_v8 import inspect_sequence, capture_prefixes, capture

    bundle = tmp_path / "base"
    layout, *_ = compile_sequence(bundle, miniature())
    seq, ir, identity = inspect_sequence(bundle, lambda context: miniature())
    arena = bytearray(layout["memory"]["arena"]["total_size"])
    fill_miniature(layout["memory"], arena)
    (bundle / "arena.bin").write_bytes(arena)
    tokens = [7, 9, 4]
    # A token without a capture must still compute independent router logits.
    scores = [next(iter(op["graph_slots"]["outputs"].values())) for op in seq.graph.ops
              if op["op"] == "bf16_logits_checked"]
    assert len(scores) > 1
    regions = {x["name"]: x for x in layout["memory"]["activations"]["buffers"]}
    for key in scores[:-1]:
        region = regions[key]
        np.ndarray((region["size"] // 4,), dtype="f4", buffer=arena,
                   offset=region["abs_offset"]).fill(np.nan)
    router_inputs = []
    expected = ref.expected

    def observe(op, inputs, weights):
        if op == "sigmoid_topk_router":
            router_inputs.append(inputs[0].clone())
        return expected(op, inputs, weights)

    state = {}
    with monkeypatch.context() as patch:
        patch.setattr(ref, "expected", observe)
        ref.compare(seq, ir["memory"], arena, propagate=True, state=state)
    assert len(router_inputs) == len(scores) - 1
    assert all(np.isfinite(t.numpy()).all() for t in router_inputs)
    assert state and all(np.isfinite(t.numpy()).all() for t in state.values())
    combined = capture_prefixes(bundle, seq, ir, identity, tokens,
                                {1: tmp_path / "one", 3: tmp_path / "three"}, "miniature")
    for n in (1, 3):
        separate = capture(bundle, seq, ir, identity, tokens[:n], tmp_path / f"cold-{n}", "miniature")
        assert combined[n]["tokens"] == separate["tokens"]
        assert combined[n]["ranking"] == separate["ranking"]
        assert combined[n]["routing"] == separate["routing"]
        route, = combined[n]["routing"].values()
        assert route["positions"] == n
        assert sum(route["counts"].values()) == n * route["rows"] * route["top_k"]
        for side in ("oracle", "subject"):
            assert [v["sha256"] for v in combined[n][side]["checkpoints"]] == [
                v["sha256"] for v in separate[side]["checkpoints"]]


def test_shared_weight_mapping_rejects_stale_size_and_preserves_source(tmp_path):
    from tests.wide_decoder_reference import private_arena
    import sys
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux mappings only")
    path = tmp_path / "arena.bin"
    data = bytes(range(256)) * 17
    path.write_bytes(data)
    layout = dict(total_size=32768, activations_base=4100)
    with pytest.raises(ValueError, match="incorrect arena"):
        private_arena(tmp_path, layout)
    marker = tmp_path / "shared-weights.json"
    marker.write_text(json.dumps(dict(file_bytes=len(data), weights_end=4100, arena_bytes=32768)))
    with private_arena(tmp_path, layout) as area:
        assert area[:4100] == data[:4100]
        area[-1] = 11
        area[0] = 1
    assert path.read_bytes() == data
    path.write_bytes(data[:-1])
    with pytest.raises(ValueError, match="size or layout"):
        private_arena(tmp_path, layout)


def test_reuse_rejects_wrong_weight_bytes(tmp_path):
    from types import SimpleNamespace
    from version.v8.scripts.build_nano_v8 import pack

    seq = SimpleNamespace(names={"w": "w"}, graph=SimpleNamespace(weights={"w": ([4], "BF16")}),
                          d={"latent": 2, "mix_width": 2})
    layout = dict(weights=dict(entries=[dict(name="w", size=8, abs_offset=4)]),
                  arena=dict(activations_base=12, total_size=100))
    shard = tmp_path / "weights"
    shard.write_bytes(b"01234567")
    tensors = {"w": (shard, 0, 8, [4], "BF16")}
    shared = tmp_path / "old"
    shared.write_bytes(b"head01234568")
    with pytest.raises(ValueError, match="shared weight mismatch"):
        pack(tmp_path, seq, layout, tensors, shared)
    assert not (tmp_path / "arena.bin").exists()
    shared.write_bytes(b"head01234567")
    assert pack(tmp_path, seq, layout, tensors, shared) == 12
    assert (tmp_path / "arena.bin").samefile(shared)


def test_compiled_oracle_preserves_reduction_order(monkeypatch):
    pytest.importorskip("numba")
    import torch
    from tests import wide_decoder_reference as ref, wide_ordered_reference as math, wide_reference_accel

    rng = np.random.default_rng(221)
    x = torch.from_numpy(rng.normal(size=256).astype("f4"))
    weights = torch.from_numpy(rng.normal(size=(128, 256)).astype("f4")).bfloat16()
    data = torch.from_numpy(rng.integers(0, 256, 128 * 128, dtype=np.uint8))
    scales = torch.from_numpy(rng.integers(117, 138, 128 * 8, dtype=np.uint8))

    def run(backend):
        monkeypatch.setattr(ref, "accelerator", backend)
        monkeypatch.setattr(math, "accelerator", backend)
        return (ref.ordered_logits(x, weights), ref.mx_projection(x, data, scales, 128, 256),
                math.sigmoid(x), ref.relu(x), math.unary(x.abs(), "log1pf"))

    for slow, compiled in zip(run(None), run(wide_reference_accel), strict=True):
        assert torch.equal(slow, compiled)


def test_router_capture_rejects_early_order_and_missing_positions():
    from version.v8.scripts.xray_checked_sequence_v8 import RouterReplay

    routes = RouterReplay(miniature())
    key, = routes.calls
    ids = np.array([3, 1, 2])
    with pytest.raises(ValueError, match="router mismatch .* position 0"):
        routes.observe(key, ids[::-1], ids)
    for bad in (np.array([1, 1, 2]), np.array([12, 1, 2])):
        with pytest.raises(ValueError, match="invalid"):
            routes.observe(key, bad, bad)
    routes.observe(key, ids, ids)
    with pytest.raises(ValueError, match="incomplete router"):
        routes.finish(2)


def test_rms_reference_rounds_before_reciprocal():
    import torch
    from tests.wide_ordered_reference import ordered_sqrt

    # Observed at two different GPT-OSS layer boundaries on Ryzen.
    values = torch.tensor([38980.6484375, 8420.9794921875], dtype=torch.float32)
    roots = ordered_sqrt(values)
    assert roots.tolist() == [197.4351806640625, 91.7658920288086]
    assert roots.reciprocal().tolist() == [0.005064953584223986, 0.010897294618189335]


@pytest.mark.parametrize("draft", [False, True])
def test_generated_long_attention_boundaries(tmp_path, draft):
    """Stress populated prefix caches. This is independent of full model replay."""
    from tests.wide_ordered_reference import attention
    from version.v8.scripts.bringup_checklist_v8 import CONTEXTS
    import torch

    maximum = max(CONTEXTS)
    with pytest.raises(ValueError, match="budget"):
        miniature(draft, maximum + 1)
    seq = miniature(draft, maximum)
    layout, _, _, lib, fn = compile_sequence(tmp_path, seq)
    validate_entry(seq.graph.circuit, tmp_path)
    memory = layout["memory"]
    size = memory["arena"]["total_size"]
    raw = ctypes.create_string_buffer(size + 64)
    arena = (ctypes.c_ubyte * size).from_buffer(raw, (-ctypes.addressof(raw)) % 64)
    fill_miniature(memory, arena)
    regions = {b["name"]: b for b in memory["activations"]["buffers"]}

    def view(name):
        name = name.removeprefix("external:")
        region = regions[name]
        dtype = np.int32 if region["dtype"] == "i32" else np.float32
        return torch.from_numpy(np.ndarray(seq.graph.buffers[name]["shape"], dtype,
                                           buffer=arena, offset=region["abs_offset"]))

    nodes = [op["graph_slots"] for op in seq.graph.ops if op["op"] == "causal_mqa_step_checked"]
    assert nodes
    rng = np.random.default_rng(337)
    view("token").fill_(7)
    for slots in nodes:
        cache = view(list(slots["inputs"].values())[3])
        cache.numpy()[:] = rng.standard_normal(cache.shape, dtype=np.float32)
    for length in (*CONTEXTS, 2049):
        view("position").fill_(length - 1)
        assert fn(arena, size) == 0
        for slots in nodes:
            inputs = [view(key) for key in slots["inputs"].values()]
            expected = attention(inputs)
            for key, ref in zip(slots["outputs"].values(), expected, strict=True):
                assert torch.equal(view(key), ref.reshape_as(view(key))), (length, key)
    view("position").fill_(maximum)
    assert fn(arena, size) != 0


def test_checkpoint_preflight_and_verified_index(tmp_path):
    import hashlib
    import struct
    from types import SimpleNamespace
    from version.v8.scripts.build_nano_v8 import index, pack
    from version.v8.scripts.checkpoint_preflight_v8 import headers, preflight

    path = tmp_path / "tiny.safetensors"
    key = "expert.*.w"
    seq = SimpleNamespace(
        names={"bank": key},
        graph=SimpleNamespace(weights={"bank": ([2, 4], "I8")}),
        template={"bank_views": {"w": ["rows", "columns/2"]}},
        d={"rows": 1, "columns": 8},
    )
    rows = {
        f"expert.{i}.w": dict(shape=[1, 4], dtype="U8", data_offsets=[4 * i, 4 * i + 4])
        for i in range(2)
    }

    def write(data):
        raw = json.dumps(rows).encode()
        path.write_bytes(struct.pack("<Q", len(raw)) + raw + data)

    write(b"abcdefgh")
    spec = {"artifacts": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}}
    preflight(seq, headers(tmp_path, spec))
    layout = dict(weights=dict(entries=[dict(name="bank", size=8, abs_offset=4)]),
                  arena=dict(activations_base=12, total_size=12))
    pack(tmp_path, seq, layout, index(tmp_path, spec))
    assert (tmp_path / "arena.bin").read_bytes()[4:] == b"abcdefgh"
    write(b"abcdefgX")
    preflight(seq, headers(tmp_path, spec))
    with pytest.raises(ValueError, match="checksum mismatch"):
        index(tmp_path, spec)
    write(b"abcdefg")
    with pytest.raises(ValueError, match="extent for expert.1.w"):
        headers(tmp_path, spec)
    rows["expert.1.w"]["shape"] = [4, 1]
    write(b"abcdefgh")
    with pytest.raises(ValueError, match="expert.1.w expected"):
        preflight(seq, headers(tmp_path, spec))
    rows["expert.1.w"]["data_offsets"] = [3, 8]
    write(b"abcdefgh")
    with pytest.raises(ValueError, match="overlap"):
        headers(tmp_path, spec)
    path.write_bytes(struct.pack("<Q", 2**63))
    with pytest.raises(ValueError, match="header length"):
        headers(tmp_path, spec)


def test_nano_checkpoint_bank_axes():
    from version.v8.scripts.checkpoint_preflight_v8 import bank_shape

    seq = decoder()
    for suffix, shape in {
        "w1.weight": [4096, 384],
        "w1.weight_scale": [4096, 24],
        "w2.weight": [768, 2048],
        "w2.weight_scale": [768, 128],
    }.items():
        assert bank_shape(seq, "experts.*." + suffix) == shape
    seq.d["latent"] += 1
    with pytest.raises(ValueError, match="inexact bank axis"):
        bank_shape(seq, "experts.*.w1.weight_scale")
