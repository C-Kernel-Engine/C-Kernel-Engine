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


def miniature(draft=False):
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
    return decoder(template=spec, context=4, draft=draft)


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
