"""Teacher-forced X-Ray capture for checked, single-token wide decoder entries."""

import ctypes
import json
import mmap

from version.v8.scripts.checked_sequence_v8 import V8, read


def inspect_sequence(folder, make_sequence):
    from version.v8.scripts.bringup_checklist_v8 import verify_profile
    from version.v8.scripts.validate_generated_entry_v8 import validate_entry

    memory = read(folder / "layout.json")["memory"]
    capacities = {json.loads(b["shape"])[0] for b in memory["activations"]["buffers"]
                  if b["name"].endswith("_kv")}
    if len(capacities) != 1:
        raise ValueError("missing or inconsistent KV capacity")
    seq = make_sequence(context=capacities.pop())
    doc, _ = seq.finish()
    identity = verify_profile(doc, folder)
    validate_entry(doc, folder)
    ir = read(folder / "call.json")
    if ir["memory"] != memory or ir["config"]["model"] != doc["name"]:
        raise ValueError("entry layout or model mismatch")
    for node, call in zip(seq.graph.ops, ir["operations"], strict=True):
        contract = call["resolved_contract"]
        expected = seq.rules[node["op"]]["phases"]["prefill"]["contract_id"]
        if (call["op"] != node["op"] or contract["resolved_contract_id"] != expected
                or contract["function"] != call["function"]):
            raise ValueError(f"resolved call mismatch at {node['id']}")
    return seq, ir, identity


def replay(folder, seq, ir, tokens, observe):
    import torch
    from tests.wide_decoder_reference import compare

    memory = ir["memory"]
    size = memory["arena"]["total_size"]
    regions = {b["name"]: b for b in memory["activations"]["buffers"]}
    entry = seq.graph.circuit["native_entry"]["function"]
    fn = getattr(ctypes.CDLL(str((folder / "generated.so").resolve())), entry)
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    state = {}
    with (folder / "arena.bin").open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as arena:
        if len(arena) != size:
            raise ValueError("incorrect arena size")
        address = ctypes.addressof(ctypes.c_uint8.from_buffer(arena))
        start = memory["arena"]["activations_base"]
        ctypes.memset(address + start, 0, size - start)
        with torch.inference_mode():
            for pos, token in enumerate(tokens):
                if pos >= seq.d["context"] or type(token) is not int or not 0 <= token < seq.d["vocab"]:
                    raise ValueError("invalid capture token or position")
                for key, value in (("token", token), ("position", pos)):
                    ctypes.c_int32.from_address(address + regions[key]["abs_offset"]).value = value
                if fn(address, size):
                    raise ValueError(f"generated step failed at position {pos}")
                compare(seq, memory, arena, propagate=True, state=state,
                        capture=observe if pos == len(tokens) - 1 else None)
                for old, new in seq.states.items():
                    a, b = regions[old], regions[new]
                    ctypes.memmove(address + a["abs_offset"], address + b["abs_offset"], a["size"])


def capture(folder, seq, ir, identity, tokens, output, model):
    from version.v8.scripts.xray_decoder_pytorch_v8 import _write_tensor, profile

    selected = {}
    for node, call in zip(seq.graph.ops, ir["operations"], strict=True):
        if node["op"] in ("wide_write_checked", "wide_read_rms_checked", "bf16_logits_checked"):
            key, = node["graph_slots"]["outputs"].values()
            selected[key] = call
    scores = seq.values["predictions"]
    if scores not in selected or len(selected) < 2:
        raise ValueError("missing checked sequence boundaries")
    manifests = {
        key: dict(schema="cke.checkpoint_manifest", schema_version=1, backend=backend,
                  run=dict(model=model, phase="teacher_forced", source=str(folder.resolve())), checkpoints=[])
        for key, backend in (("subject", "cke"), ("oracle", "pytorch"))
    }
    ranking = {}

    def observe(key, native, reference):
        if key not in selected:
            return
        call = selected[key]
        plan = call["resolved_contract"]
        for side, tensor in zip(manifests, (native, reference)):
            if not tensor.isfinite().all().item():
                raise ValueError(f"nonfinite {side} {key}")
            value = _write_tensor(output / side / (key + ".bin"), tensor.numpy().reshape(-1))
            manifests[side]["checkpoints"].append(dict(
                checkpoint_id=key, producer=call["op"], phase="teacher_forced", layer=call["layer"],
                tensor_path=value["path"], storage_dtype="fp32", exported_dtype="fp32",
                logical_shape=value["shape"], physical_shape=value["shape"], logical_layout="channel",
                axis_names=["channel"], physical_axis_names=["channel"], sha256=value["sha256"],
                resolved_contract_id=plan["resolved_contract_id"], kernel_id=plan["kernel_id"],
                function=call["function"]))
            if key == scores:
                ranking[side] = tensor.argmax().item()

    replay(folder, seq, ir, tokens, observe)
    ranking["top1_match"] = ranking["subject"] == ranking["oracle"]
    limits = profile(list(selected), {})
    limits["name"] = "checked_sequence_fp32"
    limits["observed_storage"]["default"] = "fp32"
    limits["dtype_thresholds"]["fp32"] = read(
        V8 / "parity_profiles/text_ck_persistent_replay_v1.json")["dtype_thresholds"]["fp32"]
    return dict(**manifests, ranking=ranking, profile=limits, tokens=dict(subject=tokens, oracle=tokens),
                build=dict(build_identity_sha256=identity))


def verify_weights(folder, seq, memory, checkpoint):
    """Check the packed view against pinned shards, including every expert bank."""
    from contextlib import ExitStack
    from version.v8.scripts.build_nano_v8 import index

    tensors = index(checkpoint, seq.template)
    with ExitStack() as stack:
        arena = stack.enter_context((folder / "arena.bin").open("rb"))
        sources = {}
        for region in memory["weights"]["entries"]:
            name = region["name"]
            pattern = seq.names[name]
            count = seq.graph.weights[name][0][0] if "*" in pattern else 1
            arena.seek(region["abs_offset"])
            for j in range(count):
                key = pattern.replace("*", str(j))
                path, offset, size, *_ = tensors[key]
                if count * size != region["size"]:
                    raise ValueError(f"weight length mismatch for {key}")
                if path not in sources:
                    sources[path] = stack.enter_context(path.open("rb"))
                source = sources[path]
                source.seek(offset)
                while size:
                    n = min(size, 8 << 20)
                    data = source.read(n)
                    if len(data) != n or arena.read(n) != data:
                        raise ValueError(f"weight mismatch for {key}")
                    size -= n
