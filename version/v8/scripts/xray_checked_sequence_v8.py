"""Teacher-forced X-Ray capture for checked, single-token wide decoder entries."""

import json
from copy import deepcopy

from version.v8.scripts.checked_sequence_v8 import V8, read


def inspect_sequence(folder, make_sequence):
    from version.v8.scripts.bringup_checklist_v8 import verify_profile
    from version.v8.scripts.validate_generated_entry_v8 import validate_entry

    memory = read(folder / "layout.json")["memory"]
    capacities = {json.loads(b["shape"])[0] for b in memory["activations"]["buffers"]
                  if b["name"].endswith(("_kv", "_cache"))}
    # Head-major banks expose flattened per-head rows. Recover time from
    # their declared call dimensions and verify the complete regenerated graph.
    if not capacities:
        capacities = {node["params"]["T"] for node in read(folder / "circuit.json")["block_types"]["block"]["body"]["ops"]
                      if node["op"] == "mla_yarn_step_checked"}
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


class RouterReplay:
    """Compare ordered expert IDs at every position, retaining bounded counts per call."""

    def __init__(self, seq):
        self.calls = {}
        for node in seq.graph.ops:
            if node["op"] in ("sigmoid_topk_router_checked", "selected_softmax_checked", "full_softmax_topk_checked"):
                key = node["graph_slots"]["outputs"]["indices"]
                params = node["params"]
                self.calls[key] = dict(positions=0, experts=params["E"], top_k=params["K" if node["op"] == "sigmoid_topk_router_checked" else "A"],
                                       rows=params["R"], counts={})

    def observe(self, key, native, reference):
        call = self.calls[key]
        position = call["positions"]
        ids = native.reshape(-1).tolist()
        expected = reference.reshape(-1).tolist()
        if ids != expected:
            raise ValueError(f"router mismatch {key} position {position}: generated {ids}, oracle {expected}")
        k = call["top_k"]
        if len(ids) != k * call["rows"] or any(
            len(set(ids[i:i + k])) != k for i in range(0, len(ids), k)
        ):
            raise ValueError(f"invalid router selection {key} position {position}")
        for expert in ids:
            if type(expert) is not int or not 0 <= expert < call["experts"]:
                raise ValueError(f"invalid expert {key} position {position}")
            counts = call["counts"]
            counts[expert] = counts.get(expert, 0) + 1
        call["positions"] += 1

    def finish(self, length):
        for key, call in self.calls.items():
            if call["positions"] != length:
                raise ValueError(f"incomplete router capture {key}")
        # Later tokens keep updating the live counts during multi-prefix replay.
        return deepcopy(self.calls)


def capture(folder, seq, ir, identity, tokens, output, model):
    return capture_prefixes(folder, seq, ir, identity, tokens, {len(tokens): output}, model)[len(tokens)]


def capture_prefixes(folder, seq, ir, identity, tokens, outputs, model, *, on_capture=None):
    """Observe multiple ends of the same teacher-forced prefix in one replay."""
    from tests.wide_decoder_reference import replay_checked_sequence

    sinks = {n: _sink(folder, seq, ir, identity, tokens[:n], path, model)
             for n, path in outputs.items()}
    routes = RouterReplay(seq)
    results = {}

    def completed(n):
        results[n] = sinks[n][1]()
        results[n]["routing"] = routes.finish(n)
        if on_capture is not None:
            on_capture(n, results[n])

    replay_checked_sequence(folder, seq, ir, tokens, None,
                            boundaries={n: pair[0] for n, pair in sinks.items()},
                            completed=completed, route=routes.observe)
    return results


def _sink(folder, seq, ir, identity, tokens, output, model):
    from version.v8.scripts.xray_decoder_pytorch_v8 import _write_tensor, profile

    selected = {}
    boundaries = seq.template.get("capture_ops", (
        "wide_write_checked", "wide_read_rms_checked", "bf16_logits_checked"
    ))
    for node, call in zip(seq.graph.ops, ir["operations"], strict=True):
        if node["op"] in boundaries:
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

    def finish():
        ranking["top1_match"] = ranking["subject"] == ranking["oracle"]
        limits = profile(list(selected), {})
        limits["name"] = "checked_sequence_fp32"
        limits["observed_storage"]["default"] = "fp32"
        limits["dtype_thresholds"]["fp32"] = read(
            V8 / "parity_profiles/text_ck_persistent_replay_v1.json")["dtype_thresholds"]["fp32"]
        return dict(**manifests, ranking=ranking, profile=limits, tokens=dict(subject=tokens, oracle=tokens),
                    build=dict(build_identity_sha256=identity))

    return observe, finish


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
