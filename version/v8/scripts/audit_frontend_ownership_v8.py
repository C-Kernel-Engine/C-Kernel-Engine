"""Resolve GraphIR WAV-to-log-Mel header stages against production kernel maps."""
import json

from version.v8.scripts import resolve_numerical_execution_contracts_v8 as resolver

V8 = resolver.V8_ROOT


def wav_header(circuit):
    """Both standalone and embedded header containers use the same operation ABI."""
    prefix = []
    for block in circuit["block_types"].values():
        ops = block.get("header", block.get("sequence", []))
        if not isinstance(ops, list) or not ops or not isinstance(ops[0], dict):
            continue
        if ops[0].get("op") != "audio_wav_decode":
            continue
        if prefix:
            raise ValueError("ambiguous WAV header")
        for node in ops:
            prefix.append(node)
            if node["op"] in {"audio_feature_window", "audio_feature_normalize"}:
                break
    if not prefix or prefix[-1]["op"] not in {"audio_feature_window", "audio_feature_normalize"}:
        raise ValueError("missing WAV decoder or terminal feature transform")
    operations = [step["op"] for step in prefix]
    if operations.count("audio_wav_decode") != 1 or not (
            "audio_stft" in operations and "audio_log_mel" in operations and
            operations.index("audio_stft") < operations.index("audio_log_mel")):
        raise ValueError("expected a single decoder and STFT before log-Mel")
    return prefix


def resolve_header(circuit, contracts, catalog):
    return _resolve_stages(circuit, contracts, catalog, wav_header(circuit))


def _resolve_stages(circuit, contracts, catalog, stages):
    rows = []
    requirements = circuit["required_numerical_contracts"]
    for node in stages:
        op = node["op"]
        keys = [key for key, req in requirements.items()
                if req["op"] == op and op in req["template_ops"] and "prefill" in req["phases"]]
        if len(keys) != 1:
            raise ValueError(f"{op}: expected one explicit prefill reduction, found {keys}")
        plan = resolver.resolve_contract(circuit, contracts, catalog, keys[0], "prefill", mode="production")
        selected = plan["kernel"]["id"]
        if plan["checkpoint"]["producer"] != op:
            raise ValueError(f"{op}: wrong checkpoint producer")
        for binding in (node.get("kernel"), circuit.get("kernels", {}).get(op)):
            if binding is not None and binding != selected:
                raise ValueError(f"{op}: declared {binding} conflicts with resolved {selected}")
        rows.append(dict(op=op, provider=selected, reduction=plan["contract"]["id"],
                         checkpoint=plan["checkpoint"]["id"]))
    if len({row["checkpoint"] for row in rows}) != len(rows):
        raise ValueError("duplicate WAV checkpoint")
    return rows


def validate_transducer_frontend(circuit, contracts, catalog):
    # The checked joint block has no WAV header. The worker binds the PCM
    # adapter separately and compiles STFT and log-Mel in its features stage.
    from version.v8.scripts.compile_rnnt_worker_v8 import wav_bindings

    wav_bindings(circuit["contract"]["audio_frontend"])
    _resolve_stages(circuit, contracts, catalog, [{"op": "audio_stft"}, {"op": "audio_log_mel"}])


def inventory():
    contracts = resolver.load_json(resolver.DEFAULT_CONTRACTS)
    catalog = resolver.load_kernel_capabilities(contracts=contracts)
    result = {}
    for path in sorted((V8 / "circuits").glob("*.json")):
        circuit = resolver.load_json(path)
        frontend = circuit.get("contract", {}).get("audio_frontend", {})
        if frontend.get("input_modality") != "wav_bytes":
            continue
        # A window archive declares its own adapter and prefix rather than a WAV graph.
        # Never represent such a binding as a resolved GraphIR header.
        if (circuit.get("tensor_blocks_version") and circuit.get("frontend", {}).get("pcm")
                and circuit.get("frontend", {}).get("audio_kernel") and circuit.get("prefix")):
            continue
        try:
            if (circuit.get("checked_native_entry") is True
                    and circuit["contract"].get("serving", {}).get("provider") == "audio_transducer"
                    and circuit["block_types"]
                    and all(block.get("header") == [] for block in circuit["block_types"].values())):
                validate_transducer_frontend(circuit, contracts, catalog)
                continue
            result[path.stem] = resolve_header(circuit, contracts, catalog)
        except (ValueError, KeyError, resolver.ContractError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    return result


if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2))
