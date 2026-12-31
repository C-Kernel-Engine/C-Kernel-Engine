"""Live compiler selections and reduction declarations shared by coverage and tests."""

from pathlib import Path

from version.v8.scripts.logical_reductions_v8 import declarations

from dsl_compiler.configuration import _load_builtin_template_doc, _expand_numerical_operations
from version.v8.scripts import resolve_numerical_execution_contracts_v8 as resolver
from version.v8.scripts import resolve_attention_contracts_v8 as attention

V8 = Path(__file__).resolve().parents[1]


def coverage():
    """Use both compiler resolvers without bypassing schema or production checks."""
    yield "circuit\toperation\tphase\tcontract\tprovider\tmode"
    sources = {"required_contracts": attention, "required_numerical_contracts": resolver}
    catalogs = {m: (m.load_json(m.DEFAULT_CONTRACTS), m.load_kernel_capabilities()) for m in sources.values()}
    for path in sorted((V8 / "circuits").glob("*.json")):
        doc = _expand_numerical_operations(_load_builtin_template_doc(path.stem))
        if not any(doc.get(key) for key in sources):
            yield path.stem + "\t-\t-\t-\t-\tundeclared"
        for key, m in sources.items():
            for op, rule in sorted(doc.get(key, {}).items()):
                for phase in sorted(rule["phases"]):
                    args = dict(operation=op, phase=phase, source_circuit_path=path)
                    mode = "production"
                    try:
                        p = m.resolve_contract(doc, *catalogs[m], mode=mode, **args)
                    except m.ContractError as exc:
                        if "unvalidated contract" not in str(
                            exc
                        ) and "Production contract resolution rejected" not in str(exc):
                            raise
                        mode = "bringup"
                        p = m.resolve_contract(doc, *catalogs[m], mode=mode, **args)
                    cid = (p.get("contract") or p["reduction"])["id"]
                    yield "\t".join([path.stem, op, phase, cid, p["kernel"]["id"], mode])


def reduction_maps():
    """Inventory every provider of an op with at least one registered reduction."""
    registry = resolver.load_json(resolver.DEFAULT_CONTRACTS)
    providers = resolver.load_kernel_capabilities(contracts=registry)["kernels"]
    attention_maps = attention.load_kernel_capabilities()["kernels"]
    registered = {}
    nonreducing = {}
    for name, provider in providers.items():
        for cap in provider["capabilities"]:
            cid = cap["contract_id"]
            phases = ",".join(sorted(cap["phases"]))
            entry = f"{cid}/{phases}/{cap['status']}"
            if registry["contracts"][cid]["reduction"]["kind"] == "none":
                nonreducing.setdefault(name, []).append("no_reduction:" + entry)
            else:
                registered.setdefault(name, []).append(entry)
    for name, provider in attention_maps.items():
        for cid, cap in provider.get("supported_reductions", {}).items():
            registered.setdefault(name, []).append(f"{cid}/{provider['mode']}/{cap['status']}")
    maps = {}
    for path in sorted((V8 / "kernel_maps").glob("*.json")):
        provider = resolver.load_json(path)
        if provider.get("id") and provider.get("op"):
            assert provider["id"] not in maps, path.name
            maps[provider["id"]] = provider
    logical = declarations(maps, registered.keys() | nonreducing.keys())
    maps = {name: doc["op"] for name, doc in maps.items()}
    governed = {maps[name] for name in registered.keys() | logical.keys()}
    yield "operation\tprovider\tcontract/phase/status"
    for name, op in sorted(maps.items(), key=lambda pair: (pair[1], pair[0])):
        if op in governed:
            entries = registered.get(name, nonreducing.get(name, logical.get(name, ["undeclared"])))
            yield "\t".join([op, name, " ".join(sorted(entries))])
