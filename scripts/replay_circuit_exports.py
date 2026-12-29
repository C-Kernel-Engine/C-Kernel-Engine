"""Replay pinned authoring scripts in the unprivileged PR checkout."""
from pathlib import Path
import subprocess
import sys

V8 = Path(__file__).resolve().parents[1] / "version/v8"
sys.path[:0] = [str(V8), str(V8 / "scripts")]

from dsl_compiler.configuration import _expand_numerical_operations
from dsl_compiler.reduction_preflight import check_circuit_reductions, operation_sites
from export_diagnostic_circuit_v8 import catalog
from strict_json_v8 import load_unique_json


def validate(name, graph, providers):
    if not graph.get("name") or not graph.get("sequence"):
        raise ValueError(f"{name}: wrong circuit identity or missing sequence")
    sites = list(operation_sites(graph))
    if not sites:
        raise ValueError(f"{name}: no declared operations")
    for block, section, op in sites:
        if "kernel" in op and op["kernel"] not in providers:
            raise ValueError(f"{name}/{block}/{section}: unregistered kernel {op['kernel']}")
    check_circuit_reductions(_expand_numerical_operations(graph), list(providers.values()), phase="prefill")


def main():
    registry = load_unique_json(V8 / "kernel_maps/KERNEL_REGISTRY.json")
    providers = {m["id"]: m for m in registry["kernels"]}
    for name in catalog():
        path = subprocess.check_output(
            [sys.executable, str(V8 / "scripts/export_diagnostic_circuit_v8.py"), "--name", name],
            text=True, timeout=60,
        ).strip()
        validate(name, load_unique_json(Path(path)), providers)
    print(f"Replayed {len(catalog())} pinned declarative circuits against {len(providers)} maps")


if __name__ == "__main__":
    main()
