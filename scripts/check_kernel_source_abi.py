"""Compile each outstanding kernel ABI against the defining translation unit.

The native compiler diagnoses conflicting types. nm separately checks for
a global definition, so a declaration alone can never satisfy this test.
Cross-target objects are inspected only and are never linked or executed.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from .check_kernel_representation import SOURCE_ABI, source_bindings, inventory
else:
    from check_kernel_representation import SOURCE_ABI, source_bindings, inventory


TARGETS = {
    "haswell": ["gcc", "-march=haswell"],
    "sapphirerapids": ["gcc", "-march=sapphirerapids", "-DCK_Q6_SLAB_M4", "-DCK_Q8_TILE_4X4"],
    "avx-f16c": ["gcc", "-mavx", "-mf16c"],
    "sse4.2": ["gcc", "-msse4.2"],
    "armv8.2-dotprod": ["clang", "--target=aarch64-linux-gnu", "-march=armv8.2-a+dotprod"],
}


def compile_group(source, target, entries, arm_headers, ggml_headers):
    cmd = TARGETS[target].copy()
    if target == "armv8.2-dotprod":
        cmd += ["-isystem", str(arm_headers)]
    if source == "src/kernels/attention_oracle_ggml.c":
        cmd += ["-I", str(ggml_headers)]
    unit = [f'#include "{source}"']
    for name, entry in entries.items():
        unit.append("extern " + entry["prototype"])
    with TemporaryDirectory() as temp:
        obj = Path(temp) / "probe.o"
        subprocess.run([*cmd, "-std=gnu11", "-I.", "-Iinclude", "-Isrc", "-Isrc/kernels",
                        "-Iversion/v8/src", "-x", "c", "-c", "-", "-o", str(obj)],
                       input="\n".join(unit) + "\n", text=True, check=True)
        symbols = subprocess.check_output(["nm", "-g", "--defined-only", obj], text=True)
        exported = {line.split()[-1] for line in symbols.splitlines() if " T " in line}
        missing = entries.keys() - exported
        if missing:
            raise ValueError(f"{source} ({target}) missing exported definitions {sorted(missing)}")
    return len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-headers", type=Path, default=Path("/usr/aarch64-linux-gnu/include"))
    parser.add_argument("--ggml-headers", type=Path, default=Path("third_party/oracles/llama.cpp/ggml/include"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    index = []
    inventory("HEAD", index)
    bindings = source_bindings(Path(SOURCE_ABI).read_bytes(), index)
    groups = defaultdict(dict)
    for (source, name), entry in bindings.items():
        groups[source, entry["target"]][name] = entry
    totals = Counter()
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = [(target, pool.submit(compile_group, source, target, entries,
                                     args.arm_headers, args.ggml_headers))
                for (source, target), entries in groups.items()]
        for target, future in jobs:
            totals[target] += future.result()
    print(f"Compiled {sum(totals.values())} source ABIs in {len(groups)} objects")
    print(json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    main()
