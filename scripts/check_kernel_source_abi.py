"""Generate and type-check native bindings for every map and public kernel.

A native binding describes a C call, not its tensor semantics. Only the
separate provider registry can grant scheduling or numerical eligibility.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from . import check_kernel_representation as scan
else:
    import check_kernel_representation as scan


TARGETS = {
    "portable": ["gcc", "-march=x86-64"],
    "haswell": ["gcc", "-march=haswell"],
    "sapphirerapids": ["gcc", "-march=sapphirerapids", "-DCK_Q6_SLAB_M4", "-DCK_Q8_TILE_4X4"],
    "mkl": ["gcc", "-march=sapphirerapids", "-DUSE_MKL"],
    "avx-f16c": ["gcc", "-march=x86-64", "-mavx", "-mf16c"],
    "sse4.2": ["gcc", "-march=x86-64", "-msse4.2"],
    "armv8.2-dotprod": ["clang", "--target=aarch64-linux-gnu", "-march=armv8.2-a+dotprod"],
}


def load_json(path):
    def unique(pairs):
        doc = dict(pairs)
        if len(doc) != len(pairs):
            raise ValueError(f"{path}: duplicate JSON key")
        return doc
    return json.loads(path.read_text(), object_pairs_hook=unique)


def live_maps(registry):
    """Check file membership and content before trusting generated declarations."""
    rows = load_json(registry)["kernels"]
    excluded = {registry.name, Path(scan.SOURCE_ABI).name, "kernel_bindings.json",
                "kernel_bindings.overlay.json"}
    files = {p.name: p for p in registry.parent.glob("*.json") if p.name not in excluded}
    for row in rows:
        filename = row["_source_file"]
        path = files.pop(filename, None)
        if path is None or path.is_symlink():
            raise ValueError(f"{filename}: missing, duplicate or linked kernel map")
        doc = load_json(path)
        doc.setdefault("name", doc["id"])
        doc.setdefault("_source_file", filename)
        if doc != row:
            raise ValueError(f"{filename}: stale registry, regenerate provider inventories")
    if files:
        raise ValueError(f"kernel maps missing from registry: {sorted(files)}")
    return rows


def signature(symbol, prototype):
    if not re.fullmatch(r"[A-Za-z_]\w*", symbol):
        raise ValueError(f"invalid symbol {symbol!r}")
    match = re.fullmatch(r"([\w *]+?)\b" + re.escape(symbol) + r"\(([\w *,\[\]]+)\);", prototype)
    if not match:
        raise ValueError(f"invalid C declaration for {symbol}: {prototype}")
    result, params = match.groups()
    args = []
    if params.strip() != "void":
        for arg in params.split(","):
            part = re.fullmatch(r"(.+?[ *])(\w+)(\[\d*\])?", arg.strip())
            if not part:
                raise ValueError(f"{symbol}: expected named argument in {arg}")
            args.append(dict(name=part[2], type=part[1].strip() + (part[3] or "")))
    return result.strip(), args


def binding_plan(rows, definitions, outstanding):
    """Resolve by exact source and symbol, including each alias separately."""
    plan = []
    ids = set()
    for row in rows:
        name = row["id"]
        if name in ids or not re.fullmatch(r"\w+", name):
            raise ValueError(f"invalid or duplicate map ID {name}")
        ids.add(name)
        impl = scan.implementation(row)
        symbol = impl["function"]
        linkage = impl.get("linkage", "external")
        paths = [p for p in impl["sources"] if definitions.get((p, symbol)) == linkage]
        if linkage == "internal" and (row.get("selection") or row.get("modes")
                                      or any(p.startswith("src/kernels/") for p in paths)):
            raise ValueError(f"{name}: cannot register a file-local helper as a public provider")
        if linkage == "libc" and (name, symbol, impl["sources"]) == ("copy_last_logits", "memmove", []):
            paths = ["<string.h>"]
        if len(paths) != 1:
            raise ValueError(f"{name}: expected one {linkage} definition of {symbol}, found {paths}")
        variants = [v for v in row.get("variants", []) if isinstance(v, dict)]
        mkl = variants and all("-DUSE_MKL" in v.get("compile_flags", []) for v in variants)
        target = "mkl" if mkl else "haswell"
        if "abi_target" in impl:
            if mkl or impl["abi_target"] not in ("avx-f16c", "sse4.2", "armv8.2-dotprod", "sapphirerapids"):
                raise ValueError(f"{name}: invalid architecture-specific ABI target")
            target = impl["abi_target"]
        proto = impl["c_declaration"]
        result, args = signature(symbol, proto)
        if "replay_return" in impl and (impl["replay_return"] != result or result not in ("int", "float")
                                        or "status_convention" in impl or "scalar_result" in row.get("call_abi", {})):
            raise ValueError(f"{name}: invalid replay return contract")
        if "call_abi" in row:
            if "scalar_result" in row["call_abi"] and row["call_abi"]["scalar_result"] != result:
                raise ValueError(f"{name}: scalar result differs from the C declaration")
            actual = [p["name"] for p in row["call_abi"]["params"]]
            if actual != [p["name"] for p in args]:
                raise ValueError(f"{name}: call ABI order differs from the C declaration")
            for arg, param in zip(args, row["call_abi"]["params"]):
                if "cast" not in param:
                    continue
                declared = re.sub(r"\s|__restrict", "", arg["type"])
                cast = re.sub(r"\s|__restrict", "", param["cast"])
                # C allows passing T* to const T*. Do not erase pointee
                # type, pointer depth or const in the opposite direction.
                if cast != declared and not (cast.endswith("*") and "const" + cast == declared):
                    raise ValueError(f"{name}: incompatible cast for {arg['name']}")
        plan.append(dict(source=paths[0], symbol=symbol, provider=name, linkage=linkage,
                         target=target, prototype=proto, result=result, arguments=args))
        # Legacy multi-entry APIs carry additional declarations in signature.
        legacy = row.get("signature", {})
        for field in ("init_",):
            if field + "function" not in legacy:
                continue
            fn = legacy[field + "function"]
            if definitions.get((paths[0], fn)) != "external":
                raise ValueError(f"{name}: missing legacy entry {fn}")
            params = ", ".join(p["type"] + " " + p["name"] for p in legacy[field + "params"])
            decl = f'{legacy["return"]["type"]} {fn}({params});'
            ret, params = signature(fn, decl)
            plan.append(dict(source=paths[0], symbol=fn, provider=name, linkage=linkage,
                             target=target, prototype=decl, result=ret, arguments=params))
    for (source, symbol), entry in outstanding.items():
        result, args = signature(symbol, entry["prototype"])
        plan.append(dict(source=source, symbol=symbol, provider=None, linkage="external",
                         result=result, arguments=args, **entry))
    return plan


def emit_call(entry, identifier):
    name = entry["symbol"]
    proto = entry["prototype"]
    params = proto[proto.index("("):-1]
    expr = name + "(" + ", ".join(p["name"] for p in entry["arguments"]) + ");"
    if entry["result"] != "void":
        expr = "return " + expr
    storage = "static" if entry["linkage"] == "internal" else "extern"
    return f'{storage} {proto}\n{entry["result"]} {identifier}{params} {{ {expr} }}'


def compile_group(source, target, entries, arm_headers, ggml_headers,
                  mkl_headers=None, known=None):
    cmd = TARGETS[target].copy()
    if target == "armv8.2-dotprod":
        cmd += ["-isystem", str(arm_headers)]
    if target == "mkl":
        cmd += ["-isystem", str(mkl_headers)]
    if source == "src/kernels/attention_oracle_ggml.c":
        cmd += ["-I", str(ggml_headers)]
    unit = ["#include <string.h>" if source == "<string.h>" else f'#include "{source}"']
    expected = set()
    queries = []
    for i, (key, entry) in enumerate(entries.items()):
        name = entry.get("symbol", key)
        result, args = signature(name, entry["prototype"])
        item = dict(symbol=name, result=result, arguments=args, linkage="external")
        item.update(entry)
        identifier = f"cke_abi_probe_{i}"
        unit.append(emit_call(item, identifier))
        expected.add(identifier)
        if item["linkage"] != "libc":
            expected.add(name)
        if "expected" in item:
            queries.append(f'if (strcmp({identifier}(), {json.dumps(item["expected"])})) return 1;')
    if queries:
        if target != "portable":
            raise ValueError("only portable backend queries can execute")
        expected.add("main")
        unit += ["#include <string.h>", "int main(void) {", *queries, "return 0; }"]
    with TemporaryDirectory() as temp:
        obj = Path(temp) / "probe.o"
        subprocess.run([*cmd, "-std=gnu11", "-I.", "-Iinclude", "-Isrc", "-Isrc/kernels",
                        "-Iversion/v8/src", "-ffunction-sections", "-fdata-sections",
                        "-x", "c", "-c", "-", "-o", str(obj)],
                       input="\n".join(unit) + "\n", text=True, check=True)
        symbols = subprocess.check_output(["nm", "--defined-only", obj], text=True)
        exported = {line.split()[-1] for line in symbols.splitlines() if " T " in line}
        local = {line.split()[-1] for line in symbols.splitlines() if " t " in line}
        internal = {e["symbol"] for e in entries.values() if e.get("linkage") == "internal"}
        missing = (expected - internal - exported) | (internal - local)
        if missing:
            raise ValueError(f"{source} ({target}) missing exported definitions {sorted(missing)}")
        if known is not None:
            extra = exported - known - expected
            if extra:
                raise ValueError(f"{source} ({target}) untracked compiled exports {sorted(extra)}")
        if queries:
            binary = Path(temp) / "query"
            subprocess.run(["gcc", str(obj), "-Wl,--gc-sections", "-lm", "-o", str(binary)], check=True)
            subprocess.run([str(binary)], check=True)
    return len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-headers", type=Path, default=Path("/usr/aarch64-linux-gnu/include"))
    parser.add_argument("--ggml-headers", type=Path, default=Path("third_party/oracles/llama.cpp/ggml/include"))
    parser.add_argument("--mkl-headers", type=Path, default=Path("/opt/intel/oneapi/mkl/latest/include"))
    parser.add_argument("--out", type=Path, default=Path("build/coverage/standards/native-bindings.json"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    index, definitions = [], {}
    scan.inventory("HEAD", index, definitions)
    labels = load_json(Path(scan.QUERIES))
    bindings = scan.source_bindings(Path(scan.SOURCE_ABI).read_bytes(), index, queries=labels)
    if bindings or not index:
        raise ValueError(f"every public kernel needs a direct map ({len(bindings)} unmatched)")
    rows = live_maps(Path(scan.REGISTRY))
    missing = [row["id"] for row in rows if not row.get("call_abi")]
    if missing:
        raise ValueError(f"missing map-owned call ABI: {missing}")
    plan = binding_plan(rows, definitions, bindings)
    groups = defaultdict(dict)
    known = defaultdict(set)
    for i, entry in enumerate(plan):
        expected = labels.get(entry["source"], {}).get(entry["symbol"])
        if expected is not None:
            if entry["result"] != "const char *" or entry["arguments"]:
                raise ValueError("portable label probe must return a string without arguments")
            entry.update(target="portable", expected=expected)
        groups[entry["source"], entry["target"]][i] = entry
        known[entry["source"]].add(entry["symbol"])
    public = {(r["source"], r["symbol"]) for r in index}
    represented = {(e["source"], e["symbol"]) for e in plan if e["source"].startswith("src/kernels/")}
    if public != represented:
        raise ValueError(f"native source mismatch: {public ^ represented}")
    # A macro-only source file can escape the lexical scanner entirely.
    for raw in scan.git("ls-files", "-z", "--", "src/kernels").split(b"\0"):
        source = raw.decode()
        if source.endswith(".c") and source not in known:
            groups[source, "haswell"] = {}
    totals = Counter()
    with ThreadPoolExecutor(args.jobs) as pool:
        jobs = [(target, pool.submit(compile_group, source, target, entries,
                                     args.arm_headers, args.ggml_headers, args.mkl_headers,
                                     known[source] if source.startswith("src/kernels/") else None))
                for (source, target), entries in groups.items()]
        for target, future in jobs:
            totals[target] += future.result()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    print("## Compiled kernel bindings")
    print(f"Verified {len(public)}/{len(public)} public kernel ABIs and "
          f"{len(rows)}/{len(rows)} provider maps in {len(groups)} objects.")
    print(f"Direct provider coverage is {len(public)}/{len(public)}.")
    print(json.dumps(totals, sort_keys=True))


if __name__ == "__main__":
    main()
