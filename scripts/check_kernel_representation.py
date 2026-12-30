"""Compare kernel source definitions, registered implementation sources and declaration debt."""
import argparse
from collections import Counter, defaultdict, deque
import io
import json
from pathlib import Path
import re
import subprocess

REGISTRY = "version/v8/kernel_maps/KERNEL_REGISTRY.json"
SOURCE_ABI = "version/v8/kernel_maps/KERNEL_SOURCES.json"
BASELINE = "version/v8/contracts/declaration_gaps.tsv"
SOURCE = (".c", ".cc", ".cpp", ".cxx", ".cu")
# Like the allocation audit, scan source before preprocessing to include other ISAs.
LITERALS = re.compile(r"""//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""", re.S)
FUNCTION = re.compile(
    r"(?m)^[ \t]*(?P<prefix>(?:[A-Za-z_]\w*\s+|\*\s*)+)"
    r"(?P<name>[A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{"
)


def expand_providers(source):
    """Recognize local C provider templates with an identifier as first argument.

    Only expand templates whose body defines a public function using that
    parameter. Never infer definitions from registry strings or prototypes.
    """
    joined = re.sub(r"\\\r?\n", " ", source)
    templates = {}
    for line in joined.splitlines():
        define = re.match(r"\s*#\s*define\s+(\w+)\((\w+)[^)]*\)\s*(.*)", line)
        if define:
            macro, param, body = define.groups()
            templates.pop(macro, None)
            pattern = rf"\b(?:int|void|float|double|size_t)\s+(?:\w+##)?{param}(?:##\w+)?\s*\("
            if re.search(pattern, body):
                templates[macro] = (param, body)
            continue
        undef = re.match(r"\s*#\s*undef\s+(\w+)", line)
        if undef:
            templates.pop(undef[1], None)
        invocation = re.match(r"\s*(\w+)\(\s*(\w+)\s*[,)]", line)
        if invocation and invocation[1] in templates:
            param, body = templates[invocation[1]]
            expanded = re.sub(rf"\b{param}\b", invocation[2], body).replace("##", "")
            yield expanded.replace("} ", "}\n")


def functions(source):
    masked = LITERALS.sub(" ", source)
    expanded = "\n".join(expand_providers(masked))
    masked = re.sub(r"(?m)^[ \t]*#(?:[^\n\\]|\\\n?)*", "", masked) + "\n" + expanded
    braces = re.compile(r"[{}]")
    for match in FUNCTION.finditer(masked):
        if set(match["prefix"].split()) & {"return", "else", "typedef"}:
            continue
        if match["name"] in {"if", "for", "switch", "while"}:
            continue
        signature = " ".join(match[0][:-1].split())
        depth = 1
        for brace in braces.finditer(masked, match.end()):
            depth += 1 if brace[0] == "{" else -1
            if not depth:
                body = masked[match.end():brace.start()]
                yield match["name"], "static" in match["prefix"].split(), signature, body
                break
        else:
            # Conditional compilation can leave braces unbalanced in the raw tree.
            yield match["name"], "static" in match["prefix"].split(), signature, ""


def definitions(source):
    for name, private, _, _ in functions(source):
        if not private:
            yield name


def symbol_index(symbols, calls, rows):
    """Static call witnesses only. Indirect calls and ISA reachability are unknown."""
    locations = defaultdict(set)
    for path, name in symbols:
        locations[name].add(path)
    roots = defaultdict(list)
    for row in rows:
        impl = row.get("impl", {})
        for path in impl.get("sources", []):
            key = path, impl.get("function")
            if key in symbols:
                roots[key].append(row["id"])
    parent = dict.fromkeys(roots)
    queue = deque(sorted(roots))
    while queue:
        caller = queue.popleft()
        for callee in sorted(calls.get(caller, ())):
            target = caller[0], callee
            if target not in calls:
                if len(locations[callee]) != 1:
                    continue
                target = next(iter(locations[callee])), callee
            if target not in parent:
                parent[target] = caller
                queue.append(target)
    for key in sorted(symbols):
        if not key[0].startswith("src/kernels/"):
            continue
        chain = []
        node = key
        while parent.get(node):
            node = parent[node]
            chain.append("::".join(node))
        yield {"source": key[0], "symbol": key[1], "direct_maps": sorted(roots.get(key, [])),
               "caller_chain": chain, "root_maps": sorted(roots.get(node, []))}


def git(*args, data=None):
    return subprocess.check_output(["git", *args], input=data)


def inventory(rev, index=None):
    rows = json.loads(git("show", f"{rev}:{REGISTRY}"))["kernels"]
    sources = {p for row in rows for p in row.get("impl", {}).get("sources", [])}
    files = {}
    for entry in git("ls-tree", "-rz", rev, "--", "src", "version/v8/src").split(b"\0"):
        if not entry:
            continue
        meta, path = entry.decode().split("\t", 1)
        mode, kind, oid = meta.split()
        if path in sources or (path.startswith("src/kernels/") and path.endswith(SOURCE)):
            if kind != "blob" or mode == "120000":
                raise ValueError(f"expected regular kernel source {path!r}")
            files[path] = oid
    data = io.BytesIO(git("cat-file", "--batch", data="".join(f"{oid}\n" for oid in files.values()).encode()))
    symbols = set()
    calls = defaultdict(set)
    signatures = defaultdict(set)
    for path in files:
        size = int(data.readline().split()[2])
        for name, private, signature, body in functions(data.read(size).decode()):
            if not private:
                symbols.add((path, name))
                signatures[path, name].add(signature)
            if index is not None:
                calls[path, name].update(re.findall(r"\b([A-Za-z_]\w*)\s*\(", body))
        data.read(1)
    debt = git("show", f"{rev}:{BASELINE}").decode().splitlines()
    if index is not None:
        for row in symbol_index(symbols, calls, rows):
            row["source_signatures"] = sorted(signatures[row["source"], row["symbol"]])
            index.append(row)
    return compare(symbols, rows, files, debt)


def compare(symbols, rows, files, debt):
    errors = Counter(f"declaration gap: {key}" for key in debt)
    public = {pair for pair in symbols if pair[0].startswith("src/kernels/")}
    covered = set()
    for row in rows:
        impl = row.get("impl", {})
        name = impl.get("function")
        if not name:
            errors[f"{row['id']}: no named implementation"] += 1
            continue
        matches = set()
        for path in impl.get("sources", []):
            if path not in files:
                errors[f"{row['id']}: missing source {path}"] += 1
            if (path, name) in symbols:
                matches.add((path, name))
        if not matches:
            errors[f"{row['id']}: no public definition of {name} in declared sources"] += 1
        covered.update(matches)
    for path, name in public - covered:
        errors[f"{path}: unmapped public function {name}"] += 1
    return errors, len(public), len(public & covered), len(rows)


def source_bindings(data, index, base=None):
    """Pin outstanding source ABIs without waiving a single missing map."""
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate source ABI key")
        return result

    doc = json.loads(data, object_pairs_hook=unique)
    if set(doc) != {"schema", "sources"} or doc["schema"] != "cke.v8.unbound_source_abi.v1":
        raise ValueError("invalid kernel source ABI schema")
    expected = {(row["source"], row["symbol"]) for row in index if not row["direct_maps"]}
    # Before this schema the file contained a stale v7 inventory.
    previous = json.loads(base, object_pairs_hook=unique) if base else {}
    frozen = previous.get("schema") == doc["schema"]
    bindings = {}
    for source, entries in doc["sources"].items():
        if not entries or not re.fullmatch(r"src/kernels/(?:[a-zA-Z0-9_]+/)*[a-zA-Z0-9_]+[.]c", source):
            raise ValueError(f"invalid source ABI path or empty group: {source}")
        for name, entry in entries.items():
            key = source, name
            if key not in expected:
                raise ValueError(f"remove stale ABI after promotion or removal: {key}")
            if (set(entry) != {"role", "target", "prototype"} or
                    entry["role"] not in {"compute", "optimizer", "reference", "conversion", "state",
                                          "introspection", "planning", "backward"}):
                raise ValueError(f"invalid source ABI fields for {key}")
            prototype = entry["prototype"]
            if (not isinstance(prototype, str) or not re.fullmatch(r"[A-Za-z_]\w*", name)
                    or not re.fullmatch(r"[\w *]+\b" + re.escape(name) + r"\([\w *,\[\]]+\);", prototype)
                    or not isinstance(entry["target"], str)):
                raise ValueError(f"invalid C prototype or target for {key}")
            if frozen and previous["sources"].get(source, {}).get(name) != entry:
                raise ValueError(f"new or changed unbound ABI requires a direct map: {key}")
            bindings[key] = entry
    missing = expected - bindings.keys()
    if missing:
        raise ValueError(f"missing source ABIs: {sorted(missing)}")
    return bindings


def verify_promotions(previous, current, rows, oracles, consumers):
    """Newly covered symbols need one complete path through both test gates."""
    covered = {(item["source"], item["symbol"]) for item in previous if item["direct_maps"]}
    observed = {filename for names in consumers.values() for filename in names}
    registry = {row["id"]: row for row in rows}
    promoted = 0
    for item in current:
        key = item["source"], item["symbol"]
        if not item["direct_maps"] or key in covered:
            continue
        for name in item["direct_maps"]:
            row = registry[name]
            oracle = oracles.get(name, {})
            if (row.get("operation_interface") and row.get("call_abi", {}).get("params")
                    and row.get("impl", {}).get("c_declaration")
                    and row.get("_source_file") in observed
                    and oracle.get("cases") and oracle.get("oracle") and oracle.get("python")):
                promoted += 1
                break
        else:
            raise ValueError(f"{key}: direct coverage requires an interface, C declaration, "
                             "call ABI, registered oracle cases and a generated consumer")
    return promoted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("head")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    old_index = []
    previous = inventory(args.base, old_index)[0]
    index = []
    errors, total, covered, maps = inventory(args.head, index)
    promoted = verify_promotions(
        old_index, index, json.loads(git("show", f"{args.head}:{REGISTRY}"))["kernels"],
        json.loads(git("show", f"{args.head}:version/v8/testing/kernel_oracles.json")),
        json.loads(git("show", f"{args.head}:version/v8/regression/provider_consumers.json")))
    print(f"Verified oracle and generated consumer registrations for {promoted} newly covered definitions.")
    added = errors - previous
    bindings = source_bindings(git("show", f"{args.head}:{SOURCE_ABI}"), index,
                               git("show", f"{args.base}:{SOURCE_ABI}"))
    for item in index:
        item["unbound_abi"] = bindings.get((item["source"], item["symbol"]))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "representation.json").write_text(json.dumps(
        {"gaps": errors, "new": added, "resolved": previous - errors}, indent=2, sort_keys=True
    ) + "\n")
    (args.out / "kernel-symbols.json").write_text(json.dumps(index, indent=2) + "\n")
    indirect = sum(bool(item["caller_chain"]) for item in index)
    print("## Kernel source and map ownership\n")
    print(f"Matched {covered} of {total} public definitions in src/kernels to {maps} registry entries. "
          f"Found {added.total()} new gaps. See representation.json for legacy debt and resolved items.")
    print(f"Of {total-covered} unmatched definitions, {indirect} have a potential call path "
          f"from a registered implementation and {total-covered-indirect} need source review. "
          "Neither group counts as a direct map. See kernel-symbols.json.")
    for issue in sorted(added):
        print(f"- {issue!r}")
    return int(bool(added))


if __name__ == "__main__":
    raise SystemExit(main())
