"""Compare kernel source definitions, registered implementation sources and declaration debt."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import re
import subprocess

REGISTRY = "version/v8/kernel_maps/KERNEL_REGISTRY.json"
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


def definitions(source):
    masked = LITERALS.sub(" ", source)
    expanded = "\n".join(expand_providers(masked))
    masked = re.sub(r"(?m)^[ \t]*#(?:[^\n\\]|\\\n?)*", "", masked) + "\n" + expanded
    for match in FUNCTION.finditer(masked):
        if set(match["prefix"].split()) & {"static", "return", "else", "typedef"}:
            continue
        if match["name"] not in {"if", "for", "switch", "while"}:
            yield match["name"]


def git(*args, data=None):
    return subprocess.check_output(["git", *args], input=data)


def inventory(rev):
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
    for path in files:
        size = int(data.readline().split()[2])
        symbols.update((path, name) for name in definitions(data.read(size).decode()))
        data.read(1)
    debt = git("show", f"{rev}:{BASELINE}").decode().splitlines()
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("head")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    previous = inventory(args.base)[0]
    errors, total, covered, maps = inventory(args.head)
    added = errors - previous
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "representation.json").write_text(json.dumps(
        {"gaps": errors, "new": added, "resolved": previous - errors}, indent=2, sort_keys=True
    ) + "\n")
    print("## Kernel source and map ownership\n")
    print(f"Matched {covered} of {total} public definitions in src/kernels to {maps} registry entries. "
          f"Found {added.total()} new gaps. See representation.json for legacy debt and resolved items.")
    for issue in sorted(added):
        print(f"- {issue!r}")
    return int(bool(added))


if __name__ == "__main__":
    raise SystemExit(main())
