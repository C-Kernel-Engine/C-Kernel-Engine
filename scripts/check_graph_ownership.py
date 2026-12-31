"""Reject private circuit builders and request runtimes in changed Git blobs."""

import argparse
import ast
import json
from pathlib import PurePosixPath
import re
import subprocess
import sys


def git(*args):
    return subprocess.check_output(["git", *args])


def keys(node):
    if isinstance(node, ast.Dict):
        return {k.value for k in node.keys if isinstance(k, ast.Constant)}
    if isinstance(node, ast.Call):
        return {k.arg for k in node.keywords}
    return set()


def python_issues(source):
    tree = ast.parse(source)
    nodes = list(ast.walk(tree))
    strings = {n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    calls = {n.id for n in nodes if isinstance(n, ast.Name)}
    calls.update(n.attr for n in nodes if isinstance(n, ast.Attribute))
    imports = set()
    for n in nodes:
        if isinstance(n, ast.Import):
            imports.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module:
            imports.add(n.module.split(".")[0])
    if (imports & {"torch", "numpy", "jax", "tensorflow"}
            and calls & {"CDLL", "dlopen", "LoadLibrary"}
            and calls & {"einsum", "matmul", "softmax", "scaled_dot_product_attention", "conv2d"}):
        yield "Python combines native loading and framework model math"
    for n in nodes:
        fields = keys(n)
        if ({"op", "kernel", "returns_status"} <= fields or {"native_entry", "block_types"} <= fields
                or {"op", "graph_slots"} <= fields):
            yield "Python constructs circuit operations"
            break
        if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store):
            fields = {k.slice.value for k in ast.walk(n) if isinstance(k, ast.Subscript)
                      and isinstance(k.slice, ast.Constant)}
            if {"native_entry", "function"} <= fields or {"block_types", "ops"} <= fields:
                yield "Python rewrites the executable circuit"
                break
    if "compile_native_graph" in calls and calls & {"CDLL", "dlopen", "LoadLibrary"}:
        yield "Python combines graph compilation and private native loading"
    links_generated = any(s.startswith("-l:") and s.endswith("generated.so") for s in strings)
    emits_header = any(s.endswith(".h") and "*" not in s for s in strings)
    uses_compiler = "subprocess" in calls and strings & {"cc", "gcc", "clang", "g++"}
    if uses_compiler and (links_generated or ("compile_native_graph" in calls and emits_header)):
        yield "Python builds a private native host"
    for call in (n for n in nodes if isinstance(n, ast.Call)):
        method = getattr(call.func, "attr", getattr(call.func, "id", None))
        if method in {"greedy_replay", "ck_greedy_replay_v8"}:
            args = [*call.args, *(kw.value for kw in call.keywords)]
            if any(isinstance(x, ast.Attribute) and x.attr in {"step", "decode", "forward", "prefill"}
                   for arg in args for x in ast.walk(arg)):
                yield "Python supplies model execution to a native feedback callback"
                break
    for loop in nodes:
        if not isinstance(loop, (ast.For, ast.While, ast.AsyncFor)):
            continue
        methods = {getattr(n.func, "attr", getattr(n.func, "id", None))
                   for n in ast.walk(loop) if isinstance(n, ast.Call)}
        if "argmax" in methods and methods & {"step", "decode", "forward", "prefill"}:
            yield "Python selects tokens in a model execution loop"
            break
    for n in nodes:
        if isinstance(n, ast.Assign) and "candidate" in ast.dump(n.value).lower():
            if any(isinstance(t, ast.Subscript) and "cache" in ast.dump(t).lower() for t in n.targets):
                yield "Python publishes candidate cache state"
                break


def native_issues(source):
    code = re.sub(r"/\*.*?\*/|//[^\n]*", " ", source, flags=re.S)
    entry = (re.search(r"\b\w+\s*\(\s*arena\s*,\s*(?:arena_size|\w*bytes|size)\s*\)", code)
             or re.search(r"\bint\s+\w+\s*\(\s*(?:uint8_t|void)\s*\*\s*\w*\s*,\s*size_t\b\s*\w*\s*\)", code))
    if (entry and re.search(r"\b(?:for|while)\s*\(", code)
            and re.search(r"\b(?:logits|scores|vocab)\w*\b", code, re.I)
            and re.search(r"\b\w*(?:cache|candidate|position|token)\w*\b", code, re.I)):
        yield "handwritten native token loop"


CATALOG = "version/v8/reports/diagnostic_circuit_exports.json"
RECORDS = "version/v8/testing/execution/"
DECLARATION = re.compile(r"(?:vision/)?[A-Za-z0-9_-]+")


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def document(head, path):
    if not git("ls-tree", head, "--", path).startswith(b"100644 blob "):
        raise ValueError(f"expected tracked declaration {path}")
    return json.loads(git("cat-file", "blob", f"{head}:{path}"), object_pairs_hook=unique)


def builders(head):
    if not git("ls-tree", head, "--", CATALOG):
        return {}
    result = {}
    for name, recipe in document(head, CATALOG).items():
        builder = recipe["builder"]
        if (not re.fullmatch(r"[A-Za-z0-9_-]+", name)
                or not re.fullmatch(r"(?:scripts|tts|decision)/[A-Za-z0-9_]+[.]py", builder)
                or not re.fullmatch(r"[0-9a-f]{64}", recipe["sha256"])):
            raise ValueError(f"invalid circuit export {name!r}")
        path = "version/v8/" + builder
        if not git("ls-tree", head, "--", path).startswith((b"100644 blob ", b"100755 blob ")):
            raise ValueError(f"missing regular builder {path}")
        result[name] = path
    return result


def check_record(head, path, catalog):
    record = document(head, path)
    related = record.get("related_circuits", [])
    if not isinstance(related, list):
        raise ValueError(f"{path}: related_circuits must be an array")
    seen = set()
    for name in [record.get("circuit"), *related]:
        check_circuit(head, path, name, catalog)
        if name in seen:
            raise ValueError(f"{path}: duplicate circuit {name}")
        seen.add(name)


def check_circuit(head, path, name, catalog):
    if not isinstance(name, str) or not DECLARATION.fullmatch(name):
        raise ValueError(f"{path}: identify a declared or pinned generated circuit in 'circuit'")
    if name in catalog:
        return
    graph = document(head, f"version/v8/circuits/{name}.json")
    if not isinstance(graph, dict):
        raise ValueError(f"{path}: invalid circuit {name!r}")
    if not (graph.get("block_types") or graph.get("components") or graph.get("extends")
            or (name.startswith("vision/") and graph.get("header"))):
        raise ValueError(f"{path}: empty circuit {name!r}")


def audit(base, head, body=""):
    catalog = builders(head)
    changed = git("diff", "--raw", "--no-abbrev", "--no-renames", "--diff-filter=AMT",
                  "-z", f"{base}...{head}")
    visible = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
    records = {RECORDS + slug + ".json" for slug in re.findall(
        r"^Execution:[ \t]*(?:partial|generated-e2e)[ \t]+([a-z0-9_-]+)[ \t]*\r?$",
        visible, re.MULTILINE)}
    # Validate all links, including records untouched by a circuit or catalog removal.
    for revision in (base, head):
        paths = git("ls-tree", "-r", "--name-only", "-z", revision, "--", RECORDS)
        records.update(p for p in paths.decode().split("\0") if p.endswith(".json"))
    fields = iter(changed.decode().split("\0")[:-1])
    for metadata, path in zip(fields, fields, strict=True):
        _, mode, _, blob, _ = metadata.split()
        if path.startswith(RECORDS) and path.endswith(".json"):
            records.add(path)
        file = PurePosixPath(path)
        suffix = file.suffix.lower()
        if suffix not in {".py", ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".cu"}:
            continue
        if mode == "120000":
            yield f"{path!r}: symlinked source cannot be audited"
            continue
        source = git("cat-file", "blob", blob).decode()
        check = python_issues if suffix == ".py" else native_issues
        for issue in check(source):
            fixture = (path.startswith(("tests/", "server/tests/", "unittest/"))
                       and file.name.startswith("test_"))
            # Exceptions cover authoring only. No path can waive request ownership.
            if (fixture or path.startswith("version/v8/dsl_compiler/") or path in catalog.values()):
                if issue in {"Python constructs circuit operations",
                             "Python rewrites the executable circuit"}:
                    continue
            yield f"{path!r}: {issue}"
    for path in sorted(records):
        try:
            check_record(head, path, catalog)
        except ValueError as exc:
            yield str(exc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("head")
    parser.add_argument("--body-file", type=argparse.FileType("r", encoding="utf-8"))
    args = parser.parse_args()
    errors = list(audit(args.base, args.head, args.body_file.read() if args.body_file else ""))
    if errors:
        print(*errors, sep="\n", file=sys.stderr)
        sys.exit("Use circuit/model map data, shared compiler lowering and the shared request runtime. See CONTRIBUTING.md.")
