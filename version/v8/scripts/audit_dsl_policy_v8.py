#!/usr/bin/env python3
"""Audit generic compiler code for model dispatch and model-specific literals."""

from __future__ import annotations

import argparse
from collections import Counter
import subprocess
import ast
import json
import re
from pathlib import Path
from typing import Any, Iterator


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_POLICY = REPO_ROOT / "version" / "v8" / "dsl_policy.json"


class DSLPolicyError(RuntimeError):
    pass


def _function_nodes(
    tree: ast.AST, requested: set[str]
) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    nodes: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name not in requested:
                continue
            if node.name in nodes:
                raise DSLPolicyError(f"ambiguous compiler function name: {node.name}")
            nodes[node.name] = node
    return nodes


def scan_source(source: str, functions: list[str], forbidden: list[str], *, path: str) -> list[dict[str, Any]]:
    tree = ast.parse(source, filename=path)
    available = _function_nodes(tree, set(functions))
    findings: list[dict[str, Any]] = []
    forbidden_lc = tuple(item.lower() for item in forbidden)
    for function in functions:
        node = available.get(function)
        if node is None:
            raise DSLPolicyError(f"policy function not found: {path}:{function}")
        for child in ast.walk(node):
            if not isinstance(child, ast.Constant) or not isinstance(child.value, str):
                continue
            value = child.value.lower()
            matched = sorted({item for item in forbidden_lc if item in value})
            if matched:
                findings.append(
                    {
                        "path": path,
                        "function": function,
                        "line": child.lineno,
                        "literals": matched,
                        "value": child.value,
                    }
                )
    return findings


def _scope_nodes(function: ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> list[ast.AST]:
    nodes: list[ast.AST] = []
    stack = [function.body] if isinstance(function, ast.Lambda) else list(reversed(function.body))
    while stack:
        node = stack.pop()
        nodes.append(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        stack.extend(reversed(list(ast.iter_child_nodes(node))))
    return nodes


_MAPPING_LOOKUPS = {"get", "pop", "setdefault"}


def _reads_dispatch_key(node: ast.AST, keys: set[str]) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Attribute) and child.attr in keys:
            return True
        if (isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                and child.func.id == "getattr" and len(child.args) >= 2
                and isinstance(child.args[1], ast.Constant) and child.args[1].value in keys):
            return True
        if isinstance(child, ast.Subscript) and isinstance(child.slice, ast.Constant):
            if child.slice.value in keys:
                return True
        if not isinstance(child, ast.Call) or not isinstance(child.func, ast.Attribute):
            continue
        if child.func.attr not in _MAPPING_LOOKUPS or not child.args:
            continue
        key = child.args[0]
        if isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value in keys:
            return True
    return False


def _dispatch_tests(nodes: list[ast.AST]) -> Iterator[ast.expr]:
    """Yield expressions that choose a branch, provider or filtered operation."""
    for node in nodes:
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            # A presence check that only rejects an unsupported CLI argument
            # selects no model. Comparisons and provider selection still count.
            if (isinstance(node, ast.If) and isinstance(node.test, ast.Attribute)
                    and len(node.body) == 1 and isinstance(node.body[0], ast.Raise)):
                continue
            yield node.test
        elif isinstance(node, ast.match_case) and node.guard is not None:
            yield node.guard
        elif isinstance(node, ast.Match):
            yield node.subject
        elif isinstance(node, ast.Subscript):
            yield node.slice
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr in _MAPPING_LOOKUPS and node.args):
            yield node.args[0]
        elif isinstance(node, ast.comprehension):
            yield from node.ifs


def scan_model_dispatch_source(
    source: str,
    dispatch_keys: list[str],
    *,
    path: str,
    exclude_functions: list[str] | None = None,
    tree: ast.Module | None = None,
) -> list[dict[str, Any]]:
    """Reject family-based branches while permitting exact op/kernel dispatch."""
    tree = tree or ast.parse(source, filename=path)
    excluded = set(exclude_functions or [])
    keys = set(dispatch_keys)
    findings: list[dict[str, Any]] = []
    for function in ast.walk(tree):
        if isinstance(function, ast.Module):
            name = "<module>"
        elif isinstance(function, ast.Lambda):
            name = "<lambda>"
        elif isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = function.name
            if name in excluded:
                continue
        else:
            continue
        nodes = _scope_nodes(function)
        tainted: set[str] = set()
        if not isinstance(function, ast.Module):
            args = function.args
            tainted.update(arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)
                           if arg.arg in keys)
        changed = True
        while changed:
            changed = False
            for node in nodes:
                if isinstance(node, ast.Assign):
                    targets = node.targets
                    value = node.value
                elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value is not None:
                    targets = [node.target]
                    value = node.value
                else:
                    continue
                depends = _reads_dispatch_key(value, keys) or any(
                    isinstance(child, ast.Name) and child.id in tainted for child in ast.walk(value)
                )
                if not depends:
                    continue
                for target in targets:
                    for child in ast.walk(target):
                        if isinstance(child, ast.Name) and child.id not in tainted:
                            tainted.add(child.id)
                            changed = True

        for test in _dispatch_tests(nodes):
            depends = _reads_dispatch_key(test, keys) or any(
                isinstance(child, ast.Name) and child.id in tainted for child in ast.walk(test)
            )
            if depends:
                findings.append(
                    {
                        "path": path,
                        "function": name,
                        "line": test.lineno,
                        "kind": "model_dispatch",
                        "value": ast.unparse(test),
                    }
                )
    return findings


def count_model_literal_sites(source: str, forbidden: list[str], *, path: str) -> dict[str, Any]:
    """Count existing specialization without treating comments/docstrings as code."""
    tree = ast.parse(source, filename=path)
    forbidden_lc = tuple(item.lower() for item in forbidden)
    lines: set[int] = set()
    by_function: dict[str, set[int]] = {}
    parents = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    documentation_nodes = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }
    for node in ast.walk(tree):
        if (
            not isinstance(node, ast.Constant)
            or not isinstance(node.value, str)
            or node in documentation_nodes
        ):
            continue
        if not any(item in node.value.lower() for item in forbidden_lc):
            continue
        owner = "<module>"
        parent = parents.get(node)
        while parent is not None:
            if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)):
                owner = parent.name
                break
            parent = parents.get(parent)
        by_function.setdefault(owner, set()).add(node.lineno)
        lines.add(node.lineno)
    return {
        "path": path,
        "sites": len(lines),
        "functions": {
            name: len(function_lines)
            for name, function_lines in sorted(by_function.items())
        },
    }


def audit(policy_path: Path = DEFAULT_POLICY) -> dict[str, Any]:
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if policy.get("schema") != "cke.v8_dsl_policy" or policy.get("schema_version") != 1:
        raise DSLPolicyError("unsupported DSL policy schema")
    forbidden = policy.get("forbidden_model_literals")
    compiler_functions = policy.get("compiler_functions")
    compiler_files = policy.get("compiler_files", {})
    literal_site_limits = policy.get("model_literal_site_limits", {})
    dispatch_keys = policy.get("forbidden_dispatch_keys", [])
    if not isinstance(forbidden, list) or not forbidden or not all(isinstance(item, str) and item for item in forbidden):
        raise DSLPolicyError("forbidden_model_literals must be a non-empty string list")
    if not isinstance(compiler_functions, dict) or not compiler_functions:
        raise DSLPolicyError("compiler_functions must be a non-empty object")

    findings: list[dict[str, Any]] = []
    checked = 0
    for relative_path, functions in compiler_functions.items():
        if not isinstance(relative_path, str) or not isinstance(functions, list) or not functions:
            raise DSLPolicyError("each compiler policy entry requires a path and non-empty function list")
        path = REPO_ROOT / relative_path
        if not path.is_file():
            raise DSLPolicyError(f"compiler file not found: {relative_path}")
        findings.extend(
            scan_source(path.read_text(encoding="utf-8"), functions, forbidden, path=relative_path)
        )
        checked += len(functions)
    if not isinstance(compiler_files, dict):
        raise DSLPolicyError("compiler_files must be an object")
    if not isinstance(dispatch_keys, list) or not all(isinstance(item, str) and item for item in dispatch_keys):
        raise DSLPolicyError("forbidden_dispatch_keys must be a string list")
    if compiler_files and not dispatch_keys:
        raise DSLPolicyError("compiler_files requires non-empty forbidden_dispatch_keys")
    for relative_path, file_policy in compiler_files.items():
        if not isinstance(file_policy, dict):
            raise DSLPolicyError("each compiler_files entry must be an object")
        exclude = file_policy.get("exclude_functions", [])
        if not isinstance(exclude, list) or not all(isinstance(item, str) and item for item in exclude):
            raise DSLPolicyError("exclude_functions must be a string list")
        path = REPO_ROOT / relative_path
        if not path.is_file():
            raise DSLPolicyError(f"compiler file not found: {relative_path}")
        findings.extend(
            scan_model_dispatch_source(
                path.read_text(encoding="utf-8"),
                dispatch_keys,
                path=relative_path,
                exclude_functions=exclude,
            )
        )
    if not isinstance(literal_site_limits, dict):
        raise DSLPolicyError("model_literal_site_limits must be an object")
    # A new compiler stage must participate in both independent checks.
    # The v7 training policy shares this auditor and has its own scope.
    check_stages = policy_path.resolve() == DEFAULT_POLICY or any(
        path.startswith("version/v8/") for path in compiler_files
    )
    stages = REPO_ROOT / "version/v8/dsl_compiler"
    modules = sorted(stages.rglob("*.py")) if check_stages else []
    for module in modules:
        relative_path = module.relative_to(REPO_ROOT).as_posix()
        missing = [key for key, scope in (
            ("compiler_files", compiler_files),
            ("model_literal_site_limits", literal_site_limits),
        ) if relative_path not in scope]
        if missing:
            findings.append({"kind": "missing_compiler_policy", "path": relative_path,
                             "missing": missing})
    inventory: dict[str, Any] = {}
    total_sites = 0
    for relative_path, limit in literal_site_limits.items():
        if not isinstance(relative_path, str) or not isinstance(limit, int) or limit < 0:
            raise DSLPolicyError("model literal site limits require paths and non-negative integers")
        path = REPO_ROOT / relative_path
        if not path.is_file():
            raise DSLPolicyError(f"compiler file not found: {relative_path}")
        row = count_model_literal_sites(
            path.read_text(encoding="utf-8"), forbidden, path=relative_path
        )
        inventory[relative_path] = row
        total_sites += int(row["sites"])
        if row["sites"] > limit:
            findings.append(
                {
                    "path": relative_path,
                    "kind": "model_literal_site_limit",
                    "sites": row["sites"],
                    "limit": limit,
                }
            )
    return {
        "status": "fail" if findings else "pass",
        "checked_functions": checked,
        "model_literal_sites": total_sites,
        "model_literal_inventory": inventory,
        "findings": findings,
    }


# These rules apply to execution code regardless of family, path, or PR status.
SOURCE_EXTENSIONS = {
    ".py",
    ".c",
    ".cc",
    ".cpp",
    ".cxx",
    ".h",
    ".hh",
    ".hpp",
    ".hxx",
    ".inc",
    ".cu",
    ".cuh",
    ".sh",
    ".bash",
    ".cmake",
}
_NATIVE_TOKEN = re.compile(
    r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\''
)
_GEOMETRY = r"(?:num_)?(?:layers|hidden_layers|vocab_size|experts|experts_per_tok|hidden_size|top_k|n_layers|n_experts)"
_NATIVE_RULES = {
    "fixed_geometry": rf"\b{_GEOMETRY}\s*(?:=\s*|\s+)\d+\b",
    "layer_schedule": r"\b(?:i|l|layer\w*|block\w*)\s*(?:[+-]\s*\d+\s*\))?\s*%\s*[1-9]\d*\s*(?:==|!=|\?)",
    "state_commit": r"\bmem(?:cpy|move)\s*\([^;]*?\b(?:state|cache|past|kv_cache)\b[^;]*?\b(?:candidate|proposed|next_cache|next_state)\b",
    "expert_cache": r"\b(?:expert\w*|banks?)\b[^;{}]{0,80}(?:->|\.)\s*(?:used|last_used|age)\b",
    "private_dispatch": r"\b(?:invoke|run_stage|call_stage)\s*\([^;{}]*;[^{}]*?\b(?:invoke|run_stage|call_stage)\s*\(",
}
_KEYS = ["arch", "family", "model_type", "model_name"]


# Catch host-side greedy selection even after the candidate state copy has
# moved into the graph. A standalone argmax kernel has no request feedback.
_NATIVE_SELECTION = re.compile(
    r"\bif\s*\(\s*(\w+)\s*\[\s*(\w+)\s*\]\s*>=?\s*"
    r"\1\s*\[\s*(\w+)\s*\]\s*\)\s*\{?\s*\3\s*=\s*\2\s*;"
    r"|\b(?:next(?:_id|_token)?|token|prediction|best)\s*=\s*(?:\w+_)?argmax\s*\(",
    re.I,
)


def _selects_token(expr):
    if expr is None:
        return False
    for call in ast.walk(expr):
        if not isinstance(call, ast.Call):
            continue
        fn = getattr(call.func, "attr", getattr(call.func, "id", ""))
        if fn == "argmax" or (
            fn == "max" and any(k.arg == "key" for k in call.keywords)
        ):
            return True
    return False


def _native_model_comparisons(code):
    """Check only comparison arguments, including nested calls and casts."""
    comparisons = []
    depth = 0
    for token in re.finditer(
        r"\b(?:strn?casecmp|strn?cmp|strstr)\s*\(|[()]|\b(?:arch|family|model_type|model_name)\b",
        code, re.I,
    ):
        value = token[0]
        if value.endswith("("):
            depth += 1
            if value != "(":
                comparisons.append((depth, token.start()))
        elif value == ")":
            if comparisons and comparisons[-1][0] == depth:
                comparisons.pop()
            depth -= 1
        elif comparisons:
            # Report each open comparison once, including its enclosing calls.
            for _, start in comparisons:
                yield start
            comparisons.clear()


def execution_findings(source: str, *, path: str) -> list[dict[str, Any]]:
    """Find ownership violations in a source blob without importing the candidate."""
    ext = Path(path).suffix.lower()
    findings = []

    def report(kind, line):
        findings.append(dict(path=path, line=line, kind=kind))

    if ext not in SOURCE_EXTENSIONS:
        return []
    if ext in {".sh", ".bash", ".cmake"}:
        for number, line in enumerate(source.splitlines(), 1):
            if not line.lstrip().startswith("#") and re.search(
                r"\breference/[^\s]+\.(?:py|c|cpp|h|so|o)\b", line
            ):
                report("reference_dependency", number)
        return findings
    if ext != ".py":
        for m in re.finditer(r'(?m)^\s*#\s*include\s*[<"][^">]*\breference/', source):
            report("reference_dependency", source.count("\n", 0, m.start()) + 1)
        # C splices escaped newlines before recognizing comments and tokens.
        # Keep the physical source line for diagnostics and baseline matching.
        physical = [1]
        for number, line in enumerate(source.splitlines(keepends=True), 1):
            if line.endswith("\n") and not line.endswith(("\\\n", "\\\r\n")):
                physical.append(number + 1)
        code = _NATIVE_TOKEN.sub(
            lambda m: " " + "\n" * m[0].count("\n"), re.sub(r"\\\r?\n", "", source)
        )

        def native_line(offset):
            return physical[code.count("\n", 0, offset)]

        for start in _native_model_comparisons(code):
            report("model_dispatch", native_line(start))
        if re.search(
            r"\b(?:steps|tokens?|prompt|next_id|next_token|\w+_decode)\b", code, re.I
        ):
            for match in _NATIVE_SELECTION.finditer(code):
                report("host_token_selection", native_line(match.start()))
        for kind, pattern in _NATIVE_RULES.items():
            for m in re.finditer(pattern, code, re.I):
                report(kind, native_line(m.start()))
        if re.search(r"\b(?:invoke|run_stage|call_stage)\s*\(", code) and re.search(
            r"\b(?:layers|num_layers)\b", code, re.I
        ):
            for m in re.finditer(
                r"\b(?:for|while)\s*\([^)]*\b(?:layers|num_layers)\b", code, re.I
            ):
                report("private_dispatch", native_line(m.start()))
        return findings

    tree = ast.parse(source, filename=path)
    nodes = list(ast.walk(tree))
    for n in nodes:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and re.search(
            r"(?:^|_)(?:step|decode|sample|generate|next_token)$", n.name
        ):
            for ret in ast.walk(n):
                if isinstance(ret, ast.Return) and _selects_token(ret.value):
                    report("host_token_selection", ret.lineno)
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            if any(
                getattr(t, "attr", getattr(t, "id", ""))
                in {"next_id", "next_token", "token", "prediction", "token_id"}
                for t in targets
            ) and _selects_token(n.value):
                report("host_token_selection", n.lineno)
        if isinstance(n, ast.Call) and getattr(
            n.func, "attr", getattr(n.func, "id", "")
        ) in {"__import__", "import_module", "insert", "append", "join", "joinpath"}:
            if any(
                isinstance(v, ast.Constant)
                and isinstance(v.value, str)
                and re.search(r"(?:^|[./])reference(?:[./]|$)", v.value)
                for arg in n.args
                for v in ast.walk(arg)
            ):
                report("reference_dependency", n.lineno)
        if isinstance(n, ast.ImportFrom) and "reference" in (n.module or "").split("."):
            report("reference_dependency", n.lineno)
        if isinstance(n, ast.Import) and any(
            "reference" in a.name.split(".") for a in n.names
        ):
            report("reference_dependency", n.lineno)
        if (
            isinstance(n, ast.Constant)
            and isinstance(n.value, str)
            and re.search(r"(?:^|/)reference/[^\s]+\.(?:py|so|c)$", n.value)
        ):
            report("reference_dependency", n.lineno)

    def numeric(n):
        return isinstance(n, ast.Constant) and type(n.value) is int and n.value > 0

    calls = {
        ast.unparse(n.func).split(".")[-1] for n in nodes if isinstance(n, ast.Call)
    }
    builder = bool(
        calls
        & {
            "compile_native_graph",
            "compile_checked_weight_graph",
            "Graph",
            "emit",
            "Stage",
            "routed_mapping_plan",
        }
    )
    for node in nodes:
        if (
            isinstance(node, ast.keyword)
            and node.arg in {"experts", "top_k", "num_experts_per_tok"}
            and numeric(node.value)
        ):
            if builder or {"experts", "top_k"} <= {
                n.arg for n in nodes if isinstance(n, ast.keyword)
            }:
                report("fixed_geometry", node.lineno)
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if (
                    node.value
                    and isinstance(target, ast.Attribute)
                    and target.attr in ("state", "cache")
                    and ast.unparse(node.value)
                    in {"proposed", "candidate", "next_cache", "next_state"}
                ):
                    report("state_commit", node.lineno)
                if (
                    isinstance(target, ast.Name)
                    and re.fullmatch(_GEOMETRY, target.id, re.I)
                    and numeric(node.value)
                    and builder
                ):
                    report("fixed_geometry", node.lineno)
                if (
                    builder
                    and isinstance(target, ast.Tuple)
                    and isinstance(node.value, ast.Tuple)
                    and len(target.elts) >= 3
                    and all(numeric(n) for n in node.value.elts)
                ):
                    report("fixed_geometry", node.lineno)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for k, v in ((node.left, node.right), (node.right, node.left)):
                if (
                    numeric(k)
                    and isinstance(v, ast.Subscript)
                    and isinstance(v.slice, ast.Constant)
                    and isinstance(v.slice.value, str)
                    and re.search(r"size|bytes|arena", ast.unparse(v.value), re.I)
                ):
                    report("memory_formula", node.lineno)
        if isinstance(node, ast.IfExp) or (builder and isinstance(node, ast.If)):
            for expr in ast.walk(node.test):
                if (
                    isinstance(expr, ast.BinOp)
                    and isinstance(expr.op, ast.Mod)
                    and numeric(expr.right)
                    and any(
                        isinstance(v, ast.Name)
                        and re.fullmatch(r"i|l|layer\w*|block\w*", v.id)
                        for v in ast.walk(expr.left)
                    )
                ):
                    report("layer_schedule", node.lineno)
        if (
            isinstance(node, ast.For)
            and isinstance(node.iter, ast.Call)
            and ast.unparse(node.iter.func) == "range"
            and any(numeric(n) for n in node.iter.args)
        ):
            if (
                sum(
                    isinstance(c, ast.Call)
                    and isinstance(c.func, ast.Attribute)
                    and c.func.attr == "bind"
                    for c in ast.walk(node)
                )
                >= 2
            ):
                report("private_dispatch", node.lineno)
    # Run the same alias/branch analysis on helper files and compiler modules.
    if any(k in source for k in _KEYS):
        aliases = {
            n.targets[0].id: n.value.value
            for n in nodes
            if isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name)
            and isinstance(n.value, ast.Constant)
            and n.value.value in _KEYS
        }
        for n in nodes:
            if (
                isinstance(n, ast.Subscript)
                and isinstance(n.slice, ast.Name)
                and n.slice.id in aliases
            ):
                n.slice = ast.copy_location(ast.Constant(aliases[n.slice.id]), n.slice)
        for row in scan_model_dispatch_source(source, _KEYS, path=path, tree=tree):
            if (
                builder
                or "kernel" in source
                or "provider" in source
                or "dispatch" in source
                or "lower" in source
            ):
                report(row["kind"], row["line"])
    return findings


def offline_reference(path):
    return bool(re.fullmatch(r"benchmarks/[^/]+/reference/.+", path))


def execution_changes(git, base, head, *, inventory=False):
    """Check immutable blobs, including renamed files. Inventory also reports old debt."""

    def files(rev):
        return {
            entry.split("\t", 1)[1]: entry.split(" ", 1)[0]
            for entry in git("ls-tree", "-r", "-z", rev).decode().split("\0")
            if entry and " blob " in entry.partition("\t")[0]
        }

    paths = files(head)
    changed = (
        paths
        if inventory
        else paths.keys()
        & set(
            git("diff", "--no-renames", "--name-only", "-z", base, head)
            .decode()
            .split("\0")
        )
    )
    old = files(base) if not inventory else set()
    findings = []
    for path in sorted(changed):
        if Path(path).suffix.lower() not in SOURCE_EXTENSIONS or offline_reference(
            path
        ):
            continue
        if paths[path] == "120000":
            findings.append(dict(path=path, line=1, kind="execution_symlink"))
            continue
        raw = git("cat-file", "blob", f"{head}:{path}")
        try:
            source = raw.decode()
            current = execution_findings(source, path=path)
        except (SyntaxError, UnicodeError) as exc:
            findings.append(
                dict(
                    path=path, line=getattr(exc, "lineno", 1), kind="unreadable_source"
                )
            )
            continue
        if not current:
            continue
        if (
            path.startswith("tests/")
            and Path(path).name.startswith("test_")
            and path.endswith(".py")
        ):
            # Unit fixtures supply concrete shapes. Candidate closure checks never use this exemption.
            tests = [
                n
                for n in ast.walk(ast.parse(source))
                if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
            ]
            current = [
                f
                for f in current
                if f["kind"] not in ("fixed_geometry", "model_dispatch")
                or not any(n.lineno <= f["line"] <= n.end_lineno for n in tests)
            ]
        previous = Counter()
        if path in old:
            before = git("show", f"{base}:{path}").decode()
            lines = before.splitlines()
            previous.update(
                (f["kind"], lines[f["line"] - 1].strip())
                for f in execution_findings(before, path=path)
            )
        lines = source.splitlines()
        for f in current:
            key = (f["kind"], lines[f["line"] - 1].strip())
            if previous[key]:
                previous[key] -= 1
            else:
                findings.append(f)
    return findings


def git_output(*args):
    return subprocess.check_output(["git", *args])


def staged_execution_base(git):
    """Audit the full PR delta when merging the tracked main tip into a topic."""
    merge_head = Path(git("rev-parse", "--path-format=absolute", "--git-path", "MERGE_HEAD").decode().strip())
    if merge_head.is_file():
        try:
            main = git("rev-parse", "--verify", "--quiet", "refs/remotes/origin/main").decode().strip()
        except subprocess.CalledProcessError:
            return "HEAD"
        if merge_head.read_text().splitlines() == [main]:
            return main
    return "HEAD"


def inventory_scripts(policy_path: Path) -> dict[str, Any]:
    """Report potential dispatch across v8 tooling, including approved exclusions."""
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    files = policy.get("compiler_files", {})
    root = REPO_ROOT / "version/v8"
    paths = sorted(path for path in root.rglob("*.py")
                   if not any(part.startswith(".") for part in path.relative_to(root).parts))
    rows = []
    for path in paths:
        relative = path.relative_to(REPO_ROOT).as_posix()
        hits = scan_model_dispatch_source(
            path.read_text(encoding="utf-8"), policy.get("forbidden_dispatch_keys", []), path=relative
        )
        if hits:
            rows.append({"path": relative, "dispatch_gate": relative in files,
                         "excluded_functions": files.get(relative, {}).get("exclude_functions", []),
                         "candidates": hits})
    return {"checked_files": len(paths), "files_with_candidates": len(rows),
            "candidate_count": sum(len(row["candidates"]) for row in rows), "files": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument(
        "--inventory-scripts",
        action="store_true",
        help="Include advisory dispatch candidates from all v8 tools and compiler modules",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--staged", action="store_true")
    parser.add_argument("--execution-base")
    mode.add_argument("--inventory-execution", action="store_true")
    parser.add_argument("--head", default="HEAD")
    args = parser.parse_args()
    try:
        if args.staged or args.execution_base or args.inventory_execution:
            head = (
                git_output("write-tree").decode().strip() if args.staged else args.head
            )
            base = (
                git_output("merge-base", args.execution_base, args.head)
                .decode()
                .strip()
                if args.execution_base
                else "HEAD"
            )
            if args.staged and not args.execution_base:
                base = staged_execution_base(git_output)
            hits = execution_changes(
                git_output, base, head, inventory=args.inventory_execution
            )
            report = dict(
                status="review"
                if args.inventory_execution
                else "fail"
                if hits
                else "pass",
                findings=hits,
            )
        else:
            report = audit(args.policy)
        if args.inventory_scripts:
            report["script_inventory"] = inventory_scripts(args.policy)
    except (DSLPolicyError, OSError, ValueError, SyntaxError) as exc:
        report = {"status": "error", "error": str(exc)}
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] in ("pass", "review") else 1


if __name__ == "__main__":
    raise SystemExit(main())
