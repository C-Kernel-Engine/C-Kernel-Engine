"""Keep request routing driven by serving contracts and production sessions."""

import ast
from pathlib import Path

import unittest

ROOT = Path(__file__).resolve().parents[2]
ENTRYPOINTS = (
    "server/live.py",
    "server/session_v8.py",
    "server/serving_bundle.py",
    "version/v8/scripts/ck_serve_v8.py",
    "version/v8/scripts/ck_chat_completions_v8.py",
)
IDENTITY_FIELDS = {
    "model",
    "model_id",
    "model_name",
    "model_type",
    "model_family",
    "family",
    "architecture",
}


def identity(expr):
    if isinstance(expr, ast.Name):
        return expr.id in IDENTITY_FIELDS
    if isinstance(expr, ast.Attribute):
        return expr.attr in IDENTITY_FIELDS
    if isinstance(expr, ast.Subscript):
        return (
            isinstance(expr.slice, ast.Constant) and expr.slice.value in IDENTITY_FIELDS
        )
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        if expr.func.attr in {"lower", "casefold", "strip"}:
            return identity(expr.func.value)
        if expr.func.attr == "get" and expr.args:
            return (
                isinstance(expr.args[0], ast.Constant)
                and expr.args[0].value in IDENTITY_FIELDS
            )
    return False


def literal(expr):
    if isinstance(expr, (ast.Tuple, ast.Set, ast.List)):
        return any(literal(item) for item in expr.elts)
    return (
        isinstance(expr, ast.Constant)
        and isinstance(expr.value, str)
        and bool(expr.value)
    )


def violations(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in node.names]
            if isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module)
            if any("tests" in name.split(".") for name in modules):
                yield node.lineno, "production serving cannot import test adapters"
        elif isinstance(node, ast.Compare):
            left = node.left
            for right in node.comparators:
                if (identity(left) and literal(right)) or (
                    literal(left) and identity(right)
                ):
                    yield node.lineno, "select behavior from a serving contract"
                left = right
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                node.func.attr in {"startswith", "endswith"}
                and identity(node.func.value)
                and node.args
                and literal(node.args[0])
            ):
                yield node.lineno, "select behavior from a serving contract"
        elif isinstance(node, ast.Match) and identity(node.subject):
            for case in node.cases:
                if any(
                    isinstance(p, ast.MatchValue) and literal(p.value)
                    for p in ast.walk(case.pattern)
                ):
                    yield case.pattern.lineno, "select behavior from a serving contract"


class ServingBoundaryTests(unittest.TestCase):
    def test_serving_boundaries(self):
        for path in ENTRYPOINTS:
            with self.subTest(path=path):
                self.assertEqual(list(violations((ROOT / path).read_text())), [])

    def test_rejects_shortcuts(self):
        for source in (
            "from tests.replay import Session",
            "import tests.replay as backend",
            'if "demo" in body.model.lower(): pass',
            'if model_name.startswith("demo"): pass',
            'if config.get("model_type") in {"demo", "other"}: pass',
            'match model_id:\n    case "demo": pass',
        ):
            with self.subTest(source=source):
                self.assertTrue(list(violations(source)))

    def test_allows_protocol_selection_and_identity_validation(self):
        source = 'if body.model != model or tool_protocol == "tagged_json": pass'
        self.assertEqual(list(violations(source)), [])
