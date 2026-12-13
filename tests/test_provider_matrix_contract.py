import copy
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = "unittest/test_provider_matrix.py"
spec = importlib.util.spec_from_file_location("matrix", ROOT / SCRIPT)
matrix = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matrix)


class ProviderContract(unittest.TestCase):
    def test_every_reference_runs_its_declared_symbol(self):
        observed = set()
        for path in matrix.MAPS.glob("*.json"):
            if path.name.startswith("KERNEL_"):
                continue
            data = json.loads(path.read_text())
            tests = data.get("tests") or {}
            relevant = SCRIPT in tests.get("bench", []) or SCRIPT in tests.get(
                "unit", []
            )
            for case in tests.get("parity", []):
                if isinstance(case, dict) and SCRIPT in case.get("command", ""):
                    relevant = True
                    cmd = f"python {SCRIPT} --provider {path.stem}"
                    if case["kind"] in ("llamacpp", "llama_cpp"):
                        self.assertIn(path.stem, matrix.GGML_CASES)
                        cmd += " --ggml"
                    self.assertEqual(case["command"], cmd)
            if relevant:
                observed.add(path.stem)
                self.assertEqual(
                    matrix.SYMBOLS.get(path.stem, path.stem), data["impl"]["function"]
                )
        self.assertEqual(observed, set(matrix.PROVIDERS) - set(matrix.BACKWARD))
        self.assertEqual(len(matrix.PROVIDERS), len(set(matrix.PROVIDERS)))

    def test_external_graph_targets_keep_provider_and_tolerance(self):
        graph_script = "unittest/test_provider_ggml_graphs.py"
        graph_spec = importlib.util.spec_from_file_location("graphs", ROOT / graph_script)
        graphs = importlib.util.module_from_spec(graph_spec)
        with patch.dict("sys.modules", {"test_provider_matrix": matrix}):
            graph_spec.loader.exec_module(graphs)
        for name, (_, limit) in graphs.CASES.items():
            data = json.loads((matrix.MAPS / (name + ".json")).read_text())
            expected = f"python {graph_script} --provider {name}"
            cases = [r for r in data["tests"]["parity"] if r.get("command") == expected]
            self.assertEqual(len(cases), 1, name)
            self.assertEqual(float(cases[0]["tolerance"]), limit)
            self.assertEqual(data["impl"]["function"], name)

    def test_wrong_dtype_or_provider_fails_before_native_call(self):
        name = "gemv_q4_k_q8_k"
        for section, key, value in (
            ("quant", "activation", "fp32"),
            ("impl", "function", "gemv_q6_k_q8_k"),
        ):
            data = json.loads((matrix.MAPS / (name + ".json")).read_text())
            data[section][key] = value
            with (
                patch.object(Path, "read_text", return_value=json.dumps(data)),
                self.assertRaises(ValueError),
            ):
                matrix.probe(None, name, 0)

    def test_noop_packing_fails(self):
        class Noop:
            def __call__(self, *args):
                pass

        class Broken:
            quantize_row_q8_k = Noop()

        with self.assertRaises(AssertionError):
            matrix.probe(Broken(), "quantize_row_q8_k", 0)

    def test_regression_and_unrelated_baselines_fail(self):
        row = dict(
            provider="p",
            symbol="p",
            shape=[256],
            quant={"weight": "q4_k"},
            oracle="numpy",
            samples_ns=[100] * 15,
            median_ns=100,
            max_abs=0.0,
            atol=1e-6,
        )
        current = dict(host={"cpu": "a"}, rows=[row])
        matrix.check_baseline(current, copy.deepcopy(current), 20)
        for changes in (
            dict(shape=[128]),
            dict(quant={"weight": "fp32"}),
            dict(symbol="other"),
            dict(samples_ns=[50] * 15, median_ns=50),
            dict(samples_ns=[float("nan")] * 15),
            dict(samples_ns=[]),
            dict(median_ns=1),
            dict(max_abs=1.0),
            dict(error="missing"),
        ):
            other = copy.deepcopy(current)
            other["rows"][0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                matrix.check_baseline(current, other, 20)
        for other in (
            dict(current, host={"cpu": "b"}),
            dict(current, rows=[]),
            dict(current, rows=[row, row]),
        ):
            with self.assertRaises(ValueError):
                matrix.check_baseline(current, other, 20)
