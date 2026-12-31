"""Regression cases for both directions of kernel representation."""
import unittest

from scripts.check_kernel_representation import compare, definitions


class Representation(unittest.TestCase):
    path = "src/kernels/rows.c"
    row = {"id": "rows_v1", "impl": {"function": "rows", "sources": [path]}}

    def test_public_definition_only(self):
        code = """
        /* int pretend(void) {} */
        #ifdef __AVX2__
        static inline int helper(int x) { return x; }
        void declared(int x);
        int
        rows(const float *data,
             size_t size) {
            if (size) { return helper(1); }
            return 0;
        }
        #endif
        """
        self.assertEqual(list(definitions(code)), ["rows"])

    def test_map_must_match_source_and_symbol(self):
        for symbols in (set(), {(self.path, "renamed")}, {("src/kernels/other.c", "rows")}):
            gaps, _, covered, _ = compare(symbols, [self.row], {self.path}, [])
            self.assertEqual(covered, 0)
            self.assertTrue(any("no public definition" in issue for issue in gaps))

    def test_removal_and_repair(self):
        symbols = {(self.path, "rows")}
        clear, total, covered, maps = compare(symbols, [self.row], {self.path}, [])
        self.assertEqual((total, covered, maps), (1, 1, 1))
        self.assertFalse(clear)
        missing = compare(symbols, [], {self.path}, [])[0]
        self.assertTrue(missing - clear)
        self.assertFalse(clear - missing)

    def test_source_coverage_has_no_baseline_exemption(self):
        from scripts.check_kernel_representation import blocking_gaps
        for symbols, maps in (({(self.path, "rows")}, []), (set(), [self.row])):
            gaps = compare(symbols, maps, {self.path}, ["old"])[0]
            self.assertEqual(len(blocking_gaps(gaps, gaps)), 1)
        declarations = compare(set(), [], set(), ["old"])[0]
        self.assertFalse(blocking_gaps(declarations, declarations))
        self.assertTrue(blocking_gaps(declarations, type(declarations)()))

    def test_cannot_approve_own_debt(self):
        def gaps(lines):
            return compare(set(), [], set(), lines)[0]
        self.assertTrue(gaps(["x", "x"]) - gaps(["x"]))
        self.assertTrue(gaps(["y"]) - gaps(["x"]))
        self.assertFalse(gaps([]) - gaps(["x"]))

    def test_provider_macro_needs_a_real_public_definition(self):
        source = r"""
#define PROJECTION(id, type) \
static float id##_internal(void) { return 0; } \
int rows_##id##_checked(type x) { return id##_internal(); }
PROJECTION(q4, float)
#undef PROJECTION
PROJECTION(q8, float)
#define DECLARE(id) int id(void);
DECLARE(prototype)
"""
        self.assertEqual(list(definitions(source)), ["rows_q4_checked"])

    def test_static_path_does_not_grant_a_direct_binding(self):
        from scripts.check_kernel_representation import symbol_index
        root = self.path, "rows"
        helper = self.path, "helper"
        leaf = "src/kernels/math.c", "leaf"
        calls = {root: {"helper"}, helper: {"leaf", "rows"}, leaf: set()}
        index = {x["symbol"]: x for x in symbol_index({root, leaf}, calls, [self.row])}
        self.assertEqual(index["leaf"]["direct_maps"], [])
        self.assertEqual(index["leaf"]["root_maps"], ["rows_v1"])
        self.assertEqual(index["leaf"]["caller_chain"], ["::".join(helper), "::".join(root)])
        self.assertTrue(compare({root, leaf}, [self.row], {self.path}, [])[0])
        duplicate = "src/kernels/other.c", "leaf"
        for entry in symbol_index({root, leaf, duplicate}, calls, [self.row]):
            if entry["symbol"] == "leaf":
                self.assertFalse(entry["caller_chain"])

    def test_source_abi_is_never_a_map(self):
        import json
        from scripts.check_kernel_representation import source_bindings
        entry = dict(role="compute", target="haswell", prototype="void rows(int n);")
        doc = dict(schema="cke.v8.unbound_source_abi.v1", sources={self.path: {"rows": entry}})
        index = [dict(source=self.path, symbol="rows", direct_maps=[])]
        self.assertEqual(source_bindings(json.dumps(doc), index)[self.path, "rows"], entry)
        self.assertTrue(compare({(self.path, "rows")}, [], {self.path}, [])[0])
        with self.assertRaisesRegex(ValueError, "missing"):
            source_bindings(json.dumps(dict(doc, sources={})), index)
        with self.assertRaisesRegex(ValueError, "stale"):
            source_bindings(json.dumps(doc), [dict(index[0], direct_maps=["rows_v1"])])
        base = json.dumps(doc)
        entry["prototype"] = "void rows(float n);"
        with self.assertRaisesRegex(ValueError, "changed unbound ABI"):
            source_bindings(json.dumps(doc), index, base)
        source_bindings(json.dumps(dict(doc, sources={})), [], base)
        for bad in ("void other(int n);", "void rows();", "void rows(int n); void x();"):
            entry["prototype"] = bad
            with self.assertRaises(ValueError):
                source_bindings(json.dumps(doc), index)

    def test_compiled_abi_needs_definition_and_exact_type(self):
        from pathlib import Path
        import subprocess
        import tempfile
        import platform
        from scripts.check_kernel_source_abi import compile_group
        if platform.machine() != "x86_64":
            self.skipTest("x86 compile fixture")
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder).resolve() / "probe.c"
            def compile_one():
                compile_group(source, "haswell", {"rows": {"prototype": "void rows(int n);"}}, "", "")
            source.write_text("void rows(int n);")
            with self.assertRaisesRegex(ValueError, "missing exported"):
                compile_one()
            source.write_text("void rows(float n) {}")
            with self.assertRaises(subprocess.CalledProcessError):
                compile_one()
            source.write_text("void rows(int n) {}")
            compile_one()

    def test_new_coverage_needs_one_complete_provider(self):
        from scripts.check_kernel_representation import verify_promotions

        old = dict(source=self.path, symbol="rows", direct_maps=[])
        new = dict(old, direct_maps=["rows_v1"])
        row = dict(self.row, _source_file="rows.json", operation_interface="rows.v1",
                   impl=dict(self.row["impl"], c_declaration="void rows(int n);"),
                   call_abi={"params": [{"name": "n"}]})
        cases = {"rows_v1": {"oracle": "numpy", "python": "suite", "cases": ["test.py::rows"]}}
        consumers = {"test.py::checked": ["rows.json"]}
        for previous in ([], [old]):
            self.assertEqual(verify_promotions(previous, [new], [row], cases, consumers), 1)
            for candidate, oracle, tests in (
                (row, {}, consumers), (row, cases, {"test.py::checked": ["other.json"]}),
                (dict(row, call_abi={}), cases, consumers),
                (dict(row, operation_interface=""), cases, consumers),
            ):
                with self.assertRaisesRegex(ValueError, "direct coverage"):
                    verify_promotions(previous, [new], [candidate], oracle, tests)
        self.assertEqual(verify_promotions([new], [new], [row], {}, {}), 0)
        query = dict(row, selection={"status": "diagnostic"},
                     call_abi={"version": 1, "scalar_result": "size_t", "params": []},
                     impl=dict(row["impl"], c_declaration="size_t rows(void);"))
        self.assertEqual(verify_promotions([old], [new], [query], cases, consumers), 1)
        effect = dict(row, op="lifecycle", selection={"status": "diagnostic"},
                      lifecycle={"action": "reset", "companion": "read"},
                      inputs=[], outputs=[], weights=[], scratch=[],
                      call_abi={"version": 1, "params": []},
                      impl=dict(row["impl"], c_declaration="void rows(void);"))
        read = dict(id="read", _source_file="read.json", outputs=[{"name": "counter"}])
        linked = {"test.py::rows": ["rows.json", "read.json"]}
        self.assertEqual(verify_promotions([old], [new], [effect, read], cases, linked), 1)
        for broken, observed in ((effect, consumers), (dict(effect, outputs=read["outputs"]), linked),
                                 (dict(effect, selection={"status": "production"}), linked),
                                 (dict(effect, impl=row["impl"]), linked)):
            with self.assertRaisesRegex(ValueError, "direct coverage"):
                verify_promotions([old], [new], [broken, read], cases, observed)
        for broken in (
            dict(query, impl=row["impl"]),
            dict(query, selection={"status": "production"}),
            dict(query, call_abi={"params": []}),
            dict(query, call_abi=dict(query["call_abi"], scalar_result="int")),
        ):
            with self.assertRaisesRegex(ValueError, "direct coverage"):
                verify_promotions([old], [new], [broken], cases, consumers)

    def test_attached_brace_and_pointer_return_are_definitions(self):
        source = "void first(void) {}int second(void) {return 1;}\nconst char* backend(void) {return 0;}"
        self.assertEqual(list(definitions(source)), ["first", "second", "backend"])

    def test_map_is_checked_independently_of_registry_generation(self):
        import json
        from pathlib import Path
        import tempfile
        from scripts.check_kernel_source_abi import live_maps

        with tempfile.TemporaryDirectory() as folder:
            registry = Path(folder) / "KERNEL_REGISTRY.json"
            path = Path(folder) / "rows.json"
            row = dict(self.row, name="rows_v1", _source_file=path.name)
            path.write_text(json.dumps(self.row))
            registry.write_text(json.dumps({"kernels": [row]}))
            self.assertEqual(live_maps(registry), [row])
            registry.write_text(json.dumps({"kernels": [row, row]}))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                live_maps(registry)
            registry.write_text(json.dumps({"kernels": [row]}))
            path.write_text(json.dumps(dict(self.row, impl={"function": "other"})))
            with self.assertRaisesRegex(ValueError, "stale"):
                live_maps(registry)
            path.write_text('{"id":"rows_v1","id":"other"}')
            with self.assertRaisesRegex(ValueError, "duplicate JSON"):
                live_maps(registry)
            registry.write_text('{"kernels":[]}')
            with self.assertRaisesRegex(ValueError, "missing from registry"):
                live_maps(registry)

    def test_binding_plan_rejects_wrong_source_order_and_alias(self):
        from scripts.check_kernel_source_abi import binding_plan
        locations = {(self.path, "rows"): "external"}
        row = dict(self.row, impl=dict(self.row["impl"], c_declaration="int rows(int n, int m);"),
                   call_abi={"params": [{"name": "n"}, {"name": "m"}]})
        self.assertEqual(binding_plan([row], locations, {})[0]["result"], "int")
        with self.assertRaisesRegex(ValueError, "one external"):
            binding_plan([row], {}, {})
        with self.assertRaisesRegex(ValueError, "invalid C declaration"):
            binding_plan([dict(row, impl=dict(row["impl"], function="fake"))],
                         {(self.path, "fake"): "external"}, {})
        row["call_abi"]["params"].reverse()
        with self.assertRaisesRegex(ValueError, "order differs"):
            binding_plan([row], locations, {})

    def test_compiler_detects_unscanned_export(self):
        from pathlib import Path
        import platform
        import tempfile
        from scripts.check_kernel_source_abi import compile_group
        if platform.machine() != "x86_64":
            self.skipTest("x86 compile fixture")
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder).resolve() / "unexpected.c"
            source.write_text("#define MAKE(name) int name(void) {return 1;}\nMAKE(hidden)")
            with self.assertRaisesRegex(ValueError, "untracked compiled exports.*hidden"):
                compile_group(str(source), "haswell", {}, "", "", known=set())

    def test_alias_cannot_inherit_a_consumer(self):
        from scripts.check_kernel_representation import verify_promotions
        item = dict(source=self.path, symbol="rows", direct_maps=["rows_v1"])
        alias = dict(self.row, id="alias", _source_file="alias.json")
        with self.assertRaisesRegex(ValueError, "new map alias"):
            verify_promotions([item], [dict(item, direct_maps=["rows_v1", "alias"])],
                              [self.row, alias], {}, {"test.py::rows": ["rows.json"]}, {"rows_v1"})

    def test_call_cast_must_match_pointee(self):
        from scripts.check_kernel_source_abi import binding_plan
        locations = {(self.path, "rows"): "external"}
        arg = dict(name="x", cast="float*")
        row = dict(self.row, impl=dict(self.row["impl"], c_declaration="void rows(const float *x);"),
                   call_abi={"params": [arg]})
        self.assertEqual(len(binding_plan([row], locations, {})), 1)
        for cast in ("double *", "float **", "void *"):
            arg["cast"] = cast
            with self.assertRaisesRegex(ValueError, "incompatible cast"):
                binding_plan([row], locations, {})

    def test_logical_embedding_signature_preserves_dtype_dispatch(self):
        import json
        from pathlib import Path
        from scripts.check_kernel_representation import implementation
        root = Path(__file__).resolve().parents[1]
        doc = json.loads((root / "version/v8/kernel_maps/dense_embedding_lookup.json").read_text())
        self.assertEqual(implementation(doc)["function"], doc["signature"]["function"])
        # A fixed physical entry would override FP32 training dispatch.
        self.assertNotIn("impl", doc)


def test_macro_providers():
    code = """
    #define ROW(kind, value) static void helper_##kind(void) {} void run_##kind(void) {}
    #define WRAP(NAME) int NAME(void) { return 0; }
    #define PROTO(name) void name(void);
    ROW(fp32, 1)
    WRAP(rotary)
    PROTO(unimplemented)
    #undef WRAP
    WRAP(unknown)
    """
    assert set(definitions(code)) == {"run_fp32", "rotary"}
