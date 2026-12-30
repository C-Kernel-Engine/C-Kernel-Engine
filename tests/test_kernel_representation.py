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

    def test_cannot_approve_own_debt(self):
        def gaps(lines):
            return compare(set(), [], set(), lines)[0]
        self.assertTrue(gaps(["x", "x"]) - gaps(["x"]))
        self.assertTrue(gaps(["y"]) - gaps(["x"]))
        self.assertFalse(gaps([]) - gaps(["x"]))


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
