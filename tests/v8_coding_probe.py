"""Opt-in publisher Jinja -> native session -> isolated C11 behavioral probes.

Run one bundle per process. The runner leaves generated sources in a private
tmpfs and never runs a compiler or an executable outside Bubblewrap.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

PROMPTS = {
    "lower_bound": "Implement C11 function size_t lower_bound(const int *a, size_t n, int x). For sorted input return the first index with a[i] >= x or n if absent. Handle duplicates, NULL when n=0, O(log n), no overflow. Output only the function in a C code block.",
    "reverse": "Write a C function void reverse(char *s) to reverse a NUL-terminated string in place. Handle NULL and empty strings safely. O(1) space. Output only the function inside a C code block.",
}
HEADERS = """#include <stddef.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
"""
CHECKS = {
    "lower_bound": """
size_t lower_bound(const int *, size_t, int);
int main(void) {
    if (lower_bound(NULL, 0, 42) != 0) return 1;
    const int a[] = {INT_MIN, -9, -2, -2, -2, 0, 3, 3, 12, INT_MAX};
    const int keys[] = {INT_MIN, -10, -9, -3, -2, -1, 0, 1, 3, 5, 12, 13, INT_MAX};
    for (size_t n = 1; n <= sizeof(a)/sizeof(*a); ++n)
        for (size_t j = 0; j < sizeof(keys)/sizeof(*keys); ++j) {
            size_t expected = 0;
            while (expected < n && a[expected] < keys[j]) ++expected;
            if (lower_bound(a, n, keys[j]) != expected) return 2;
        }
    return 42;
}
""",
    "reverse": """
void reverse(char *);
int main(void) {
    reverse(NULL);
    for (size_t n = 0; n <= 257; ++n) {
        char data[260], original[260];
        memset(data, 42, sizeof data);
        for (size_t i = 1; i <= n; ++i) data[i] = (char)(1 + (i*7)%125);
        data[n+1] = 0;
        memcpy(original, data, sizeof data);
        reverse(data+1);
        if (data[0] != 42 || data[n+1] || data[n+2] != 42) return 1;
        for (size_t i = 1; i <= n; ++i)
            if (data[i] != original[n+1-i]) return 2;
    }
    return 42;
}
"""
}


def grade(name, answer):
    match = re.search(r"```(?:c|c11)?[ \t]*\n(.*?)```", answer, re.I | re.S)
    if not match:
        return "missing_complete_block"
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise RuntimeError("Bubblewrap is required for isolated execution")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # Keep a supplied demo main intact, but link the independent test entry instead.
        (root / "candidate.c").write_text(HEADERS + "#define main candidate_demo_main\n" + match[1])
        (root / "check.c").write_text(HEADERS + CHECKS[name])
        # Build in a separate translation unit so candidate macros cannot
        # change the test cases. Exit 42 distinguishes success from exit(0).
        cmd = [bwrap, "--unshare-all", "--die-with-parent", "--new-session",
               "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
               "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin",
               "--dev", "/dev", "--tmpfs", "/tmp", "--ro-bind", tmp, "/src",
               "--chdir", "/tmp", "--clearenv", "--setenv", "PATH", "/usr/bin",
               "/usr/bin/prlimit", "--core=0", "--as=268435456", "--cpu=3", "--nproc=16",
               "--fsize=2097152", "--nofile=64", "--", "/bin/sh", "-c",
               "gcc -std=c11 -O1 -Werror=implicit-function-declaration -fsanitize=undefined "
               "-fno-sanitize-recover=all /src/candidate.c /src/check.c -o /tmp/probe || exit 91; "
               "exec /tmp/probe"]
        try:
            proc = subprocess.run(cmd, timeout=7, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return "timeout"
    return {42: "passed", 91: "compile_failed"}.get(proc.returncode, "runtime_or_wrong_result")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=420)
    args = parser.parse_args()
    from tests.v8_native_release_probe import native_worker, responses

    if grade("reverse", "```c\nvoid reverse(char*s){if(!s)return;size_t n=strlen(s);"
             "for(size_t i=0;i<n/2;i++){char c=s[i];s[i]=s[n-1-i];s[n-1-i]=c;}}\n```") != "passed":
        raise RuntimeError("isolated C11 self-test failed")
    capacity = json.loads((args.bundle / "layout_decode.json").read_bytes())["config"]["context_length"]
    template = (args.bundle / "chat_template.jinja").read_text()
    if not template:
        raise ValueError("publisher template required")
    results = {}
    with native_worker(args.bundle) as endpoint:
        for key, prompt in PROMPTS.items():
            with responses(endpoint, model="local", input=prompt, temperature=0,
                           max_output_tokens=args.limit, stream=False) as response:
                reply = json.load(response)
            text = reply.get("output_text") or ""
            results[key] = dict(prompt=prompt, output=text, response_status=reply.get("status"),
                                usage=reply.get("usage"), grade=grade(key, text))
    args.output.write_text(json.dumps(dict(template_sha256=hashlib.sha256(template.encode()).hexdigest(),
                                           capacity=capacity, limit=args.limit, results=results), indent=2))
    return int(any(row["grade"] != "passed" for row in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
