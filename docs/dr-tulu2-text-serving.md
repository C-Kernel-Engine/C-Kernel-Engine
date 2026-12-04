# DR-Tulu2-4B BF16 text serving

This runbook targets Linux x86-64 with AVX-512 BF16 and a generated
[DR-Tulu2-4B bundle](https://huggingface.co/allenai/DR-Tulu2-4B/tree/bde87918a2252548660c1ed7cdb46bc87fc341d9)
built for 4096 context and a 1024-row prefill chunk. The acceptance scope is
short text, one offline tool round trip, and a separate bounded PyTorch replay.
A configured context of 4096 is not long-context certification. Image input
and Python-free HTTP deployment are not supported by this recipe.

## Install the providers

Run from the repository root. Use a fresh writable directory with spare
inodes and disk space. Install system build prerequisites first: Python 3.14
with venv, a GNU C/C++ toolchain with OpenMP, make, git, curl, and dpkg-deb.
The provider versions apply to this bundle's numerical contract, not to all
CKE models.

```bash
set -e
ROOT=$(mktemp -d "${TMPDIR:-/var/tmp}/cke-tulu2.XXXXXX")
python3.14 -m venv "$ROOT/serve"
"$ROOT/serve/bin/python" -m pip install -r server/requirements-text-serving.txt \
    mkl==2024.2.0 intel-openmp==2024.2.0 tbb==2021.13.0
"$ROOT/serve/bin/python" -m pip check
python3.14 -m venv "$ROOT/build-tools"
"$ROOT/build-tools/bin/python" -m pip install cmake==3.31.10 ninja==1.13.2

git clone --depth 1 --branch v3.7.1 https://github.com/uxlfoundation/oneDNN.git "$ROOT/oneDNN-3.7.1"
test "$(git -C "$ROOT/oneDNN-3.7.1" rev-parse HEAD)" = 8d263e693366ef8db40acc569cc7d8edf644556d
curl -fL -o "$ROOT/sleef.deb" \
    https://ftp.ussg.iu.edu/linux/ubuntu/ubuntu/pool/universe/s/sleef/libsleef3_3.7-0ubuntu2_amd64.deb
(
  cd "$ROOT"
  sha256sum -c <<'SUMS'
0c60cee45e993cfde86a5c58cf9d25304982c58b39217e584493d00c02e81ac2  sleef.deb
SUMS
  dpkg-deb -x sleef.deb native
)
cmake="$ROOT/build-tools/bin/cmake"
"$cmake" -S "$ROOT/oneDNN-3.7.1" -B "$ROOT/onednn-build" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$ROOT/build-tools/bin/ninja" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$ROOT/onednn" -DCMAKE_INSTALL_LIBDIR=lib \
    -DDNNL_CPU_RUNTIME=OMP -DDNNL_GPU_RUNTIME=NONE \
    -DDNNL_BUILD_TESTS=OFF -DDNNL_BUILD_EXAMPLES=OFF
"$cmake" --build "$ROOT/onednn-build" --parallel 6
"$cmake" --install "$ROOT/onednn-build"

export CK_ONEDNN_LIBRARY="$ROOT/onednn/lib/libdnnl.so"
export CK_ONEDNN_INCLUDE="$ROOT/onednn/include"
export CK_MKL_LIBRARY="$ROOT/serve/lib/libmkl_rt.so.2"
export CK_SLEEF_LIBRARY="$ROOT/native/usr/lib/x86_64-linux-gnu/libsleef.so.3"
export LD_LIBRARY_PATH="$ROOT/onednn/lib:$ROOT/serve/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CK_ENABLE_OPENMP=1 CK_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

"$ROOT/serve/bin/python" - <<'PY'
import ctypes
import importlib.util
import os

class OneDnnVersion(ctypes.Structure):
    _fields_ = [
        ("major", ctypes.c_int), ("minor", ctypes.c_int), ("patch", ctypes.c_int),
        ("revision", ctypes.c_char_p), ("cpu_runtime", ctypes.c_uint),
        ("gpu_runtime", ctypes.c_uint),
    ]


for key, symbols in (
    ("CK_ONEDNN_LIBRARY", ("dnnl_version",)),
    ("CK_MKL_LIBRARY", ("sgemm_", "vsExp")),
    ("CK_SLEEF_LIBRARY", ("Sleef_expf16_u10", "Sleef_log1pf16_u10")),
):
    lib = ctypes.CDLL(os.environ[key])
    for symbol in symbols:
        getattr(lib, symbol)
    if key == "CK_ONEDNN_LIBRARY":
        lib.dnnl_version.restype = ctypes.POINTER(OneDnnVersion)
        version = lib.dnnl_version().contents
        assert (version.major, version.minor, version.patch) == (3, 7, 1)
        assert version.revision == b"8d263e693366ef8db40acc569cc7d8edf644556d"
        assert version.cpu_runtime == 2  # DNNL_RUNTIME_OMP
    print(key, os.path.realpath(os.environ[key]))
assert all(importlib.util.find_spec(name) is None for name in ("torch", "transformers"))
PY
```

Use an upstream-SONAME-compatible oneDNN with a retained bundle linked against
`libdnnl.so.3`. Build from Git, not a source tarball: a version-only build
returns `N/A` instead of the Git hash and fails CKE's provider contract on the
first inference request. Some distribution builds have a different SONAME. Do not alias
those binaries to the upstream SONAME; either use the upstream build or
regenerate the bundle against the intended provider and retest.

## Build and validate separately

Skip conversion for a retained matching bundle. Otherwise use a separate
environment for conversion and reference validation:

```bash
python3.14 -m venv "$ROOT/reference"
ref="$ROOT/reference/bin/python"
"$ref" -m pip install -r version/v8/requirements.txt \
    torch==2.13.0+cpu transformers==5.15.1 numpy==2.5.2 pytest==9.1.1

export CK_DR_TULU2_CHECKPOINT="$ROOT/checkpoint"
export CK_DR_TULU2_RUNTIME="$ROOT/bundle"
"$ROOT/reference/bin/hf" download allenai/DR-Tulu2-4B \
    --revision bde87918a2252548660c1ed7cdb46bc87fc341d9 --local-dir "$CK_DR_TULU2_CHECKPOINT"
"$ref" version/v8/scripts/ck_run_v8.py run "$CK_DR_TULU2_CHECKPOINT" \
    --run "$CK_DR_TULU2_RUNTIME" --context-len 4096 --prefill-chunk-len 1024 \
    --logits-layout last --generate-only --resolve-serving
"$ref" -m pytest -q -s server/tests/test_dr_tulu2_bf16_assets.py
```

The reference test verifies checkpoint hashes, prompt IDs, teacher-forced
logits, greedy IDs and repeatability. It does not run inside the HTTP host.

## Serve and check the ordinary HTTP path

The direct entry point skips the convenience wrapper's build-environment
dependency check. Run with a prebuilt native session library (`make
ck-session-v8`) and bundle. For a retained bundle, set
`CK_DR_TULU2_RUNTIME` to its directory instead.

```bash
ldd "$CK_DR_TULU2_RUNTIME/libckernel_engine.so"
env -u PYTHONPATH "$ROOT/serve/bin/python" version/v8/scripts/ck_serve_v8.py \
    "$CK_DR_TULU2_RUNTIME" --no-build --host 127.0.0.1 --port 8387 \
    --model-name dr-tulu2-4b --temperature 0
```

In another terminal, run the 20 short text cases and the offline tool
round trip (pytest is a test-client dependency, not a host dependency):

```bash
CK_DR_TULU2_HTTP_URL=http://127.0.0.1:8387 \
  "$ROOT/reference/bin/python" -m pytest -q server/tests/test_dr_tulu2_text_http.py
```

Confirm the live process actually maps the intended oneDNN, MKL and SLEEF
libraries in `/proc/<server-pid>/maps`. Retain the bundle and library hashes
with the HTTP and numerical results; do not infer the loaded providers from
installed package versions alone.
