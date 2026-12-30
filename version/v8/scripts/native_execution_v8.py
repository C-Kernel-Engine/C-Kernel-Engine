"""Verify a trusted checked entry and replay its bound arena without site packages."""

import ctypes
import hashlib
import json
import mmap
import re
from pathlib import Path
import subprocess
import sys

V8 = Path(__file__).resolve().parents[1]
SYSTEM = {"libc.so.6", "libm.so.6", "libpthread.so.0", "libdl.so.2", "librt.so.1", "libgcc_s.so.1"}


def load(path):
    return json.loads(path.read_bytes())


def worker(folder, digest):
    # This process only loads stdlib modules and the verified candidate.
    if not sys.flags.isolated or not sys.flags.no_site:
        raise RuntimeError("requires -I -S")
    sys.path.append(str(V8 / "scripts"))
    from checked_bundle_evidence_v8 import load_verified_checked_bundle

    library = folder / "generated.so"
    arena = folder / "arena.bin"
    shape = load(folder / "layout.json")["memory"]["arena"]
    entry = load(folder / "circuit.json")["native_entry"]
    if [p["c_type"] for p in entry["params"]] != ["uint8_t *", "size_t"]:
        raise ValueError("unsupported native arena ABI")
    size = shape["total_size"]
    if type(size) is not int or size <= 1 or arena.stat().st_size != size:
        raise ValueError("invalid native replay arena size")

    def images():
        return {line.split(maxsplit=5)[5].strip() for line in Path("/proc/self/maps").read_text().splitlines()
                if "x" in line.split()[1] and len(line.split(maxsplit=5)) == 6}

    before = images()
    lib = load_verified_checked_bundle(library, folder / "build-identity.json", digest)
    fn = getattr(lib, entry["function"])
    fn.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    fn.restype = ctypes.c_int
    with arena.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY) as data:
        address = ctypes.addressof(ctypes.c_char.from_buffer(data))
        if fn(address, size - 1) == 0:
            raise ValueError("native entry accepted truncated arena")
    with arena.open("rb") as source, mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_COPY) as data:
        address = ctypes.addressof(ctypes.c_char.from_buffer(data))
        if fn(address, size) != 0:
            raise ValueError("isolated native entry failed")
    extra = images() - before - {str(library.resolve())}
    unexpected = sorted(path for path in extra if Path(path).name not in SYSTEM)
    if unexpected:
        raise ValueError(f"unexpected runtime images {unexpected}")
    print(json.dumps(dict(entry=entry["function"], isolated=True, failure_propagated=True)))


def loader_dependencies():
    """TLS providers may depend directly on the worker's existing ELF interpreter."""
    probe = subprocess.run(["readelf", "--program-headers", "--wide", sys.executable], capture_output=True, text=True)
    match = re.search(r"Requesting program interpreter: ([^\]]+)\]", probe.stdout)
    if probe.returncode or not match:
        return set()
    path = Path(match.group(1))
    return {path.name} if path.is_absolute() else set()


def verify(folder, calls):
    from scripts.audit_model_runtime_dependencies import elf_dependencies
    from version.v8.scripts.checked_bundle_evidence_v8 import digest_json
    from version.v8.scripts.resolve_serving_bundle_v8 import plan_dependencies

    plan = load(folder / "call.json")
    registry = load(V8 / "kernel_maps/KERNEL_REGISTRY.json")
    deps = plan_dependencies([plan], registry, strict=True)
    if deps:
        raise ValueError(f"external runtime dependencies {deps}")
    if [op["function"] for op in plan["operations"]] != [op["function"] for op in calls]:
        raise ValueError("call plan differs from independently verified generated calls")
    identity = folder / "build-identity.json"
    selected = load(identity)["identity_inputs"]["selected_provider_sha256"]
    ids = {op["call_abi"]["kernel_id"] for op in plan["operations"]}
    current = {k["id"]: digest_json(k) for k in registry["kernels"] if k["id"] in ids}
    if selected != current:
        raise ValueError("provider registry drift")
    elf = elf_dependencies(folder / "generated.so")
    if elf.get("error") or set(elf["dt_needed"]) - SYSTEM - loader_dependencies():
        raise ValueError(f"unverified native library dependencies {elf}")
    if not (folder / "arena.bin").is_file():
        return dict(status="blocked", reason="provide a valid bound arena.bin for isolated replay")
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(Path(__file__).resolve()), str(folder.resolve()),
         hashlib.sha256(identity.read_bytes()).hexdigest()],
        env={"LC_ALL": "C"}, capture_output=True, text=True, timeout=240,
    )
    if result.returncode:
        raise ValueError(f"isolated native replay failed ({result.returncode}) {result.stderr[-500:]}")
    return dict(status="pass", providers=sorted(ids), library_sha256=elf["sha256"],
                generated_c_sha256=load(identity)["identity_inputs"]["generated_source_sha256"],
                **json.loads(result.stdout))


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2])
