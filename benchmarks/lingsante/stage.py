"""Load verified stage entries and describe their arena offsets."""

import ctypes as c
import hashlib
import json
import mmap
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "version/v8/scripts"))
from checked_bundle_evidence_v8 import load_verified_checked_bundle


def load(path):
    return json.loads(path.read_bytes())


class Stage:
    def __init__(self, folder, capture):
        self.name = folder.name
        self.folder = folder
        meta = folder / "build-identity.json"
        digest = hashlib.sha256(meta.read_bytes()).hexdigest()
        hashes = load(meta)["identity_inputs"]
        for file, key in [
            ("layout", "layout"),
            ("call", "call_ir"),
            ("circuit", "circuit"),
        ]:
            if (
                hashlib.sha256((folder / (file + ".json")).read_bytes()).hexdigest()
                != hashes[key + "_sha256"]
            ):
                raise ValueError(f"stale {file} in {folder}")
        graph = load(folder / "circuit.json")
        self.lib = load_verified_checked_bundle(folder / "generated.so", meta, digest)
        self.fn = getattr(self.lib, graph["native_entry"]["function"])
        self.fn.argtypes = [c.c_void_p, c.c_size_t]
        self.fn.restype = c.c_int
        self.states = graph["state_transitions"]
        mem = load(folder / "layout.json")["memory"]
        self.buf = mmap.mmap(
            -1, mem["arena"]["total_size"], flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS
        )
        self.ptr = c.addressof(c.c_char.from_buffer(self.buf))
        self.slots = {a["name"]: a for a in mem["activations"]["buffers"]}
        self.weights = {a["name"]: a for a in mem["weights"]["entries"]}
        self.capture = folder / "arena.bin" if capture else None
        self.calls = 0
        self.elapsed = 0

    def view(self, name):
        a = self.slots[name]
        start = a["abs_offset"]
        return memoryview(self.buf)[start : start + a["size"]]

    def bind(self, chunks, prefix):
        remaining = set(self.weights)
        for task, entries in chunks:
            bind = [
                (key[len(prefix) :], value)
                for key, value in entries.items()
                if key.startswith(prefix) and key[len(prefix) :] in remaining
            ]
            if not bind:
                continue
            with task.result().open("rb", buffering=0) as f:
                for name, (pos, n, meta) in bind:
                    w = self.weights[name]
                    if w["size"] != n or w["dtype"] != {"F8_E4M3": "I8"}.get(
                        meta["dtype"], meta["dtype"]
                    ):
                        raise ValueError((name, w, meta))
                    start = w["abs_offset"]
                    f.seek(pos)
                    if f.readinto(memoryview(self.buf)[start : start + n]) != n:
                        raise ValueError("short weight read")
                    remaining.remove(name)
        if remaining:
            raise ValueError((self.name, prefix, remaining))

    def __call__(self, **bindings):
        for name, data in bindings.items():
            self.view(name)[:] = data
        if self.capture and not self.calls:
            with self.capture.open("wb") as f:
                if self.name == "embedding":
                    f.truncate(len(self.buf))
                    f.seek(self.row)
                    f.write(self.buf[self.row : self.row + 8192])
                    f.seek(self.slots["token"]["abs_offset"])
                    f.write(self.view("token"))
                else:
                    f.write(self.buf)
        start = time.perf_counter()
        status = self.fn(self.ptr, len(self.buf))
        if status:
            raise RuntimeError((self.name, status))
        self.calls += 1
        self.elapsed += time.perf_counter() - start
        return self
