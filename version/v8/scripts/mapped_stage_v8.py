"""Bind checked entries only after verifying their source and layout identities."""

import ctypes as c
import hashlib
import json
import mmap
from version.v8.scripts.checked_bundle_evidence_v8 import load_verified_checked_bundle


def load(path):
    return json.loads(path.read_bytes())


class Stage:
    def __init__(self, folder):
        self.folder = folder
        self.name = folder.name
        meta = folder / "build-identity.json"
        hashes = load(meta)["identity_inputs"]
        docs = {}
        for file, key in [
            ("layout", "layout"),
            ("call", "call_ir"),
            ("circuit", "circuit"),
        ]:
            raw = (folder / (file + ".json")).read_bytes()
            if hashlib.sha256(raw).hexdigest() != hashes[key + "_sha256"]:
                raise ValueError(f"stale {file} in {folder}")
            docs[file] = json.loads(raw)
        self.lib = load_verified_checked_bundle(
            folder / "generated.so", meta, hashlib.sha256(meta.read_bytes()).hexdigest()
        )
        self.graph = docs["circuit"]
        self.fn = getattr(self.lib, self.graph["native_entry"]["function"])
        self.fn.argtypes = [c.c_void_p, c.c_size_t]
        self.fn.restype = c.c_int
        mem = docs["layout"]["memory"]
        self.tag = hashlib.sha256(json.dumps(mem, sort_keys=True).encode()).digest()[
            :16
        ]
        self.size = mem["arena"]["total_size"]
        if type(self.size) is not int or not 0 < self.size < 2**63:
            raise ValueError("invalid stage size")
        self.slots = {e["name"]: e for e in mem["activations"]["buffers"]}
        self.weights = {e["name"]: e for e in mem["weights"]["entries"]}
        self.external = set()
        self.outputs = set()
        for op in docs["call"]["operations"]:
            for arg in op["args"]:
                key = arg.get("buffer_ref")
                if key is None:
                    continue
                if arg["source"].startswith("output:"):
                    self.outputs.add(key)
                elif key not in self.outputs:
                    self.external.add(key)
        for e in [*self.slots.values(), *self.weights.values()]:
            if not (
                type(e["abs_offset"]) is int
                and type(e["size"]) is int
                and 0 < e["size"] <= self.size
                and 0 <= e["abs_offset"] <= self.size - e["size"]
            ):
                raise ValueError("arena extent violation")

    def allocate(self):
        self.buf = mmap.mmap(-1, self.size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        return c.addressof(c.c_char.from_buffer(self.buf))
