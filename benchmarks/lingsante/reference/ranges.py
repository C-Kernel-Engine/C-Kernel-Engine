"""Pinned LingSanté checkpoint. Cache only ranges touched by the decoder."""

import fcntl
import hashlib
import json
import os
import time
import urllib.request
from concurrent import futures
from pathlib import Path

BASE = "https://huggingface.co/inclusionAI/LingSante-3.1-flash/resolve/7a6274439e29a425e62f0189dee2b4068ced0301/"


def metadata(file, digest):
    p = Path(file)
    if not p.exists():
        if os.getenv("LING_OFFLINE") == "1":
            raise FileNotFoundError(file)
        with urllib.request.urlopen(BASE + file, timeout=60) as response:
            raw = response.read(16 * 1024**2)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(file)
        p.write_bytes(raw)
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise ValueError(file)


def fetch(file, start, end):
    with open(f"{file}.{start}-{end}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _fetch(file, start, end)


def _fetch(file, start, end):
    path = Path(f"{file}.{start}-{end}")
    if path.exists() and path.stat().st_size == end - start:
        return path
    if os.getenv("LING_OFFLINE") == "1":
        raise FileNotFoundError(path)
    tmp = path.with_suffix(f".{start}-{end}.{os.getpid()}.tmp")
    spec = f"bytes={start}-{end - 1}"
    for attempt in range(6):
        try:
            req = urllib.request.Request(BASE + file, headers={"Range": spec})
            with urllib.request.urlopen(req, timeout=90) as r:
                if r.status != 206 or not r.headers.get("Content-Range", "").startswith(
                    f"bytes {start}-{end - 1}/"
                ):
                    raise ValueError("unexpected range")
                with tmp.open("wb") as out:
                    remaining = end - start
                    while remaining:
                        data = r.read(min(remaining, 2**20))
                        if not data:
                            raise EOFError(spec)
                        remaining -= out.write(data)
            tmp.replace(path)
            return path
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            print(file, spec, exc, flush=True)
            if attempt == 5:
                raise
            time.sleep(2**attempt)


class Checkpoint:
    def __init__(self):
        self.pool = futures.ThreadPoolExecutor(8)
        self.groups = {}
        headers = hashlib.sha256()
        metadata(
            "config.json",
            "df3f9883ca478ceefc4ffb0058815fdf33f5ef9b03e0a41f913f1095b0c34604",
        )
        metadata(
            "tokenizer.json",
            "40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60",
        )
        for i in range(1, 55):
            name = f"model-{i:05d}-of-00054.safetensors"
            header = Path(name + ".header")
            if not header.exists():
                size = int.from_bytes(fetch(name, 0, 8).read_bytes(), "little")
                if not 0 < size < 20000000:
                    raise ValueError(size)
                header.write_bytes(fetch(name, 8, 8 + size).read_bytes())
            offset = 8 + header.stat().st_size
            headers.update(header.read_bytes())
            entries = json.loads(header.read_bytes())
            entries.pop("__metadata__", None)
            for k, t in sorted(
                entries.items(), key=lambda kv: kv[1]["data_offsets"][0]
            ):
                a, b = [offset + x for x in t["data_offsets"]]
                parts = k.split(".")
                if k.startswith("model.layers."):
                    layer = int(parts[2])
                    if layer >= 72:
                        continue
                    group = (layer, int(parts[5]) if ".mlp.experts." in k else None)
                else:
                    group = k
                chunks = self.groups.setdefault(group, [])
                if not chunks or chunks[-1][0] != name or chunks[-1][2] != a:
                    chunks.append([name, a, b, {}])
                chunks[-1][2] = b
                chunks[-1][3][k] = (a - chunks[-1][1], b - a, t)
        if (
            headers.hexdigest()
            != "a57f87137f36fe1b1376c87d14a40bb05d77f821ca279bee9be7d47a19f9aa5b"
        ):
            raise ValueError("unrecognized safetensors headers")
        if len(self.groups) != 72 + 68 * 512 + 3:
            raise ValueError(len(self.groups))

    def prefetch(self, keys):
        return [
            (self.pool.submit(fetch, name, a, b), entries)
            for key in keys
            for name, a, b, entries in self.groups[key]
        ]
