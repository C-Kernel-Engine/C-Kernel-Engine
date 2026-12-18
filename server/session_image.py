"""Run a local, operator-built checked image encoder with the native visual session."""

import argparse
from array import array
import base64
from contextlib import closing
import ctypes as C
import hashlib
import json
import mmap
from pathlib import Path
import re

from server.session_v8 import SessionV8
from server.vision_bundle import sha
from version.v8.scripts.checked_execution_exports_v8 import load_exports
from version.v8.scripts.checked_bundle_evidence_v8 import load_verified_checked_bundle


class ImageEncoder:
    """One fixed-resolution RGB image per request. The session host serializes calls."""

    def __init__(self, folder, decoder):
        profile = json.loads((folder / "image.json").read_text())
        for name in ("config.json", "weights.bump", "libmodel.so"):
            if sha(decoder / name) != profile["decoder"][name]:
                raise ValueError("decoder differs from pinned bundle")
        library = folder / "generated.so"
        self.library = load_verified_checked_bundle(
            library, folder / "build-identity.json", profile["identity"]
        )
        spec = load_exports(folder, self.library)
        props = spec["properties"]
        if "visual_prefix" in props:
            from version.v8.scripts.visual_prefix_v8 import bind_ports

            link = props["visual_prefix"]
            config = json.loads((decoder / "config.json").read_text())
            entry, self.input, self.output = bind_ports(link, config, spec)
            if any(profile.get(k) != v for k, v in link["boundary"].items()):
                raise ValueError("image boundary differs from compiled composition")
        else:
            # Older checked exports had fixed entry and port names.
            entry = spec["entries"]["encode"]
            self.input, self.output = (spec["ports"][k] for k in ("input", "output"))
        self.entry = getattr(self.library, entry)
        self.entry.argtypes = [C.c_void_p, C.c_size_t]
        self.entry.restype = C.c_int
        self.size = props["width"], props["height"]
        if (
            props["format"] != "rgb8"
            or self.input["shape"] != [self.size[0] * self.size[1], 3]
            or any(port["dtype"] != "fp32" for port in (self.input, self.output))
        ):
            raise ValueError("unsupported image ABI")
        with (folder / "arena.bin").open("rb") as stream:
            self.arena = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY)
        if (
            len(self.arena) != spec["arena_bytes"]
            or hashlib.sha256(self.arena).hexdigest() != profile["arena"]
        ):
            self.arena.close()
            raise ValueError("invalid encoder arena")
        self.profile = profile
        self.properties = props

    def close(self):
        self.arena.close()

    def encode(self, image):
        header = re.match(rb"P6\s+(\d{1,6})\s+(\d{1,6})\s+255\s", image)
        if not header or tuple(map(int, header.groups())) != self.size:
            raise ValueError(f"expected a binary PPM image sized {self.size}")
        pixels = image[header.end() :]
        if len(pixels) != self.input["elements"]:
            raise ValueError("invalid PPM length")
        start = self.input["offset"]
        self.arena[start : start + self.input["bytes"]] = array("f", iter(pixels)).tobytes()
        if self.entry(C.addressof(C.c_char.from_buffer(self.arena)), len(self.arena)):
            raise RuntimeError("image encoder failed")
        start = self.output["offset"]
        return array("f", self.arena[start : start + self.output["bytes"]])

    def generate(self, session, system, prompt, image, limit, on_token):
        from version.v8.scripts.visual_prefix_v8 import position_args

        p = self.profile
        rendered = session.format_chat(system, p["placeholder"] + p["end"] + prompt)
        ids = session.encode_ids(rendered)
        if ids.count(p["placeholder_id"]) != 1:
            raise ValueError("expected one image boundary")
        pos = ids.index(p["placeholder_id"])
        if p["end"] and (ids.count(p["end_id"]) != 1 or ids.index(p["end_id"]) != pos + 1):
            raise ValueError("invalid image boundary")
        n, width = self.output["shape"]
        link = self.properties.get("visual_prefix", {"positions":"sequential"})
        positions = position_args(link, self.properties, n, pos)
        return session.generate_visual(
            ids[:pos],
            self.encode(image),
            ids[pos + 1 :],
            prefix_tokens=n,
            prefix_width=width,
            **positions,
            max_tokens=limit,
            on_token=on_token,
        )


def image_parts(content):
    if not isinstance(content, list) or len(content) != 2:
        raise ValueError("expected one inline PPM and text")
    image, text = content
    if (
        not isinstance(image, dict)
        or set(image) != {"type", "image_url"}
        or image["type"] != "image_url"
        or not isinstance(image["image_url"], dict)
        or set(image["image_url"]) != {"url"}
        or not isinstance(text, dict)
        or set(text) != {"type", "text"}
        or text["type"] != "text"
    ):
        raise ValueError("invalid image parts")
    url = image["image_url"]["url"]
    prefix = "data:image/x-portable-pixmap;base64,"
    if not isinstance(url, str) or not url.startswith(prefix):
        raise ValueError("only inline PPM data supported")
    return base64.b64decode(url[len(prefix) :], validate=True), text["text"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("decoder", "encoder", "image"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--system")
    parser.add_argument("--prompt")
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()
    image = args.image.read_bytes()
    with (
        closing(ImageEncoder(args.encoder, args.decoder)) as encoder,
        closing(SessionV8.open(args.decoder)) as session,
    ):
        while True:
            try:
                text = args.prompt if args.prompt is not None else input("> ")
            except EOFError:
                break
            if text == "/exit":
                break
            encoder.generate(
                session,
                args.system,
                text,
                image,
                args.max_tokens,
                lambda token, piece: print(piece, end="", flush=True),
            )
            print()
            if args.prompt is not None:
                break
