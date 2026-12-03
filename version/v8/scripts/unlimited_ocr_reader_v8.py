"""Read images with the pinned single-view Unlimited-OCR BF16 generated circuits."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
from tokenizers import Tokenizer

from version.v8.scripts.xray_operation_bundle_v8 import verify_edge
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.sam_attention_circuit_v8 import (
    prepare_sam_base_rgb, sam_activation_dtypes, sam_image_encoder_circuit,
)
from version.v8.scripts.unlimited_ocr_weights_v8 import (
    block_weights, clip_weights, decoder_layer, fp32, neck_native, neck_weights,
)
from version.v8.scripts.unlimited_ocr_clip_v8 import clip_activation_dtypes, unlimited_ocr_clip_circuit
from version.v8.scripts.unlimited_ocr_bridge_v8 import unlimited_ocr_bridge_circuit
from version.v8.scripts.unlimited_ocr_decoder_v8 import (
    prefill_logits_dtypes, ring_tail_layout, unlimited_ocr_prefill_logits_circuit,
    unlimited_ocr_ring_logits_circuit,
)


def checked_asset(root, name, digest):
    path = root / name
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"unexpected Unlimited-OCR checkpoint asset: {path}")
    return path


def checkpoint_tensors(root):
    path = checked_asset(root, "model.safetensors",
                         "2bc48a7a110061ea58fff65d3169367eebe3aee371ca6968dc2219c1b2855fc6")
    with path.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        entries = json.loads(stream.read(size))
    data = np.memmap(path, mode="r", dtype="<u2", offset=8 + size)

    def tensor(name):
        entry = entries[name]
        start, end = entry["data_offsets"]
        if entry["dtype"] != "BF16" or (start | end) & 1 or not 0 <= start < end <= data.nbytes:
            raise ValueError(f"invalid tensor range for {name}")
        return data[start//2:end//2].reshape(entry["shape"])
    return entries, tensor


def bits(value):
    word = np.asarray(value, dtype=np.float32).view(np.uint32)
    return ((word + 0x7fff + ((word >> 16) & 1)) >> 16).astype(np.uint16)

class Stage:
    def __init__(self, folder, graph, weights, width, heads, inner, rows, dtypes):
        folder.mkdir()
        declarations = {k: (list(v.shape), "F32" if v.dtype == np.float32 else "BF16")
                        for k, v in weights.items()}
        config = dict(num_layers=1, embed_dim=width, head_dim=width//heads,
                      intermediate_size=inner, num_heads=heads, num_kv_heads=heads,
                      context_length=rows, max_seq_len=rows, activation_buffer_dtypes=dtypes)
        self.fn, self.arena, self.view, self.library = compile_checked_weight_graph(
            folder, graph, weights, declarations, source_config=config, file_backed=True)

    def run(self):
        status = self.fn(self.arena, len(self.arena))
        if status:
            raise RuntimeError(f"{self.fn.__name__} failed with status {status}")

    def next_token(self):
        logits = self.view("logits")
        if not np.isfinite(logits).all():
            raise ValueError("generated decoder returned nonfinite logits")
        return int(logits.argmax())

    def bf16(self, name):
        return self.view(name, np.uint16)


class Reader:
    def __init__(self, checkpoint, work):
        tokenizer = checked_asset(checkpoint, "tokenizer.json",
                                  "a02f8fd5228c90256bb4f6554c34a579d48f909e5beb232dc4afad870b55a8b4")
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        entries, tensor = checkpoint_tensors(checkpoint)
        self.embedding = tensor("model.embed_tokens.weight")
        self.prompt_ids = self.tokenizer.encode("\nFree OCR. ", add_special_tokens=False).ids
        self.rows = 1 + 273 + len(self.prompt_ids)

        def sam_tensor(name):
            return tensor("model.sam_model." + name)
        weights = {"patch.weight": sam_tensor("patch_embed.proj.weight").reshape(768, 768),
                   "patch.bias": sam_tensor("patch_embed.proj.bias"),
                   "absolute_position": sam_tensor("pos_embed").reshape(-1)}
        windows = [(64, 64) if i in (2, 5, 8, 11) else (14, 14) for i in range(12)]
        for i in range(12):
            prefix = f"block_{i}__" if i else ""
            for name, value in block_weights(sam_tensor, i).items():
                weights[prefix + name] = fp32(value) if name.startswith("norm") else value
        weights.update(neck_native(neck_weights(sam_tensor)))
        graph = sam_image_encoder_circuit(1024, 1024, 16, tuple(windows), 12, 64, 3072)
        self.sam = Stage(work/"sam", graph, weights, 768, 12, 3072, 4096, sam_activation_dtypes(graph))

        graph = unlimited_ocr_clip_circuit(layers=24)
        weights = clip_weights(lambda name: tensor("model.vision_model." + name), 24)
        self.clip = Stage(work/"clip", graph, weights, 1024, 16, 4096, 257, clip_activation_dtypes(graph))
        graph = unlimited_ocr_bridge_circuit(16, 16, 1024, 1024, 1280)
        weights = {name: tensor("model." + key) for name, key in (
            ("projector.bias", "projector.layers.bias"), ("projector.weight", "projector.layers.weight"),
            ("image_newline", "image_newline"), ("view_separator", "view_seperator"))}
        self.bridge = Stage(work/"bridge", graph, weights, 1280, 1, 1280, 257,
                            dict.fromkeys(graph["activation_buffers"], "bf16"))

        weights = {f"layers.{i}.{k}": v for i in range(12)
                   for k, v in decoder_layer(entries, tensor, i).items()}
        weights.update({"norm.weight": tensor("model.norm.weight"), "lm_head.weight": tensor("lm_head.weight")})
        graph = unlimited_ocr_prefill_logits_circuit(self.rows, retain_kv=True)
        self.prefill = Stage(work/"prefill", graph, weights, 1280, 10, 6848, self.rows, prefill_logits_dtypes(graph))
        graph = unlimited_ocr_ring_logits_circuit(self.rows)
        self.step = Stage(work/"step", graph, weights, 1280, 10, 6848, 1, prefill_logits_dtypes(graph))

    def read(self, image_path, budget, border, *, audit_edges=False):
        start = perf_counter()
        with Image.open(image_path) as image:
            doc = image.convert("RGB")
            if border:
                doc = ImageOps.expand(doc, border=(0, border, 0, border), fill=(250, 250, 250))
            self.sam.view("rgb", np.uint8)[:] = np.asarray(prepare_sam_base_rgb(doc))
        prepared = perf_counter()
        self.sam.run()
        encoded = perf_counter()
        sam = self.sam.bf16("sam_features")
        self.clip.bf16("sam_features")[:] = sam
        self.clip.run()
        clipped = perf_counter()
        self.bridge.bf16("clip_with_class")[:] = self.clip.bf16("clip_with_class")
        self.bridge.bf16("sam")[:] = sam
        self.bridge.run()
        bridged = perf_counter()

        rows = self.rows
        phase = np.arange(rows + budget, dtype=np.float32)[:, None] * np.power(
            10000.0, -np.arange(0, 128, 2, dtype=np.float32)/128)[None, :]
        cos, sin = bits(np.cos(phase)), bits(np.sin(phase))
        pre = self.prefill
        pre.bf16("hidden")[:] = np.concatenate((self.embedding[:1], self.bridge.bf16("prefix"),
                                                self.embedding[self.prompt_ids]))
        edge_hashes = {}
        def record_edge(name, produced, consumed):
            edge_hashes[name] = verify_edge(name, produced, consumed)

        if audit_edges:
            prefix = self.bridge.bf16("prefix")
            record_edge("bridge_to_prefill", prefix, pre.bf16("hidden")[1:1 + len(prefix)])
        pre.bf16("cosine")[:] = cos[:rows]
        pre.bf16("sine")[:] = sin[:rows]
        ranges = pre.view("ranges", np.int32)
        ranges[:, 0] = 0
        ranges[:, 1] = np.arange(1, rows + 1)
        ranges[:, 2:] = rows
        pre.run()
        prefilled = perf_counter()
        step = self.step
        cache = []
        for i in range(12):
            scope = f"layer_{i}__" if i else ""
            for source, target in (("positioned_k", "past_key"), ("v", "past_value")):
                history = step.bf16(scope + target)
                history[:rows] = pre.bf16(scope + source)
                history[rows:] = 0
                cache.append((history, step.bf16(scope + source)))
            if audit_edges:
                # Look up the consumer by its semantic role independently of the copy loop.
                record_edge(scope + "past_key", pre.bf16(scope + "positioned_k"), step.bf16(scope + "past_key")[:rows])
                record_edge(scope + "past_value", pre.bf16(scope + "v"), step.bf16(scope + "past_value")[:rows])
        ids = [pre.next_token()]
        while len(ids) < budget and ids[-1] != 1:
            n = len(ids) - 1
            step.bf16("hidden")[:] = self.embedding[ids[-1]]
            step.bf16("cosine")[:] = cos[rows+n]
            step.bf16("sine")[:] = sin[rows+n]
            indices, visible, slot = ring_tail_layout(rows, 128, n)
            step.view("cache_indices", np.int32)[:] = indices
            step.view("ranges", np.int32)[:] = [[0, visible, rows+128, rows+128]]
            step.run()
            for history, fresh in cache:
                history[slot] = fresh[0]
            if audit_edges and n == 0:
                for layer in range(12):
                    scope = f"layer_{layer}__" if layer else ""
                    record_edge(f"decode_0.{layer}.key", step.bf16(scope + "positioned_k")[0],
                                step.bf16(scope + "past_key")[rows])
                    record_edge(f"decode_0.{layer}.value", step.bf16(scope + "v")[0],
                                step.bf16(scope + "past_value")[rows])
            ids.append(step.next_token())
        text = self.tokenizer.decode(ids)
        finished = perf_counter()
        seconds = dict(image=prepared-start, sam=encoded-prepared, clip=clipped-encoded,
                       bridge=bridged-clipped, prefill=prefilled-bridged, decode=finished-prefilled,
                       total=finished-start)
        return {**({"edge_hashes": edge_hashes} if audit_edges else {}), "image": str(image_path), "text": text, "seconds": seconds, "token_count": len(ids),
                "token_ids": ids, "stop": "eos" if ids[-1] == 1 else "budget"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-edges", action="store_true",
                        help="verify the image prefix and first K/V transfers and report their hashes")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--vertical-border", type=int, choices=(0, 128), default=0)
    parser.add_argument("--work-dir", type=Path, help="parent directory for temporary file-backed arenas")
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= 160:
        parser.error("--max-tokens must be between 1 and 160")
    for image in args.images:
        if not image.is_file():
            parser.error(f"image file does not exist: {image}")
    with tempfile.TemporaryDirectory(dir=args.work_dir) as tmp:
        reader = Reader(args.checkpoint, Path(tmp))
        for image in args.images:
            print(json.dumps(reader.read(image, args.max_tokens, args.vertical_border, audit_edges=args.audit_edges), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
