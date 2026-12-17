"""Run pinned Baidu single-view image-to-text checkpoints through generated BF16 circuits."""

import argparse
import contextlib
import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree

import numpy as np

from version.v8.scripts.xray_operation_bundle_v8 import verify_edge
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph, export_checked_ir
from version.v8.scripts.sam_attention_circuit_v8 import (
    prepare_sam_base_rgb, sam_activation_dtypes, sam_image_encoder_circuit,
)
from version.v8.scripts.unlimited_ocr_weights_v8 import (
    block_weights, clip_weights, decoder_layer, fp32, neck_native, neck_weights,
)
from version.v8.scripts.unlimited_ocr_clip_v8 import clip_activation_dtypes, unlimited_ocr_clip_circuit
from version.v8.scripts.unlimited_ocr_bridge_v8 import unlimited_ocr_bridge_circuit
from version.v8.scripts.checked_circuit_authoring_v8 import BF16_PROJECTION_REDUCTIONS
from version.v8.scripts.unlimited_ocr_decoder_v8 import (
    prefill_logits_dtypes, ring_tail_layout, unlimited_ocr_cached_logits_circuit, unlimited_ocr_prefill_logits_circuit,
    unlimited_ocr_ring_logits_circuit,
)


def checked_asset(root, name, digest):
    path = root / name
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"unexpected checkpoint asset: {path}")
    return path


def checkpoint_tensors(root, *, svg=False):
    if svg:
        path = checked_asset(root, "model-00001-of-000001.safetensors",
                             "d37b9687838eebfd01cb672ef35257e4aa8cddb3b43418545e4f3499b82f8282")
    else:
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


def resize_positions(table, *, has_class=False):
    """Double a square BF16 checkpoint grid with half-pixel antialiased bicubic weights."""
    flat = table.reshape(-1, table.shape[-1])
    grid = flat[int(has_class):]
    side = int(len(grid)**0.5)
    grid = fp32(grid).reshape(side, side, -1)
    # Separably apply the four Keys cubic taps (a=-0.5), dropping off-grid
    # samples and renormalizing at edges as in the publisher's antialias path.
    centers = (np.arange(2*side, dtype=np.float32) + .5) / 2 - .5
    indices = np.floor(centers).astype(int)[:, None] + np.arange(-1, 3)
    d = np.abs(centers[:, None] - indices).astype(np.float32)
    taps = np.where(d < 1, (1.5*d - 2.5)*d*d + 1, ((-.5*d + 2.5)*d - 4)*d + 2)
    taps[(indices < 0) | (indices >= side)] = 0
    taps /= taps.sum(1, keepdims=True)
    for axis in (1, 0):
        src = np.moveaxis(grid, axis, 0)
        out = np.zeros((2*side, *src.shape[1:]), dtype=np.float32)
        # Round once per multiply-add, matching the FP32 interpolation reference.
        for idx, weight in zip(indices.T, taps.T):
            out[:] = out + src[idx.clip(0, side-1)] * weight.astype(np.float64)[:, None, None]
        grid = np.moveaxis(out, 0, axis)
    return np.concatenate((flat[:int(has_class)], bits(grid.reshape(-1, flat.shape[1]))))


def resize_relative(table, length):
    """Interpolate a signed-distance table in FP32 with half-pixel centers."""
    scale = np.float32(len(table) / length)
    points = ((np.arange(length, dtype=np.float64) + .5) * scale - .5).astype(np.float32)
    points = points.clip(0, len(table)-1)
    lo = points.astype(int)
    alpha = (points - lo).astype(np.float32)[:, None]
    x = fp32(table)
    return bits((1-alpha).astype(np.float64)*x[lo] + alpha*x[(lo+1).clip(max=len(table)-1)])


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


def load_tokenizer(path):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(path))
    # Tokenizers 1.x separates the editable configuration from execution.
    return tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer


def audit_cache_write(step, position, slot):
    """Check every generated K/V edge at the expected physical destination."""
    for layer in range(12):
        scope = f"layer_{layer}__" if layer else ""
        for kind, source in (("key", "positioned_k"), ("value", "v")):
            name = f"decode_{position}.{layer}.{kind}"
            digest = verify_edge(name, step.bf16(scope + source)[0],
                                 step.bf16(scope + "past_" + kind)[slot])
            yield name, digest


def rotation_tables(rows, budget):
    phase = np.arange(rows + budget, dtype=np.float32)[:, None] * np.power(
        10000.0, -np.arange(0, 128, 2, dtype=np.float32)/128)[None, :]
    return bits(np.cos(phase)), bits(np.sin(phase))


class Reader:
    def __init__(self, checkpoint, work, *, svg=False, budget=160, image_size=1024, document_parsing=False,
                 tree64_decode=False, prefill_reduction="fp64"):
        if image_size not in (1024, 2048) or (not svg and image_size != 1024):
            raise ValueError("unsupported image size")
        self.image_size = image_size
        patches, grid = image_size // 16, image_size // 64
        if type(budget) is not int or not 1 <= budget <= 8192:
            raise ValueError("invalid token budget")
        if svg and document_parsing:
            raise ValueError("incompatible image tasks")
        if prefill_reduction not in BF16_PROJECTION_REDUCTIONS:
            raise ValueError("unsupported prefill projection reduction")
        if tree64_decode and not svg:
            raise ValueError("tree64 decode requires append-only SVG history")
        self.svg = svg
        self.window = budget if svg else 128
        digest = ("1c48b414abc79b697aeda45882188988393557ac349850e684fa1cd5c47304ad" if svg else
                  "a02f8fd5228c90256bb4f6554c34a579d48f909e5beb232dc4afad870b55a8b4")
        self.tokenizer = load_tokenizer(checked_asset(checkpoint, "tokenizer.json", digest))
        entries, tensor = checkpoint_tensors(checkpoint, svg=svg)
        self.embedding = tensor("model.embed_tokens.weight")
        prompt = " SVG:" if svg else "\nFree OCR. "
        if document_parsing:
            prompt = "document parsing."
        self.prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        self.rows = 1 + grid*(grid+1) + 1 + len(self.prompt_ids)

        def sam_tensor(name):
            return tensor("model.sam_model." + name)
        weights = {"patch.weight": sam_tensor("patch_embed.proj.weight").reshape(768, 768),
                   "patch.bias": sam_tensor("patch_embed.proj.bias"),
                   "absolute_position": sam_tensor("pos_embed").reshape(-1)}
        if patches != 64:
            weights["absolute_position"] = resize_positions(sam_tensor("pos_embed")).reshape(-1)
        windows = [(patches, patches) if i in (2, 5, 8, 11) else (14, 14) for i in range(12)]
        for i in range(12):
            prefix = f"block_{i}__" if i else ""
            for name, value in block_weights(sam_tensor, i).items():
                if name in ("rel.h", "rel.w") and len(value) != 2*windows[i][0]-1:
                    value = resize_relative(value, 2*windows[i][0]-1)
                weights[prefix + name] = fp32(value) if name.startswith("norm") else value
        weights.update(neck_native(neck_weights(sam_tensor)))
        graph = sam_image_encoder_circuit(image_size, image_size, 16, tuple(windows), 12, 64, 3072)
        self.sam = Stage(work/"sam", graph, weights, 768, 12, 3072, patches*patches, sam_activation_dtypes(graph))

        graph = unlimited_ocr_clip_circuit(grid=grid, layers=24)
        weights = clip_weights(lambda name: tensor("model.vision_model." + name), 24)
        if grid != 16:
            pos = weights["position_embedding"].reshape(-1, 1024)
            weights["position_embedding"] = resize_positions(pos, has_class=True).reshape(-1)
        self.clip = Stage(work/"clip", graph, weights, 1024, 16, 4096, grid*grid+1, clip_activation_dtypes(graph))
        graph = unlimited_ocr_bridge_circuit(grid, grid, 1024, 1024, 1280)
        weights = {name: tensor("model." + key) for name, key in (
            ("projector.bias", "projector.layers.bias"), ("projector.weight", "projector.layers.weight"),
            ("image_newline", "image_newline"), ("view_separator", "view_seperator"))}
        self.bridge = Stage(work/"bridge", graph, weights, 1280, 1, 1280, grid*grid+1,
                            dict.fromkeys(graph["activation_buffers"], "bf16"))

        weights = {f"layers.{i}.{k}": v for i in range(12)
                   for k, v in decoder_layer(entries, tensor, i).items()}
        weights.update({"norm.weight": tensor("model.norm.weight"), "lm_head.weight": tensor("lm_head.weight")})
        graph = unlimited_ocr_prefill_logits_circuit(self.rows, retain_kv=True,
                                                     projection_reduction=prefill_reduction)
        self.prefill = Stage(work/"prefill", graph, weights, 1280, 10, 6848, self.rows, prefill_logits_dtypes(graph))
        graph = (unlimited_ocr_cached_logits_circuit(self.rows + self.window, tree64=tree64_decode) if svg else
                 unlimited_ocr_ring_logits_circuit(self.rows, self.window))
        self.step = Stage(work/"step", graph, weights, 1280, 10, 6848, 1, prefill_logits_dtypes(graph))

    def read(self, image_path, budget, border, *, audit_edges=False):
        from PIL import Image, ImageOps

        if type(budget) is not int or not 1 <= budget <= 8192:
            raise ValueError("invalid token budget")
        if self.svg and (border or budget > self.window):
            raise ValueError("SVG requires an unbordered image and a budget within the planned history")
        start = perf_counter()
        with Image.open(image_path) as image:
            if self.svg:
                rgba = ImageOps.exif_transpose(image).convert("RGBA")
                doc = Image.new("RGB", rgba.size, "white")
                doc.paste(rgba, mask=rgba.getchannel("A"))
            else:
                doc = image.convert("RGB")
            if border:
                doc = ImageOps.expand(doc, border=(0, border, 0, border), fill=(250, 250, 250))
            if self.svg:
                doc = ImageOps.pad(doc, (self.image_size, self.image_size),
                                   method=Image.Resampling.BICUBIC, color=(127, 127, 127))
            else:
                doc = prepare_sam_base_rgb(doc)
            self.sam.view("rgb", np.uint8)[:] = np.asarray(doc)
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
        cos, sin = rotation_tables(rows, budget)
        pre = self.prefill
        pre.bf16("hidden")[:] = np.concatenate((self.embedding[:1], self.bridge.bf16("prefix"),
                                                self.embedding[self.prompt_ids]))
        edge_hashes = {}
        cache_digest = hashlib.sha256() if audit_edges else None
        writes_checked = 0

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
            capacity = rows + self.window
            if self.svg:
                # Cached attention appends the current row after the reserved history.
                # Skip the unused gap without gathering every past row at each layer.
                slot = rows + n
                spans = (0, slot, capacity, capacity + 1)
            else:
                indices, visible, slot = ring_tail_layout(rows, self.window, n)
                step.view("cache_indices", np.int32)[:] = indices
                spans = (0, visible, capacity, capacity)
            step.view("ranges", np.int32)[:] = spans
            step.run()
            for history, fresh in cache:
                history[slot] = fresh[0]
            if audit_edges:
                # Recompute the destination independently of the write loop.
                expected = rows + (n if self.svg else n % self.window)
                for name, digest in audit_cache_write(step, n, expected):
                    if n == 0:
                        edge_hashes[name] = digest
                    cache_digest.update(bytes.fromhex(digest))
                    writes_checked += 1
            ids.append(step.next_token())
        text = self.tokenizer.decode(ids)
        finished = perf_counter()
        seconds = dict(image=prepared-start, sam=encoded-prepared, clip=clipped-encoded,
                       bridge=bridged-clipped, prefill=prefilled-bridged, decode=finished-prefilled,
                       total=finished-start)
        result = {"image": str(image_path), "text": text, "seconds": seconds,
                  "token_count": len(ids), "token_ids": ids,
                  "stop": "eos" if ids[-1] == 1 else "budget"}
        if self.svg:
            result.update(image_size=self.image_size, prompt_rows=rows, task="image-to-svg")
        if audit_edges:
            result.update(edge_hashes=edge_hashes, cache_write_sha256=cache_digest.hexdigest(),
                          cache_writes_checked=writes_checked)
        return result


def svg_document(text):
    """Extract complete XML only. Generated content remains untrusted."""
    import re

    match = re.search(r"<svg\b.*?</svg>", text, re.DOTALL)
    if not match:
        raise ValueError("incomplete SVG output")
    document = match.group()
    if ElementTree.fromstring(document).tag not in ("svg", "{http://www.w3.org/2000/svg}svg"):
        raise ValueError("unexpected SVG namespace")
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-edges", action="store_true",
                        help="verify image prefix and every K/V transfer and report their hashes")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, help="defaults to 160 for Free OCR, 1024 for document parsing or 2048 for SVG")
    parser.add_argument("--image-size", type=int, choices=(1024, 2048))
    parser.add_argument("--svg-output", type=Path, action="append", help="one new SVG path per image, in input order")
    parser.add_argument("--document-parsing", action="store_true",
                        help="use the publisher document parsing prompt instead of Free OCR")
    parser.add_argument("--vertical-border", type=int, choices=(0, 128), default=0)
    parser.add_argument("--ir-dir", type=Path, help="new directory for stage IR reports and generated C")
    parser.add_argument("--prefill-reduction", choices=BF16_PROJECTION_REDUCTIONS, default="fp64",
                        help="BF16 decoder prefill projections only (default: fp64)")
    parser.add_argument("--tree64-decode", action="store_true", help="experimental single-token SVG reductions")
    parser.add_argument("--work-dir", type=Path, help="parent directory for temporary file-backed arenas")
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    svg = args.svg_output is not None
    if args.max_tokens is None:
        args.max_tokens = 2048 if svg else (1024 if args.document_parsing else 160)
    if args.tree64_decode and not svg:
        parser.error("--tree64-decode requires --svg-output")
    if not svg and args.image_size == 2048:
        parser.error("2048 requires --svg-output")
    if svg and args.document_parsing:
        parser.error("--document-parsing is only available for OCR")
    if svg and (len(args.svg_output) != len(args.images) or args.vertical_border):
        parser.error("repeat --svg-output once per image, with no vertical border")
    if svg:
        outputs = {path.resolve() for path in args.svg_output}
        if len(outputs) != len(args.images):
            parser.error("choose distinct SVG output paths")
        for path in args.svg_output:
            if path.exists() or path.is_symlink() or not path.parent.is_dir():
                parser.error(f"choose a new SVG file in an existing directory: {path}")
        if args.ir_dir and args.ir_dir.resolve() in outputs:
            parser.error("IR directory conflicts with an SVG output")
    if not 1 <= args.max_tokens <= 8192:
        parser.error("--max-tokens must be between 1 and 8192")
    for image in args.images:
        if not image.is_file():
            parser.error(f"image file does not exist: {image}")
    if args.ir_dir is not None and args.ir_dir.exists():
        parser.error("choose a new IR directory")
    with tempfile.TemporaryDirectory(dir=args.work_dir) as tmp:
        reader = Reader(args.checkpoint, Path(tmp), svg=svg, budget=args.max_tokens,
                        image_size=args.image_size or (2048 if svg else 1024),
                        document_parsing=args.document_parsing, tree64_decode=args.tree64_decode,
                        prefill_reduction=args.prefill_reduction)
        if args.ir_dir is not None:
            args.ir_dir.mkdir(parents=True)
            with contextlib.redirect_stdout(sys.stderr):
                for stage in ("sam", "clip", "bridge", "prefill", "step"):
                    export_checked_ir(Path(tmp) / stage, args.ir_dir / stage)
        failed = False
        for index, image in enumerate(args.images):
            result = reader.read(image, args.max_tokens, args.vertical_border, audit_edges=args.audit_edges)
            if svg:
                path = args.svg_output[index]
                try:
                    document = svg_document(result["text"])
                    with path.open("x", encoding="utf-8") as output:
                        output.write(document)
                except (ValueError, ElementTree.ParseError, OSError) as error:
                    failed = True
                    result["svg_error"] = str(error)
                    print(f"{image}: cannot export {path}: {error}", file=sys.stderr)
                else:
                    result["svg_output"] = str(path)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        if failed:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
