"""Read local PNG/JPEG pages with the pinned Granite Docling V2 500M."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile
from time import perf_counter

import numpy as np

from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.granite_docling_decoder_v8 import granite_docling_text_logits_circuit
from version.v8.scripts.granite_docling_encoder_v8 import granite_docling_image_prefix_circuit
from version.v8.scripts.granite_docling_page_v8 import EOS, page_prompt, prepare_page


WEIGHT_SHA256 = "eb24074394103f012c7286c221bcc44bd90724b1d0ee7a592efb205cdeac8338"
TOKENIZER_SHA256 = "15021f1dcf6a15acdd41da0894165be39af26e75ca96b0bcd9db9a444fa62461"
PORTS = ("prefix", "deepstack_0", "deepstack_1", "deepstack_2")


def checked_file(directory, name, digest):
    path = directory / name
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"unexpected Docling checkpoint asset: {name}")
    return path


def checkpoint_tensors(directory):
    path = checked_file(directory, "model.safetensors", WEIGHT_SHA256)
    with path.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        entries = json.loads(stream.read(size))
    data = np.memmap(path, mode="r", dtype="<u2", offset=8 + size)

    def tensor(name):
        entry = entries[name]
        start, end = entry["data_offsets"]
        if entry["dtype"] != "BF16" or not 0 <= start < end <= data.nbytes or (start | end) & 1:
            raise ValueError(f"invalid packed BF16 tensor: {name}")
        return data[start // 2:end // 2].reshape(entry["shape"])

    return tensor


def bf16(value):
    word = np.asarray(value, dtype=np.float32).view(np.uint32)
    return ((word + 0x7fff + ((word >> 16) & 1)) >> 16).astype(np.uint16)


def fixed_connector_position(route):
    axis = np.arange(8 if route == "coarse" else 16, dtype=np.float64)
    frequencies = 1 / 10000 ** (np.arange(256, dtype=np.float64) / 256)
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    x, y = xx.reshape(-1, 1) * frequencies, yy.reshape(-1, 1) * frequencies
    return bf16(np.concatenate((np.sin(x), np.cos(x), np.sin(y), np.cos(y)), axis=-1))


def graph_weights(graph, tensor, route):
    weights = {}
    for block in graph["block_types"].values():
        for op in block["body"]["ops"]:
            for name in op.get("weight_refs", {}).values():
                if name in weights:
                    continue
                if name == f"model.vision_model.connector.{route}.fixed_position":
                    value = fixed_connector_position(route)
                else:
                    value = tensor(name)
                if name == "model.vision_model.embeddings.patch_embedding.weight":
                    value = value.reshape(768, 768)
                if op["kernel"] == "layernorm_rows_checked_param_epsilon_f32":
                    value = (value.astype(np.uint32) << 16).view(np.float32)
                weights[name] = value
    return weights


class Stage:
    def __init__(self, work, graph, weights, *, rows, width, heads, groups, inner, dtypes):
        folder = Path(tempfile.mkdtemp(prefix=graph["name"] + "-", dir=work))
        declarations = {name: (list(x.shape), "F32" if x.dtype == np.float32 else "BF16")
                        for name, x in weights.items()}
        config = dict(num_layers=1, embed_dim=width, num_heads=heads, num_kv_heads=groups,
                      head_dim=width // heads, intermediate_size=inner, context_length=rows,
                      max_seq_len=rows, activation_buffer_dtypes=dtypes)
        self.fn, self.arena, self.view, self.library = compile_checked_weight_graph(
            folder, graph, weights, declarations, source_config=config, file_backed=True,
        )

    def run(self):
        status = self.fn(self.arena, len(self.arena))
        if status:
            raise RuntimeError(f"{self.fn.__name__} failed with status {status}")

    def bf(self, name):
        return self.view(name, np.uint16)

    def positions(self, cosine, sine, ranges):
        self.bf("cosine")[:] = cosine
        self.bf("sine")[:] = sine
        self.view("ranges", np.int32)[:] = ranges

    def next_token(self):
        logits = self.view("logits")
        if not np.isfinite(logits).all():
            raise RuntimeError("Docling decoder returned nonfinite logits")
        return int(logits.argmax())


class Reader:
    """Serial page reader with at most one resident pair of decoder stages."""

    def __init__(self, checkpoint, work, *, route="coarse"):
        from tokenizers import Tokenizer

        if route not in {"coarse", "fine"}:
            raise ValueError("unsupported Docling route")
        self.route, self.work = route, work
        self.tensor = checkpoint_tensors(checkpoint)
        tokenizer = checked_file(checkpoint, "tokenizer.json", TOKENIZER_SHA256)
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        if self.tokenizer.token_to_id("<|end_of_text|>") != EOS:
            raise ValueError("unexpected Docling EOS token")
        self.vision = None
        self.decoder = None

    def _compile_decoder(self, rows, capacity, spans):
        plan = rows, capacity, spans
        if self.decoder is not None and self.decoder[0] == plan:
            return self.decoder[1:]
        self.decoder = None

        def stage(count, past, visual):
            graph = granite_docling_text_logits_circuit(count, past_rows=past, visual_spans=visual,
                                                        token_input=True)
            dtypes = dict.fromkeys(graph["activation_buffers"], "bf16")
            dtypes.update(ranges="i32", input_token_rows="i32", logits="fp32")
            return Stage(self.work, graph, graph_weights(graph, self.tensor, self.route),
                         rows=count + past, width=1024, heads=16, groups=4, inner=2048, dtypes=dtypes)

        prefill, step = stage(rows, 0, spans), stage(1, capacity, ())
        self.decoder = (plan, prefill, step)
        return prefill, step

    def read(self, path, budget=384):
        if type(budget) is not int or not 1 <= budget <= 1024:
            raise ValueError("Docling token budget must be between 1 and 1024")
        start = perf_counter()
        grid, tiles = prepare_page(path)
        ids, spans = page_prompt(self.tokenizer, grid, route=self.route)
        rows, capacity = len(ids), len(ids) + budget - 1
        prefill, step = self._compile_decoder(rows, capacity, spans)
        if self.vision is None:
            graph, dtypes = granite_docling_image_prefix_circuit(self.route)
            self.vision = Stage(self.work, graph, graph_weights(graph, self.tensor, self.route),
                                rows=1024, width=768, heads=12, groups=12, inner=3072, dtypes=dtypes)
        setup = perf_counter()
        start_row = 0
        for tile, (_, count) in zip(tiles, spans, strict=True):
            self.vision.bf("pixels")[:] = bf16(tile.reshape(-1, 3))
            self.vision.run()
            for index, port in enumerate(PORTS):
                target = "image_prefix" if index == 0 else port
                prefill.bf(target)[start_row:start_row + count] = self.vision.bf("bridge__" + port)
            start_row += count
        encoded = perf_counter()

        inverse = 1.0 / (1e7 ** (np.arange(0, 64, 2, dtype=np.float32) / 64))
        angles = np.arange(capacity + 1, dtype=np.float32)[:, None] * inverse
        cos, sin = bf16(np.cos(angles)), bf16(np.sin(angles))
        prefill.view("input_token_rows", np.int32)[:] = ids
        prefill.positions(cos[:rows], sin[:rows], [(0, n, n, n) for n in range(1, rows + 1)])
        prefill.run()
        generated = [prefill.next_token()]
        slots = []
        for layer in range(28):
            tag = f"layer_{layer}__" if layer else ""
            for past, current in (("past_key", "positioned_k"), ("past_value", "v")):
                history = step.bf(tag + past)
                history[:rows] = prefill.bf(tag + current)
                history[rows:] = 0
                slots.append((history, step.bf(tag + current)))
        prefilled = perf_counter()
        for index in range(rows, capacity):
            if generated[-1] == EOS:
                break
            step.view("input_token_rows", np.int32)[0] = generated[-1]
            step.positions(cos[index:index + 1], sin[index:index + 1], [(0, index, capacity, capacity + 1)])
            step.run()
            for history, current in slots:
                history[index] = current[0]
            generated.append(step.next_token())
        stopped = generated[-1] == EOS
        answer = self.tokenizer.decode(generated[:-1] if stopped else generated, skip_special_tokens=False)
        finished = perf_counter()
        return {"image": str(path), "route": self.route, "tiles": len(tiles), "text": answer,
                "token_ids": generated, "stop": "eos" if stopped else "budget",
                "seconds": dict(setup=setup - start, vision=encoded - setup, prefill=prefilled - encoded,
                                decode=finished - prefilled, total=finished - start)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, help="parent directory for temporary file-backed arenas")
    parser.add_argument("--route", choices=("coarse", "fine"), default="coarse")
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("pages", nargs="+", type=Path)
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= 1024:
        parser.error("--max-tokens must be between 1 and 1024")
    status = 0
    with tempfile.TemporaryDirectory(dir=args.work_dir) as folder:
        reader = Reader(args.checkpoint, Path(folder), route=args.route)
        for page in args.pages:
            try:
                answer = reader.read(page, args.max_tokens)
            except (OSError, ValueError, RuntimeError) as error:
                status = 1
                answer = {"image": str(page), "error": str(error)}
            print(json.dumps(answer, ensure_ascii=False), flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
