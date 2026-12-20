"""Indra Tiny OCR. CKE compiles all six pinned networks into C.
Python handles page processing. Neither onnx nor onnxruntime is required.
"""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

REVISION = "3ad0f39b22b21028792139f257a80986b51ea51b"
DIGESTS = {
    "det.onnx": "3b7af3238a3fdc7edb042a169b977bcc9fa24675ba89d580e0603c4ba4132c82",
    "meta.json": "269982c8d877324427ab90c2a99b3d07995a168e8f3873e5ef8cedcb6886e3bd",
    "order.onnx": "bed19d0e6d1fdc4b536d920765efdcd68362c9a81033c1e793b39720d88b064c",
    "orient.onnx": "1d3b50d64ac37774475db48511ae2c0e8819e0728df3af43bde4dd5138773592",
    "rec.onnx": "b8606c991c411b4f7c95dbe0b87d4de952bcb1fe418190ddfbc53a5080d17019",
    "table_verify.json": "3aa1e21044109c17d46842f8306b68c4919e506840fa3a76ba071ca2c850edd9",
    "tsr_rel.onnx": "587225948bd8dd39be9cdb41d932084dd35a33f16258cba2cc2609059899a0a1",
    "tsr_split.onnx": "644528ba4c613967dad4ad2b3d7c71e59b7a193b7f785b23858d14bff9425371",
}
MAX_ASSET_BYTES = 2_000_000
TILE = 32
WIDTH = 56
CLASSES = 1698


def stage(folder, destination, download):
    """Expose only pinned files. Extra optional models can change Indra's routing."""
    for name, expected in DIGESTS.items():
        path = folder / name
        missing = not path.exists()
        if missing:
            if not download:
                raise FileNotFoundError(
                    f"missing asset {path}, use --download to fetch it"
                )
            import urllib.request

            url = f"https://huggingface.co/datalab-to/indra-tiny/resolve/{REVISION}/{name}"
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read(MAX_ASSET_BYTES + 1)
        else:
            if not path.is_file():
                raise ValueError(f"expected an asset file at {path}")
            with path.open("rb") as stream:
                data = stream.read(MAX_ASSET_BYTES + 1)
        if len(data) > MAX_ASSET_BYTES or hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"wrong Indra Tiny asset: {name}")
        if missing:
            folder.mkdir(parents=True, exist_ok=True)
            # Concurrent readers must never see an incomplete cache entry.
            with tempfile.TemporaryDirectory(dir=folder) as scratch:
                pending = Path(scratch) / name
                pending.write_bytes(data)
                pending.replace(path)
        (destination / name).write_bytes(data)


def footer(folder, arrays):
    import struct
    from array import array

    from version.v8.scripts.checked_circuit_authoring_v8 import linear
    from version.v8.scripts.compile_checked_bundle_v8 import (
        compile_checked_weight_graph,
    )
    from version.v8.scripts.ocria_generated_detector_v8 import checked_circuit

    # Fold the width-one convolution, constant sentinel and vocabulary gather
    # into one projection. ONNX dequantizes the per-output scales to FP16.
    q, scales, bias, order = (arrays[k] for k in ("_77", "_78", "_79", "_0"))
    # Keep the folded verification projection independent of the importer's
    # dequantization and unmodified convolution/gather path.
    half = struct.Struct("<e")
    rows = [
        array(
            "f",
            (
                half.unpack(half.pack(float(x) * float(scales[i])))[0]
                for x in q[i * WIDTH : (i + 1) * WIDTH]
            ),
        )
        for i in range(973)
    ]
    rows.append(array("f", [0.0]) * WIDTH)
    weights = array("f")
    offsets = array("f")
    for i in order:
        weights.extend(rows[i])
        offsets.append(bias[i] if i < 973 else -10000)
    payload = {
        "head.weight": memoryview(weights).cast("B").cast("f", [CLASSES, WIDTH]),
        "head.bias": memoryview(offsets),
    }
    declarations = {k: (list(v.shape), "F32") for k, v in payload.items()}
    shapes = {
        "frames": [TILE, WIDTH],
        "logits": [TILE, CLASSES],
        "planes": [CLASSES, TILE],
        "ids": [TILE],
        "confidence": [TILE],
    }
    head = linear("head", "external:frames", "logits", WIDTH, CLASSES, TILE, "head")
    del head["kernel"]
    graph = checked_circuit(
        "indra_tiny_footer",
        {k: {"shape": v} for k, v in shapes.items()},
        [
            head,
            {
                "id": "planes",
                "op": "channel_time_transpose_checked",
                "kernel": "channel_time_transpose_f32_checked",
                "returns_status": True,
                "graph_slots": {
                    "inputs": {"input": "logits"},
                    "outputs": {"output": "planes"},
                },
                "params": {"channels": TILE, "rows": CLASSES, "width": 1},
            },
            {
                "id": "top1",
                "op": "ctc_top1_confidence_checked",
                "kernel": "ctc_top1_confidence_f32",
                "returns_status": True,
                "graph_slots": {
                    "inputs": {"input": "planes"},
                    "outputs": {"ids": "ids", "confidence": "confidence"},
                },
                "params": {
                    "C": CLASSES,
                    "T": TILE,
                    "call_constants": {
                        "input_elements": CLASSES * TILE,
                        "ids_elements": TILE,
                        "confidence_elements": TILE,
                        "classes": CLASSES,
                        "steps": TILE,
                    },
                },
            },
        ],
    )
    spec = ROOT / "version/v8/circuits/components/indra_tiny_footer.json"
    graph["required_numerical_contracts"] = json.loads(spec.read_text())["required_numerical_contracts"]
    config = {
        "model": graph["name"],
        "arch": graph["name"],
        "num_layers": 1,
        "embed_dim": 1,
        "num_heads": 1,
        "num_kv_heads": 1,
        "head_dim": 1,
        "intermediate_size": 1,
        "context_length": 1,
        "max_seq_len": 1,
        "vocab_size": 1,
        "activation_buffer_dtypes": {"ids": "i32"},
    }
    folder.mkdir()
    return compile_checked_weight_graph(
        folder,
        graph,
        payload,
        declarations,
        source_config=config,
        preserve_activations=["logits", "ids"],
    )


# Shapes exposed to the publisher's document and layout routines. Dynamic
# dimensions are specialized on the first occurrence of each feed shape.
PORTS = {
    "orient": ({"x": (None, 1, 768, 768)}, ("p",)),
    "det": ({"x": (1, 1, None, None)}, ("out",)),
    "rec": (
        {"x": (None, 1, 96, None), "widths": (None,)},
        ("ids", "lengths", "logits"),
    ),
    "order": (
        {
            "feats": (1, None, 16),
            "mask": (1, None),
            "thumbs": (1, None, 1, 12, 48),
            "has_img": (1, None),
        },
        ("a", "cls", "same", "tab"),
    ),
    "tsr_split": ({"x": (1, 1, None, None)}, ("logits",)),
    "tsr_rel": (
        {"feat": (1, None, 41), "box": (1, None, 4), "wid": (1, None)},
        ("pair", "tag"),
    ),
}


class Network:
    def __init__(self, models, work, name, verify):
        from functools import lru_cache

        from version.v8.scripts.indra_tiny_import_v8 import read_graph

        self.name = name
        self.work = work
        self.inputs, self.outputs = PORTS[name]
        path = models / (name + ".onnx")
        self.graph = read_graph(path, DIGESTS[path.name])
        # Recognition revisits several line widths on the same page. Bound
        # retained specializations independently of the number of documents.
        self.compiled = lru_cache(maxsize=12 if name == "rec" else 2)(self.compile)
        self.frames = 0
        self.calls = 0
        self.max_error = 0.0
        self.check = None
        if name == "rec" and verify:
            self.check = footer(
                work / "footer", {k: t.values for k, t in self.graph[0].items()}
            )

    def get_inputs(self):
        from types import SimpleNamespace

        return [SimpleNamespace(name=k, shape=s) for k, s in self.inputs.items()]

    def get_outputs(self):
        from types import SimpleNamespace

        return [SimpleNamespace(name=k) for k in self.outputs]

    def get_modelmeta(self):
        from types import SimpleNamespace

        return SimpleNamespace(
            custom_metadata_map={"n_vocab": "4096"} if self.name == "tsr_rel" else {}
        )

    def compile(self, shapes):
        from version.v8.scripts.indra_tiny_graph_v8 import Plan

        p = Plan(dict(zip(self.inputs, shapes, strict=True)))
        outputs = list(self.outputs)
        if self.check:
            outputs.append("_358")
        p.build(self.graph, outputs)
        with tempfile.TemporaryDirectory(dir=self.work) as folder:
            return p.compile(folder, "indra_tiny_" + self.name)

    def run(self, names, feed):
        if feed.keys() != self.inputs.keys():
            raise ValueError(f"{self.name}: wrong inputs")
        shapes = tuple(feed[key].shape for key in self.inputs)
        for shape, expected in zip(shapes, self.inputs.values()):
            if len(shape) != len(expected) or any(
                d <= 0 or (e and e != d) for d, e in zip(shape, expected)
            ):
                raise ValueError(f"{self.name}: unexpected shape {shape}")
        values = self.compiled(shapes)(feed)
        self.calls += 1
        if self.name == "rec":
            for key in ("lengths", "ids"):
                values[key] = values[key].astype("int64")
            self.frames += values["ids"].size
            if self.check:
                self.verify_footer(values)
        return [values[k] for k in (names or self.outputs)]

    def verify_footer(self, values):
        fn, arena, view, _ = self.check
        frames = values["_358"].transpose(0, 2, 1).reshape(-1, WIDTH)
        for start in range(0, len(frames), TILE):
            part = frames[start : start + TILE]
            view("frames").fill(0)
            view("frames")[: len(part)] = part
            if fn(arena, len(arena)):
                raise ValueError("generated Indra projection failed")
            ids = view("ids", "int32")[: len(part)]
            ref = values["logits"].reshape(-1, CLASSES)[start : start + len(part)]
            diff = abs(view("logits")[: len(part)] - ref)
            if (
                not (ids == values["ids"].reshape(-1)[start : start + len(part)]).all()
                or not (diff <= 1e-4 + 1e-5 * abs(ref)).all()
            ):
                raise ValueError("folded footer disagrees with generated recognizer")
            self.max_error = max(self.max_error, float(diff.max()))


def page_converter(models, work, verify):
    import indra_ocr
    from indra_ocr.pipeline import OrtOCR, TableVerifier, Vocab

    if indra_ocr.__version__ != "1.3.1":
        raise ValueError("expected indra-ocr 1.3.1 page processing")
    meta = json.loads((models / "meta.json").read_text())

    class TinyPages(OrtOCR):
        """Reuse page algorithms with CKE networks instead of publisher sessions."""

        def __init__(self):
            self.networks = {k: Network(models, work, k, verify) for k in PORTS}
            for key, net in self.networks.items():
                setattr(self, key, net)
            self.vocab = Vocab.from_json(meta["vocab"])
            self.height = meta["rec_height"]
            self.window = meta["rec_window"]
            self.long_side = meta["det_long_side"]
            self._thumb = (12, 48, meta["order_thumbs_interp"])
            self.tsr_rel_layer = meta["tsr_rel_layer"]
            self.tsr_rel_span = meta["tsr_rel_span"]
            self.table_verify, self.table_verify_layer = TableVerifier.load(
                models / "table_verify.json"
            )
            self.adaptive = self._order_thumbs = True
            self.words = self.table_heads = self.furniture = self.rot_gate = False
            self.pool = self._pic = self.mask = self.tsr_refine = self.script = None
            self.math = self.math_span = self.math_span_img = self.rot_cls = None
            self.rec_hw = self.hw_cls = self.hw_conf_gate = self.lm = None
            self.groups, self.xscale, self.lms = {}, {}, {}
            self.script_groups = tuple(meta["script_groups"])
            self.hw_height = meta["rec_hw_height"]
            self.hw_window = meta["rec_hw_window"]
            self.hw_route_min = meta["hw_route_min"]
            self.hw_min = 0.0

    return indra_ocr.Converter(TinyPages(), dpi=200.0, mode="ocr")


def convert(assets, inputs, threads, work, *, verify=False, download=False):
    if threads < 1:
        raise ValueError("use positive threads")
    for path in inputs:
        if not path.is_file():
            raise ValueError(f"expected a local image or PDF file at {path}")
    models = work / "models"
    models.mkdir()
    stage(assets, models, download)
    converter = page_converter(models, work, verify)
    rec = converter.ocr.rec
    pages = []
    for path in inputs:
        count = 0
        for index, page in converter.convert(path):
            if page.source == "error":
                raise RuntimeError(f"{path} page {index + 1}: {page.note}")
            pages.append(
                {"path": str(path), "page": index + 1, "markdown": page.markdown}
            )
            count += 1
        if not count:
            raise ValueError(f"no pages in {path}")
    if verify and not rec.frames:
        raise ValueError("no recognition frames to verify")
    return {
        "model": "datalab-to/indra-tiny",
        "revision": REVISION,
        "backbone": "cke-generated-c",
        "network_calls": {k: n.calls for k, n in converter.ocr.networks.items()},
        "footer": "cke",
        "frames": rec.frames,
        "max_logit_error": rec.max_error if verify else None,
        "pages": pages,
    }


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument(
        "--assets", type=Path, default=Path("build/indra-tiny") / REVISION
    )
    parser.add_argument(
        "--download", action="store_true", help="download missing pinned files"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--backend", choices=["cke"], default="cke")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="compare the generated recognizer with an independently folded CKE footer",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="include provenance and verification metrics",
    )
    args = parser.parse_args()
    os.environ["CK_NUM_THREADS"] = str(args.threads)
    try:
        with tempfile.TemporaryDirectory() as folder:
            result = convert(
                args.assets,
                args.inputs,
                args.threads,
                Path(folder),
                verify=args.verify,
                download=args.download,
            )
    except ImportError as exc:
        parser.error(f"{exc}. Install the Indra Tiny OCR dependencies from README.md")
    except (OSError, ValueError, RuntimeError, AssertionError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    print(
        json.dumps(result, ensure_ascii=False)
        if args.json
        else "\n\n".join(page["markdown"] for page in result["pages"])
    )


if __name__ == "__main__":
    main()
