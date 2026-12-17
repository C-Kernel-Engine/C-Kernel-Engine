"""Experimental Indra Tiny CPU OCR. Both backends require ONNX Runtime and
NumPy for inference, including when verification is off. The backend selects
the recognizer footer only.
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
                raise FileNotFoundError(f"missing asset {path}, use --download to fetch it")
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
    import numpy as np

    from version.v8.scripts.checked_circuit_authoring_v8 import linear
    from version.v8.scripts.compile_checked_bundle_v8 import (
        compile_checked_weight_graph,
    )
    from version.v8.scripts.ocria_generated_detector_v8 import checked_circuit

    # Fold the width-one convolution, constant sentinel and vocabulary gather
    # into one projection. ONNX dequantizes the per-output scales to FP16.
    weights = np.zeros((974, WIDTH), np.float32)
    weights[:-1] = arrays["_77"][:, :, 0].astype(np.float16) * arrays["_78"][:, None]
    bias = np.append(arrays["_79"], -10000).astype(np.float32)
    order = arrays["_0"]
    payload = {"head.weight": weights[order], "head.bias": bias[order]}
    declarations = {k: (list(v.shape), "F32") for k, v in payload.items()}
    shapes = {
        "frames": [TILE, WIDTH],
        "logits": [TILE, CLASSES],
        "planes": [CLASSES, TILE],
        "ids": [TILE],
        "confidence": [TILE],
    }
    graph = checked_circuit(
        "indra_tiny_footer",
        {k: {"shape": v} for k, v in shapes.items()},
        [
            linear("head", "external:frames", "logits", WIDTH, CLASSES, TILE, "head"),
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


class Recognizer:
    def __init__(self, model, folder, original, threads, verify):
        import onnx
        import onnxruntime as ort
        from onnx import helper, numpy_helper

        self.original = original
        self.verify = verify
        self.frames = 0
        self.max_error = 0.0
        graph = onnx.load(model)
        arrays = {t.name: numpy_helper.to_array(t) for t in graph.graph.initializer}
        self.run_c, self.arena, self.view, self.library = footer(folder, arrays)
        # Retain the publisher's variable-width feature extractor and lengths.
        cut = next(
            i
            for i, node in enumerate(graph.graph.node)
            if node.op_type == "Conv" and list(node.input) == ["_358", "_135", "_e9"]
        )
        del graph.graph.node[cut:]
        lengths = graph.graph.output[1]
        del graph.graph.output[:]
        graph.graph.output.extend(
            [
                helper.make_tensor_value_info(
                    "_358", onnx.TensorProto.FLOAT, ["B", WIDTH, "T"]
                ),
                lengths,
            ]
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.enable_cpu_mem_arena = False
        options.log_severity_level = 3
        self.prefix = ort.InferenceSession(
            graph.SerializeToString(), options, providers=["CPUExecutionProvider"]
        )

    def get_outputs(self):
        return self.original.get_outputs()

    def run(self, names, feed):
        import numpy as np

        if names != ["ids", "lengths", "logits"]:
            raise ValueError(f"unexpected recognition outputs {names}")
        features, lengths = self.prefix.run(None, feed)
        if features.ndim != 3 or features.shape[1] != WIDTH:
            raise ValueError(f"unexpected recognition features {features.shape}")
        batch, _, steps = features.shape
        if lengths.shape != (batch,) or np.any((lengths < 0) | (lengths > steps)):
            raise ValueError("invalid recognition lengths")
        frames = features.transpose(0, 2, 1).reshape(-1, WIDTH)
        logits = np.empty((len(frames), CLASSES), np.float32)
        ids = np.empty(len(frames), np.int64)
        for i in range(0, len(frames), TILE):
            part = frames[i : i + TILE]
            self.view("frames").fill(0)
            self.view("frames")[: len(part)] = part
            if self.run_c(self.arena, len(self.arena)):
                raise RuntimeError("generated Indra projection failed")
            logits[i : i + TILE] = self.view("logits")[: len(part)]
            ids[i : i + TILE] = self.view("ids", np.int32)[: len(part)]
        ids = ids.reshape(batch, steps)
        logits = logits.reshape(batch, steps, CLASSES)
        if self.verify:
            ref, sizes, scores = self.original.run(names, feed)
            np.testing.assert_array_equal(lengths, sizes)
            np.testing.assert_array_equal(ids, ref)
            self.max_error = max(self.max_error, float(np.max(np.abs(logits - scores))))
            np.testing.assert_allclose(logits, scores, rtol=1e-5, atol=1e-4)
        self.frames += len(frames)
        return ids, lengths, logits


def convert(
    assets, inputs, threads, work, *, backend="cke", verify=False, download=False
):
    if threads < 1 or backend not in ("cke", "onnx") or (verify and backend != "cke"):
        raise ValueError("use positive threads and --backend cke for verification")
    for path in inputs:
        if not path.is_file():
            raise ValueError(f"expected a local image or PDF file at {path}")

    import indra_ocr

    models = work / "models"
    models.mkdir()
    stage(assets, models, download)
    converter = indra_ocr.load(
        models,
        variant="tiny",
        mode="ocr",
        threads=threads,
        providers=["CPUExecutionProvider"],
    )
    rec = None
    if backend == "cke":
        rec = Recognizer(
            models / "rec.onnx", work / "footer", converter.ocr.rec, threads, verify
        )
        converter.ocr.rec = rec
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
        "backbone": "onnxruntime-cpu",
        "footer": backend,
        "frames": rec.frames if rec else None,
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
    parser.add_argument(
        "--backend", choices=["cke", "onnx"], default="cke",
        help="use generated C for the footer (cke) or the original recognizer (onnx)"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="compare CKE with publisher frame IDs and logits",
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
                backend=args.backend,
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
