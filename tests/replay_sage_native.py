"""Experimental generated Sage-Decision inference and strict publisher comparison."""

import argparse
import ctypes as C
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from tests.replay_sage_decision import publisher
from version.v8.decision.build_sage_backbone import PROFILE
from version.v8.decision.run_sage_decision import GEOMETRY, readout

IP = C.POINTER(C.c_int32)
FP = C.POINTER(C.c_float)
IMAGE = 248056


def positions(ids, grid):
    """Qwen section-major time, height, width and unused fourth section."""
    p = np.tile(np.arange(len(ids), dtype=np.int32), (4, 1))
    p[3] = 0
    pads = np.flatnonzero(ids == IMAGE)
    if grid is None:
        if pads.size:
            raise ValueError("unexpected image tokens")
        return p
    h, w = grid
    if min(h, w) < 1 or len(pads) != h * w or np.any(np.diff(pads) != 1):
        raise ValueError("image prefix geometry mismatch")
    start = int(pads[0])
    p[0, pads] = start
    p[1, pads] = start + np.arange(h * w) // w
    p[2, pads] = start + np.arange(h * w) % w
    p[:3, start + h * w :] -= h * w - max(h, w)
    return p


class Frontend:
    def __init__(self, checkpoint, *, with_oracle=False):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        self.api = publisher(checkpoint, frontend_only=not with_oracle)
        self.tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        self.symbols, self.codes = self.api.build_codebook(self)
        self.marker = self.tokenizer.token_to_id(self.api.DECISION_TOKEN)
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        self.chat = env.from_string((checkpoint / "chat_template.jinja").read_text())

    def encode(self, text, *, add_special_tokens=False):
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def prepare(self, request, grid):
        row = self.api.validate_request(request)
        c = self.api.compile_row(row, self.symbols)
        if len(row.get("images") or []) != int(grid is not None):
            raise ValueError("expected at most one image and a matching encoder")
        if grid:
            for part in c.messages[1]["content"]:
                if part["type"] == "image_url":
                    part.clear()
                    part.update(type="image")
        text = self.chat.render(
            messages=c.messages,
            add_generation_prompt=False,
            enable_thinking=False,
            add_vision_id=True,
        )
        if grid:
            text = text.replace("<|image_pad|>", "<|image_pad|>" * (grid[0] * grid[1]))
        ids = np.array(self.encode(text), np.int32)
        markers = (np.flatnonzero(ids == self.marker) - 1).tolist()
        if (
            len(markers) != len(c.fields)
            or min(markers) < 0
            or ids.min() < 0
            or ids.max() >= 248320
        ):
            raise ValueError("invalid decision markers or embedding IDs")
        return (
            row,
            ids,
            positions(ids, grid),
            markers,
            [len(c.symbols[k]) for k in c.fields],
        )


def verify_decay_parameters(entries, bump, oracle):
    """Conversion-time exp(A_log) can vary across CPU/library builds."""
    import torch

    layers = oracle.backend.model.model.language_model.layers
    by_name = {entry["name"]: entry for entry in entries}
    for i, layer in enumerate(layers):
        if not hasattr(layer, "linear_attn"):
            continue
        e = by_name[f"layer.{i}.ssm_a"]
        expected = -torch.exp(layer.linear_attn.A_log.detach().float()).numpy()
        actual = np.memmap(
            bump,
            mode="r",
            dtype="<f4",
            offset=e["file_offset"],
            shape=tuple(e["shape"]),
        )
        if not np.array_equal(actual, expected):
            raise ValueError(
                f"layer {i} decay conversion differs from the oracle. Reconvert on the same CPU with the pinned PyTorch build."
            )


class Backbone:
    def __init__(self, bundle, weights, size, oracle=None):
        self.width, layers = GEOMETRY[size]
        from server.serving_bundle import verify_runtime_dependencies

        manifest = json.loads((bundle / "weights_manifest.json").read_text())
        if (
            manifest["template"]["name"] != PROFILE
            or manifest["template"]["contract"]["attention_contract"]["causal"]
            is not False
        ):
            raise ValueError("expected bidirectional BF16 prefill")
        if "avx512f" not in Path("/proc/cpuinfo").read_text().split():
            raise RuntimeError("BF16 recurrent gate requires AVX-512")
        if (
            manifest["config"]["num_layers"] != layers
            or manifest["config"]["embed_dim"] != self.width
        ):
            raise ValueError("checkpoint and generated geometry differ")
        if oracle is not None:
            verify_decay_parameters(
                manifest["entries"], weights / "weights.bump", oracle
            )
        table = "output.weight" if size == "9B" else "token_emb"
        entry = next(e for e in manifest["entries"] if e["name"] == table)
        if entry["shape"] != [248320, self.width] or entry["dtype"] != "bf16":
            raise ValueError("invalid candidate table")
        self.table = np.memmap(
            weights / "weights.bump",
            mode="r",
            dtype="<u2",
            offset=entry["file_offset"],
            shape=tuple(entry["shape"]),
        )
        library = bundle / "libmodel.so"
        verify_runtime_dependencies(
            {
                "runtime_dependencies": [
                    "mkl_sgemm",
                    "mkl_strsm",
                    "mkl_vsexp",
                    "sleef_expf16_u10",
                    "sleef_log1pf16_u10",
                ]
            },
            native_library=library,
        )
        self.model = C.CDLL(str(library))
        signatures = {
            "init_with_manifest": ([C.c_char_p, C.c_char_p], C.c_int),
            "embed_tokens_at": ([IP, C.c_int, C.c_int], C.c_int),
            "write_embeddings": ([FP, C.c_int, C.c_int], C.c_int),
            "prefill_positioned_features": (
                [C.c_int, IP, C.c_size_t, FP, C.c_size_t],
                C.c_int,
            ),
            "get_context_window": ([], C.c_int),
            "kv_cache_reset": ([], None),
            "free": ([], None),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(self.model, "ck_model_" + name)
            function.argtypes, function.restype = arguments, result
        status = self.model.ck_model_init_with_manifest(
            os.fsencode(weights / "weights.bump"),
            os.fsencode(bundle / "weights_manifest.map"),
        )
        if status:
            self.close()
            raise RuntimeError(f"native backbone initialization failed ({status})")
        self.context = self.model.ck_model_get_context_window()

    def close(self):
        if self.model is not None:
            self.model.ck_model_free()
            self.model = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def capture(self, ids, pos, image):
        n = len(ids)
        if not 2 <= n <= min(self.context, 32768):
            raise ValueError("request exceeds context, truncation forbidden")
        model = self.model
        model.ck_model_kv_cache_reset()
        if model.ck_model_embed_tokens_at(ids.ctypes.data_as(IP), n, 0) != n:
            raise RuntimeError("embedding lookup failed")
        if image is not None:
            pads = np.flatnonzero(ids == IMAGE)
            if image.shape != (
                len(pads),
                self.width,
            ) or model.ck_model_write_embeddings(
                image.ctypes.data_as(FP), len(pads), int(pads[0])
            ) != len(pads):
                raise RuntimeError("vision bridge failed")
        hidden = np.empty((n, self.width), np.float32)
        if model.ck_model_prefill_positioned_features(
            n, pos.ctypes.data_as(IP), pos.size, hidden.ctypes.data_as(FP), hidden.size
        ):
            raise RuntimeError("positioned feature prefill failed")
        if not np.isfinite(hidden).all() or (hidden.view(np.uint32) & 65535).any():
            raise ValueError("expected finite BF16 storage boundary")
        return hidden


def vision(path, d, width):
    from version.v8.scripts.numeric_parity_qwen3vl_mmproj_v8 import (
        _run_generated_encoder,
    )
    from version.v8.scripts.run_multimodal_bridge_v8 import (
        _load_image_file,
        _qwen3vl_geometry_overrides,
    )

    cfg = json.loads((d / "layout.json").read_text())["config"]
    geometry = _qwen3vl_geometry_overrides(
        cfg, path, image_min_tokens=64, image_max_tokens=16384
    )
    h, w = cfg["image_height"], cfg["image_width"]
    if (h, w) != (geometry["image_height"], geometry["image_width"]) or cfg.get(
        "vision_attention_reduction_policy"
    ) != "portable_tiled_sdpa":
        raise ValueError("rebuild the portable vision bundle for this geometry")
    pixels = _load_image_file(path, h, w, resize_algorithm="bicubic")["planar"]
    y = _run_generated_encoder(
        d / "libencoder_v8.so",
        d / "weights.bump",
        d / "weights_manifest.map",
        d / "layout.json",
        pixels,
    )
    return np.array(y, np.float32).reshape(-1, width), (h // 32, w // 32)


def timed(fn, repeat):
    if repeat > 1:
        fn()
    samples = []
    for _ in range(repeat):
        start = time.perf_counter()
        result = fn()
        samples.append(1000 * (time.perf_counter() - start))
    return result, samples


def decide(front, back, request, vision_dir, oracle, repeat):
    image = grid = None
    front.api.validate_request(request)
    if request.get("images"):
        if not vision_dir or len(request["images"]) != 1:
            raise ValueError("one image and --vision required")
        item = request["images"][0]
        image, grid = vision(
            Path((item.get("url") or item["path"]) if isinstance(item, dict) else item),
            vision_dir,
            back.width,
        )
    row, ids, pos, markers, counts = front.prepare(request, grid)
    hidden, samples = timed(lambda: back.capture(ids, pos, image), repeat)
    codes = list(front.codes[: max(counts)])
    with tempfile.TemporaryDirectory() as folder:
        logits, probs = readout(
            Path(folder),
            (hidden.view(np.uint32) >> 16).astype(np.uint16),
            back.table[codes],
            markers,
            counts,
            temperature=front.api.DEFAULT_TEMPERATURE,
        )
    result = {
        "model": "internlm/" + front.api.MODEL_NAME,
        "revision": front.api.revision,
        "backend": "experimental-cke-bf16",
        "input_tokens": len(ids),
        "positions": markers,
        "backbone_ms": samples,
        "answers": {},
    }
    for i, (name, q) in enumerate(row["questions"].items()):
        options = dict(front.api._options(q))
        p = dict(zip(options, probs[i, : counts[i]].tolist(), strict=True))
        best = front.api.argmax(p)
        raw = dict(zip(options, logits[i, : counts[i]].tolist(), strict=True))
        if front.api.argmax(raw) != best:
            raise ArithmeticError("calibration changed decision")
        answer = {
            "type": q["type"],
            "decision": best,
            "confidence": p[best],
            "probabilities": p,
            "source": "local",
        }
        if q["type"] == "score":
            answer.update(legend=options, score=sum(float(k) * v for k, v in p.items()))
        elif q["type"] == "choice":
            answer.update(choice=best)
        else:
            answer.update(noul=p["yes"])
        result["answers"][name] = answer
    if oracle:
        import torch

        b = oracle.backend
        _, batch, expected = b.encode(row)
        np.testing.assert_array_equal(batch.input_ids[0].numpy(), ids)
        np.testing.assert_array_equal(expected.numpy(), markers)
        np.testing.assert_array_equal(b.code_ids, front.codes)
        if image is not None:
            ref_pos, _ = b.model.model.get_rope_index(**batch)
            np.testing.assert_array_equal(pos[:3], ref_pos[:, 0].numpy())
        with torch.inference_mode():
            # Isolate projection and calibration from upstream backbone drift.
            local_logits = b.model.lm_head(torch.from_numpy(hidden[markers]).bfloat16())
            np.testing.assert_array_equal(
                logits, local_logits[:, codes].float().numpy()
            )
            local = oracle._format_result(
                row, (front.api.compile_row(row, b.symbols), local_logits, len(ids), 0)
            )["answers"]
            for key, answer in result["answers"].items():
                if answer["decision"] != local[key]["decision"]:
                    raise ValueError("readout changed winner")
                for label, p in answer["probabilities"].items():
                    if abs(p - local[key]["probabilities"][label]) > 1e-6:
                        raise ValueError("native calibration mismatch")
            ref, ms = timed(
                lambda: b.model.model(**batch, use_cache=False).last_hidden_state[0],
                repeat,
            )
            scores = b.model.lm_head(ref[expected])[:, codes].float().numpy()
        target = oracle._format_result(row, b.score(row))["answers"]
        actual = result["answers"]
        diff = [
            abs(p - target[k]["probabilities"][v])
            for k, a in actual.items()
            for v, p in a["probabilities"].items()
        ]
        mismatches = [
            k for k in actual if actual[k]["decision"] != target[k]["decision"]
        ]
        errors = np.concatenate(
            [abs(logits[i, :n] - scores[i, :n]) for i, n in enumerate(counts)]
        )
        result["verification"] = {
            "isolated_readout_passed": True,
            "reference_backbone_ms": ms,
            "reference_includes_vision": image is not None,
            "decision_mismatches": mismatches,
            "max_hidden_error": float(abs(hidden - ref.float().numpy()).max()),
            "candidate_logits": len(errors),
            "exact_logits": int((errors == 0).sum()),
            "max_logit_error": float(errors.max()),
            "max_probability_error": max(diff),
            "passed": bool(not mismatches and not errors.any() and max(diff) <= 1e-6),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "weights", "bundle"):
        parser.add_argument(name, type=Path)
    parser.add_argument("requests", nargs="+", type=Path)
    parser.add_argument("--vision", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    front = Frontend(args.checkpoint, with_oracle=args.verify)
    oracle = (
        front.api.DecisionEngine(checkpoint=args.checkpoint, device="cpu")
        if args.verify
        else None
    )
    failed = False
    with Backbone(args.bundle, args.weights, front.api.size, oracle) as back:
        for path in args.requests:
            result = decide(
                front,
                back,
                json.loads(path.read_text()),
                args.vision,
                oracle,
                args.repeat,
            )
            print(json.dumps(result, allow_nan=False), flush=True)
            failed |= args.verify and not result["verification"]["passed"]
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
