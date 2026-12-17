"""Vision geometry, BF16 checkpoint interpolation and optional CPU image-to-SVG replay."""
import json
import os
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from version.v8.scripts.sam_attention_circuit_v8 import sam_image_encoder_circuit
from version.v8.scripts.unlimited_ocr_clip_v8 import unlimited_ocr_clip_circuit
from version.v8.scripts.unlimited_ocr_decoder_v8 import unlimited_ocr_cached_logits_circuit
from version.v8.scripts.unlimited_ocr_reader_v8 import (
    bits, fp32, resize_positions, resize_relative, svg_document,
)


def test_tree64_requires_svg_output(tmp_path):
    run = subprocess.run(
        [sys.executable, "-m", "version.v8.scripts.unlimited_ocr_reader_v8",
         "--checkpoint", str(tmp_path), "--tree64-decode", "image.png"],
        capture_output=True, text=True,
    )
    assert run.returncode == 2
    assert "--tree64-decode requires --svg-output" in run.stderr


def test_position_tables():
    torch = pytest.importorskip("torch")
    interpolate = torch.nn.functional.interpolate
    rng = np.random.default_rng(1658)
    for side, cls in ((16, True), (64, False)):
        table = bits(rng.standard_normal((side*side+int(cls), 8)))
        x = torch.from_numpy(fp32(table[int(cls):])).reshape(1, side, side, 8)
        y = interpolate(x.permute(0, 3, 1, 2).contiguous(), size=(2*side, 2*side),
                        mode="bicubic", antialias=True, align_corners=False)
        expected = y.permute(0, 2, 3, 1).reshape(-1, 8).bfloat16().view(torch.uint16).numpy()
        actual = resize_positions(table, has_class=cls)
        if cls:
            np.testing.assert_array_equal(actual[0], table[0])
        np.testing.assert_array_equal(actual[int(cls):], expected)

    table = bits(rng.standard_normal((127, 64)))
    x = torch.from_numpy(fp32(table)).T[None]
    expected = interpolate(x, size=255, mode="linear")[0].T.bfloat16().view(torch.uint16).numpy()
    np.testing.assert_array_equal(resize_relative(table, 255), expected)


def test_global_geometry_and_history():
    windows = tuple((128, 128) if i in (2, 5, 8, 11) else (14, 14) for i in range(12))
    sam = sam_image_encoder_circuit(2048, 2048, 16, windows, 12, 64, 3072)
    clip = unlimited_ocr_clip_circuit(grid=32)
    assert sam["activation_buffers"]["sam_features"]["shape"] == [1024, 1024]
    assert clip["activation_buffers"]["clip_with_class"]["shape"] == [1025, 1024]
    cached = unlimited_ocr_cached_logits_circuit(1060 + 8192)
    assert cached["activation_buffers"]["past_key"]["shape"] == [9252, 1280]
    assert "cache_indices" not in cached["activation_buffers"]
    with pytest.raises(ValueError):
        unlimited_ocr_cached_logits_circuit(32768)
    with pytest.raises(ValueError):
        sam_image_encoder_circuit(2064, 2048, 16, windows, 12, 64, 3072)


def test_svg_requires_complete_xml():
    doc = '<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0Z"/></svg>'
    assert svg_document("prefix " + doc + " suffix") == doc
    for bad in ("<svg>", "<svg><path></svg>", '<svg xmlns="other"></svg>'):
        with pytest.raises((ValueError, ET.ParseError)):
            svg_document(bad)


def test_published_svg_favicon(tmp_path):
    checkpoint = os.getenv("CK_UNLIMITED_SVG_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set CK_UNLIMITED_SVG_CHECKPOINT to run the published SVG checkpoint")
    import cairosvg

    root = Path(__file__).resolve().parents[1]
    source, output = tmp_path/"ck.png", tmp_path/"ck.svg"
    cairosvg.svg2png(url=str(root/"docs/site/assets/favicon.svg"), write_to=str(source),
                     output_width=512, output_height=512)
    command = [sys.executable, "-m", "version.v8.scripts.unlimited_ocr_reader_v8",
               "--checkpoint", str(Path(checkpoint).resolve()), "--work-dir", str(tmp_path),
               "--ir-dir", str(tmp_path/"ir"), "--audit-edges", "--svg-output", str(output), str(source)]
    result = subprocess.run(command, cwd=root, text=True, capture_output=True, check=True)
    report = json.loads(result.stdout)
    for name in ("sam", "clip", "bridge", "prefill", "step"):
        stage = tmp_path / "ir" / name
        assert (stage / "generated.c").is_file()
        assert (stage / "ir_report.html").stat().st_size > 10000
        assert json.loads((stage / "lowered_prefill_call.json").read_text())["operations"]
    assert report["image_size"] == 2048 and report["prompt_rows"] == 1060
    assert report["stop"] == "eos" and report["token_ids"][-1] == 1
    assert len(report["edge_hashes"]) == 49
    assert output.read_text() == svg_document(report["text"])
    assert ET.parse(output).findall(".//{http://www.w3.org/2000/svg}path")



def _svg_history(torch, stage, count, layer_count):
    """Snapshot only the incoming rows of the append-only SVG cache."""
    result = []
    for layer in range(layer_count):
        scope = f"layer_{layer}__" if layer else ""
        pair = []
        for role in ("past_key", "past_value"):
            bits = stage.bf16(scope + role)[:count].copy().reshape(count, 10, 128)
            pair.append(torch.from_numpy(bits).view(torch.bfloat16).transpose(0, 1))
        result.append(pair)
    return result


def test_svg_history_excludes_current_and_future_rows():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    storage = {scope + role: np.full((5, 1280), i, np.uint16)
               for i, (scope, role) in enumerate((("", "past_key"), ("", "past_value"),
                                                  ("layer_1__", "past_key"), ("layer_1__", "past_value")))}
    storage["past_key"][2:, :] = 65535
    snapshot = _svg_history(torch, SimpleNamespace(bf16=storage.__getitem__), 2, 2)
    storage["past_key"][:] = 42
    for i, item in enumerate(snapshot[0] + snapshot[1]):
        assert item.shape == (10, 2, 128)
        assert (item.view(torch.uint16) == i).all()


def _check_svg_continuations(torch, tensor, layers, caches, prefix_rows, ids, norm, head, stage):
    """Keep the independent trajectory strict. Replay disagreements with shared incoming K/V."""
    from tests.test_v8_unlimited_ocr_dense_prefill import oracle_block
    from tests.test_v8_unlimited_ocr_routed_prefill import oracle_moe

    embeddings = tensor("model.embed_tokens.weight")

    def predict(step, history):
        previous = ids[step]
        hidden = torch.from_numpy(embeddings[previous:previous+1].copy()).view(torch.bfloat16)
        position = torch.tensor([prefix_rows + step], dtype=torch.float32)
        for layer, weights in enumerate(layers):
            ffn = (lambda x: oracle_moe(torch, x, weights)[0]) if layer else None
            hidden, *_ = oracle_block(torch, hidden, weights, position, ffn=ffn,
                                      cache=history[layer], ring=(prefix_rows, len(ids), step))
        y = hidden.float()
        y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).bfloat16() * norm
        logits = torch.nn.functional.linear(y, head).float().flatten()
        assert torch.isfinite(logits).all(), f"nonfinite logits at {step+1}"
        best = int(logits.argmax())
        return best, float(logits[best] - logits[ids[step+1]])

    differences = []
    with torch.inference_mode():
        for step, native in enumerate(ids[1:]):
            reference, margin = predict(step, caches)
            if native != reference:
                # SVG appends without wrapping. After generation, earlier rows
                # still contain exactly what this decode call consumed.
                incoming = _svg_history(torch, stage, prefix_rows + step, len(layers))
                isolated, local_margin = predict(step, incoming)
                differences.append((step+1, native, reference, margin, isolated, local_margin))
    print("teacher-forced mismatches (index, CKE, torch, margin, torch with CKE history, margin):",
          differences)
    assert not differences, f"{len(differences)} mismatches in {len(ids)-1} continuations, first {differences[0]}"


def test_svg_decoder_shared_prefix(tmp_path):
    """Independent 12-layer decoder check starting at the generated image bridge."""
    checkpoint = os.getenv("CK_UNLIMITED_SVG_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set CK_UNLIMITED_SVG_CHECKPOINT for the SVG decoder oracle")
    import cairosvg
    import torch
    from tests.test_v8_unlimited_ocr_dense_prefill import oracle_block
    from tests.test_v8_unlimited_ocr_routed_prefill import oracle_moe
    from version.v8.scripts.unlimited_ocr_reader_v8 import Reader, checkpoint_tensors
    from version.v8.scripts.unlimited_ocr_weights_v8 import decoder_layer

    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "ck.png"
    cairosvg.svg2png(url=str(root/"docs/site/assets/favicon.svg"), write_to=str(source),
                     output_width=512, output_height=512)
    reduction = os.getenv("CK_UNLIMITED_SVG_PREFILL_REDUCTION", "fp64")
    reader = Reader(Path(checkpoint), tmp_path, svg=True, image_size=1024, budget=512,
                    prefill_reduction=reduction,
                    tree64_decode=os.getenv("CK_UNLIMITED_SVG_TREE64") == "1")
    assert reader.prompt_ids == [125430, 28]
    result = reader.read(source, 512, 0, audit_edges=True)
    assert result["stop"] == "eos"
    assert svg_document(result["text"])
    entries, tensor = checkpoint_tensors(Path(checkpoint), svg=True)
    prefix = reader.prefill.bf16("hidden").copy()
    actual = reader.prefill.view("logits").copy()
    positions = torch.arange(len(prefix), dtype=torch.float32)
    steps = os.getenv("CK_UNLIMITED_SVG_ORACLE_STEPS", "1")
    steps = len(result["token_ids"]) if steps == "all" else int(steps)
    assert 1 <= steps <= len(result["token_ids"])
    layers, caches = [], []
    with torch.inference_mode():
        x = torch.from_numpy(prefix).view(torch.bfloat16)
        for i in range(12):
            weights = decoder_layer(entries, tensor, i)
            if i == 0:
                # Separate the projection contract from the framework's default
                # accumulator. Keep the independent BF16 trajectory below.
                gamma = torch.from_numpy(weights["input_layernorm.weight"].copy()).view(torch.bfloat16)
                values = x.float()
                norm = (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)).bfloat16() * gamma
                np.testing.assert_array_equal(reader.prefill.bf16("input_layernorm"), norm.view(torch.uint16).numpy())
                for role in ("q", "k", "v"):
                    matrix = torch.from_numpy(weights[f"self_attn.{role}_proj.weight"].copy()).view(torch.bfloat16)
                    if reduction == "tree64":
                        projected = torch.nn.functional.linear(norm, matrix)
                    else:
                        projected = torch.nn.functional.linear(norm.double(), matrix.double()).float().bfloat16()
                    np.testing.assert_array_equal(reader.prefill.bf16(role), projected.view(torch.uint16).numpy())
            ffn = (lambda hidden: oracle_moe(torch, hidden, weights)[0]) if i else None
            cache = []
            x, *_ = oracle_block(torch, x, weights, positions, ffn=ffn, cache=cache)
            if steps > 1:
                layers.append(weights)
                caches.append(cache)
            for name, ref in zip(("positioned_k", "v"), cache):
                key = f"layer_{i}__{name}" if i else name
                native = fp32(reader.prefill.bf16(key)).reshape(len(prefix), -1)
                reference = ref.transpose(0, 1).reshape(native.shape).float().numpy()
                diff = native - reference
                assert np.isfinite(diff).all()
                print(f"{key} mismatches={np.count_nonzero(diff)}/{diff.size} "
                      f"max_abs={abs(diff).max()} rmse={np.sqrt(np.mean(diff**2))}")
        y = x[-1:].float()
        norm = torch.from_numpy(tensor("model.norm.weight").copy()).view(torch.bfloat16)
        head = torch.from_numpy(tensor("lm_head.weight").copy()).view(torch.bfloat16)
        y = (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)).bfloat16() * norm
        expected = torch.nn.functional.linear(y, head).float().numpy()
    delta = actual.astype(np.float64) - expected
    print(f"shared prefix max_abs={abs(delta).max()}, rmse={np.sqrt(np.mean(delta**2))}, "
          f"greedy={actual.argmax()}/{expected.argmax()}, tokens={len(result['token_ids'])}")
    assert actual.shape == expected.shape and np.isfinite(delta).all()
    assert actual.argmax() == expected.argmax() == result["token_ids"][0]
    if steps > 1:
        _check_svg_continuations(torch, tensor, layers, caches, len(prefix),
                                 result["token_ids"][:steps], norm, head, reader.step)


def test_svg_tokenizer_versions():
    checkpoint = os.getenv("CK_UNLIMITED_SVG_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set CK_UNLIMITED_SVG_CHECKPOINT for the SVG tokenizer")
    from version.v8.scripts.unlimited_ocr_reader_v8 import load_tokenizer

    tokenizer = load_tokenizer(Path(checkpoint) / "tokenizer.json")
    assert tokenizer.encode(" SVG:", add_special_tokens=False).ids == [125430, 28]
    assert tokenizer.decode([127993]) == "<svg"


def test_audit_catches_stale_slot_after_wrap():
    from version.v8.scripts.unlimited_ocr_reader_v8 import audit_cache_write
    from version.v8.scripts.xray_operation_bundle_v8 import BundleError

    class Stage:
        def __init__(self):
            self.buffers = {}

        def bf16(self, name):
            return self.buffers.setdefault(name, np.ones((5, 4), dtype=np.uint16))

    stage = Stage()
    assert len(dict(audit_cache_write(stage, 128, 3))) == 24
    stage.bf16("layer_11__past_value")[3, 2] = 0
    with pytest.raises(BundleError, match=r"decode_128\.11\.value.*index=\(2,\)"):
        dict(audit_cache_write(stage, 128, 3))


def test_svg_batch_preflight(tmp_path, monkeypatch, capsys):
    import version.v8.scripts.unlimited_ocr_reader_v8 as reader

    image = tmp_path / "source.png"
    image.touch()
    first, second = tmp_path / "a.svg", tmp_path / "b.svg"
    second.write_text("preserve")
    base = ["reader", "--checkpoint", str(tmp_path), str(image), str(image)]

    def unexpected_build(*args, **kwargs):
        pytest.fail("invalid paths should fail before checkpoint load")

    monkeypatch.setattr(reader, "Reader", unexpected_build)
    for paths, error in (((first,), "once per image"), ((first, first), "distinct"),
                         ((first, second), "new SVG file")):
        monkeypatch.setattr(sys, "argv", base + [v for p in paths for v in ("--svg-output", str(p))])
        with pytest.raises(SystemExit) as exc:
            reader.main()
        assert exc.value.code == 2 and error in capsys.readouterr().err
    assert second.read_text() == "preserve" and not first.exists()


def test_published_svg_batch_isolation(tmp_path):
    checkpoint = os.getenv("CK_UNLIMITED_SVG_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set CK_UNLIMITED_SVG_CHECKPOINT for SVG batch replay")
    import cairosvg

    root = Path(__file__).resolve().parents[1]
    icon, diagram = tmp_path/"icon.png", tmp_path/"diagram.png"
    for asset, target, width in (("favicon", icon, 512), ("ir-dumb-codegen", diagram, 1024)):
        cairosvg.svg2png(url=str(root/f"docs/site/assets/{asset}.svg"), write_to=str(target),
                         output_width=width)
    paths = [tmp_path/f"{index}.svg" for index in range(3)]
    cmd = [sys.executable, "-m", "version.v8.scripts.unlimited_ocr_reader_v8",
           "--checkpoint", str(Path(checkpoint).resolve()), "--work-dir", str(tmp_path),
           "--image-size", "1024", "--audit-edges"]
    for path in paths:
        cmd.extend(["--svg-output", str(path)])
    result = subprocess.run([*cmd, str(icon), str(diagram), str(icon)], cwd=root,
                            text=True, capture_output=True, check=True)
    first, other, again = reports = [json.loads(line) for line in result.stdout.splitlines()]
    for report, path in zip(reports, paths):
        assert report["stop"] == "eos"
        assert report["cache_writes_checked"] == 24 * (report["token_count"] - 1)
        assert path.read_text() == svg_document(report["text"])
    for key in ("text", "token_ids", "edge_hashes", "cache_write_sha256"):
        assert first[key] == again[key] and first[key] != other[key]
    assert other["token_count"] > 1024


def test_batch_reports_partial_xml_and_keeps_later_images(tmp_path, monkeypatch, capsys):
    import version.v8.scripts.unlimited_ocr_reader_v8 as reader

    image = tmp_path / "image.png"
    image.touch()
    bad, good = tmp_path / "partial.svg", tmp_path / "complete.svg"
    document = '<svg xmlns="http://www.w3.org/2000/svg"><path d="M0 0"/></svg>'

    class Fixture:
        def __init__(self, *args, **kwargs):
            self.outputs = iter(("<svg>", document))

        def read(self, *args, **kwargs):
            return {"text": next(self.outputs)}

    monkeypatch.setattr(reader, "Reader", Fixture)
    monkeypatch.setattr(sys, "argv", ["reader", "--checkpoint", str(tmp_path), "--svg-output",
                                     str(bad), "--svg-output", str(good), str(image), str(image)])
    with pytest.raises(SystemExit) as exc:
        reader.main()
    assert exc.value.code == 1
    first, second = map(json.loads, capsys.readouterr().out.splitlines())
    assert "incomplete SVG" in first["svg_error"] and not bad.exists()
    assert second["svg_output"] == str(good) and good.read_text() == document
