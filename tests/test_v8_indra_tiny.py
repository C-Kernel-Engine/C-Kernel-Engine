"""No downloads in tests. Set CKE_INDRA_TINY to include the published model."""

import os
from pathlib import Path

import pytest

from version.v8.scripts.run_indra_tiny_v8 import ROOT, convert, footer, stage


def test_wrong_checkpoint_fails_before_session_creation(tmp_path):
    (tmp_path / "det.onnx").write_bytes(b"another variant")
    with pytest.raises(ValueError, match="det.onnx"):
        stage(tmp_path, tmp_path / "unused", False)


def test_generated_indra_projection(tmp_path):
    import numpy as np

    rng = np.random.default_rng(12)
    q = rng.integers(-127, 128, (973, 56, 1), dtype=np.int8)
    scales = rng.uniform(0.001, 0.01, 973).astype(np.float16)
    bias = rng.normal(size=973).astype(np.float16)
    order = np.full(1698, 973, np.int64)
    order[rng.choice(1698, 973, replace=False)] = rng.permutation(973)
    run, arena, view, _lib = footer(
        tmp_path / "footer", {"_77": q, "_78": scales, "_79": bias, "_0": order}
    )
    x = rng.normal(size=(32, 56)).astype(np.float32)
    view("frames")[:] = x
    assert run(arena, len(arena)) == 0
    # Keep the ONNX gather after the convolution in the independent oracle.
    w = (q[:, :, 0].astype(np.float64) * scales[:, None]).astype(np.float16)
    expected = x.astype(np.float64) @ w.T + bias
    expanded = np.column_stack([expected, np.full(32, -10000)])[:, order]
    np.testing.assert_allclose(view("logits"), expanded, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(view("ids", np.int32), expanded.argmax(axis=1))
    view("frames")[0, 0] = np.nan
    assert run(arena, len(arena)) != 0


@pytest.mark.skipif(
    "CKE_INDRA_TINY" not in os.environ, reason="local Indra Tiny assets required"
)
def test_publisher_pages(tmp_path):
    from PIL import Image

    folder = ROOT / "tests/fixtures/nano_vl_ocr"
    receipt = folder / "receipt.png"
    rotated = tmp_path / "rotated.png"
    pdf = tmp_path / "receipt.pdf"
    with Image.open(receipt) as image:
        image.transpose(Image.Transpose.ROTATE_90).save(rotated)
        image.convert("RGB").save(pdf, resolution=200)
    paths = [
        receipt,
        rotated,
        pdf,
        folder / "cheque.png",
        folder / "checkbox.png",
        *sorted((ROOT / "version/v8/test_assets").glob("v8_ocr*.ppm")),
    ]
    assets = Path(os.environ["CKE_INDRA_TINY"])
    for mode in ("onnx", "cke"):
        (tmp_path / mode).mkdir()
    ref = convert(assets, paths, 2, tmp_path / "onnx", backend="onnx")
    got = convert(assets, paths, 2, tmp_path / "cke", verify=True)
    assert ref["footer"] == "onnx" and got["footer"] == "cke"
    assert got["pages"] == ref["pages"]
    assert len(got["pages"]) == len(paths)
    for page in got["pages"][:3]:
        assert all(
            s in page["markdown"]
            for s in ("NORTH MARKET", "OAT MILK", "13.39", "<table>")
        )
    assert "MIRA CHEN" in got["pages"][3]["markdown"]


def test_cache_only_publishes_verified_assets(tmp_path, monkeypatch):
    import hashlib
    import io
    import urllib.request
    from version.v8.scripts import run_indra_tiny_v8 as runner

    cache = tmp_path / "cache"
    models = tmp_path / "models"
    models.mkdir()
    digest = hashlib.sha256(b"complete").hexdigest()
    monkeypatch.setattr(runner, "DIGESTS", {"det.onnx": digest})
    replies = iter([b"partial", b"complete"])
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(next(replies)))
    with pytest.raises(FileNotFoundError, match="--download"):
        stage(cache, models, False)
    with pytest.raises(ValueError, match="det.onnx"):
        stage(cache, models, True)
    assert not (cache / "det.onnx").exists()
    stage(cache, models, True)
    assert (cache / "det.onnx").read_bytes() == b"complete"
    stage(cache, models, False)
    assert (models / "det.onnx").read_bytes() == b"complete"


@pytest.mark.parametrize("args", [["--threads", "0"], ["--verify", "--backend", "onnx"], []])
def test_cli_rejects_invalid_requests_before_download(tmp_path, args):
    import subprocess
    import sys

    cache = tmp_path / "assets"
    result = subprocess.run(
        [sys.executable, str(ROOT / "version/v8/scripts/run_indra_tiny_v8.py"),
         "--download", "--assets", str(cache), *args, str(tmp_path)],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert not result.stdout and not cache.exists()
    assert "Traceback" not in result.stderr
    assert ("positive threads" if args else "local image or PDF") in result.stderr


@pytest.mark.skipif(
    "CKE_INDRA_TINY" not in os.environ, reason="local Indra Tiny assets required"
)
def test_default_cli_reports_runtime_without_verification(tmp_path):
    import json
    import subprocess
    import sys

    receipt = ROOT / "tests/fixtures/nano_vl_ocr/receipt.png"
    assets = Path(os.environ["CKE_INDRA_TINY"]).resolve()
    reference = convert(assets, [receipt], 2, tmp_path, backend="onnx")
    result = subprocess.run(
        [sys.executable, str(ROOT / "version/v8/scripts/run_indra_tiny_v8.py"),
         "--assets", str(assets), "--threads", "2", "--json", str(receipt)],
        check=True, capture_output=True, text=True,
    )
    default = json.loads(result.stdout)
    assert default["pages"] == reference["pages"]
    assert default["backbone"] == reference["backbone"] == "onnxruntime-cpu"
    assert default["footer"] == "cke" and default["frames"] > 0
    assert default["max_logit_error"] is None
