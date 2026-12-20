"""No downloads in tests. Set CKE_INDRA_TINY to include the published model."""

import json
import os
from pathlib import Path

import pytest

from version.v8.scripts.run_indra_tiny_v8 import ROOT, convert, footer, stage


pytestmark = pytest.mark.filterwarnings("error:BRING-UP REDUCTION GAP:RuntimeWarning")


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
        tmp_path / "footer", {"_77": q.ravel(), "_78": scales, "_79": bias, "_0": order}
    )
    # A numerically plausible answer must still have used the declared provider.
    projection = json.loads((tmp_path / "footer" / "call.json").read_text())["operations"][0]
    contract = projection["resolved_contract"]
    expected_contract = "linear_rows_checked_f32_scalar_fp64_accumulation"
    assert projection["required_contract"]["contract_id"] == expected_contract
    assert contract["resolved_contract_id"] == expected_contract
    assert contract["phase"] == "prefill"
    assert contract["kernel_id"] == projection["function"] == "linear_rows_checked_f32"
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
def test_publisher_pages(tmp_path, monkeypatch):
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
    from version.v8.scripts.run_indra_tiny_v8 import Network

    calls = []
    execute = Network.run

    def capture(network, names, feed):
        outputs = execute(network, names, feed)
        if network.name == "rec":
            values = dict(zip(names or network.outputs, outputs, strict=True))
            calls.append([values["ids"].tolist(), values["lengths"].tolist()])
        return outputs

    monkeypatch.setattr(Network, "run", capture)
    got = convert(assets, paths, 2, tmp_path, verify=True)
    expected = json.loads((ROOT / "tests/fixtures/indra_tiny_pages.json").read_text())
    assert [p.name for p in paths] == expected["inputs"]
    assert got["revision"] == expected["revision"]
    assert calls == expected["recognition"]
    assert got["backbone"] == "cke-generated-c"
    assert got["frames"] == 4196 and got["max_logit_error"] is not None
    assert set(got["network_calls"]) == {
        "det",
        "orient",
        "order",
        "tsr_rel",
        "tsr_split",
        "rec",
    }
    assert all(got["network_calls"].values())
    assert [p["markdown"] for p in got["pages"]] == expected["markdown"]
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
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda url, timeout: io.BytesIO(next(replies))
    )
    with pytest.raises(FileNotFoundError, match="--download"):
        stage(cache, models, False)
    with pytest.raises(ValueError, match="det.onnx"):
        stage(cache, models, True)
    assert not (cache / "det.onnx").exists()
    stage(cache, models, True)
    assert (cache / "det.onnx").read_bytes() == b"complete"
    stage(cache, models, False)
    assert (models / "det.onnx").read_bytes() == b"complete"


@pytest.mark.parametrize(
    "args", [["--threads", "0"], ["--verify", "--backend", "onnx"], []]
)
def test_cli_rejects_invalid_requests_before_download(tmp_path, args):
    import subprocess
    import sys

    cache = tmp_path / "assets"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "version/v8/scripts/run_indra_tiny_v8.py"),
            "--download",
            "--assets",
            str(cache),
            *args,
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert not result.stdout and not cache.exists()
    assert "Traceback" not in result.stderr
    assert (
        "invalid choice"
        if "--backend" in args
        else "positive threads"
        if args
        else "local image or PDF"
    ) in result.stderr


@pytest.mark.skipif(
    "CKE_INDRA_TINY" not in os.environ, reason="local Indra Tiny assets required"
)
def test_default_cli_reports_runtime_without_verification(tmp_path):
    import subprocess
    import sys

    receipt = ROOT / "tests/fixtures/nano_vl_ocr/receipt.png"
    assets = Path(os.environ["CKE_INDRA_TINY"]).resolve()
    # Exercise the ordinary command with both external packages unavailable,
    # even on machines that have them installed for separate reference work.
    guard = tmp_path / "guard"
    guard.mkdir()
    for package in ("onnx", "onnxruntime"):
        (guard / (package + ".py")).write_text(
            "raise RuntimeError('external inference package loaded')"
        )
    expected = json.loads((ROOT / "tests/fixtures/indra_tiny_pages.json").read_text())

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "version/v8/scripts/run_indra_tiny_v8.py"),
            "--assets",
            str(assets),
            "--threads",
            "2",
            "--json",
            str(receipt),
        ],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(guard)},
    )
    default = json.loads(result.stdout)
    assert default["pages"][0]["markdown"] == expected["markdown"][0]
    assert default["backbone"] == "cke-generated-c"
    assert default["footer"] == "cke" and default["frames"] > 0
    assert default["max_logit_error"] is None


@pytest.fixture(scope="module")
def tensor_lib(tmp_path_factory):
    import ctypes
    import subprocess

    so = tmp_path_factory.mktemp("tensor") / "ops.so"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-Wall",
            "-Werror",
            "-O2",
            "-shared",
            "-fPIC",
            str(ROOT / "src/kernels/tensor_ops_checked.c"),
            "-lm",
            "-o",
            str(so),
        ],
        check=True,
    )
    return ctypes.CDLL(str(so))


@pytest.mark.parametrize(
    "name",
    [
        "constant",
        "unary",
        "binary",
        "select",
        "expand",
        "axis",
        "pick",
        "mm",
        "pool",
        "join",
        "conv",
    ],
)
def test_tensor_provider(tensor_lib, name):
    """Run every checked ABI against an independent NumPy expression."""
    import ctypes as ct

    import numpy as np

    fn = getattr(tensor_lib, f"tensor_{name}_f32_checked")
    x = np.linspace(-1, 1, 24, dtype=np.float32).reshape(2, 3, 4)
    y = x[::-1].copy()

    def run(inputs, expected, *dims, invalid=False):
        values = [np.ascontiguousarray(a, dtype=np.float32) for a in inputs]
        result = np.full(expected.shape, np.nan, dtype=np.float32)
        arrays = values + [result]
        args = [ct.c_void_p(a.ctypes.data) for a in arrays]
        lengths = [a.size for a in arrays]

        def call():
            return fn(*args, *(ct.c_size_t(n) for n in lengths + list(dims)))

        if invalid:
            assert call() != 0 and np.isnan(result).all()
            return
        lengths[-1] -= 1
        assert call() != 0 and np.isnan(result).all()
        lengths[-1] += 1
        assert call() == 0
        np.testing.assert_allclose(result, expected, rtol=2e-5, atol=1e-6)

    if name == "constant":
        run([x], x)
    if name == "binary":
        run([x, y], x * y, 3)
    if name == "unary":
        run([x], x * np.clip(x / 6 + 0.5, 0, 1), 1)
    if name == "select":
        run([x > 0, x, y], np.where(x > 0, x, y))
    if name == "expand":
        run([x], x.transpose(1, 0, 2), 3, 0, 3, 4, 2, 12, 4, 1, 1, 0, 1, 0, 1, 0)
        run([x], x, 3, 1, 3, 4, 2, 12, 4, 1, 1, 0, 1, 0, 1, 0, invalid=True)
    if name == "axis":
        run([x], x.mean(1), 2, 3, 4, 2)
        run([x], x.argmax(1), 2, 3, 4, 3)
        run([x], np.exp(x) / np.exp(x).sum(1, keepdims=True), 2, 3, 4, 4)
    if name == "pick":
        run([x, [2, -2]], x[:, [2, -2]], 2, 3, 4)
        run([x, [0, 3]], x[:, [0, 1]], 2, 3, 4, invalid=True)
    if name == "mm":
        run([x, y.transpose(0, 2, 1)], x @ y.transpose(0, 2, 1), 2, 3, 4, 3)
    if name == "pool":
        run([x], x.max(-1), 4, 1)
    if name == "join":
        run([x, y], np.concatenate([x, y], axis=1), 2)
    if name == "conv":
        w = x.reshape(2, 1, 3, 4)
        batch = np.stack([x, y])
        bias = np.array([0.25, -0.1])
        expected = (batch * x).sum((-1, -2)) + bias
        run([batch, w, bias], expected, 2, 2, 3, 4, 2, 3, 4, 1, 1, 0, 0, 2)


def test_generated_indra_tensor_chain(tmp_path):
    """Exercise the image-to-scores path without downloading the checkpoint."""
    import numpy as np

    from version.v8.scripts.indra_tiny_graph_v8 import Plan
    from version.v8.scripts.indra_tiny_import_v8 import Tensor

    image = np.arange(-12, 12, dtype=np.float32).reshape(1, 1, 4, 6)
    weights = np.arange(-9, 9, dtype=np.float32).reshape(6, 3) / 32
    constants = {
        "filter": Tensor((1, 1, 1, 1), [-0.5]),
        "bias": Tensor((1,), [1.0]),
        "weights": Tensor(weights.shape, weights.ravel()),
        "offset": Tensor((3,), [0.25, -0.5, 0.75]),
        "indices": Tensor((2,), [2, 1], dtype=7),
    }
    nodes = [
        (
            "Conv",
            ["image", "filter", "bias"],
            ["features"],
            {"strides": [1, 1], "pads": [0, 0, 0, 0], "group": 1},
        ),
        ("Relu", ["features"], ["positive"], {}),
        ("MaxPool", ["positive"], ["pooled"], {"kernel_shape": [2, 2]}),
        ("Flatten", ["pooled"], ["flat"], {"axis": 1}),
        ("MatMul", ["flat", "weights"], ["scores"], {}),
        ("Add", ["scores", "offset"], ["shifted"], {}),
        ("Where", ["mask", "shifted", "scores"], ["selected"], {}),
        ("Gather", ["selected", "indices"], ["picked"], {"axis": 1}),
        ("Concat", ["picked", "scores"], ["joined"], {"axis": 1}),
        ("Softmax", ["joined"], ["probabilities"], {"axis": 1}),
    ]
    plan = Plan({"image": image.shape, "mask": (1, 3)})
    plan.build((constants, nodes), ["pooled", "joined", "probabilities"])
    run = plan.compile(tmp_path, "indra_tiny_tensor_chain")
    for pixels in (image, -image):
        mask = np.array([[True, False, True]])
        result = run({"image": pixels, "mask": mask})
        positive = np.maximum(1 - 0.5 * pixels, 0)
        pooled = positive.reshape(1, 1, 2, 2, 3, 2).max(axis=(3, 5))
        scores = pooled.reshape(1, 6) @ weights
        selected = np.where(mask, scores + [0.25, -0.5, 0.75], scores)
        joined = np.concatenate([selected[:, [2, 1]], scores], axis=1)
        probs = np.exp(joined - joined.max(axis=1, keepdims=True))
        np.testing.assert_array_equal(result["pooled"], pooled)
        np.testing.assert_array_equal(result["joined"], joined)
        np.testing.assert_allclose(
            result["probabilities"], probs / probs.sum(axis=1, keepdims=True), rtol=1e-6
        )
