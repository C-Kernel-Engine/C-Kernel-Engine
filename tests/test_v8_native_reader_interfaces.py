"""Set CK_NATIVE_{OCR,SVG}_{DIR,PPM,GOLDEN} to run each native acceptance case.

GOLDEN is the original generated reader's single-image JSON or first JSONL row.
This checks interface parity separately from the independent Torch oracle.
"""
import json
import subprocess
from urllib.request import Request, urlopen

import pytest

from tests.test_v8_native_speech_interfaces import CLI, ENV, ROOT, package, resident, post
from version.v8.scripts.package_unlimited_reader_v8 import byte_pieces


def test_byte_pieces(tmp_path):
    tok = tmp_path / "tokenizer.json"
    config = dict(decoder=dict(type="ByteLevel"), model=dict(vocab={"Ġ": 0, "Ã": 1, "©": 2}),
                  added_tokens=[dict(id=3, special=True, content="<end>")])
    tok.write_text(json.dumps(config))
    pieces = byte_pieces(tok, 5)
    assert pieces == ["20", "c3", "a9", "", None]
    assert bytes.fromhex("".join(pieces[:4])).decode() == " é"
    config["decoder"]["type"] = "WordPiece"
    tok.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="ByteLevel"):
        byte_pieces(tok, 5)


@pytest.mark.parametrize("task", ["ocr", "svg"])
def test_native_reader(task, tmp_path):
    prefix = f"CK_NATIVE_{task.upper()}_"
    root = package(prefix + "DIR")
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=root, check=True)
    image = package(prefix + "PPM")
    expected = json.loads(package(prefix + "GOLDEN").read_text().splitlines()[0])
    args = [CLI, "--reader", root]

    def execute(*extra, lines=""):
        return subprocess.run([*args, *extra], input=lines, text=True, capture_output=True,
                              check=True, env=ENV, timeout=900).stdout

    actual = json.loads(execute("--image", image))
    assert actual["task"] == task
    assert actual["token_count"] == len(expected["token_ids"]) > 0
    for key in ("token_ids", "text", "stop"):
        assert actual[key] == expected[key]
    assert json.loads(execute(lines=f"{image}\n/quit\n")) == actual
    with resident("--reader", root) as url:
        endpoint = url + "/v1/images/read"
        post(endpoint, b"bad", "image/x-portable-pixmap", 400)
        post(endpoint, b"bad", "text/plain", 415)
        for _ in range(2):
            req = Request(endpoint, image.read_bytes(), {"Content-Type": "image/x-portable-pixmap"})
            with urlopen(req, timeout=900) as res:
                assert json.load(res) == actual

    for path in root.iterdir():
        if path.name != "reader.json":
            (tmp_path / path.name).symlink_to(path)
    config = json.loads((root / "reader.json").read_text())
    config["stages"]["step"]["identity"] += "-stale"
    (tmp_path / "reader.json").write_text(json.dumps(config))
    result = subprocess.run([CLI, "--reader", tmp_path], input=b"", env=ENV, timeout=30)
    assert result.returncode == 1


def test_reader_raster_boundary(tmp_path):
    """No weights required. A whitespace-valued first pixel must survive parsing."""
    import shutil

    if not shutil.which("cc"):
        pytest.skip("C compiler unavailable")
    headers = subprocess.run(["cc", "-E", "-include", "json-c/json.h", "-"],
                             input=b"", capture_output=True)
    if headers.returncode:
        pytest.skip("install json-c development headers")
    source = tmp_path / "pixels.c"
    source.write_text(r'''
#include "version/v8/vision/reader.c"
#include <assert.h>
int main(void) {
    Reader r={0};
    const uint8_t raster[]="P6\n1 1\n255\n\n\x00\xff";
    int w,h;
    uint8_t *rgb=decode(&r,raster,sizeof raster-1,&w,&h);
    assert(rgb && w==1 && h==1 && rgb[0]==10 && rgb[1]==0 && rgb[2]==255);
    free(rgb);
    assert(!decode(&r,raster,sizeof raster-2,&w,&h));
    assert(!decode(&r,raster,sizeof raster,&w,&h));
    const uint8_t huge[]="P6\n4294967297 1\n255\nabc";
    assert(!decode(&r,huge,sizeof huge-1,&w,&h));
    return 0;
}
''')
    binary = tmp_path / "pixels"
    subprocess.run(["cc", "-std=c11", "-I", str(ROOT), str(source),
                    "-o", str(binary), "-ljson-c", "-ldl", "-lm"], check=True)
    subprocess.run([binary], check=True)


def check_invoice_order(pages):
    """Check page identity without confusing layout coordinates for printed numbers."""
    import re

    assert len(pages) == 2
    for text, expected in zip(pages, ("0142", "8927")):
        assert text.count("NORTH MARKET") == 1
        assert text.count("INVOICE") == 1
        assert re.findall(r"\bINVOICE\s+(\d+)\b", text) == [expected]
        assert ("0142" if expected == "8927" else "8927") not in text


def test_invoice_order_rejects_bad_sequences():
    first, second = "NORTH MARKET INVOICE 0142", "NORTH MARKET INVOICE 8927"
    check_invoice_order([first, second])
    for pages in ([first], [first, first], [second, first], [first, second, first],
                  [first, second + " 0142"], [first, second + second]):
        with pytest.raises(AssertionError):
            check_invoice_order(pages)


def test_native_ocr_ordered_pages(tmp_path):
    """One loaded reader per interface, with a repeated header and a changed number."""
    from time import perf_counter

    root = package("CK_NATIVE_OCR_DIR")
    from PIL import Image

    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=root, check=True)
    images = []
    for number in ("0142", "8927"):
        path = tmp_path / f"{number}.ppm"
        with Image.open(ROOT / "tests/fixtures/v8" / f"invoice-{number}.png") as image:
            image.convert("RGB").save(path)
        images.append(path)

    lines = "".join(f"{path}\n" for path in images) + "/quit\n"
    result = subprocess.run([CLI, "--reader", root], input=lines, text=True,
                            capture_output=True, check=True, env=ENV, timeout=1800)
    pages = [json.loads(line) for line in result.stdout.splitlines()]
    check_invoice_order([page["text"] for page in pages])
    for page in pages:
        assert page["task"] == "ocr" and page["stop"] == "eos"
        assert page["token_count"] == len(page["token_ids"]) > 0

    with resident("--reader", root) as url:
        endpoint = url + "/v1/images/read"
        for index, (image, expected) in enumerate(zip(images, pages)):
            if index:
                post(endpoint, b"bad", "image/x-portable-pixmap", 400)
            req = Request(endpoint, image.read_bytes(), {"Content-Type": "image/x-portable-pixmap"})
            start = perf_counter()
            with urlopen(req, timeout=900) as res:
                actual = json.load(res)
            print(f"HTTP page {index + 1} took {perf_counter() - start:.3f}s")
            assert actual == expected


def test_native_reader_codecs(tmp_path):
    """Compare file and HTTP decoders with the identical pixels delivered as PPM."""
    import io
    from PIL import Image

    root = package("CK_NATIVE_OCR_DIR")
    files, results = [], []
    with resident("--reader", root) as url:
        with urlopen(url + "/v1/models/local") as res:
            media = json.load(res)["cke_media"]
        assert {"image/png", "image/jpeg"} <= set(media["input_types"])
        endpoint = url + media["endpoint"]
        answers = []
        for number, fmt in (("0142", "png"), ("8927", "jpeg")):
            with Image.open(ROOT / "tests/fixtures/v8" / f"invoice-{number}.png") as source:
                encoded = io.BytesIO()
                source.convert("RGB").save(encoded, fmt, quality=95)
            with Image.open(io.BytesIO(encoded.getvalue())) as decoded:
                ppm = io.BytesIO()
                decoded.convert("RGB").save(ppm, "PPM")
            expected = json.loads(post(endpoint, ppm.getvalue(), media["content_type"]))
            post(endpoint, encoded.getvalue()[:16], "image/" + fmt, 400)
            actual = json.loads(post(endpoint, encoded.getvalue(), "image/" + fmt))
            assert actual == expected
            answers.append(actual["text"])
            path = tmp_path / f"{number}.bin"
            path.write_bytes(encoded.getvalue())
            files.append(path)
            results.append(expected)
        check_invoice_order(answers)

    # Close the HTTP reader before loading the CLI on small-memory hosts.
    args = [CLI, "--reader", root]
    for image, expected in zip(files, results):
        out = subprocess.run([*args, "--image", image], env=ENV, capture_output=True,
                             check=True, timeout=900)
        assert json.loads(out.stdout) == expected
    truncated = tmp_path / "broken.png"
    truncated.write_bytes(files[0].read_bytes()[:16])
    repl = subprocess.run(args, input=f"{files[0]}\n{truncated}\n{files[1]}\n/exit\n",
                          text=True, env=ENV, capture_output=True, check=True, timeout=1800)
    assert "Image request failed (400)" in repl.stderr
    assert [json.loads(row) for row in repl.stdout.splitlines()] == results


def test_native_document_chat():
    """The invoice number is present only in the uploaded document."""
    import base64
    image = ROOT / "tests/fixtures/v8/invoice-0142.png"
    with resident("--reader", package("CK_NATIVE_OCR_DIR"),
                  chat_bundle=package("CK_DOCUMENT_CHAT_MODEL")) as url:
        endpoint = url + "/v1/chat/completions"
        def payload(uri):
            parts = [{"type": "text", "text": "Copy the four-digit invoice identifier verbatim, preserving leading zeros. Return only those four digits."},
                     {"type": "image_url", "image_url": {"url": uri}}]
            return json.dumps(dict(model="local", temperature=0, max_tokens=128,
                                   messages=[dict(role="user", content=parts)])).encode()

        for invalid in ("file:///tmp/local", "https://example.invalid/image.png",
                        "data:image/png;base64,====", "data:image/jpeg;base64,YWJj"):
            post(endpoint, payload(invalid), status=400)
        uri = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
        body = json.loads(post(endpoint, payload(uri)))
        assert "0142" in body["choices"][0]["message"]["content"]
