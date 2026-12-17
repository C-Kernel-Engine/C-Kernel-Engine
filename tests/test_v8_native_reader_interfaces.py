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
