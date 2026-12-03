"""Bounded public DocLang pages via generated C to EOS."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree

import numpy as np
import pytest

from tests.test_v8_granite_docling_decoder import compile_text
from tests.test_v8_granite_docling_embeddings import ingress_payload
from tests.test_v8_granite_docling_full_connector import connector_native_weights
from tests.test_v8_granite_docling_text_logits import released_weights
from tests.test_v8_granite_docling_vision_stack import VISION, build, encoder_payload
from tests.test_v8_unlimited_ocr_clip import bits
from version.v8.scripts.granite_docling_decoder_v8 import granite_docling_text_logits_circuit
from version.v8.scripts.granite_docling_page_v8 import EOS, page_grid, page_prompt, prepare_page


FIXTURE = Path(__file__).parent / "fixtures/nano_vl_ocr"


def text_positions(view, cosine, sine, ranges):
    view("cosine", np.uint16)[:] = cosine
    view("sine", np.uint16)[:] = sine
    view("ranges", np.int32)[:] = ranges


def test_page_tiles_keep_publisher_order_and_reject_oversize(tmp_path):
    from PIL import Image

    assert page_grid(512, 512) == (1, 1)
    assert page_grid(512, 1024) == (2, 1)
    assert page_grid(1024, 512) == (1, 2)
    path = tmp_path / "wide.png"
    canvas = Image.new("RGB", (1024, 512), "black")
    canvas.paste("white", (512, 0, 1024, 512))
    canvas.save(path)
    grid, tiles = prepare_page(path)
    assert grid == (1, 2) and len(tiles) == 3
    assert np.all(tiles[0] < 0) and np.all(tiles[1] > 0)
    assert np.all(tiles[2][:, 0] < 0) and np.all(tiles[2][:, -1] > 0)
    with pytest.raises(ValueError, match="pixel limit"):
        prepare_page(path, max_pixels=512 * 512)
    animated = tmp_path / "animated.png"
    canvas.save(animated, save_all=True, append_images=[Image.new("RGB", canvas.size, "red")], duration=10)
    with pytest.raises(ValueError, match="one PNG or JPEG"):
        prepare_page(animated)
    invalid = tmp_path / "invalid.png"
    invalid.write_bytes(b"not an image")
    with pytest.raises(OSError):
        prepare_page(invalid)


@pytest.mark.parametrize("spans", [((1, 2), (2, 1)), ((3, 1), (0, 1)), ((1, 0),), ((3, 2),)])
def test_rejects_invalid_visual_spans(spans):
    with pytest.raises(ValueError, match="ordered and disjoint"):
        granite_docling_text_logits_circuit(4, 8, 4, 2, 12, visual_spans=spans, layers=3)


def normalized(text):
    return " ".join((text or "").upper().split())


def table_cells(table):
    rows, cells = [], []
    for node in table:
        if node.tag in {"fcel", "rhed"}:
            cells.append(normalized(node.tail))
        elif node.tag == "nl" and len(cells) == 2:
            rows.append(tuple(cells))
            cells = []
        elif node.tag != "location":
            raise ValueError("unexpected receipt table structure")
    if cells:
        raise ValueError("unterminated receipt table row")
    return rows


def receipt_cells(doclang):
    doc = ElementTree.fromstring(doclang)
    if doc.tag != "doclang" or [node.tag for node in doc] != ["heading", "table"]:
        raise ValueError("expected a heading followed by a receipt table")
    return normalized("".join(doc[0].itertext())), table_cells(doc[1])


def test_receipt_scorer_preserves_cell_association_and_order():
    raw = "<doclang><heading>SHOP</heading><table><fcel/>TAX<fcel/>0.64<nl/><fcel/>TOTAL<fcel/>13.39<nl/></table></doclang>"
    expected = ("SHOP", [("TAX", "0.64"), ("TOTAL", "13.39")])
    assert receipt_cells(raw) == expected
    swapped = raw.replace("0.64", "TMP").replace("13.39", "0.64").replace("TMP", "13.39")
    assert receipt_cells(swapped) != expected
    with pytest.raises(ValueError, match="unterminated"):
        receipt_cells(raw.replace("<nl/></table>", "</table>"))


@pytest.mark.parametrize("spans", [((1, 2),), ((0, 1), (3, 1))])
def test_native_token_lookup_replaces_only_the_declared_image_span(tmp_path, spans):
    shape = (4, 8, 4, 2, 12)
    graph = granite_docling_text_logits_circuit(
        *shape, layers=3, vocab=8, token_input=True, visual_spans=spans,
    )
    weights = {}
    for op in graph["block_types"]["block"]["body"]["ops"]:
        refs = op.get("weight_refs", {})
        for port, name in refs.items():
            if name.endswith("embed_tokens.weight"):
                weights[name] = bits(np.eye(8))
            elif port == "gamma":
                weights[name] = bits(np.ones(8))
            else:
                weights[name] = bits(np.zeros((op["params"]["N"], op["params"]["K"])))
    run, arena, view, _ = compile_text(tmp_path, shape, weights, graph, 0)
    ids = [2, 6, 6, 4]
    view("input_token_rows", np.int32)[:] = ids
    image = np.array([[1, 2, 3, 4, 5, 6, 7, 8], [-1, -2, -3, -4, -5, -6, -7, -8]])
    view("image_prefix", np.uint16)[:] = bits(image)
    text_positions(view, bits(np.ones((4, 1))), bits(np.zeros((4, 1))),
                   [(0, n, n, n) for n in range(1, 5)])
    assert run(arena, len(arena)) == 0
    expected = np.eye(8)[ids]
    np.testing.assert_array_equal(view("token_embeddings", np.uint16), bits(expected))
    index = [i for offset, n in spans for i in range(offset, offset + n)]
    expected[index] = image
    np.testing.assert_array_equal(view("scaled_embeddings", np.uint16), bits(expected * 12))
    for layer in range(3):
        view(f"deepstack_{layer}", np.uint16)[:] = bits(np.full((2, 8), layer + 1))
    assert run(arena, len(arena)) == 0
    after = next(op for op in graph["block_types"]["block"]["body"]["ops"] if op["id"] == "last_hidden")
    final_rows = 12 * expected
    final_rows[index] += 6
    np.testing.assert_array_equal(view(after["graph_slots"]["inputs"]["input"], np.uint16), bits(final_rows))
    logits = view("logits").copy()
    view("input_token_rows", np.int32)[0] = 8
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("logits"), logits)


@pytest.mark.parametrize("fixture,layout,route", [
    ("receipt", "square", "coarse"),
    ("receipt", "wide", "coarse"),
    ("cheque", "square", "coarse"),
    ("receipt", "square", "fine"),
    ("prose", "portrait", "coarse"),
])
def test_released_page_generates_doclang_to_eos(tmp_path, fixture, layout, route):
    path = os.environ.get("CK_GRANITE_DOCLING_RECEIPT_ASSETS")
    if not path:
        pytest.skip("optional released Docling receipt assets not configured")
    tokenizers = pytest.importorskip("tokenizers")
    root = Path(path)
    tok = root / "tokenizer.json"
    assert hashlib.sha256(tok.read_bytes()).hexdigest() == "15021f1dcf6a15acdd41da0894165be39af26e75ca96b0bcd9db9a444fa62461"
    tokenizer = tokenizers.Tokenizer.from_file(str(tok))
    assert tokenizer.token_to_id("<|end_of_text|>") == EOS
    if fixture == "prose":
        from PIL import Image, ImageDraw, ImageFont

        source = tmp_path / "prose.png"
        canvas = Image.new("RGB", (512, 1024), "white")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default(size=32)
        draw.text((36, 100), "FIELD SERVICE REPORT", fill="black", font=font)
        draw.text((36, 160), "Work order A-1472", fill="black", font=font)
        draw.text((36, 640), "Valve test completed.", fill="black", font=font)
        draw.text((36, 700), "Inspection: 2027-03-15", fill="black", font=font)
        canvas.save(source)
        expected = ("FIELD SERVICE REPORT", "A-1472", "VALVE TEST COMPLETED", "2027-03-15")
    else:
        source = FIXTURE / f"{fixture}.png"
        case = next(x for x in json.loads((FIXTURE / "cases.json").read_text()) if x["name"] == fixture)
        assert hashlib.sha256(source.read_bytes()).hexdigest() == case["image_sha256"]
        expected = case["expected"]
    if layout == "wide":
        from PIL import Image

        with Image.open(source) as original:
            canvas = Image.new("RGB", (1024, 512), original.getpixel((0, 0)))
            canvas.paste(original, (0, 0))
        source = tmp_path / "wide.png"
        canvas.save(source)
    grid, tiles = prepare_page(source)
    assert grid == {"wide": (1, 2), "portrait": (2, 1), "square": (1, 1)}[layout]
    ids, spans = page_prompt(tokenizer, grid, route=route)
    rows = len(ids)
    budget = 384
    capacity = rows + budget - 1

    vision_weights = encoder_payload(root)
    bias, weight, position = ingress_payload(root)
    vision_weights.update({VISION + "embeddings.patch_embedding.bias": bias,
                           VISION + "embeddings.patch_embedding.weight": weight,
                           VISION + "embeddings.position_embedding.weight": position})
    vision_weights.update(connector_native_weights(root, route))
    vision_folder = tmp_path / "vision"
    vision_folder.mkdir()
    image_run, image_arena, image, _ = build(
        vision_folder, (1024, 768, 12, 3072), vision_weights, (512, 16), route,
    )
    parts = [[] for _ in range(4)]
    start = perf_counter()
    for tile in tiles:
        image("pixels", np.uint16)[:] = bits(tile.reshape(-1, 3))
        assert image_run(image_arena, len(image_arena)) == 0
        for dest, key in zip(parts, ("prefix", "deepstack_0", "deepstack_1", "deepstack_2")):
            dest.append(image("bridge__" + key, np.uint16).copy())
    vision_seconds = perf_counter() - start
    prefix, *taps = (np.concatenate(part) for part in parts)
    del image, image_arena, vision_weights

    weights = released_weights(root)
    geometry = (1024, 16, 4, 2048)
    prefill = granite_docling_text_logits_circuit(
        rows, *geometry, visual_spans=spans, token_input=True,
    )
    prefill_run, prefill_arena, prompt, _ = compile_text(tmp_path / "prefill", (rows, *geometry), weights, prefill, 0)
    step = granite_docling_text_logits_circuit(1, *geometry, past_rows=capacity, token_input=True)
    step_run, step_arena, decode, _ = compile_text(tmp_path / "decode", (1, *geometry), weights, step, capacity)
    prompt("input_token_rows", np.int32)[:] = ids
    prompt("image_prefix", np.uint16)[:] = prefix
    for i, tap in enumerate(taps):
        prompt(f"deepstack_{i}", np.uint16)[:] = tap

    # Position tables are immutable inputs. Neural operations use generated providers.
    inv = 1.0 / (1e7 ** (np.arange(0, 64, 2, dtype=np.float32) / 64))
    angles = np.arange(capacity + 1, dtype=np.float32)[:, None] * inv
    cos, sin = bits(np.cos(angles)), bits(np.sin(angles))
    text_positions(prompt, cos[:rows], sin[:rows], [(0, n, n, n) for n in range(1, rows + 1)])
    start = perf_counter()
    assert prefill_run(prefill_arena, len(prefill_arena)) == 0
    prefill_seconds = perf_counter() - start
    generated = [int(np.argmax(prompt("logits")))]
    slots = []
    for layer in range(28):
        tag = f"layer_{layer}__" if layer else ""
        for past, current in (("past_key", "positioned_k"), ("past_value", "v")):
            history = decode(tag + past, np.uint16)
            history[:rows] = prompt(tag + current, np.uint16)
            slots.append((history, decode(tag + current, np.uint16)))
    del prompt, prefill_arena, weights

    start = perf_counter()
    for index in range(rows, capacity):
        if generated[-1] == EOS:
            break
        decode("input_token_rows", np.int32)[0] = generated[-1]
        text_positions(decode, cos[index:index + 1], sin[index:index + 1],
                       [(0, index, capacity, capacity + 1)])
        assert step_run(step_arena, len(step_arena)) == 0
        for history, current in slots:
            history[index] = current[0]
        generated.append(int(np.argmax(decode("logits"))))
    decode_seconds = perf_counter() - start
    answer = tokenizer.decode([token for token in generated if token != EOS], skip_special_tokens=False)
    print(f"{fixture}/{layout}/{route}: tiles={len(tiles)} vision={vision_seconds:.3f}s "
          f"prefill={prefill_seconds:.3f}s decode={decode_seconds:.3f}s "
          f"generated={len(generated)} stop={'eos' if generated[-1] == EOS else 'budget'}\n{answer}", flush=True)

    assert generated[-1] == EOS
    if fixture == "receipt":
        table = [("DATE", expected["date"]), *expected["items"].items()]
        table.extend((key.upper(), expected[key]) for key in ("subtotal", "tax", "total"))
        document = ElementTree.fromstring(answer)
        if (route == "fine" and document.tag == "doclang"
                and [node.tag for node in document] == ["table"] and table_cells(document[0]) == table[1:]):
            pytest.xfail("Publisher also omits the merchant and date on this forced-fine receipt")
        assert receipt_cells(answer) == (expected["merchant"], table)
    else:
        doc = ElementTree.fromstring(answer)
        assert doc.tag == "doclang"
        text = normalized(" ".join(doc.itertext()))
        if fixture == "cheque":
            missing = [key for key, value in expected.items() if value not in text]
            if missing == ["number"]:
                pytest.xfail("Publisher also omits cheque number 0142")
            assert not missing, (missing, text)
        else:
            end = 0
            for value in expected:
                position = text.find(value, end)
                assert position >= 0, (value, text)
                end = position + len(value)
