"""Bounded single-tile OCR from a public PNG via generated C to EOS."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from xml.etree import ElementTree

import numpy as np
import pytest

from tests.test_v8_granite_docling_decoder import compile_text
from tests.test_v8_granite_docling_embeddings import ingress_payload, receipt_tile_pixels
from tests.test_v8_granite_docling_full_connector import connector_native_weights
from tests.test_v8_granite_docling_text_logits import released_weights
from tests.test_v8_granite_docling_vision_stack import VISION, build, encoder_payload
from tests.test_v8_unlimited_ocr_clip import bits
from version.v8.scripts.granite_docling_decoder_v8 import granite_docling_text_logits_circuit


IMAGE_ID = 100337
EOS = 100257


def text_positions(view, cosine, sine, ranges):
    view("cosine", np.uint16)[:] = cosine
    view("sine", np.uint16)[:] = sine
    view("ranges", np.int32)[:] = ranges


def fixed_receipt_prompt(tokenizer):
    # Template plus one coarse tile, pinned to the released processor replacement.
    source = ("<|start_of_role|>user<|end_of_role|><fake_token_around_image><row_1_col_1>"
              + "<image>" * 64 + "\n<doclang><|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>")
    ids = tokenizer.encode(source, add_special_tokens=False).ids
    start = ids.index(IMAGE_ID)
    assert [i for i, token in enumerate(ids) if token == IMAGE_ID] == list(range(start, start + 64))
    return ids, start


def receipt_cells(doclang):
    def normalized(text):
        return " ".join((text or "").upper().split())

    doc = ElementTree.fromstring(doclang)
    if doc.tag != "doclang" or [node.tag for node in doc] != ["heading", "table"]:
        raise ValueError("expected a heading followed by a receipt table")
    merchant = normalized("".join(doc[0].itertext()))
    rows, cells = [], []
    for node in doc[1]:
        if node.tag == "fcel":
            cells.append(normalized(node.tail))
        elif node.tag == "nl" and len(cells) == 2:
            rows.append(tuple(cells))
            cells = []
        elif node.tag != "location":
            raise ValueError("unexpected receipt table structure")
    if cells:
        raise ValueError("unterminated receipt table row")
    return merchant, rows


def test_receipt_scorer_preserves_cell_association_and_order():
    raw = "<doclang><heading>SHOP</heading><table><fcel/>TAX<fcel/>0.64<nl/><fcel/>TOTAL<fcel/>13.39<nl/></table></doclang>"
    expected = ("SHOP", [("TAX", "0.64"), ("TOTAL", "13.39")])
    assert receipt_cells(raw) == expected
    swapped = raw.replace("0.64", "TMP").replace("13.39", "0.64").replace("TMP", "13.39")
    assert receipt_cells(swapped) != expected
    with pytest.raises(ValueError, match="unterminated"):
        receipt_cells(raw.replace("<nl/></table>", "</table>"))


def test_native_token_lookup_replaces_only_the_declared_image_span(tmp_path):
    shape = (4, 8, 4, 2, 12)
    graph = granite_docling_text_logits_circuit(
        *shape, layers=3, vocab=8, token_input=True, visual_start=1, visual_rows=2,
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
    expected[1:3] = image
    np.testing.assert_array_equal(view("scaled_embeddings", np.uint16), bits(expected * 12))
    logits = view("logits").copy()
    view("input_token_rows", np.int32)[0] = 8
    assert run(arena, len(arena)) != 0
    np.testing.assert_array_equal(view("logits"), logits)


def test_released_receipt_generates_doclang_to_eos(tmp_path):
    path = os.environ.get("CK_GRANITE_DOCLING_RECEIPT_ASSETS")
    if not path:
        pytest.skip("optional released Docling receipt assets not configured")
    tokenizers = pytest.importorskip("tokenizers")
    root = Path(path)
    tok = root / "tokenizer.json"
    assert hashlib.sha256(tok.read_bytes()).hexdigest() == "15021f1dcf6a15acdd41da0894165be39af26e75ca96b0bcd9db9a444fa62461"
    tokenizer = tokenizers.Tokenizer.from_file(str(tok))
    assert tokenizer.token_to_id("<|end_of_text|>") == EOS
    ids, image_start = fixed_receipt_prompt(tokenizer)
    rows = len(ids)
    budget = 384
    capacity = rows + budget - 1

    vision_weights = encoder_payload(root)
    bias, weight, position = ingress_payload(root)
    vision_weights.update({VISION + "embeddings.patch_embedding.bias": bias,
                           VISION + "embeddings.patch_embedding.weight": weight,
                           VISION + "embeddings.position_embedding.weight": position})
    vision_weights.update(connector_native_weights(root, "coarse"))
    vision_folder = tmp_path / "vision"
    vision_folder.mkdir()
    image_run, image_arena, image, _ = build(
        vision_folder, (1024, 768, 12, 3072), vision_weights, (512, 16), "coarse",
    )
    image("pixels", np.uint16)[:] = bits(receipt_tile_pixels().reshape(-1, 3))
    start = perf_counter()
    assert image_run(image_arena, len(image_arena)) == 0
    vision_seconds = perf_counter() - start
    prefix = image("bridge__prefix", np.uint16).copy()
    taps = [image(f"bridge__deepstack_{i}", np.uint16).copy() for i in range(3)]
    del image, image_arena, vision_weights

    weights = released_weights(root)
    geometry = (1024, 16, 4, 2048)
    prefill = granite_docling_text_logits_circuit(
        rows, *geometry, visual_start=image_start, visual_rows=64, token_input=True,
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
    print(f"vision={vision_seconds:.3f}s prefill={prefill_seconds:.3f}s decode={decode_seconds:.3f}s "
          f"generated={len(generated)} stop={'eos' if generated[-1] == EOS else 'budget'}\n{answer}", flush=True)

    receipt = next(case for case in json.loads(
        (Path(__file__).parent / "fixtures/nano_vl_ocr/cases.json").read_text()
    ) if case["name"] == "receipt")["expected"]
    expected = [("DATE", receipt["date"]), *receipt["items"].items()]
    expected.extend((key.upper(), receipt[key]) for key in ("subtotal", "tax", "total"))
    assert generated[-1] == EOS
    assert receipt_cells(answer) == (receipt["merchant"], expected)
