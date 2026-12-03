"""Host input preparation for the Granite Docling V2 500M page circuit."""

from itertools import groupby


TILE = 512
IMAGE_ID = 100337
EOS = 100257


def page_grid(width, height):
    """Return the released processor's (rows, columns) for an RGB page."""
    if any(type(n) is not int or n < 1 for n in (width, height)):
        raise ValueError("invalid Docling page dimensions")

    def choose(budget):
        grids = [(x, y) for x in range(1, 17) for y in range(1, 17) if x * y <= budget]
        delta = float("inf")
        cols = rows = 1
        for x, y in sorted(grids, key=lambda grid: grid[0] * grid[1]):
            error = abs(width / height - x / y)
            if error < delta or (error == delta and 2 * width * height > TILE * TILE * x * y):
                cols, rows, delta = x, y, error
        return rows, cols

    rows, cols = choose(32)
    if 1.2 < width / height <= 2.5 and cols * TILE / width < 0.75:
        return choose(54)
    return rows, cols


def prepare_page(path, *, max_pixels=32_000_000):
    """Decode an admitted page, then emit normalized HWC tiles in prompt order."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as source:
        if source.format not in {"PNG", "JPEG"} or getattr(source, "n_frames", 1) != 1:
            raise ValueError("Docling expects one PNG or JPEG page")
        if source.width * source.height > max_pixels:
            raise ValueError("Docling page exceeds the decoded pixel limit")
        rows, cols = page_grid(source.width, source.height)
        image = source.convert("RGB")
    canvas = image.resize((cols * TILE, rows * TILE), Image.Resampling.BICUBIC)
    mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
    std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

    def normalize(tile):
        return (np.asarray(tile, dtype=np.float32) * np.float32(1 / 255) - mean) / std

    tiles = [normalize(canvas.crop((x * TILE, y * TILE, (x + 1) * TILE, (y + 1) * TILE)))
             for y in range(rows) for x in range(cols)]
    if len(tiles) > 1:
        tiles.append(normalize(image.resize((TILE, TILE), Image.Resampling.BICUBIC)))
    return (rows, cols), tiles


def page_prompt(tokenizer, grid, *, route="coarse"):
    """Pack the publisher's DocLang prompt; validate the exact extent per tile."""
    rows, cols = grid
    if (any(type(n) is not int or not 1 <= n <= 16 for n in grid)
            or rows * cols > 54 or route not in {"coarse", "fine"}):
        raise ValueError("unsupported Docling prompt geometry")
    extent = 64 if route == "coarse" else 256
    tokens = "<image>" * extent
    marker = "<fake_token_around_image>"
    image = "".join("".join(f"{marker}<row_{r + 1}_col_{c + 1}>{tokens}"
                           for c in range(cols)) + "\n" for r in range(rows))
    if rows * cols > 1:
        image += f"\n{marker}<global-img>{tokens}{marker}"
    prompt = ("<|start_of_role|>user<|end_of_role|>" + image
              + "<doclang><|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>")
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    spans = tuple(_image_groups(ids))
    expected_tiles = rows * cols + int(rows * cols > 1)
    if len(spans) != expected_tiles or any(count != extent for _, count in spans):
        raise ValueError("Docling tokenizer did not preserve one image span per tile")
    return ids, spans


def _image_groups(ids):
    for visual, indices in groupby(range(len(ids)), key=lambda i: ids[i] == IMAGE_ID):
        if visual:
            first = next(indices)
            yield first, 1 + sum(1 for _ in indices)
