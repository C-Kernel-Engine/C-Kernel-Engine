"""Structural long-output canary. This is deliberately a small static SVG subset."""

from defusedxml import ElementTree as ET
import re


def validate_svg(text):
    root = ET.fromstring(text, forbid_dtd=True)
    ns = "{http://www.w3.org/2000/svg}"
    if root.tag != ns + "svg":
        raise ValueError("missing SVG namespace")
    tags = {
        "svg",
        "rect",
        "line",
        "path",
        "circle",
        "text",
        "tspan",
        "g",
        "polygon",
        "polyline",
        "title",
        "desc",
        "ellipse",
        "defs",
        "linearGradient",
        "stop",
    }
    labels = []
    # Only check direct, untransformed text in a simple pixel viewport.
    # Nested coordinate systems require a real renderer.
    if "viewBox" not in root.attrib:
        for text_node in root.findall(ns + "text"):
            if "transform" in text_node.attrib:
                continue
            for axis, extent in (("x", "width"), ("y", "height")):
                pos = text_node.get(axis, "")
                limit = root.get(extent, "")
                if all(
                    re.fullmatch(r"-?[0-9]+(?:[.][0-9]+)?", v) for v in (pos, limit)
                ):
                    if not 0 <= float(pos) <= float(limit):
                        raise ValueError("text outside SVG viewport")
    for node in root.iter():
        if not node.tag.startswith(ns) or node.tag[len(ns) :] not in tags:
            raise ValueError(f"unsupported SVG element {node.tag}")
        for k, v in node.attrib.items():
            if k.lower().startswith("on") or k.lower().endswith("href") or k == "style":
                raise ValueError("active SVG attribute")
            if "url(" in v.lower() and not re.fullmatch(r"url\(#[\w-]+\)", v):
                raise ValueError("external reference")
            if k in ("width", "height", "r", "rx", "ry") and v.strip().startswith("-"):
                raise ValueError("negative extent")
        if (
            node.tag in {ns + "rect", ns + "circle", ns + "ellipse", ns + "path"}
            and node.find(ns + "text") is not None
        ):
            raise ValueError("text inside a shape")
        if node.tag == ns + "text":
            labels.append("".join(node.itertext()))
    contents = " ".join(labels).lower()
    if len(labels) < 4 or any(
        word not in contents for word in ("kernel", "compiler", "generated c")
    ):
        raise ValueError("missing pipeline labels")
    return dict(elements=sum(1 for _ in root.iter()), labels=labels)


def extract_svg(text, *, allow_preface=False):
    """Permit a single leading Markdown fence, preserving the raw response separately."""
    body = text.lstrip()
    for label in ("xml", "svg", ""):
        if body.startswith(f"```{label}\n"):
            body = body.split("\n", 1)[1]
            break
    if allow_preface:
        start = body.find("<svg")
        if start < 0 or "<" in body[:start]:
            raise ValueError("missing SVG or preceding markup")
        body = body[start:]
    svg, end, _ = body.partition("</svg>")
    if not end:
        raise ValueError("truncated SVG")
    return svg + end
