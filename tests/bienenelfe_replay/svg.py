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
        if node.tag == ns + "text":
            labels.append("".join(node.itertext()))
    contents = " ".join(labels).lower()
    if len(labels) < 4 or any(
        word not in contents for word in ("kernel", "compiler", "generated c")
    ):
        raise ValueError("missing pipeline labels")
    return dict(elements=sum(1 for _ in root.iter()), labels=labels)
