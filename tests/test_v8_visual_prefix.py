"""Composition validation is independent of a particular decoder family."""

import pytest

from version.v8.scripts.visual_prefix_v8 import bind_ports, position_args


def fixture():
    link = dict(
        schema="cke.visual_prefix.v1",
        encoder="encoder",
        decoder="decoder",
        entry="run",
        image="rgb",
        embeddings="features",
        consumer="ck_session_v8_generate_visual",
        width="hidden_size",
        positions="grid_2d",
        require_template_marker=True,
        boundary=dict(placeholder="<image>", placeholder_id=4, end="</image>", end_id=5),
    )
    cfg = dict(
        model_type="decoder",
        hidden_size=8,
        vocab_size=12,
        max_position_embeddings=64,
        chat_contract={"template_markers": ["<image>"]},
    )
    spec = dict(
        properties=dict(format="rgb8", width=8, height=4, grid_x=4, grid_y=2),
        entries={"run": "encode"},
        entry_parameters=[{"c_type": "uint8_t *"}, {"c_type": "size_t"}],
        entry_writes={"encode": ["out"]},
        ports={
            "rgb": dict(buffer="in", shape=[32, 3], dtype="fp32", elements=96, bytes=384),
            "features": dict(buffer="out", shape=[8, 8], dtype="fp32", elements=64, bytes=256),
        },
    )
    return link, cfg, spec


def test_named_ports_and_grid_policy():
    link, cfg, spec = fixture()
    entry, image, features = bind_ports(link, cfg, spec)
    assert (entry, image["buffer"], features["buffer"]) == ("encode", "in", "out")
    assert position_args(link, spec["properties"], 8, 3) == dict(grid_x=4, grid_y=2, text_position=7)
    link["positions"] = "sequential"
    assert position_args(link, spec["properties"], 8, 3) == dict(grid_x=0, grid_y=0, text_position=11)


@pytest.mark.parametrize(
    "change",
    [
        lambda l, c, s: l.update(entry="missing"),
        lambda l, c, s: s.update(entry_parameters=[{"c_type":"int"}]),
        lambda l, c, s: l.update(embeddings="rgb"),
        lambda l, c, s: l.update(positions="unknown"),
        lambda l, c, s: l["boundary"].update(end_id=4),
        lambda l, c, s: c.update(model_type="wrong"),
        lambda l, c, s: c.update(hidden_size=4),
        lambda l, c, s: c.update(max_position_embeddings=8),
        lambda l, c, s: c.update(vocab_size=5),
        lambda l, c, s: s["ports"]["features"].update(dtype="bf16"),
        lambda l, c, s: s["ports"]["features"].update(bytes=128),
        lambda l, c, s: s["properties"].update(grid_x=3),
        lambda l, c, s: s["entry_writes"].update(encode=["in"]),
    ],
)
def test_reject_incompatible_links(change):
    args = fixture()
    change(*args)
    with pytest.raises(ValueError):
        bind_ports(*args)
