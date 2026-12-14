"""Exercise exactly the projection subgraph used by the full ZAYA decoder."""

import numpy as np
import pytest

from tests.test_v8_intellect3_gguf import q4_k_blocks, q5_k_blocks, q6_k_blocks, q8_0_blocks
from version.v8.scripts.build_zaya_decoder_v8 import build_decoder
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.packed_draft_projection_v8 import packed_draft_ops
from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph


def compile_projection(directory, precision, packed, vocab, width):
    directory.mkdir(parents=True)
    graph = projection_graph(16, width, vocab)
    buffers = {"hidden": {"shape": [16, width]}}
    dtypes = {"hidden": "bf16"}

    def buffer(name, shape, dtype="bf16"):
        buffers[name] = {"shape": shape}
        dtypes[name] = dtype
        return name

    graph["block_types"]["block"]["body"]["ops"] = packed_draft_ops(
        16, width, vocab, precision, "external:hidden", "weight", "logits", buffer
    )
    graph["activation_buffers"] = buffers
    graph["activation_bindings"] = {name: name for name in buffers}
    config = dict(
        num_layers=1,
        embed_dim=width,
        intermediate_size=width,
        num_heads=1,
        num_kv_heads=1,
        head_dim=width,
        context_length=16,
        max_seq_len=16,
        vocab_size=vocab,
        activation_buffer_dtypes=dtypes,
    )
    run, arena, view, _ = compile_checked_weight_graph(
        directory, graph, {"weight": packed}, {"weight": ([vocab, width], precision)}, source_config=config
    )

    def project(hidden):
        view("hidden", np.uint16)[:] = hidden
        if run(arena, len(arena)):
            raise ValueError("draft projection failed")
        return view("logits_f32", np.float32).copy(), view("logits", np.uint16).copy()

    return project


@pytest.mark.parametrize(
    "precision,pack",
    [("Q4_K", q4_k_blocks), ("Q5_K", q5_k_blocks), ("Q6_K", q6_k_blocks), ("Q8_0", q8_0_blocks)],
    ids=["Q4_K", "Q5_K", "Q6_K", "Q8_0"],
)
def test_generated_draft(tmp_path, precision, pack):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(1415)
    packed, dense = pack(rng, 17 * (8 if precision == "Q8_0" else 1))
    graph, _, schema = build_decoder(24, layers=1, diffusion=True, draft_dtype=precision)
    assert schema["diffusion_output_layer.weight"][1] == precision
    assert schema["model.embed_tokens.weight"][1] == "BF16"
    assert (
        graph["block_types"]["block"]["body"]["ops"][-2]["kernel"]
        == f"linear_rows_{precision.lower()}_checked_f32"
    )
    project = compile_projection(tmp_path / "proj", precision, packed, 17, 256)
    x = torch.from_numpy(rng.standard_normal((16, 256))).bfloat16()
    wide, bits = project(x.view(torch.uint16).numpy())
    expected = x.float() @ torch.from_numpy(dense.reshape(17, 256)).float().T
    torch.testing.assert_close(torch.from_numpy(wide), expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(torch.from_numpy(bits).view(torch.bfloat16), torch.from_numpy(wide).bfloat16())
    with pytest.raises(ValueError):
        compile_projection(tmp_path / "short", precision, packed[:-1], 17, 256)
