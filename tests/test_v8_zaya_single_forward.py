"""CPU single-forward replay. Only committed tokens enter the next prefix."""

import numpy as np
import pytest

from tests.test_v8_zaya_decoder import run_decoder
from tests.zaya_reference_inputs import rope_tables
from version.v8.scripts.build_zaya_decoder_v8 import build_decoder
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph
from version.v8.scripts.zaya_packed_weights_v8 import PackedDecoderWeights
from version.v8.scripts.zaya_single_forward_v8 import committed_history, stage_block
from version.v8.scripts.build_markov_mtp_v8 import compile_markov_mtp


def compile_step(directory, torch, prompt_length, geometry, weights, *, file_backed=False, history=None):
    rows = prompt_length + 23
    prefix = len(history[0]["prefix_key"]) if history else 0
    graph, config, schema = build_decoder(rows, diffusion=True, prefix_rows=prefix, **geometry)
    if geometry.get("packed"):
        weights = PackedDecoderWeights(graph, weights)
    directory.mkdir(parents=True)
    run, arena, view, _ = compile_checked_weight_graph(
        directory,
        graph,
        weights,
        schema,
        source_config=config,
        file_backed=file_backed,
    )
    # The sixteen masks share the anchor's prefix but have their own positions.
    cosine, sine = rope_tables(torch, prefix, prefix + prompt_length + 16, geometry["rotary_dim"])
    for layer in range(geometry["layers"]):
        for key in ("qk_history", "v_history"):
            view(f"layer_{layer}__{key}", np.uint16).fill(0)

        if history:
            for key, value in history[layer].items():
                view(f"layer_{layer}__{key}", np.uint16)[:] = value

    def retain(committed):
        return committed_history(view, geometry["layers"], prefix, prompt_length, committed)

    def forward(prompt, drafts, *, trace=None):
        if len(prompt) != prompt_length or len(drafts) != 7:
            raise ValueError("invalid single-forward input")
        stage_block(view, prompt, drafts, bits(cosine), bits(sine), geometry["vocab"], prefix)
        status = run(arena, len(arena))
        if status:
            raise RuntimeError(f"generated decoder failed with status {status}")
        if trace is not None and geometry.get("draft_dtype", "BF16") != "BF16":
            trace["wide"] = torch.from_numpy(view("draft_logits_f32", np.float32).copy())
        return tuple(
            torch.from_numpy(view(key, np.uint16).copy()).view(torch.bfloat16)
            for key in ("readout_logits", "draft_logits", "canvas_norm", "readout_input")
        )

    return forward, retain


def bits(tensor):
    import torch

    return tensor.view(torch.uint16).numpy()


def compile_mtp(directory, torch, w1, w2_transposed):
    run = compile_markov_mtp(directory, bits(w1), bits(w2_transposed))

    def step(target, canvas, drafts):
        committed, proposals, scores = run(bits(target), bits(canvas), drafts)
        return committed, proposals, torch.from_numpy(np.concatenate(scores)).view(torch.bfloat16)

    return step


def contiguous_canvas(directory, torch, prompt, geometry, weights):
    """Separate pass without any candidate rows, using ordinary temporal history."""
    rows = len(prompt) + 16
    graph, config, schema = build_decoder(rows, **geometry)
    directory.mkdir()
    run, arena, view, _ = compile_checked_weight_graph(directory, graph, weights, schema, source_config=config)
    view("prompt_ids", np.int32)[:] = prompt + [4] * 16
    cos, sin = rope_tables(torch, 0, rows, geometry["rotary_dim"])
    view("cosine", np.uint16)[:] = bits(cos)
    view("sine", np.uint16)[:] = bits(sin)
    for i in range(rows):
        end = i + 1 if i < len(prompt) else rows
        view("ranges", np.int32)[i] = [0, end, end, end]
    assert run(arena, len(arena)) == 0
    hidden = torch.from_numpy(view("readout_input", np.uint16)[-16:].copy()).view(torch.bfloat16)
    return hidden


def test_generated_single_forward(tmp_path):
    torch = pytest.importorskip("torch")
    g = dict(
        layers=2,
        vocab=23,
        width=17,
        heads=4,
        kv_heads=2,
        head_dim=8,
        rotary_dim=4,
        router_width=7,
        experts=3,
        expert_inner=9,
    )
    _, _, schema = build_decoder(26, diffusion=True, **g)
    rng = torch.Generator().manual_seed(877)
    weights = {}
    for key, (shape, dtype) in schema.items():
        value = torch.randn(shape, generator=rng) * 0.25
        if key.endswith("_scale"):
            value += 1
        weights[key] = value.bfloat16().view(torch.uint16).numpy() if dtype == "BF16" else value.numpy()
    prompt, drafts = [3, 8, 11], [7, 0, 1, 2, 3, 5, 6]
    forward, retain = compile_step(tmp_path / "joint", torch, len(prompt), g, weights)
    target, canvas, hidden, raw = forward(prompt, drafts)
    changed, alternate, _, _ = forward(prompt, [12] * 7)
    assert torch.equal(canvas, alternate)
    assert torch.equal(target[0], changed[0]) and not torch.equal(target[1:], changed[1:])
    regular = {k: v for k, v in weights.items() if k != "diffusion_output_layer.weight"}
    assert torch.equal(raw[-16:], contiguous_canvas(tmp_path / "separate", torch, prompt, g, regular))
    with pytest.raises(ValueError):
        forward(prompt, [-1] * 7)
    w1, w2 = [torch.randn(23, 8, generator=rng).bfloat16() for _ in range(2)]
    mtp = compile_mtp(tmp_path / "mtp", torch, w1, w2)
    invalid = target.clone()
    invalid[0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        mtp(invalid, canvas, drafts)
    assert mtp(torch.zeros_like(target), canvas, [0] * 7)[0] == [0] * 8
    assert mtp(target, canvas, [])[0] == [target[0].argmax().item()]
    for i in (0, 3, 7):
        expected, _ = run_decoder(tmp_path / str(i), torch, prompt + drafts[:i], g, regular)
        assert torch.equal(target[i].float(), expected[0])
    # Build a real greedy prefix one token at a time. At each length, force
    # two different rejected suffixes through the decoder and verifier.
    greedy = []
    for count in range(7):
        probe, _, _, _ = forward(prompt, greedy + [0] * (7 - count))
        correction = probe[count].argmax().item()
        committed = greedy + [correction]
        cache = None
        for shift in (1, 2):
            candidates = greedy + [(correction + shift) % g["vocab"]] * (7 - count)
            verified, masked, _, _ = forward(prompt, candidates)
            actual, _, _ = mtp(verified, masked, candidates)
            assert actual == committed
            assert torch.equal(verified[: count + 1], probe[: count + 1])
            retained = retain(actual)
            if cache is not None:
                # Identical next anchor and every byte of continuation state.
                for left, right in zip(cache, retained, strict=True):
                    for name in left:
                        np.testing.assert_array_equal(left[name], right[name])
            cache = retained
        continuation, _ = compile_step(tmp_path / f"cached-{count}", torch, 1, g, weights, history=cache)
        cached, _, _, _ = continuation([correction], [5] * 7)
        expected, _ = run_decoder(tmp_path / f"full-{count}", torch, prompt + committed, g, regular)
        assert torch.equal(cached[0].float(), expected[0])
        greedy = committed
    from version.v8.scripts.zaya_resident_v8 import ResidentDecoder

    rope = tuple(map(bits, rope_tables(torch, 0, 31, g["rotary_dim"])))
    engine = ResidentDecoder(tmp_path / "resident", g, 15, weights, bits(w1), bits(w2), rope)
    expected, _ = run_decoder(tmp_path / "long", torch, prompt + greedy, g, regular)
    for _ in range(2):
        assert [i for ids, _, _ in engine.blocks(prompt, 7) for i in ids] == greedy
        ids, rows, _ = next(engine.blocks(prompt + greedy, 1))
        assert ids == [expected[0].argmax().item()]
        assert torch.equal(torch.from_numpy(rows[0]).view(torch.bfloat16).float(), expected[0])
    assert not list(engine.blocks(prompt, 1, lambda: True))
    with pytest.raises(ValueError, match="fit context"):
        next(engine.blocks(prompt, 13))
    projection = torch.from_numpy(weights["diffusion_output_layer.weight"]).view(torch.bfloat16)
    assert torch.equal(canvas, (hidden.double() @ projection.double().T).bfloat16())
    for count in range(8):
        tokens = target.argmax(-1).tolist()
        candidates = tokens[:7]
        if count < 7:
            candidates[count] = (tokens[count] + 1) % 23
        committed, proposed, scores = mtp(target, canvas, candidates)
        assert committed == tokens[: count + 1]
        prev = committed[-1]
        for i in range(7):
            oracle = (canvas[count + 1 + i].double() + w1[prev].double() @ w2.double().T).bfloat16()
            assert torch.equal(scores[i], oracle)
            prev = oracle.argmax().item()
            assert proposed[i] == prev


def test_packed_routes_do_not_mix_prefix_candidates_and_masks():
    graph, _, _ = build_decoder(29, layers=1, packed=True, reference_arithmetic=True, diffusion=True)
    ops = graph["block_types"]["block"]["body"]["ops"]
    routing = [
        op["params"]["call_constants"] for op in ops if op["kernel"] == "routed_swiglu_packed_bf16_checked"
    ]
    assert [op["rows"] for op in routing] == [6, 7, 16]
    assert routing[1]["single_row_pairs"] == routing[1]["multi_row_pairs"] == 256
    assert routing[0]["multi_row_pairs"] == 512
    PackedDecoderWeights(graph, {})
    with pytest.raises(ValueError):
        build_decoder(23, layers=1, diffusion=True)


def test_cache_boundaries():
    rows = np.arange(40, dtype=np.uint16)
    for accepted in range(8):
        keep = 1 + accepted
        state = committed_history(lambda *_: rows, 1, 5, 1, [0] * keep)[0]
        np.testing.assert_array_equal(state["prefix_key"], rows[: 5 + keep])
        np.testing.assert_array_equal(state["prefix_value"], rows[: 5 + keep])
        np.testing.assert_array_equal(state["qk_history"], rows[keep : keep + 2])
        np.testing.assert_array_equal(state["v_history"], rows[keep : keep + 1])


def test_short_markov_chain(tmp_path):
    torch = pytest.importorskip("torch")
    w = torch.eye(4).bfloat16()
    run = compile_markov_mtp(tmp_path / "two", bits(w), bits(w), steps=2)
    target = bits(w[:3])
    canvas = np.zeros((6, 4), dtype=np.uint16)
    assert run(target, canvas, [0, 1])[:2] == ([0, 1, 2], [2, 2])
    assert run(target, canvas, [0, 2])[:2] == ([0, 1], [1, 1])
    with pytest.raises(ValueError):
        run(target, canvas[:1], [])
    with pytest.raises(ValueError):
        run(target, canvas, [0, 4])


@pytest.mark.parametrize(
    "reference_ids,eos,stop,compared,unchecked",
    [
        ([1, 2], 7, "reference_exhausted", 2, 2),
        ([1], 7, "reference_exhausted", 1, 3),
        ([1, 2, 5, 4], 7, "token_mismatch", 4, 0),
        ([1, 2, 3], 3, "eos", 3, 0),
        ([1, 2, 3, 4, 5], 7, "pass_limit", 4, 0),
        ([1, 2, 3, 4], 7, "logit_mismatch", 4, 0),
    ],
)
def test_replay_coverage(tmp_path, monkeypatch, capsys, reference_ids, eos, stop, compared, unchecked):
    """Exercise CLI status and JSON with deterministic blocks and a short oracle."""
    import json
    import sys

    torch = pytest.importorskip("torch")
    from tests import replay_zaya_single_forward as replay

    config = dict(
        eos_token_id=eos,
        single_forward=dict(block_size=16, draft_head_type="dspark_markov", markov_rank=256, mask_token_id=4),
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    logits = np.eye(8, dtype=np.float32)[reference_ids]
    if stop == "logit_mismatch":
        logits[2, 0] = 0.25  # Argmax still matches.
    fixture = tmp_path / "reference.npz"
    np.savez(fixture, prompt_ids=np.array([[6]]), expected_ids=reference_ids, logits=logits)
    output = tmp_path / "run"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "replay",
            "--checkpoint",
            str(tmp_path),
            "--reference",
            str(fixture),
            "--output",
            str(output),
            "--checkpoint-revision",
            "fixture",
        ],
    )
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(replay, "decoder_geometry", lambda config: {"vocab": 8})
    monkeypatch.setattr(replay, "build_decoder", lambda *a, **kw: (None, None, {}))
    monkeypatch.setattr(replay, "load_weights", lambda *a: {})

    def zeros(*shape):
        return torch.zeros(*shape, dtype=torch.bfloat16)

    monkeypatch.setattr(
        replay,
        "load_file",
        lambda path: {
            "diffusion_output_layer.weight": zeros(8, 2),
            "diffusion_markov_head.w1": zeros(8, 256),
            "diffusion_markov_head.w2": zeros(256, 8),
        },
    )
    retained = []

    def compile_block(directory, *a, **kw):
        directory.mkdir(parents=True)
        target = torch.eye(8, dtype=torch.bfloat16)[[1] if not retained else [2, 3, 4]]
        return (lambda *args, **kwargs: (target, zeros(16, 8), zeros(16, 2), None)), retained.append

    monkeypatch.setattr(replay, "compile_step", compile_block)

    def verify(target, canvas, drafts):
        return target.argmax(1).tolist(), [2, 3, 5, 0, 0, 0, 0], zeros(7, 8)

    monkeypatch.setattr(replay, "compile_mtp", lambda *a: verify)
    failed = stop not in ("eos", "pass_limit")
    assert replay.main() == int(failed)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["stop_reason"] == stop
    assert summary["parity_status"] == ("fail" if failed else "pass")
    assert summary["compared_tokens"] == compared
    assert summary["unchecked_tokens"] == unchecked
    assert summary["generated_tokens"] == compared + unchecked
    assert summary["attempted_drafts"] == 7 and summary["accepted_drafts"] == 2
    assert summary["bootstrap_tokens"] == 1 and summary["bonus_tokens"] == 0
    assert summary["correction_tokens"] == int(stop != "eos")
    assert retained == [[1], [2, 3] if stop == "eos" else [2, 3, 4]]
    assert summary["checkpoint_revision"] == "fixture"
    assert summary["cpu_profile"] == "portable_experimental"
    assert summary["total_seconds"] >= sum(
        summary[name + "_seconds"]
        for name in ("build", "forward", "proposal_verification", "state_retention", "oracle")
    )
    if failed:
        assert stop in capsys.readouterr().err


def test_shared_arena_rejects_weight_relocation():
    from version.v8.scripts.compile_checked_bundle_v8 import SharedWeightArena

    shared = SharedWeightArena()
    def plan(offset):
        return {"memory": {"arena": {"total_size": 128}, "weights": {
            "entries": [{"name": "w", "abs_offset": offset}]
        }}}
    try:
        first = shared.bind(plan(0), {"w": ([4], "BF16")})
        second = shared.bind(plan(0), {"w": ([4], "BF16")})
        first[0] = 31
        assert second[0] == 31
        with pytest.raises(ValueError, match="layouts differ"):
            shared.bind(plan(64), {"w": ([4], "BF16")})
        with pytest.raises(ValueError, match="layouts differ"):
            shared.bind(plan(0), {"w": ([2], "F32")})
    finally:
        shared.backing.close()
