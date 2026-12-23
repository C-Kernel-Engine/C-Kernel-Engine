"""Independent scan oracle, branch isolation and prefix versus cached MTP."""

import numpy as np
import pytest

from tests.lightning_decode import Decoder, compile_draft
from tests.test_v8_lightning_mtp import geometry
from version.v8.scripts.lightning_mtp_v8 import build_mtp, build_target
from version.v8.scripts.speculative_policy_v8 import AcceptancePolicy, acceptance_graph

pytestmark = pytest.mark.filterwarnings("error:BRING-UP REDUCTION GAP:RuntimeWarning")


def hybrid():
    return dict(
        geometry(),
        layers_block_type=["mamba", "moe", "attention"],
        num_hidden_layers=3,
        mamba_num_heads=4,
        mamba_head_dim=16,
        n_groups=2,
        ssm_state_size=8,
        conv_kernel=4,
        use_conv_bias=True,
        mamba_proj_bias=False,
        mamba_hidden_act="silu",
        time_step_min=0.001,
    )


def random_weights(schema):
    rng = np.random.default_rng(77)
    weights = {}
    for name, (shape, dtype) in schema.items():
        data = rng.normal(0, 0.09, shape).astype(np.float32)
        if "norm" in name:
            data += 1
        if name.endswith("mixer.params"):
            data[-64:] += 1
            data[-72:-68] = -np.exp(data[-72:-68])
        weights[name] = (data.view(np.uint32) >> 16).astype(np.uint16) if dtype == "BF16" else data
    return weights


def test_oracle_rejects_nonwinning_logit_and_hidden_drift():
    from tests.bench_lightning_decode import check_target

    class Target:
        def reset(self):
            pass

        def step(self, token):
            return 1, np.array([0.5])

        def view(self, name):
            if name == "l0__out":
                return np.array([[0.75]])
            assert name == "draft_logits"
            return np.array([[0.0, 2.0, 1.0]])

    target = Target()
    args = (target, [1], [[0.5]], np.array([[0.0, 2.0, 1.0]]))
    trace = {}
    check_target(*args, residuals={"l0__out": np.array([[0.5]])}, trace=trace)
    assert trace == {"l0__out": 0.25}
    for invalid in (np.array([[np.nan]]), np.array([[1, 2]])):
        with pytest.raises(ValueError, match="l0__out"):
            check_target(*args, residuals={"l0__out": invalid}, trace={})
    with pytest.raises(ValueError, match="target logits differs at row 0, column 0"):
        check_target(target, [1], [[0.5]], np.array([[0.01, 2.0, 1.0]]))
    for bad in (0.6, np.inf, np.nan):
        with pytest.raises(ValueError, match="target hidden"):
            check_target(target, [1], [[bad]], np.array([[0.0, 2.0, 1.0]]))


def test_recurrent_prefix_without_kv_position(tmp_path):
    c = dict(hybrid(), layers_block_type=["mamba", "moe"], num_hidden_layers=2)
    graph, _, schema = build_target(c, 3)
    assert [p["name"] for p in graph["native_entry"]["params"]] == ["arena", "arena_bytes"]
    model = Decoder(tmp_path / "prefix", c, 3, weights=random_weights(schema), verifier=True)
    truth, first = model.step(1)
    bonus, second = model.step(truth)
    model.reset()
    actual, hidden, extra = model.verify_pair(1, truth)
    assert actual == truth and extra[0] == bonus
    np.testing.assert_array_equal(hidden, first)
    np.testing.assert_array_equal(extra[1], second)
    assert model.position == 2


def test_generated_target(tmp_path):
    torch = pytest.importorskip("torch")
    c = hybrid()
    weights = random_weights(build_target(c, 5)[2])
    model = Decoder(
        tmp_path / "target",
        c,
        5,
        loader=lambda name: np.array_split(weights[name], 2) if len(weights[name]) > 1 else [weights[name]],
    )
    params = torch.from_numpy(weights["backbone.layers.0.mixer.params"])
    filt, bias, dt_bias, a, d, norm = params.split([384, 96, 4, 4, 4, 64])
    hist = torch.zeros(96, 4)
    state = torch.zeros(4, 16, 8)
    for token in [1, 5, 6]:
        model.step(token)
        gate, xbc, t = torch.from_numpy(model.view("l0__in_proj")[0]).split([64, 96, 4])
        hist = torch.cat([hist[:, 1:], xbc[:, None]], dim=1)
        x, b, z = torch.nn.functional.silu((hist * filt.view(96, 4)).sum(1) + bias).split([64, 16, 16])
        x = x.view(4, 16)
        b, z = (r.view(2, 8).repeat_interleave(2, 0) for r in (b, z))
        dt = torch.nn.functional.softplus(t + dt_bias).clamp_min(0.001)
        state = state * torch.exp(dt * a)[:, None, None] + dt[:, None, None] * x[:, :, None] * b[:, None, :]
        y = (state * z[:, None, :]).sum(-1) + d[:, None] * x
        y = (y.flatten() * torch.nn.functional.silu(gate)).view(2, 32)
        y = y * torch.rsqrt(y.square().mean(1, keepdim=True) + 1e-5)
        np.testing.assert_allclose(model.view("l0__scan")[0], y.flatten() * norm, atol=2e-6, rtol=1e-5)
        np.testing.assert_allclose(
            model.view("l0__mamba_state"), torch.cat([hist.flatten(), state.flatten()]), atol=1e-7
        )
    saved = model.view("l0__mamba_state").copy()
    with model.transaction() as commit:
        model.step(10)
        model.step(11)
        with pytest.raises(RuntimeError), model.transaction():
            pass
    assert model.position == 3
    np.testing.assert_array_equal(model.view("l0__mamba_state"), saved)
    with pytest.raises(RuntimeError):
        commit()
    with pytest.raises(RuntimeError, match="generated decode failed"), model.transaction():
        model.view("l0__mamba_state")[0] = np.nan
        model.step(7)
    assert model.position == 3 and not model.failed
    np.testing.assert_array_equal(model.view("l0__mamba_state"), saved)
    with pytest.raises(ValueError), model.transaction() as commit:
        model.step(12)
        commit()
        model.step(-1)
    assert model.position == 3
    with model.transaction() as commit:
        model.step(7)
        commit()
    assert model.position == 4
    model.step(9)
    expected = model.view("draft_logits").copy()
    with pytest.raises(RuntimeError):
        model.step(10)
    model.reset()
    for token in [1, 5, 6, 7, 9]:
        model.step(token)
    np.testing.assert_array_equal(model.view("draft_logits"), expected)


def test_cached_draft(tmp_path):
    c = geometry()
    weights = random_weights(build_mtp(c, 3)[2])
    draft = Decoder(tmp_path / "draft", c, 3, draft=True, weights=weights)
    # Each small square disappears if added sequentially to 1.0 in FP32.
    probe = np.full(64, 2.0**-13, dtype=np.float32)
    probe[0] = 1.0
    draft.step(1, probe)
    mean = np.float32(np.mean(probe * probe, dtype=np.float64))
    scale = np.float32(1) / np.sqrt(mean + np.float32(c["layer_norm_epsilon"]))
    expected_norm = probe * scale * weights["mtp.layers.0.hnorm.weight"]
    np.testing.assert_array_equal(draft.view("hnorm")[0], expected_norm)
    draft.reset()
    hidden = np.random.default_rng(42).normal(size=(3, 64)).astype(np.float32)
    folder = tmp_path / "prefix"
    folder.mkdir()
    run, view = compile_draft(folder, c, 3, weights)
    ids = [1, 7, 3]
    proposal = run(ids, hidden)
    with pytest.raises(ValueError):
        draft.step(0, hidden[:1])
    for i, token in enumerate(ids):
        with draft.transaction():
            draft.step(11, hidden[i])
        actual, row = draft.step(token, hidden[i])
        np.testing.assert_allclose(row, view("draft_hidden")[i], atol=1e-5)
        np.testing.assert_allclose(draft.view("draft_logits")[0], view("draft_logits")[i], atol=1e-5)
    assert actual == proposal
    from tests.bench_lightning_decode import check_draft
    from tests.replay_lightning_mtp import reference
    import torch

    expected = {k: v.numpy() for k, v in reference(c, weights, ids, torch.from_numpy(hidden)).items()}
    assert check_draft(draft, ids, hidden, expected)["matched"] == 3
    expected["indices"][2, 0] = -1
    with pytest.raises(ValueError, match="expert selection differs at row 2"):
        check_draft(draft, ids, hidden, expected)
    draft.reset()
    for i in range(2):
        draft.sync(ids[i], hidden[i])
    actual, row = draft.step(ids[2], hidden[2])
    assert actual == proposal
    np.testing.assert_allclose(draft.view("draft_logits")[0], view("draft_logits")[2], atol=1e-5)


@pytest.mark.parametrize("loader", [lambda name: [], lambda name: [np.zeros(2)]])
def test_bad_stream(tmp_path, loader):
    with pytest.raises(ValueError, match="streamed weight"):
        Decoder(tmp_path / "broken", hybrid(), 2, loader=loader)


@pytest.mark.parametrize("change", [{"time_step_min": float("nan")}, {"n_groups": 3}, {"conv_kernel": 65}])
def test_unsupported_scan(change):
    with pytest.raises(ValueError, match="Mamba"):
        build_target(dict(hybrid(), **change), 2)


def test_verification_frontier(tmp_path):
    c = hybrid()
    weights = random_weights(build_target(c, 6)[2])
    model = Decoder(tmp_path / "model", c, 6, verifier=True, loader=lambda name: [weights[name]])
    from tests.bench_lightning_decode import check_pairs

    first, h = model.step(1)
    ids = [1, (first + 1) % c["vocab_size"]]
    states, scores = [h], [model.view("draft_logits")[0].copy()]
    for i in (1, 2):
        token, h = model.step(ids[i])
        states.append(h)
        scores.append(model.view("draft_logits")[0].copy())
        if i == 1:
            ids.append(token)
    result = check_pairs(model, ids, states, scores)
    assert result["accepted"] == result["rejected"] == 1
    model.reset()
    model.step(1)
    # Fail at attention, after the verifier has already run Mamba and MoE.
    # A failed private branch must leave the live recurrent state untouched.
    state = model.view("l0__mamba_state").copy()
    cache = model.view("l2__cache_k")
    value = cache[0, 0, 0]
    cache[0, 0, 0] = np.nan
    with pytest.raises(RuntimeError, match="generated verifier failed"):
        model.verify_pair(3, 9)
    assert model.position == 1
    np.testing.assert_array_equal(model.view("l0__mamba_state"), state)
    cache[0, 0, 0] = value
    truth, row1 = model.step(3)
    bonus, row2 = model.step(truth)
    next_id, row3 = model.step(7)
    for accept in [True, False, True]:
        model.reset()
        model.step(1)
        candidate = truth if accept else (truth + 1) % 128
        actual, hidden, extra = model.verify_pair(3, candidate)
        pair_view = model._pair[2]
        # Independent causal grouped-query attention over both verifier rows.
        q = pair_view("l2__q").reshape(2, 4, 16).astype(np.float64)
        k, v = (
            np.repeat(pair_view("l2__cache_" + kind), 2, axis=0).astype(np.float64) for kind in ("k", "v")
        )
        for r in range(2):
            scores = (q[r, :, None, :] * k[:, : 2 + r]).sum(-1) / 4
            prob = np.exp(scores - scores.max(axis=1, keepdims=True))
            prob /= prob.sum(axis=1, keepdims=True)
            expected = (prob[:, :, None] * v[:, : 2 + r]).sum(1)
            np.testing.assert_allclose(pair_view("l2__context")[r], expected.flatten(), atol=1e-6)
        assert actual == truth
        np.testing.assert_array_equal(hidden, row1)
        assert model.position == 2 + int(accept)
        if accept:
            assert extra[0] == bonus
            np.testing.assert_array_equal(extra[1], row2)
        else:
            assert extra is None
            assert model.step(truth)[0] == bonus
        observed, hidden = model.step(7)
        assert observed == next_id
        np.testing.assert_array_equal(hidden, row3)
    with model.transaction():
        model.verify_pair(3, truth)
    assert model.position == 4
    model.step(7)
    with pytest.raises(RuntimeError):
        model.verify_pair(3, truth)


def test_greedy_stop_boundaries():
    from tests.bench_lightning_decode import generate

    class Counter:
        def reset(self):
            self.position = 0

        def step(self, token, hidden=None):
            if hidden is not None:
                assert hidden == self.position
            self.position += 1
            return token + 1, self.position - 1

        sync = step

        def verify_pair(self, anchor, proposal):
            truth, row = self.step(anchor)
            return truth, row, self.step(proposal) if truth == proposal else None

    for boundary in range(3, 11):
        seen = []
        stopped = generate(
            Counter(),
            Counter(),
            [1, 2],
            8,
            999,
            stop=lambda t, seen=seen, boundary=boundary: seen.append(t) or t == boundary,
        )
        assert stopped["tokens"] == seen == list(range(3, boundary + 1))
        for mode in [None, Counter()]:
            result = generate(Counter(), mode, [1, 2], 8, boundary)
            assert result["tokens"] == seen
            limited = generate(Counter(), mode, [1, 2], len(seen), 999)
            assert limited["tokens"] == seen


def test_horizon_resume(tmp_path):
    from types import SimpleNamespace

    from tests.bench_lightning_horizon import run
    from version.v8.scripts.strict_json_v8 import load_unique_json

    c = dict(hybrid(), eos_token_id=127)
    capacity = 192
    target = Decoder(
        tmp_path / "target",
        c,
        capacity,
        verifier=True,
        weights=random_weights(build_target(c, capacity)[2]),
    )
    draft = Decoder(
        tmp_path / "draft",
        c,
        capacity,
        draft=True,
        weights=random_weights(build_mtp(c, 1, capacity=capacity)[2]),
    )

    class Tokenizer:
        def encode(self, text, add_special_tokens):
            return SimpleNamespace(ids=[len(w) % 126 for w in text.split()])

        def token_to_id(self, token):
            return 126

        def decode(self, ids, **kwargs):
            return str(ids)

    for name in ["config.json", "model.safetensors.index.json", "tokenizer.json"]:
        (tmp_path / name).write_text("{}")
    (tmp_path / "chat_template.jinja").write_text("{{messages[1].content}}")
    args = SimpleNamespace(
        tasks=["summary", "documentation"],
        budgets=[128, 192],
        fill=True,
        tokens=16,
        adaptive=True,
    )
    run(args, tmp_path, tmp_path, c, Tokenizer(), target, draft)
    path = tmp_path / "192-documentation.json"
    expected = load_unique_json(path)
    assert 160 < expected["prompt_tokens"] <= 176
    assert len(expected["prompt_sha256"]) == 64
    assert expected["source_segments"][0]["offset"] == expected["prefix_tokens"]
    path.unlink()
    target.reset()
    draft.reset()
    run(args, tmp_path, tmp_path, c, Tokenizer(), target, draft)
    result = load_unique_json(path)
    assert result["adaptive"]["cutoff_after"] == 8
    assert result["adaptive"]["proposed"] < result["proposed"]
    assert result["adaptive"]["seconds"] > 0
    args.adaptive = False
    with pytest.raises(ValueError, match="identity mismatch"):
        run(args, tmp_path, tmp_path, c, Tokenizer(), target, draft)
    assert expected["output_ids"] == result["output_ids"]
    assert expected["proposal_and_truth"] == result["proposal_and_truth"]


def test_task_checks():
    from tests.lightning_tasks import check

    call = (
        "<tool_call><function=read_guide><parameter=section>quantization</parameter></function></tool_call>"
    )
    assert check("tool", call)
    assert not check("tool", call + call)
    assert not check("tool", call.replace("quantization", "../etc/passwd"))
    svg = '<svg viewBox="0 0 320 100"><rect/><rect/><line/><text>BF16</text><text>FP32</text></svg>'
    assert check("svg", svg)
    assert not check("svg", svg.replace("<line/>", "<script/>"))
    assert not check("kernel", '#include "file.h"')


@pytest.mark.parametrize("capacity", [16384, 32768, 65536, 131072, 262144])
def test_long_cache_keeps_transient_rows_bounded(capacity):
    for pair in (False, True):
        graph, cfg, _ = build_target(hybrid(), capacity, verify=pair)
        assert cfg["prefill_chunk_length"] == 1 + int(pair)
        assert graph["activation_buffers"]["l2__cache_k"]["shape"] == [2, capacity, 16]


@pytest.mark.parametrize("hits", ["00011111", "11111000", "111111000", "00111111"])
def test_adaptive_boundary(hits, tmp_path):
    from tests.bench_lightning_decode import continue_decode

    class Target:
        def step(self, token):
            return token + 1, token

        def verify_pair(self, anchor, proposal):
            truth, row = self.step(anchor)
            return truth, row, self.step(truth) if truth == proposal else None

    class Draft:
        count = 0

        def step(self, anchor, hidden):
            assert hidden == anchor - 1
            self.count += 1
            return anchor + int(self.count > len(hits) or hits[self.count - 1] == "1"), None

        def sync(self, token, hidden):
            assert token == hidden + 1
            assert self.count < len(hits) or hits == "00111111"

    seen = []
    draft = Draft()
    result = continue_decode(Target(), draft, 1, 0, 32, 24, stop=seen.append, policy=AcceptancePolicy(tmp_path, 8, 6))
    assert result["tokens"] == seen == list(range(1, 25))
    if hits == "00111111":
        assert result["cutoff_after"] is None and draft.count > 8
    else:
        assert result["cutoff_after"] == draft.count == len(hits)


def test_checked_acceptance_policy(tmp_path):
    from itertools import product

    for window, minimum in [(0, 0), (True, 1), (8, -1), (8, 9), (8, 1.2), (65537, 1)]:
        with pytest.raises(ValueError):
            acceptance_graph(window, minimum)
    policy = AcceptancePolicy(tmp_path, 8, 6)
    for length in range(10):
        for bits in product((0, 1), repeat=length):
            pairs = [(1, bit) for bit in bits]
            assert policy(pairs) == (length >= 8 and sum(bits[-8:]) < 6)
    # Count matches on real IDs, including the largest signed int32 token.
    rng = np.random.default_rng(1663)
    pairs = rng.integers(0, 2**31, size=(24, 2), dtype=np.int32)
    pairs[0] = 2147483647
    pairs[2:8, 1] = pairs[2:8, 0]
    for end in range(8, len(pairs) + 1):
        history = pairs[:end]
        hits = np.count_nonzero(history[-8:, 0] == history[-8:, 1])
        assert policy(history.tolist()) == (hits < 6)
    for bad in [[(-1, 0)], [(1, 1), (-1, -1)], [(0, -2)]]:
        policy.pairs.fill(-1)
        policy.pairs[-len(bad):] = bad
        policy.output.fill(42)
        assert policy.run(policy.arena, len(policy.arena)) != 0
        assert policy.output[0, 0] == 42
    for bad in [[(1,)], [(-1, -1)], [(1.0, 1)], [(0, 2**31)], [True]]:
        with pytest.raises(ValueError, match="int32"):
            policy(bad)
    assert not policy([])


def test_adaptive_requires_native_decision(tmp_path, monkeypatch):
    """Make the native result disagree with a host-side acceptance calculation."""
    from tests.bench_lightning_decode import continue_decode

    class AlwaysHit:
        def step(self, token, hidden=None):
            return token + 1, token

        sync = step

        def verify_pair(self, token, proposal):
            assert proposal == token + 1
            return proposal, token, self.step(proposal)

    policy = AcceptancePolicy(tmp_path, 8, 6)
    calls = []

    def force_stop(arena, size):
        assert arena is policy.arena and size == len(arena)
        calls.append(tuple(policy.pairs[-1]))
        policy.output[0, 0] = 1
        return 0

    args = AlwaysHit(), AlwaysHit(), 1, 0, 24, 99
    monkeypatch.setattr(policy, "run", force_stop)
    result = continue_decode(*args, policy=policy)
    assert calls == [(2, 2)]
    assert result["cutoff_after"] == 1
    assert result["tokens"] == list(range(1, 25))

    monkeypatch.setattr(policy, "run", lambda *args: -2)
    with pytest.raises(ValueError, match="generated acceptance policy failed"):
        continue_decode(*args, policy=policy)


def test_lightning_grade_stages():
    from tests.lightning_tasks import grade

    assert grade("kernel", '// "quoted"\nvoid unpack() {}', stopped=True) == "source_filter"
    assert grade("kernel", "void unpack(", stopped=False) == "incomplete"
    assert grade("svg", "<svg>", stopped=True) == "task_check"


def test_lightning_wasm_failure_stages():
    import shutil
    from tests.lightning_tasks import grade

    if not all(shutil.which(name) for name in ("clang", "wasm-ld", "node")):
        pytest.skip("requires clang, wasm-ld and node")
    assert grade("kernel", "void unpack(", stopped=True) == "compile"
    wrong = "void unpack(const unsigned char *x, float d, float *y) { y[0]=0; }"
    assert grade("kernel", wrong, stopped=True) == "wasm_check"


def test_prompt_digest_rejected_before_runtime(tmp_path):
    from version.v8.scripts.true_bpe_v8 import nemotron_tokenizer

    path = tmp_path / "tokenizer.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="unverified"):
        nemotron_tokenizer(path)


def test_checkpoint_plan_counts_shared_weights_once(tmp_path):
    import json
    from tests.bench_lightning_decode import checkpoint_plan

    index = tmp_path / "model.safetensors.index.json"
    shard = "one.safetensors"
    index.write_text(json.dumps({"weight_map": {"a": shard, "b": shard}}))
    with pytest.raises(ValueError, match="missing or empty"):
        checkpoint_plan(tmp_path, hybrid(), 12)
    (tmp_path / shard).write_bytes(b"metadata-only")
    plan = checkpoint_plan(tmp_path, hybrid(), 12)
    assert plan["shards"] == 1
    assert plan["checkpoint_file_bytes"] == len(b"metadata-only")
    expected = sum(w.nbytes for schema in (build_target(hybrid(), 12)[2],
                                          build_mtp(hybrid(), 1, capacity=12)[2])
                   for w in random_weights(schema).values())
    assert plan["combined_weight_bytes"] == expected
    index.write_text(json.dumps({"weight_map": {"a": "../" + shard}}))
    with pytest.raises(ValueError, match="invalid"):
        checkpoint_plan(tmp_path, hybrid(), 12)
