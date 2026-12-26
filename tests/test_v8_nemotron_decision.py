"""Independent decision reads, including isolation across multiple questions."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.replay_nemotron_decision import decode, prepare, run, yarn
from version.v8.decision.nemotron_decision import build, options
from version.v8.decision.packed_question_layout import PackedQuestionLayout
from version.v8.scripts.compile_checked_bundle_v8 import compile_checked_weight_graph


def test_yarn_periods_are_rounded_before_inversion():
    """A one-ULP period change flips the BF16 sine at position 223, pair 15."""
    from decimal import Decimal, localcontext

    settings = dict(rope_theta=5_000_000., original_max_position_embeddings=16384,
                    beta_fast=32., beta_slow=1., factor=16.)
    actual = yarn(128, settings)
    # Independent high-precision powers. The pinned YaRN ramp spans pairs 18..33.
    with localcontext() as ctx:
        ctx.prec = 60
        periods = np.array([float(Decimal(5_000_000) ** (Decimal(i) / 64))
                            for i in range(64)], dtype=np.float32)
    blend = np.array([min(15, max(0, i - 18)) for i in range(64)], dtype=np.float32) / 15
    expected = (1 - blend) / periods + blend / (16 * periods)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, expected)


def test_isolated_reads(tmp_path):
    torch = pytest.importorskip("torch")
    torch.manual_seed(91)
    cfg = dict(hidden_size=16, num_attention_heads=4, num_key_value_heads=2, head_dim=4,
               intermediate_size=24, num_hidden_layers=2, rms_norm_eps=1e-5)
    layout = PackedQuestionLayout((0, 1, 2, 0, 3, 4, 2), (0, 1, 2, 0, 1, 2, 3),
                                  ((0, 3, 3, 3),)*3 + ((3, 7, 7, 7),)*4, (), (("first", 2, ()), ("second", 6, ())))
    graph = build(cfg, layout, 5, 3)
    assert not any("blas" in op["kernel"] for op in graph.ops)
    freq = torch.tensor([1., .013])
    table = torch.randn(5, 16).bfloat16()
    weights = {}
    for name, (shape, dtype) in graph.weights.items():
        if dtype == "BF16":
            weights[name] = ((torch.randn(shape)*.1) + (1 if len(shape) == 1 else 0)).bfloat16()
    storage = {key: value.view(torch.uint16).numpy() for key, value in weights.items()}
    storage["rope.full.4"] = freq.numpy()
    invoke, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph.graph, storage, graph.weights, source_config=graph.config, target_isa="portable")
    view("embedding_table", np.uint16)[:] = table.view(torch.uint16).numpy()
    view("positions", np.int32)[:] = layout.position_ids
    view("token_rows", np.int32)[:] = layout.token_ids
    view("full_ranges", np.int32)[:] = layout.full_ranges
    view("answer_rows", np.int32)[:] = [2, 6]
    assert invoke(arena, len(arena)) == 0
    actual = torch.from_numpy(view("scores", np.uint16).copy()).view(torch.bfloat16)

    host = Path(__file__).parents[1] / "build/ck-host-v8"
    if host.is_file():
        import subprocess

        from tests.package_nemotron_decision import write_manifest

        # Exercise the actual generated graph through the package loader as well.
        base = np.frombuffer(arena, dtype=np.uint8).ctypes.data
        offsets = {k: view(k, np.uint16 if k == "scores" else np.int32).ctypes.data - base
                   for k in ("token_rows", "positions", "full_ranges", "answer_rows", "scores")}
        (tmp_path / "arena.bin").write_bytes(bytes(arena))
        write_manifest(tmp_path, layout, [0, 1, 2], 5, offsets, tmp_path / "generated.so", len(arena))
        cmd = [host, "--decision", tmp_path, "--request", (tmp_path / "reads.json").read_text().strip()]
        response = subprocess.check_output(cmd, env={"PATH": ""})
        assert json.loads(response)["logits"] == actual.float().tolist()

    def norm(x, key):
        return torch.nn.functional.rms_norm(x.float(), (16,), eps=1e-5).bfloat16()*weights[key]

    for index, ids in enumerate((layout.token_ids[:3], layout.token_ids[3:])):
        x = table[list(ids)]
        phase = torch.outer(torch.arange(len(ids)).float(), freq)[:, None, :]

        def rotate(t):
            a, b = t.chunk(2, dim=-1)
            c, s = phase.cos().bfloat16(), phase.sin().bfloat16()
            return torch.cat((a*c-b*s, b*c+a*s), dim=-1)

        for layer in range(2):
            prefix = f"model.layers.{layer}."
            z = norm(x, prefix+"input_layernorm.weight")
            q, k, v = [(z @ weights[prefix+"self_attn."+key+"_proj.weight"].T).reshape(len(ids), -1, 4)
                       for key in "qkv"]
            context = torch.nn.functional.scaled_dot_product_attention(
                rotate(q).transpose(0, 1), rotate(k).repeat_interleave(2, 1).transpose(0, 1),
                v.repeat_interleave(2, 1).transpose(0, 1))
            x = x + context.transpose(0, 1).reshape(len(ids), 16) @ weights[prefix+"self_attn.o_proj.weight"].T
            z = norm(x, prefix+"post_attention_layernorm.weight")
            gate, up = [z @ weights[prefix+"mlp."+k+"_proj.weight"].T for k in ("gate", "up")]
            x = x + (torch.nn.functional.silu(gate)*up) @ weights[prefix+"mlp.down_proj.weight"].T
        expected = norm(x[-1], "model.norm.weight") @ weights["option.weight"].T
        torch.testing.assert_close(actual[index].float(), expected.float(), atol=.01, rtol=0)
    view("token_rows", np.int32)[1] = 4
    assert invoke(arena, len(arena)) == 0
    changed = torch.from_numpy(view("scores", np.uint16).copy()).view(torch.bfloat16)
    assert not torch.equal(changed[0], actual[0])
    assert torch.equal(changed[1], actual[1])


def test_schema():
    logits = np.zeros(2)
    assert decode({"type": "noul"}, ["false", "true"], logits)["noul"] == .5
    score = decode({"type": "score", "criteria": ["low", "high"]}, ["0", "1"], logits)
    assert score["score"] == .5 and score["confidence"] == 0.
    assert decode({"type": "choice"}, ["x", "y"], logits)["confidence"] == 0.
    with pytest.raises(ValueError):
        options({"type": "noul", "instructions": "test", "criteria": {"x": "bad"}}, {})
    with pytest.raises(ValueError):
        decode({"type": "choice"}, ["x", "y"], np.array([0, np.nan]))


FIXTURES = Path(__file__).parent / "fixtures/nemotron_decision"


def checkpoint():
    root = os.getenv("CK_NEMOTRON_DECISION")
    if not root:
        pytest.skip("set CK_NEMOTRON_DECISION to the pinned BF16 directory")
    return Path(root)


def test_official_read_layout():
    import hashlib

    root = checkpoint()
    request = json.loads((FIXTURES / "request.json").read_text())
    expected = json.loads((FIXTURES / "reads.json").read_text())
    layout = prepare(root, request)
    start = 0
    for (_, row, opts), read in zip(layout.answers, expected, strict=True):
        end = row + 1
        ids = np.asarray(layout.token_ids[start:end], dtype="<i4")
        assert len(ids) == read["count"]
        assert hashlib.sha256(ids.tobytes()).hexdigest() == read["sha256"]
        assert [token for _, token in opts] == read["candidates"]
        assert layout.position_ids[start:end] == tuple(range(end-start))
        assert layout.full_ranges[start:end] == ((start, end, end, end),)*(end-start)
        start = end
    for state in ("<SPECIAL_100>", "<|im_start|>", "too long " * 600):
        with pytest.raises(ValueError):
            prepare(root, {**request, "state": state})


@pytest.fixture(scope="module")
def invoice(tmp_path_factory):
    root = checkpoint()
    request = json.loads((FIXTURES / "request.json").read_text())
    return run(root, request, tmp_path_factory.mktemp("model") / "invoice")


def test_publisher_scores(invoice):
    """Pinned NVIDIA eager BF16 scores from three separate reads."""
    reference = json.loads((FIXTURES / "scores.json").read_text())
    assert invoice["raw_scores"] == reference


def test_invoice_outcomes(invoice):
    report = invoice
    assert report["usage"] == {"input_tokens": 420, "output_tokens": 0}
    assert report["answers"]["team"]["choice"] == "billing"
    assert report["answers"]["duplicate"]["noul"] > .99
    assert abs(report["answers"]["urgency"]["score"] - 1.) < .01


def test_tree64_generated_projection(tmp_path):
    from version.v8.scripts.replay_bf16_projection_bundle_v8 import projection_graph
    from version.v8.decision.run_bison_backbone import widen, bf16_bits

    rows, width, channels = 5, 4096, 71
    rng = np.random.default_rng(61)
    x = bf16_bits(rng.standard_normal((rows, width), dtype=np.float32))
    w = bf16_bits(rng.standard_normal((channels, width), dtype=np.float32))
    # Include a cancellation that distinguishes lane reduction from FP64.
    x[0] = bf16_bits(np.ones(width, dtype=np.float32))
    w[0].fill(0)
    w[0, [0, 64, 128]] = bf16_bits(np.array([2**25, 1, -2**25], np.float32))
    graph = projection_graph(rows, width, channels)
    graph["block_types"]["block"]["body"]["ops"][0]["kernel"] = "linear_rows_bf16_tree64_checked"
    config = dict(num_layers=1, embed_dim=width, num_heads=1, num_kv_heads=1,
                  head_dim=width, intermediate_size=channels, context_length=rows, max_seq_len=rows,
                  activation_buffer_dtypes={"input": "bf16", "output": "bf16"})
    invoke, arena, view, _ = compile_checked_weight_graph(
        tmp_path, graph, {"projection.weight": w}, {"projection.weight": ([channels, width], "BF16")},
        source_config=config)
    view("input", np.uint16)[:] = x
    products = (widen(x)[:, None, :] * widen(w)).reshape(rows, channels, -1, 64)
    lanes = np.add.accumulate(products, axis=2)[:, :, -1]
    while lanes.shape[-1] > 1:
        left, right = np.split(lanes, 2, axis=-1)
        lanes = left + right
    assert invoke(arena, len(arena)) == 0
    out = view("output", np.uint16)
    np.testing.assert_array_equal(out, bf16_bits(lanes[..., 0]))
    view("input", np.uint16)[-1, -1] = 0x7fc0
    out.fill(13)
    assert invoke(arena, len(arena)) != 0
    assert np.all(out == 13)


def test_modelopt_weight_formats():
    torch = pytest.importorskip("torch")
    from tests.nemotron_mixed_weights import expand

    codes = np.arange(256, dtype=np.uint8)
    codes = codes[(codes & 127) != 127]
    expected = torch.from_numpy(codes).view(torch.float8_e4m3fn).float() * .125
    np.testing.assert_array_equal(expand(codes, .125), expected.bfloat16().view(torch.uint16).numpy())
    values = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
    packed = np.arange(256, dtype=np.uint8).reshape(8, 32)
    blocks = np.arange(44, 76, dtype=np.uint8).reshape(8, 4)
    nibbles = torch.tensor([(int(byte) >> shift) & 15 for byte in packed.flat for shift in (0, 4)])
    unpacked = torch.where(nibbles < 8, 1., -1.) * values[nibbles % 8]
    scales = torch.from_numpy(blocks).view(torch.float8_e4m3fn).float() * .25
    expected = unpacked.reshape(8, 64)*scales.repeat_interleave(16, 1)
    np.testing.assert_array_equal(expand(packed, .25, blocks), expected.bfloat16().view(torch.uint16).numpy())
    for bad in (blocks[:, :3], np.full_like(blocks, 127), np.full_like(blocks, 192)):
        with pytest.raises(ValueError):
            expand(packed, .25, bad)


def test_readout_gradient(tmp_path):
    torch = pytest.importorskip("torch")
    from tests.train_nemotron_readout import train
    from version.v8.decision.run_bison_backbone import bf16_bits, widen

    if not (Path(__file__).parents[1] / "build/libckernel_engine.so").exists():
        pytest.skip("build native training engine for readout test")
    rng = np.random.default_rng(77)
    capture = dict(selected=rng.standard_normal((2, 32), dtype=np.float32),
                   weight=bf16_bits(rng.standard_normal((3, 32), dtype=np.float32)*.1),
                   tokens=[1, 2, 3], answers=[("a", 2, [("red", 1), ("blue", 2)]),
                                              ("b", 5, [("x", 1), ("y", 2), ("z", 3)])])
    losses, grad = train(capture, {"a": "blue", "b": "z"}, tmp_path / "train", 1, 1e-4)
    w = torch.tensor(widen(capture["weight"]), requires_grad=True)
    y = torch.tensor(capture["selected"]) @ w.T
    loss = -(y[0, :2].log_softmax(0)[1] + y[1].log_softmax(0)[2])/2
    loss.backward()
    np.testing.assert_allclose(grad, w.grad.numpy(), atol=2e-6, rtol=1e-5)
    assert losses[1] < losses[0]
    capture["tokens"].reverse()
    with pytest.raises(ValueError, match="prefix"):
        train(capture, {"a": "blue", "b": "z"}, tmp_path / "bad", 1, 1e-4)


def test_readout_reload(tmp_path):
    from tests.replay_nemotron_decision import load_readout

    path = tmp_path / "readout.npz"
    np.savez(path, tokens=[5, 8], weight=np.ones((2, 16), np.float32))
    np.testing.assert_array_equal(load_readout(path, [5, 8], 16), 0x3f80)
    for labels, width in [([8, 5], 16), ([5, 8], 15)]:
        with pytest.raises(ValueError):
            load_readout(path, labels, width)


def test_native_package(tmp_path, monkeypatch):
    """Exercise native CLI, line mode, HTTP validation and package corruption."""
    import hashlib
    import socket
    import subprocess
    import time
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    host = Path(__file__).parents[1] / "build/ck-host-v8"
    if not host.is_file():
        pytest.skip("build ck-host-v8 to test native decision dispatch")
    source = tmp_path / "fixture.c"
    source.write_text("""
#include <stdint.h>
#include <stddef.h>
const char *ck_checked_bundle_build_identity(void) { return "%s"; }
int ck_packed_decision_backbone(uint8_t *p, size_t n) {
    if (n!=128) return 1;
    const int32_t *t=(int32_t *)p, *r=t+8, *a=t+24;
    if (r[1]!=2 || r[8]!=2 || a[0]!=1 || a[1]!=3 || t[6]!=0) return 2;
    uint16_t *s=(uint16_t *)(p+104);
    s[0]=t[0]==1 ? 0x3f80 : 0; s[1]=0; s[2]=0; s[3]=0x4000;
    return 0;
}
""" % ("a"*64))
    so = tmp_path / "generated.so"
    subprocess.run(["cc", "-shared", "-fPIC", str(source), "-o", str(so)], check=True)
    arena = tmp_path / "arena.bin"
    arena.write_bytes(bytes(128))
    manifest = dict(rows=4, labels=[4, 5], questions=2, vocab=8, identity="a"*64, arena_bytes=128,
                    offsets=dict(token_rows=0, positions=16, full_ranges=32, answer_rows=96, scores=104),
                    library_sha256=hashlib.sha256(so.read_bytes()).hexdigest(),
                    arena_sha256=hashlib.sha256(arena.read_bytes()).hexdigest())
    (tmp_path / "decision.json").write_text(json.dumps(manifest))
    command = [str(host), "--decision", str(tmp_path)]
    env = dict(os.environ, PATH="/nonexistent")
    req = '{"reads":[[1,2],[3,2]]}'
    expected = {"logits": [[1., 0.], [0., 2.]]}
    assert json.loads(subprocess.check_output(command+["--request", req], env=env)) == expected
    # A tiny pinned BPE turns the state and closing quote into one token.
    from version.v8.scripts import compile_native_bpe_v8 as compiler
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_text(json.dumps({
        "model": {"vocab": {'!': 0, '!"': 1, 'b': 2, '"': 3, 'c': 4, 'd': 5, 'e': 6, '<s>': 7},
                  "merges": [['!', '"']]},
        "added_tokens": [{"id": 7, "special": True}],
    }))
    monkeypatch.setattr(compiler, "NEMOTRON_TOKENIZER_SHA256", hashlib.sha256(tokenizer.read_bytes()).hexdigest())
    compiler.compile_text(tokenizer, tmp_path, plan=("", [[2], [2]], manifest))
    (tmp_path / "decision.json").write_text(json.dumps(manifest))
    standalone = tmp_path / "ck-text"
    state = '{"state":"!"}'
    assert not (tmp_path / "text.so").exists()
    assert json.loads(subprocess.check_output([standalone, "--ids", "!"], env=env)) == [1, 2, 1, 2]
    assert json.loads(subprocess.check_output([standalone, "!"], cwd=tmp_path, env=env)) == expected
    assert json.loads(subprocess.check_output(command+["--request", state], env=env)) == expected
    lines = subprocess.check_output(command, input=req+'\n'+req.replace('1','0')+'\n/exit\n',
                                    env=env, text=True).splitlines()
    assert [json.loads(line) for line in lines] == [expected, {"logits": [[0., 0.], [0., 2.]]}]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = subprocess.Popen(command+["--server", "--port", str(port)], env=env)
    try:
        url = f"http://127.0.0.1:{port}/v1/"
        for _ in range(100):
            assert server.poll() is None
            try:
                urlopen(url+"models", timeout=2).close()
                break
            except OSError:
                time.sleep(.05)

        def post(body):
            r = Request(url+"decisions", body.encode(), {"Content-Type": "application/json"})
            with urlopen(r, timeout=3) as response:
                return json.load(response)
        for bad in ("{}", req.replace("1", "8"), req.replace("1", "-1"), req+"{}", req.replace("1,", "")):
            with pytest.raises(HTTPError) as exc:
                post(bad)
            assert exc.value.code == 400
        assert post(req) == expected
        assert post(state) == expected
        with pytest.raises(HTTPError) as exc:
            post('{"state":"<s>"}')
        assert exc.value.code == 400
    finally:
        server.terminate()
        server.wait(timeout=5)
    asset = tmp_path / "text.bin"
    original = asset.read_bytes()
    for blob in (original[:-1], original + b"x", b"CKTEXT01", original.replace(b"a"*64, b"b"*64)):
        asset.write_bytes(blob)
        damaged = dict(manifest, text_sha256=hashlib.sha256(blob).hexdigest())
        (tmp_path / "decision.json").write_text(json.dumps(damaged))
        assert subprocess.run(command+["--request", state], env=env).returncode != 0
    asset.write_bytes(original)
    for key in ("identity", "library_sha256", "text_sha256"):
        (tmp_path / "decision.json").write_text(json.dumps({**manifest, key: "0"*64}))
        assert subprocess.run(command+["--request", req], env=env).returncode != 0
    (tmp_path / "decision.json").write_text(json.dumps(manifest))
    arena.write_bytes(b"x"*128)
    assert subprocess.run(command+["--request", req], env=env).returncode != 0


@pytest.mark.parametrize("state,count,digest", [
    ("Überweisung nicht erhalten", 408, "987151a5e88e64d5fdd682e66fcd3a97c2cba78935f07bc89cc32f080a18e314"),
    ("  A\t\n   B\r\n  ", 420, "0c23da4698dcf1995ab07eb2f2a4a5a896ce624fb42200f16c0ad360adef982f"),
    ("def HTTPServer(x):\n    return x+42\n", 435, "7e8cbfe26692a0857eeeda4c4650d04b1470a5454284bf5bdfc9873a3592b5c5"),
])
def test_native_rendered_decision_ids(state, count, digest):
    """Independent tokenizer 0.22.2 on the entire rendered invoice, including controls."""
    import hashlib
    from tests.package_nemotron_decision import inputs

    request = json.loads((FIXTURES / "request.json").read_text())
    layout = prepare(checkpoint(), dict(request, state=state))
    ids = np.asarray(layout.token_ids, dtype="<i4")
    assert ids.size == count
    assert hashlib.sha256(ids.tobytes()).hexdigest() == digest
    assert tuple(x for read in inputs(layout)["reads"] for x in read) == layout.token_ids


def test_native_string_package(tmp_path):
    """Exercise both standalone programs without a Python executable in PATH."""
    import subprocess
    from tests.bench_lightning_decode import PROMPTS
    from tests.package_nemotron_decision import compile_state_input
    from version.v8.scripts.compile_native_bpe_v8 import compile_text

    root = checkpoint()
    req = json.loads((FIXTURES / "request.json").read_text())
    packed = prepare(root, req)
    # Only exercise input preparation. No model or arena should be opened in --ids mode.
    manifest = dict(identity="a"*64, library_sha256="b"*64, arena_sha256="c"*64,
                    rows=len(packed.token_ids), questions=3, labels=[1, 2, 3],
                    arena_bytes=1, vocab=131072, offsets=dict.fromkeys(
                        ("token_rows", "positions", "full_ranges", "answer_rows", "scores"), 0))
    (tmp_path/"decision.json").write_text(json.dumps(manifest))
    compile_state_input(root, tmp_path, packed)
    cmd = [tmp_path/"ck-text", "--ids"]
    env = {"PATH": "/nonexistent"}
    for text in (req["state"], "Überweisung nicht erhalten", "  A\t\n   B\r\n  ", "",
                 'he said "ä"\\', "\x01", "<think>", "資料 12345", "🙂 hi", "e\u0301\n"):
        expected = prepare(root, {**req, "state": text})
        assert json.loads(subprocess.check_output([*cmd, text], env=env)) == list(expected.token_ids)
    for text in ("<SPECIAL_100>", "<|im_end|>", "x "*600, b"\xc0\xa0", b"\xed\xa0\x80"):
        assert subprocess.run([*cmd, text], env=env).returncode != 0
    assert subprocess.run([tmp_path/"ck-text", "x"], cwd=tmp_path, env=env).returncode != 0
    compile_text(root/"tokenizer.json", tmp_path/"lightning")
    expected = json.loads((FIXTURES.parent/"lightning/prompts.json").read_text())
    for name, prompt in PROMPTS.items():
        result = subprocess.check_output([tmp_path/"lightning/ck-text", prompt], env=env)
        assert json.loads(result) == expected[name]


def _active_scores(logits, labels, questions, reads):
    """Use the independent publisher candidate order, excluding padding cells."""
    assert labels == sorted({i for read in reads for i in read["candidates"]})
    active = {}
    for name, read, row in zip(questions, reads, logits, strict=True):
        assert len(row) == len(labels)
        active[name] = [row[labels.index(token)] for token in read["candidates"]]
    return active


def test_candidate_score_alignment():
    reads = [{"candidates": [7, 4]}, {"candidates": [4]}]
    names = ["first", "second"]
    matrix = [[1, 2], [3, 99]]
    assert _active_scores(matrix, [4, 7], names, reads) == {"first": [2, 1], "second": [3]}
    with pytest.raises(AssertionError):
        _active_scores(matrix, [7, 4], names, reads)
    with pytest.raises(ValueError):
        _active_scores(matrix[:1], [4, 7], names, reads)


def test_static_invoice_from_text(tmp_path):
    """Full-weight deployment with no shared library, Python or tokenizer files at runtime."""
    import hashlib
    import subprocess
    from tempfile import TemporaryDirectory

    from tests.package_nemotron_decision import package

    root = checkpoint()
    request = json.loads((FIXTURES / "request.json").read_text())
    # NVIDIA eager BF16, one independent call per question at the same pinned revision.
    cases = [{
        "state": request["state"],
        "reads": json.loads((FIXTURES / "reads.json").read_text()),
        "scores": json.loads((FIXTURES / "scores.json").read_text()),
    }, *json.loads((FIXTURES / "additional_states.json").read_text())]
    longest = max(cases, key=lambda case: sum(r["count"] for r in case["reads"]))
    # Release the large arena immediately, including on assertion or build failures.
    with TemporaryDirectory(dir=tmp_path) as work:
        bundle = Path(work) / "package"
        package(root, {**request, "state": longest["state"]}, bundle, static=True)
        plan = json.loads((bundle / "decision.json").read_text())
        deployed = Path(work) / "standalone"
        deployed.mkdir()
        for filename in ("ck-text-static", "arena.bin"):
            (bundle / filename).rename(deployed / filename)
        opts = dict(cwd=deployed, env={"PATH": "/nonexistent"}, text=True, timeout=900)
        cmd = ["./ck-text-static"]
        assert plan["rows"] == sum(r["count"] for r in longest["reads"])
        for case in cases:
            ids = json.loads(subprocess.check_output([*cmd, "--ids", case["state"]], **opts))
            start = 0
            for read in case["reads"]:
                end = start + read["count"]
                tokens = np.asarray(ids[start:end], dtype="<i4")
                assert hashlib.sha256(tokens.tobytes()).hexdigest() == read["sha256"]
                start = end
            assert start == len(ids) <= plan["rows"]
        # Rejection must not poison later requests in the same process.
        lines = ["<SPECIAL_100>", *(case["state"] for case in cases)]
        run = subprocess.run(cmd, input="\n".join(lines) + "\n", capture_output=True, **opts)
        assert run.returncode == 1, run.stderr
        error, *results = map(json.loads, run.stdout.splitlines())
        assert error == {"error": "invalid input"}
        for case, result in zip(cases, results, strict=True):
            actual = _active_scores(result["logits"], plan["labels"], request["questions"], case["reads"])
            assert actual == case["scores"], case["state"]


@pytest.mark.parametrize("missing", ["libmicrohttpd", "json-c", "libcrypto"])
def test_decision_host_rejects_missing_dependency_before_build(tmp_path, missing):
    import subprocess

    # An installed text-only host must not mask missing Decision dependencies.
    probe = tmp_path / "pkg-config"
    probe.write_text('#!/bin/sh\nfor arg do if [ "$arg" = "$MISSING" ]; then exit 1; fi; done\n')
    probe.chmod(0o755)
    result = subprocess.run(
        ["make", "ck-decision-host-v8", "MAKE=false"],
        cwd=Path(__file__).resolve().parents[1], text=True, capture_output=True,
        env=dict(PATH=f"{tmp_path}:{os.environ['PATH']}", MISSING=missing),
    )
    assert result.returncode != 0
    assert f"Decision host requires {missing}" in result.stderr
