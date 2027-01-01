from pathlib import Path
import pytest

from benchmarks import runtime_ledger as ledger
from benchmarks.svg_workload import CATALOG, prompt
from benchmarks.score_svg_workload import answer, score, static_svg

ASSETS = Path(__file__).resolve().parents[1] / 'docs/site/assets'


def test_catalog_and_pins(tmp_path):
    assert len(CATALOG) == 7
    for task in CATALOG.values():
        assert ledger.fingerprint(ASSETS / task['asset']) == task['asset_sha256']
    assert 'ck_rope_split_f32_avx2' in prompt('rope_simd', tmp_path)
    (tmp_path / 'prompt.txt').write_text('wrong')
    with pytest.raises(ValueError):
        prompt('system-overview', tmp_path)


def test_answer():
    assert answer('<think>draft</think> <svg/>') == '<svg/>'
    assert answer('<think>unfinished <svg/>') == ''
    assert answer('<|message|>draft<|eom|><|start|>assistant to=user<|message|>x<|eot|>') == 'x'
    assert answer('<|message|>draft') == ''


@pytest.mark.parametrize('body', ['<script/>', '<image/>', '<foreignObject/>',
                                  '<g onload="x"/>', '<rect fill="url(http://example.org)"/>',
                                  '<style>@import "foo"</style>', '<path href="other"/>'])
def test_static_only(body):
    pytest.importorskip('defusedxml')
    with pytest.raises(ValueError):
        static_svg('<svg>'+body+'</svg>')


def test_render(tmp_path):
    for dependency in ('defusedxml', 'cairosvg', 'PIL'):
        pytest.importorskip(dependency)
    svg = (ASSETS / CATALOG['rope_simd']['asset']).read_text()
    preview = tmp_path / 'a.png'
    result = score(svg, 'rope_simd', preview)
    assert result['rendered'] and result['structure']['pass']
    assert result['compliance']['missing_labels'] == ['separate multiply/add', 'no allocation']
    assert not result['strict_pass']
    assert ledger.fingerprint(preview) == result['preview_sha256']
    assert not score(svg[:100], 'rope_simd', tmp_path/'b.png')['rendered']


def test_dossier_file_preserves_all_bytes(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from benchmarks.svg_workload import cert

    body = 'CPU — ' * 45000 + 'final task'
    def intercept(command, **kwargs):
        assert '--prompt' not in command
        assert command[command.index('--max-tokens')+1] == '1024'
        path = Path(command[command.index('--prompt-file')+1])
        assert path.read_bytes() == body.encode()
        raise RuntimeError('command checked')

    monkeypatch.setattr(cert, 'run_command', intercept)
    args = SimpleNamespace(ck_cli='ck-cli-v8', resume=False, quality_timeout=20)
    with pytest.raises(RuntimeError, match='command checked'):
        cert.run_quality(dict(id='sample', label='Sample'), tmp_path, 262144,
                         [dict(id='svg', text=body, max_tokens=1024)], args, {}, tmp_path)


def test_nonstandard_description_does_not_satisfy_accessibility(tmp_path):
    for dependency in ('defusedxml', 'cairosvg', 'PIL'):
        pytest.importorskip(dependency)
    svg = (ASSETS / CATALOG['rope_simd']['asset']).read_text()
    svg = svg.replace('<desc>', '<description>').replace('</desc>', '</description>')
    result = score(svg, 'rope_simd', tmp_path/'description.png')
    assert result['rendered']
    assert not result['structure']['has_description']
    assert not result['strict_pass']


def test_timing_with_native_feedback(tmp_path):
    import numpy as np
    from benchmarks.muse_svg_session import TimedDecoder, muse

    if not (muse.ROOT / 'build/libck_session_v8.so').exists():
        pytest.skip('make ck-session-v8 to exercise native greedy feedback')

    class Replay:
        def step(self, tokens, *, logits=True):
            if not logits:
                return None
            return np.array([0, 2, 1] if tokens == [7] else [1, 2, 3], dtype='f4')

        def decode(self, ids, **kwargs):
            return str(ids)

    timed = TimedDecoder(Replay(), 257, Replay(), tmp_path)
    result = muse.generate(timed, [7]*257, 5, {2})
    assert result == [1, 2]
    assert len(timed.chunks) == 2 and len(timed.steps) == 1
    assert timed.save(result) == (tmp_path / 'response.txt').read_text() == '[1, 2]'
