"""Extract fixed instruction spans from pinned tool templates on the builder."""
import hashlib
import json
from pathlib import Path

from server.chat_render import render_selected_template

ROOT = Path(__file__).resolve().parents[2]
V8 = ROOT / 'version/v8'
CASES = (
    ('qwen38', 'qwen38_native', 'publisher'),
    ('nemotron_h', 'nemotron_nano_9b_v2_publisher', 'tools'),
    ('muse_glimmer_text', 'muse_glimmer_publisher', 'publisher'),
)


def contract(family, fixture, variant):
    template = (ROOT / 'server/tests/fixtures' / (fixture + '_chat_template.jinja')).read_bytes()
    circuit = json.loads((V8 / 'circuits' / (family + '.json')).read_text())
    profile = json.loads((V8 / circuit['serving']['profile_ref']).read_text())
    protocol = profile['variants'][variant]['output_protocol']
    pin = circuit['contract']['chat_contract_by_template_sha256'][hashlib.sha256(template).hexdigest()]
    if pin['tool_protocol'] != protocol:
        raise ValueError(f'{family} tool protocol differs from serving profile')
    return template.decode(), protocol


def generate():
    spans = {}
    for family, fixture, variant in CASES:
        template, protocol = contract(family, fixture, variant)
        fn = dict(name='probe', description='sample', parameters={'type': 'object'})
        prompt = render_selected_template(template, [
            dict(role='system', content='PROBE_SYSTEM'), dict(role='user', content='PROBE_INPUT')],
            tools=[dict(type='function', function=fn)], renderer_tokens={'bos_token': '<|begin_of_text|>'})
        if protocol == 'qwen_xml':
            before, after = prompt.split(json.dumps(dict(type='function', function=fn)))
            after = after.split('\n\nPROBE_SYSTEM')[0]
        elif protocol == 'nemotron_toolcall_v1':
            before, after = prompt.split(json.dumps(fn))
            before = before.split('PROBE_SYSTEM\n\n')[1]
            after = after.split('<SPECIAL_11>User')[0]
        elif protocol == 'muse_atem_v1':
            before = prompt.split('PROBE_SYSTEM\n\nReasoning strength: high.\n\n')[1].split('// Tool metadata\n')[0]
            after = prompt.split(json.dumps(fn))[1].split('# Valid recipients:')[0]
        else:
            raise ValueError(protocol)
        spans[protocol] = [before, after]
    variant = (ROOT / 'server/tests/fixtures/qwen_code_xml_compat.jinja').read_bytes()
    primary, _ = contract(*next(case for case in CASES if case[0] == "qwen38"))
    declarations = json.loads((V8 / 'circuits/qwen38.json').read_text())['contract']
    pin = declarations['chat_contract_by_template_sha256'][hashlib.sha256(primary.encode()).hexdigest()]
    variants = pin['tool_variants_by_template_sha256'][hashlib.sha256(variant).hexdigest()]
    sample = dict(type='function', function=dict(name='probe'))
    prompt = render_selected_template(variant.decode(), [dict(role='user', content='PROBE')], tools=[sample])
    before, after = prompt.split(json.dumps(sample))
    after = after.split('<|im_start|>user')[0]
    for protocol in variants:
        if protocol not in {'qwen_code_xml', 'qwen_code_xml_raw_v2'}:
            raise ValueError(protocol)
        spans[protocol] = [before, after]
    circuit = json.loads((V8 / "circuits/gemma4.json").read_text())
    profile = json.loads((V8 / circuit["serving"]["profile_ref"]).read_text())
    tool = profile["variants"]["tools"]
    if tool["output_protocol"] != "gemma4_dsl_v1" or tool["stop_text"][0] != "<|tool_response>":
        raise ValueError("Gemma tool stop contract changed")
    spans[tool["output_protocol"]] = {"stop_after": tool["stop_text"][0]}
    return json.dumps(spans, sort_keys=True, indent=2) + '\n'


if __name__ == '__main__':
    (V8 / 'dsl_compiler/serving_spans.json').write_text(generate())
