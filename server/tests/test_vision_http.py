import asyncio
import base64
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from server.vision_http import Worker, create_app, validate

IMAGE=Path(__file__).resolve().parents[2]/'tests/fixtures/vision_session/two_colors.png'
def body():
    return {'model':'test','max_tokens':4,'messages':[{'role':'user','content':[
        {'type':'text','text':'Before'}, {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(IMAGE.read_bytes()).decode()}},
        {'type':'text','text':'After'}]}]}

FAKE='''import json,sys
p=json.load(sys.stdin)
if p.get('probe'): print(json.dumps({'type':'complete','capabilities':{'vision':True}}))
else:
 print(json.dumps({'type':'delta','text':'Blue'}))
 print(json.dumps({'type':'complete','finish_reason':'length','usage':{'prompt_tokens':20,'completion_tokens':1,'total_tokens':21}}))
'''

class VisionHTTPTests(unittest.TestCase):
    def test_native_probe_rejects_incompatible_encoder_width_before_encoder_init(self):
        from server import live, session_v8, vision_worker

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            encoder, decoder = root / 'encoder', root / 'decoder'
            encoder.mkdir()
            decoder.mkdir()
            (encoder / 'layout.json').write_text('{"config":{}}')
            (decoder / 'layout_decode.json').write_text(json.dumps({'config': {
                'context_length': 32,
                'multimodal_bridge_contract': {
                    'position_policy': 'mrope_2d', 'cache_policy': 'persistent_decoder_kv',
                },
            }}))
            (decoder / 'chat_template.jinja').write_text('template')
            profile = {'schema': 'cke.vision.http.v1', 'encoder': str(encoder),
                       'decoder': str(decoder), 'image_placeholder': '<image>',
                       'tokenizer_gguf': 'fixture', 'identity': 'pinned',
                       'files': {'encoder/libckernel_engine.so': 'sha', 'encoder/libencoder_v8.so': 'sha'}}
            bridge = SimpleNamespace(
                _load_prebuilt_encoder_runtime=Mock(),
                _planned_encoder_prefix_shape=Mock(return_value=(4, 16)),
                _planned_encoder_prefix_tokens=Mock(return_value=4),
                _run_encoder=Mock(),
                _load_encoder_lib=Mock(),
                _resolved_symbol_library=Mock(),
                _encode_prompt_segment=Mock(return_value=[1]),
                _segment_text_has_bos_prefix=Mock(return_value=False),
                _local_prefix_text_pos_for_policy=Mock(),
                _vision_prefix_position_policy=Mock(return_value='mrope_2d'),
                _vision_prefix_decode_policy=Mock(return_value='causal_mixed_prefix'),
                GGUFTokenizer=Mock(),
            )
            bridge._load_encoder_lib.return_value.ck_model_init_with_manifest.return_value = 0
            bridge._load_prebuilt_encoder_runtime.return_value = {
                key: root / key for key in ('so_path', 'engine_so', 'weights_bump', 'manifest_map')
            }
            session = Mock()
            model = Mock()
            model.ck_model_get_visual_prefix_width.return_value = 8
            model.ck_model_get_visual_position_policy.return_value = 1
            emit = Mock()
            with patch.dict(sys.modules, {'run_multimodal_bridge_v8': bridge}), \
                    patch.object(sys, 'path', sys.path[:]), \
                    patch('server.vision_bundle.load', return_value=profile), \
                    patch('server.vision_bundle.sha', return_value='sha'), \
                    patch.object(live, '_render_with_chat_templates', return_value='a<image>b'), \
                    patch.object(session_v8.SessionV8, 'open', return_value=session), \
                    patch('ctypes.CDLL', return_value=model):
                with self.assertRaisesRegex(ValueError, 'planned encoder width'):
                    vision_worker.run('unused', {'probe': True, 'threads': 1}, emit)
                bridge._load_encoder_lib.assert_not_called()
                bridge._run_encoder.assert_not_called()
                emit.assert_not_called()
                session.close.assert_called_once()

                model.ck_model_get_visual_prefix_width.return_value = 16
                vision_worker.run('unused', {'probe': True, 'threads': 1}, emit)
                self.assertEqual(emit.call_args.args[0]['capabilities']['visual_width'], 16)
                bridge._load_encoder_lib.assert_called_once()

    def test_order_and_followup(self):
        b=body();b['messages'] += [{'role':'assistant','content':'Blue'},{'role':'user','content':'Again?'}]
        messages,image,budget=validate(b,'test','<|image_pad|>')
        self.assertEqual([p['type'] for p in messages[0]['content']],['text','image','text'])
        self.assertEqual(messages[2]['content'][0]['text'],'Again?')
        self.assertEqual(image.data,IMAGE.read_bytes())
    def test_rejections(self):
        for change in ({'tools':[]},{'tools':[],'tool_choice':'auto'},
                       {'tool_choice':{'type':'function','function':{'name':'read_file'}}},
                       {'tools':{},'tool_choice':'none'}, {'temperature':1},{'max_tokens':True},{'model':'other'},
                       {'stream_options':{'include_usage':True}},
                       {'stream':True,'stream_options':{'include_usage':1}},
                       {'stream':True,'stream_options':{'include_usage':True,'other':False}}):
            with self.subTest(change=change),self.assertRaises(ValueError):
                validate(dict(body(),**change),'test','<|image_pad|>')
        b=body();b['messages'][0]['content'][0]['text']='<|image_pad|>'
        with self.assertRaises(ValueError):validate(b,'test','<|image_pad|>')
    def test_http_stream_and_recovery(self):
        with patch('server.vision_bundle.load',return_value={'model':'test','image_placeholder':'<|image_pad|>'}):
            app=create_app('unused',command=[sys.executable,'-c',FAKE])
        with TestClient(app) as client:
            self.assertTrue(client.get('/health').json()['ready'])
            self.assertEqual(client.post('/v1/chat/completions',json=dict(body(),tools=[])).status_code,400)
            path_only = dict(body(),messages=[{'role':'user','content':'Read /tmp/image.png'}])
            self.assertEqual(client.post('/v1/chat/completions',json=path_only).status_code,400)
            result=client.post('/v1/chat/completions',json=body())
            self.assertEqual(result.status_code,200)
            self.assertEqual(result.json()['choices'][0]['message']['content'],'Blue')
            result=client.post('/v1/chat/completions',json=dict(body(),stream=True))
            self.assertEqual(result.text.count('[DONE]'),1)
            self.assertIn('"finish_reason": "length"',result.text)
            self.assertFalse(client.get('/health').json()['busy'])

    def test_stream_usage_and_disabled_tools(self):
        with patch('server.vision_bundle.load',return_value={'model':'test','image_placeholder':'<|image_pad|>'}):
            fake = FAKE.replace("else:\n print", "else:\n assert 'tools' not in p and 'tool_choice' not in p\n print", 1)
            app = create_app('unused',command=[sys.executable,'-c',fake])
        with TestClient(app) as client:
            for include_usage in (True,False):
                with self.subTest(include_usage=include_usage):
                    request = dict(body(),stream=True,stream_options={'include_usage':include_usage},
                                   tools=[{'type':'function','function':{'name':'read_file'}}],tool_choice='none')
                    result = client.post('/v1/chat/completions',json=request)
                    self.assertEqual(result.status_code,200)
                    events = [line[6:] for line in result.text.splitlines() if line.startswith('data: ')]
                    self.assertEqual(events[-1],'[DONE]')
                    chunks = [json.loads(event) for event in events[:-1]]
                    finish = chunks[-2] if include_usage else chunks[-1]
                    self.assertEqual(finish['choices'][0]['finish_reason'],'length')
                    if include_usage:
                        self.assertTrue(all(chunk['usage'] is None for chunk in chunks[:-1]))
                        self.assertEqual(chunks[-1]['choices'],[])
                        self.assertEqual(chunks[-1]['usage']['total_tokens'],21)
                        self.assertTrue(all(chunk['id']==finish['id'] and chunk['model']=='test' for chunk in chunks))
                    else:
                        self.assertTrue(all('usage' not in chunk for chunk in chunks))
    def test_transport_failure_before_iteration_releases_admission(self):
        with patch('server.vision_bundle.load',return_value={'model':'test','image_placeholder':'<|image_pad|>'}):
            app=create_app('unused',command=[sys.executable,'-c',FAKE])
        failed=False
        async def transport(scope,receive,send):
            async def broken_send(message):
                nonlocal failed
                if scope.get('path')=='/v1/chat/completions' and message['type']=='http.response.start' and not failed:
                    failed=True
                    raise OSError('injected transport disconnect before stream starts')
                await send(message)
            await app(scope,receive,broken_send)
        with TestClient(transport,raise_server_exceptions=False) as client:
            client.post('/v1/chat/completions',json=dict(body(),stream=True))
            self.assertTrue(failed)
            self.assertFalse(client.get('/health').json()['busy'])
            self.assertEqual(client.post('/v1/chat/completions',json=body()).status_code,200)

    def test_reference_replay_is_operator_selected(self):
        fake=FAKE.replace("else:\n print", "else:\n assert p.get('verify_reference') is True\n print",1)
        with patch('server.vision_bundle.load',return_value={'model':'test','image_placeholder':'<|image_pad|>'}):
            app=create_app('unused',command=[sys.executable,'-c',fake],verify_reference=True)
        with TestClient(app) as client:
            self.assertTrue(client.get('/v1/capabilities').json()['reference_replay'])
            self.assertEqual(client.post('/v1/chat/completions',json=body()).status_code,200)
            self.assertEqual(client.post('/v1/chat/completions',json=dict(body(),verify_reference=False)).status_code,400)

    def test_minimum_encoder_geometry_refuses_undersized_or_unknown_bundles(self):
        with patch('server.vision_bundle.load', return_value={'model':'test','image_placeholder':'<image>'}):
            for geometry in ([224,128], [1024,128], [], [512,True], ['512',512], None):
                with self.subTest(geometry=geometry):
                    worker = FAKE.replace("{'vision':True}", repr({'vision':True,'image_geometry':geometry}))
                    app = create_app('unused', command=[sys.executable,'-c',worker], min_encoder_short_edge=512)
                    with self.assertRaisesRegex(RuntimeError, 'compiled encoder geometry'):
                        with TestClient(app):
                            self.fail('undersized or unknown bundle became ready')
            for invalid in (False, 0, -32, 512.0):
                with self.assertRaises(ValueError):
                    create_app('unused', min_encoder_short_edge=invalid)
            worker = FAKE.replace("{'vision':True}", repr({'vision':True,'image_geometry':[512,768]}))
            app = create_app('unused', command=[sys.executable,'-c',worker], min_encoder_short_edge=512)
            with TestClient(app) as client:
                self.assertTrue(client.get('/health').json()['ready'])
                self.assertEqual(client.get('/v1/capabilities').json()['min_encoder_short_edge'],512)

    def test_parent_cleans_probe_and_interrupted_request_scratch(self):
        code = '''import json,os,sys
from pathlib import Path
p=json.load(sys.stdin)
root=Path(p['work_dir'])
(root/'generated.so').write_bytes(b'diagnostic')
Path(sys.argv[1], 'probe' if p.get('probe') else 'request').write_text(str(root))
if p.get('probe'): print(json.dumps({'type':'complete'}),flush=True)
else: os._exit(1)
'''
        with tempfile.TemporaryDirectory() as evidence, patch('server.vision_bundle.load',
                return_value={'model':'test','image_placeholder':'<|image_pad|>'}):
            app=create_app('unused',command=[sys.executable,'-c',code,evidence])
            with TestClient(app) as client:
                self.assertFalse(Path((Path(evidence)/'probe').read_text()).exists())
                self.assertEqual(client.post('/v1/chat/completions',json=body()).status_code,500)
                self.assertFalse(Path((Path(evidence)/'request').read_text()).exists())
                self.assertFalse(client.get('/health').json()['busy'])

    def test_worker_failure_is_not_complete(self):
        async def check():
            worker=Worker('',1,1<<30,[sys.executable,'-c','print("not json")'])
            with self.assertRaises(RuntimeError):
                async for _ in worker.events({}):pass
            self.assertIsNone(worker.process)
        asyncio.run(check())
    def test_cancel_while_process_creation_returns_still_reaps(self):
        async def check():
            original=asyncio.create_subprocess_exec
            created=asyncio.Event();release=asyncio.Event();children=[]
            async def delayed(*args,**kwargs):
                process=await original(*args,**kwargs)
                children.append(process);created.set()
                await release.wait()
                return process
            worker=Worker('',1,1<<30,[sys.executable,'-c','import time;time.sleep(60)'])
            async def consume():
                async for event in worker.events({}):pass
            task=None
            try:
                with patch('server.vision_http.asyncio.create_subprocess_exec',side_effect=delayed):
                    task=asyncio.create_task(consume())
                    await asyncio.wait_for(created.wait(),5)
                    task.cancel();await asyncio.sleep(0)
                    self.assertFalse(task.done())
                    release.set()
                    with self.assertRaises(asyncio.CancelledError):await asyncio.wait_for(task,5)
                self.assertIsNotNone(children[0].returncode)
                self.assertIsNone(worker.process)
            finally:
                release.set()
                if task is not None:
                    if not task.done():task.cancel()
                    await asyncio.gather(task,return_exceptions=True)
                for child in children:
                    if child.returncode is None:child.kill()
                    await child.wait()
        asyncio.run(check())

    def test_cancel_reaps_worker_and_recovers(self):
        async def check():
            worker=Worker('',1,1<<30,[sys.executable,'-c','import time; print(\'{"type":"stage"}\',flush=True); time.sleep(60)'])
            events=worker.events({})
            self.assertEqual((await anext(events))['type'],'stage')
            process=worker.process
            await worker.stop()
            self.assertIsNotNone(process.returncode)
            with self.assertRaises(RuntimeError):await anext(events)
            worker.command=[sys.executable,'-c',FAKE]
            result=[e async for e in worker.events({'probe':True})]
            self.assertEqual(result[-1]['type'],'complete')
        asyncio.run(check())

if __name__=='__main__':unittest.main()
