"""Experimental, loopback-only, one-request-at-a-time vision HTTP adapter."""
import argparse
import anyio
import asyncio
from contextlib import asynccontextmanager, aclosing
import json
from pathlib import Path
import signal
import sys
import tempfile
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from server.vision_input import prepare_vision_input, ImagePart, TextPart, VisionInputError


def validate(body, model, marker, *, schemas=None):
    if not isinstance(body, dict) or set(body) - {
        'model','messages','max_tokens','stream','temperature','stream_options','tools','tool_choice',
    }:
        raise ValueError('unsupported request fields; tools are not supported')
    if body.get('model') != model or type(body.get('stream',False)) is not bool:
        raise ValueError('invalid model or stream')
    if not schemas and (('tool_choice' in body and body['tool_choice'] != 'none') or (
        'tools' in body and (body.get('tool_choice') != 'none' or not isinstance(body['tools'],list))
    )):
        raise ValueError('tool execution is not supported')
    if 'stream_options' in body:
        options = body['stream_options']
        if (not body.get('stream') or not isinstance(options,dict)
                or set(options) != {'include_usage'} or type(options['include_usage']) is not bool):
            raise ValueError('invalid stream options')
    budget=body.get('max_tokens',64)
    if type(budget) is not int or not 1 <= budget <= 1024 or body.get('temperature',0) != 0:
        raise ValueError('greedy generation requires temperature zero and 1–1024 output tokens')
    messages=body.get('messages')
    if not isinstance(messages,list) or not 1 <= len(messages) <= 32:
        raise ValueError('one to 32 messages required')
    if schemas:
        from server.vision_tools import history
        messages, pairs = history(messages, schemas, marker)
    flat=[]; lengths=[]
    for message in messages:
        if not isinstance(message,dict) or set(message)!={'role','content'} or message['role'] not in ('system','user','assistant'):
            raise ValueError('unsupported message')
        content=message['content']
        parts=[{'type':'text','text':content}] if isinstance(content,str) else content
        if not isinstance(parts,list): raise ValueError('invalid content')
        if message['role'] != 'user' and any(p.get('type') in ('image_url','input_image') for p in parts if isinstance(p,dict)):
            raise ValueError('images must belong to user messages')
        lengths.append(len(parts));flat.extend(parts)
    parsed=prepare_vision_input(flat)
    images=[p for p in parsed.parts if isinstance(p,ImagePart)]
    if len(images)!=1: raise ValueError('exactly one image required in supplied history')
    normalized=[];offset=0
    for message,n in zip(messages,lengths):
        content=[]
        for part in parsed.parts[offset:offset+n]:
            if isinstance(part,TextPart):
                if marker in part.text: raise ValueError('reserved image placeholder in text')
                content.append({'type':'text','text':part.text})
            else: content.append({'type':'image'})
        normalized.append({'role':message['role'],'content':content});offset+=n
    if schemas:
        for index, item in pairs.items():
            normalized.insert(index, item)
    return normalized,images[0],budget


class Worker:
    def __init__(self, profile, threads, memory, command=None):
        self.command=command or [sys.executable,'-m','server.vision_worker',str(profile)]
        self.threads=threads;self.memory=memory
        self.busy=False;self.process=None;self.request_id=None;self.cancelled=False

    async def stop(self):
        process=self.process
        if process is not None and process.returncode is None:
            try: __import__('os').killpg(process.pid,signal.SIGTERM)
            except ProcessLookupError: pass
            try: await asyncio.wait_for(process.wait(),2)
            except asyncio.TimeoutError:
                try: __import__('os').killpg(process.pid,signal.SIGKILL)
                except ProcessLookupError: pass
                await process.wait()

    async def events(self,payload):
        payload=dict(payload,threads=self.threads,address_space_bytes=self.memory)
        if self.cancelled: raise RuntimeError("request cancelled")
        data=json.dumps(payload,ensure_ascii=False).encode()
        if len(data)>256*1024: raise ValueError('worker input too large')
        launch=None
        try:
            launch=asyncio.create_task(asyncio.create_subprocess_exec(*self.command,stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.DEVNULL,start_new_session=True,limit=128*1024))
            self.process=await asyncio.shield(launch)
            if self.cancelled: raise RuntimeError("request cancelled")
            self.process.stdin.write(data);await self.process.stdin.drain();self.process.stdin.close()
            terminal=None;event_bytes=0
            while line:=await self.process.stdout.readline():
                event_bytes+=len(line)
                if event_bytes>8*1024*1024: raise ValueError("worker output exceeds budget")
                event=json.loads(line)
                if terminal is not None or not isinstance(event,dict) or event.get('type') not in ('stage','delta','complete','error'):
                    raise ValueError('invalid worker protocol')
                if event['type'] in ('complete','error'): terminal=event
                else: yield event
            status=await self.process.wait()
            if terminal is None or (status and terminal['type']=='complete'):
                raise ValueError('worker exited without successful terminal event')
            yield terminal
        except Exception as error:
            raise RuntimeError("vision worker protocol failed") from error
        finally:
            with anyio.CancelScope(shield=True):
                if launch is not None and self.process is None:
                    # Retain ownership even when cancellation races process creation.
                    try: self.process=await launch
                    except Exception: pass
                await self.stop();self.process=None


class OwnedStreamingResponse(StreamingResponse):
    """Keep admission owned even if transport fails before iteration starts."""
    def __init__(self, content, cleanup, **kwargs):
        super().__init__(content, **kwargs)
        self.cleanup = cleanup

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    await self.cleanup()


def create_app(profile, *, threads=4, memory=32<<30, command=None, verify_reference=False,
               min_encoder_short_edge=None):
    from server.vision_bundle import RADIO_SCHEMA, load
    if min_encoder_short_edge is not None and (
        type(min_encoder_short_edge) is not int or min_encoder_short_edge <= 0
    ):
        raise ValueError('minimum encoder short edge must be a positive integer')
    pinned=load(profile)
    if verify_reference and pinned.get('schema') == RADIO_SCHEMA:
        raise ValueError('reference replay is not supported by the Nemotron vision profile')
    worker=Worker(profile,threads,memory,command)
    readiness={}
    @asynccontextmanager
    async def lifespan(app):
        with tempfile.TemporaryDirectory(prefix='cke-vision-probe-') as scratch:
            async with asyncio.timeout(300), aclosing(worker.events({'probe':True, 'work_dir':scratch})) as events:
                async for event in events:
                    if event['type']=='complete':
                        readiness.update(event)
                        readiness['server_instance_id']=uuid.uuid4().hex
                        readiness['reference_replay']=verify_reference
                    elif event['type']=='error': raise RuntimeError('vision preflight failed')
        if not readiness: raise RuntimeError('missing preflight result')
        if min_encoder_short_edge is not None:
            caps = readiness.get('capabilities')
            geometry = caps.get('image_geometry') if isinstance(caps, dict) else None
            if (not isinstance(geometry, list) or len(geometry) != 2
                    or any(type(value) is not int or value <= 0 for value in geometry)):
                raise RuntimeError('vision preflight did not report valid compiled encoder geometry')
            width, height = geometry
            if min(width, height) < min_encoder_short_edge:
                raise RuntimeError(f'compiled encoder geometry {width}x{height} falls below the '
                                   f'{min_encoder_short_edge}-pixel minimum short edge')
            readiness['min_encoder_short_edge'] = min_encoder_short_edge
        try:
            yield
        finally:
            with anyio.CancelScope(shield=True):
                await worker.stop()
    from server import warn_legacy_http
    warn_legacy_http("reader")
    app=FastAPI(lifespan=lifespan)
    def error(code,message,status):return JSONResponse({'error':{'code':code,'message':message}},status_code=status)
    @app.get('/health')
    async def health():return {'ready':bool(readiness),'busy':worker.busy,'resident':False}
    @app.get('/v1/models')
    async def models():return {'object':'list','data':[{'id':pinned['model'],'object':'model'}]}
    @app.get('/v1/capabilities')
    async def capabilities():return readiness
    @app.delete('/v1/requests/{request_id}')
    async def cancel(request_id:str):
        if worker.request_id!=request_id:return error('not_found','No active request with this ID',404)
        worker.cancelled=True
        await worker.stop()
        return {'request_id':request_id,'status':'cancellation_requested'}
    @app.post('/v1/chat/completions')
    async def chat(request:Request):
        if worker.busy:return error('busy','One active request supported; retry after completion',429)
        worker.cancelled=False
        worker.busy=True;worker.request_id='vision-'+uuid.uuid4().hex
        rid=worker.request_id;directory=None;transferred=False
        created=int(time.time())
        async def release():
            with anyio.CancelScope(shield=True):
                await worker.stop()
                if directory:directory.cleanup()
                worker.busy=False;worker.request_id=None
        try:
            raw=bytearray()
            async with asyncio.timeout(30):
                async for chunk in request.stream():
                    if len(raw)+len(chunk)>12*1024*1024:return error('body_limit','Upload exceeds 12 MiB',413)
                    raw.extend(chunk)
            body=json.loads(raw)
            schemas = None
            if isinstance(body, dict) and body.get('tools') and body.get('tool_choice') != 'none':
                from server.vision_tools import declarations, parse_call
                if ('decoder/tool_protocol.json' not in pinned.get('files', {})
                        or readiness.get('capabilities', {}).get('tools') is not True
                        or readiness.get('bundle_identity') != pinned['identity']):
                    raise ValueError('unverified tool profile')
                schemas = declarations(body, pinned['image_placeholder'])
            messages,image,budget=validate(body,pinned['model'],pinned['image_placeholder'],schemas=schemas)
            directory=tempfile.TemporaryDirectory(prefix='cke-vision-')
            path=Path(directory.name)/('image.png' if image.mime_type=='image/png' else 'image.jpg')
            path.write_bytes(image.data)
            payload={'messages':messages,'image_path':str(path),'max_tokens':budget,
                     'verify_reference':verify_reference,'work_dir':directory.name}
            if schemas:
                payload.update(tools=body['tools'], bundle_identity=pinned['identity'])

            def answer(text, event):
                if schemas and event['finish_reason'] == 'stop':
                    try:
                        call = parse_call(text, schemas)
                    except ValueError as exc:
                        raise RuntimeError('invalid tool output') from exc
                    if call:
                        return {'role':'assistant','content':None,'tool_calls':[call]}, 'tool_calls'
                return {'role':'assistant','content':text}, event['finish_reason']

            def completion(text,event):
                message, reason = answer(text, event)
                return {'id':rid,'object':'chat.completion','model':pinned['model'],'created':created,
                    'choices':[{'index':0,'message':message,'finish_reason':reason}],
                    'usage':event['usage'],'cke_evidence':event.get('evidence')}
            async def stream():
                options = body.get('stream_options')
                envelope = {'id':rid,'object':'chat.completion.chunk','model':pinned['model'],'created':created}
                buffered = []
                events=worker.events(payload)
                try:
                    async for event in events:
                        if event['type']=='stage':yield ': native stage\n\n';continue
                        if event['type']=='delta':
                            if schemas:
                                buffered.append(event['text'])
                                continue
                            value=dict(envelope,choices=[{'index':0,'delta':{'content':event['text']},'finish_reason':None}])
                        elif event['type']=='complete':
                            reason = event['finish_reason']
                            if schemas:
                                delta, reason = answer(''.join(buffered), event)
                                if reason == 'tool_calls':
                                    delta['tool_calls'][0]['index'] = 0
                                chunk = dict(envelope, choices=[{'index':0,'delta':delta,'finish_reason':None}])
                                if options and options['include_usage']:
                                    chunk['usage'] = None
                                yield 'data: '+json.dumps(chunk)+'\n\n'
                            value=dict(envelope,choices=[{'index':0,'delta':{},'finish_reason':reason}],
                                       cke_evidence=event.get('evidence'))
                            if options is None: value['usage']=event['usage']
                        else:value={'error':event}
                        if options and options['include_usage'] and 'choices' in value:
                            value['usage']=None
                        yield 'data: '+json.dumps(value)+'\n\n'
                        if event['type']=='complete' and options and options['include_usage']:
                            yield 'data: '+json.dumps(dict(envelope,choices=[],usage=event['usage']))+'\n\n'
                    yield 'data: [DONE]\n\n'
                except Exception:
                    yield 'data: {"error":{"code":"worker_failed"}}\n\n'
                finally:
                    with anyio.CancelScope(shield=True):
                        await events.aclose()
            if body.get('stream',False):
                transferred=True
                return OwnedStreamingResponse(stream(),release,media_type='text/event-stream',headers={'X-Request-ID':rid})
            async def collect():
                text=''
                async with aclosing(worker.events(payload)) as events:
                    async for event in events:
                        if event['type']=='delta':text+=event['text']
                        elif event['type']=='error':return error(event['code'],event['message'],400 if event['code']=='context_length_exceeded' else 500)
                        elif event['type']=='complete':return JSONResponse(completion(text,event),headers={'X-Request-ID':rid})
            task=asyncio.create_task(collect())
            try:
                while not task.done():
                    await asyncio.wait({task},timeout=.1)
                    if await request.is_disconnected():
                        task.cancel();await worker.stop()
                        return error('disconnected','Client disconnected',499)
                return await task
            finally:
                if not task.done():task.cancel()
                await asyncio.gather(task,return_exceptions=True)
        except (ValueError,VisionInputError):return error('invalid_request','Invalid or unsupported vision request',400)
        except TimeoutError:return error('upload_timeout','Upload timed out',408)
        except Exception:return error('worker_failed','Vision worker failed; state discarded',500)
        finally:
            if not transferred:await release()
    return app


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',required=True);parser.add_argument('--port',type=int,default=8120)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--min-encoder-short-edge', type=int,
                        help='Refuse startup if either compiled encoder dimension is below this pixel count')
    parser.add_argument('--verify-reference',action='store_true',help='Replay direct generated prefill and require exact initial logits; adds work')
    args=parser.parse_args()
    if args.threads<1:parser.error('threads must be positive')
    if args.min_encoder_short_edge is not None and args.min_encoder_short_edge <= 0:
        parser.error('minimum encoder short edge must be positive')
    import uvicorn
    uvicorn.run(create_app(args.profile, threads=args.threads, verify_reference=args.verify_reference,
                           min_encoder_short_edge=args.min_encoder_short_edge),
                host='127.0.0.1', port=args.port, timeout_graceful_shutdown=5)

if __name__=='__main__':main()
