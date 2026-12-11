"""Single-arena loopback SSE adapter for the checked INTELLECT-3 text reader."""

import asyncio
import json
import logging
import threading

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from version.v8.scripts.intellect3_chat_v8 import generate_request


class TextRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    prompt: str = Field(min_length=1, max_length=65536)
    max_new_tokens: int = Field(default=32, ge=1, le=2048)


def make_app(chat, capacity, get_rows):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    arena = threading.Lock()

    @app.post("/generate")
    async def generate(request: TextRequest, connection: Request):
        try:
            prepared = chat.prepare(request.prompt)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if len(prepared[1]) + request.max_new_tokens - 1 > capacity:
            raise HTTPException(422, "prompt and decode budget exceed cache capacity")
        if not arena.acquire(blocking=False):
            raise HTTPException(409, "direct-mapped arena is busy")

        loop = asyncio.get_running_loop()
        events = asyncio.Queue()
        cancelled = threading.Event()

        def send(event, data):
            loop.call_soon_threadsafe(events.put_nowait, (event, data))

        def run():
            try:
                from tokenizers.decoders import DecodeStream

                decoder = DecodeStream(skip_special_tokens=False)

                def on_token(token):
                    delta = decoder.step(chat.tokenizer, token)
                    send("token", {"id": token, "text": delta or ""})

                result = generate_request(chat, prepared, capacity, request.max_new_tokens, get_rows,
                                          should_cancel=cancelled.is_set, on_token=on_token)
                if result["finish_reason"] == "cancelled":
                    logging.getLogger("uvicorn.error").info(
                        "INTELLECT-3 request cancelled after %d consumed positions",
                        result["consumed_positions"])
            except Exception:
                logging.getLogger(__name__).exception("direct-mapped generation failed")
                outcome = ("error", {"error": "generated execution failed"})
            else:
                outcome = ("done", result)
            finally:
                arena.release()
            send(*outcome)

        # Keep all native calls for a request on one worker, even if the socket disconnects.
        worker = loop.run_in_executor(None, run)

        async def stream():
            try:
                while True:
                    try:
                        event, data = await asyncio.wait_for(events.get(), timeout=0.1)
                    except TimeoutError:
                        if await connection.is_disconnected():
                            break
                        continue
                    yield f"event: {event}\ndata: {json.dumps(data)}\n\n"
                    if event in ("done", "error"):
                        break
            finally:
                cancelled.set()
                # The worker owns the lock until it returns from its current native call.
                await asyncio.shield(worker)

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app
