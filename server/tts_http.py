"""Local, single-flight WAV synthesis for an already loaded speech session."""
from threading import Lock
from typing import Literal

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field, ConfigDict


class SpeechRequest(BaseModel):
    model: str
    input: str = Field(min_length=1, max_length=4096)
    voice: Literal["default"] = "default"
    response_format: Literal["wav"] = "wav"

    model_config = ConfigDict(extra="forbid")


def create_app(model, synthesize_wav):
    from server import warn_legacy_http
    warn_legacy_http("tts")
    app = FastAPI()
    busy = Lock()

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model, "object": "model", "owned_by": "cke"}]}

    @app.post("/v1/audio/speech")
    def speech(request: SpeechRequest):
        if request.model != model:
            raise HTTPException(404, "Unknown speech model")
        if not request.input.strip():
            raise HTTPException(400, "Supply nonempty text")
        if not busy.acquire(False):
            raise HTTPException(503, "Speech session busy")
        try:
            audio = synthesize_wav(request.input)
            return Response(content=audio, media_type="audio/wav", headers={"Cache-Control": "no-store"})
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        except RuntimeError as error:
            raise HTTPException(500, "Speech generation failed to complete") from error
        finally:
            busy.release()

    return app
