"""Single-flight local decision scoring with operator-configured questions."""
from threading import Lock

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field


class State(BaseModel):
    model_config = ConfigDict(extra="forbid")
    state: str = Field(min_length=1, max_length=8192)


def create_app(score):
    from server import warn_legacy_http
    warn_legacy_http("decision")
    app = FastAPI()
    busy = Lock()

    @app.post("/v1/decisions")
    def decisions(request: State):
        if not request.state.strip():
            raise HTTPException(400, "Supply nonempty state")
        if not busy.acquire(False):
            raise HTTPException(503, "Decision session busy")
        try:
            return score(request.state)
        finally:
            busy.release()

    return app
