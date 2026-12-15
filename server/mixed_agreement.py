"""Single-token tutorial session for the standard CKE live HTTP app."""

from pathlib import Path
import tempfile
import numpy as np
from version.v8.examples.mixed_agreement import Model, VOCAB, dataset
from version.v8.scripts.ck_serve_v8 import create_app


class Session:
    def __init__(self, model):
        self.model = model

    def generate(self, system, user, *, on_token, **kwargs):
        scores = self.model.forward(user)
        token = int(scores.argmax())
        on_token(token, VOCAB[token])
        return dict(prompt_tokens=7, generated_tokens=1, stop_reason=1)

    def cancel(self):
        pass

    def close(self):
        pass


def serve(folder: Path, port: int):
    import uvicorn
    from fastapi.responses import JSONResponse

    with tempfile.TemporaryDirectory() as tmp:
        model = Model(Path(tmp), folder / "trained.npz")
        rows = [r for r in dataset() if r["held_out"]]
        actual = np.stack([model.forward(r["text"]) for r in rows])
        np.testing.assert_array_equal(actual, np.load(folder / "expected.npy", allow_pickle=False))
        print(f"Reload matched all {actual.size} logits", flush=True)
        app = create_app(
            Session(model),
            model="mixed-agreement",
            viz=False,
            chat_template="{{ messages[-1]['content'] }}",
            temperature=0,
            max_tokens=1,
            request_output_cap=1,
            request_prompt_byte_cap=256,
        )

        @app.middleware("http")
        async def validate_example(request, call_next):
            if request.method == "POST" and request.url.path.rstrip("/") in (
                "/v1/chat/completions",
                "/v1/responses",
            ):
                try:
                    body = await request.json()
                    if request.url.path.rstrip("/").endswith("responses"):
                        text = body["input"]
                    else:
                        messages = body["messages"]
                        if len(messages) != 1 or messages[0]["role"] != "user":
                            raise ValueError
                        text = messages[0]["content"]
                    if (
                        not isinstance(text, str)
                        or len(text.split()) != 7
                        or set(text.split()) - set(VOCAB)
                    ):
                        raise ValueError
                except (TypeError, ValueError, IndexError, KeyError):
                    return JSONResponse(
                        {
                            "error": {
                                "message": "Use one seven-word prompt from the tutorial vocabulary"
                            }
                        },
                        status_code=400,
                    )
            return await call_next(request)

        uvicorn.run(app, host="127.0.0.1", port=port)
