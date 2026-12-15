"""Adapters for checked generated C sessions using the normal CKE CLI and HTTP lifecycle."""

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from server.session_v8 import SessionBusyError, SessionError, _longest_marker_prefix_len, truncate_stop_markers


class DiffusionBlocks:
    """Expose completed diffusion blocks without re-tokenizing the chat prompt."""

    combined_timing = True

    def __init__(self, native, capacity):
        self.native = native
        self.capacity = capacity

    def blocks(self, ids, budget, cancelled):
        width = self.native.state.block_rows
        padded = (budget + width - 1) // width * width
        result = self.native.generate_ids(ids, seed=41, budget=padded, should_cancel=cancelled)
        tokens = result["generated_ids"][:budget]
        for start in range(0, len(tokens), width):
            yield tokens[start:start + width], None, None


class BlockSession:
    """Translate verified blocks into the v8 single-flight session protocol."""

    use_chat_template = True

    def __init__(self, engine, tokenizer, template, eos):
        self.engine = engine
        self.tokenizer = tokenizer
        self.template = template
        self.eos = frozenset(eos)
        self.renderer_tokens = {
            key: tokenizer.id_to_token(idx)
            for key, idx in (("bos_token", 2), ("eos_token", 1), ("pad_token", 0))
        }
        self.lock = threading.Lock()
        self.cancelled = threading.Event()

    def default_min_new_tokens(self):
        return 0

    def format_chat_conversation(self, turns):
        from server.live import _render_with_chat_templates

        return _render_with_chat_templates(
            self.template,
            None,
            [dict(role=role, content=text) for role, text in turns],
            None,
            renderer_tokens=self.renderer_tokens,
        )

    def format_chat_prompt(self, text):
        return self.format_chat_conversation([("user", text)])

    def encode_prompt_once(self, text, context_length):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def count_tokens(self, text):
        return len(self.encode_prompt_once(text, None))

    def cancel(self):
        self.cancelled.set()

    def close(self):
        self.cancel()
        with self.lock:
            self.engine = None

    @staticmethod
    def validate_sampling(temperature, top_p):
        if temperature != 0 or top_p != 1:
            raise ValueError("This session supports greedy decoding only (temperature=0 and top_p=1)")

    def generate(
        self,
        system,
        user,
        *,
        max_tokens,
        temperature,
        top_p,
        on_token,
        flags=0,
        stop_on_text=(),
        stop_at_eos=False,
        prompt_ids=None,
    ):
        from tokenizers.decoders import DecodeStream

        self.validate_sampling(temperature, top_p)
        if system:
            raise SessionError(-1, "expected a rendered prompt")
        if not self.lock.acquire(False):
            raise SessionBusyError(-6, "session busy")
        try:
            if self.engine is None:
                raise SessionError(-7, "closed session")
            self.cancelled.clear()
            ids = list(prompt_ids) if prompt_ids is not None else self.encode_prompt_once(user, None)
            if not ids or max_tokens < 1 or len(ids) + max_tokens > self.engine.capacity:
                raise SessionError(-1, "prompt and output budget must fit context")
            stream = DecodeStream(skip_special_tokens=False)
            pending = ""
            count = blocks = 0
            start = time.monotonic()
            first = None

            def result(reason):
                now = time.monotonic()
                return dict(
                    prompt_tokens=len(ids),
                    generated_tokens=count,
                    stop_reason=reason,
                    prefill_time_ms=((first or now) - start) * 1000,
                    decode_time_ms=(now - (first or now)) * 1000,
                    verified_blocks=blocks,
                )

            for committed, _, _ in self.engine.blocks(ids, max_tokens, self.cancelled.is_set):
                # Diffusion returns a completed request. Charge its combined cost
                # to generation, otherwise only detokenization is timed as decode.
                first = first or (start if getattr(self.engine, "combined_timing", False) else time.monotonic())
                blocks += 1
                for token in committed:
                    if self.cancelled.is_set():
                        return result(3)
                    count += 1
                    if token in self.eos:
                        if pending and on_token(token, pending):
                            return result(4)
                        return result(1)
                    pending += stream.step(self.tokenizer, token) or ""
                    clean = truncate_stop_markers(pending, stop_on_text)
                    stopped = clean != pending
                    hold = (
                        0 if stopped or count == max_tokens else _longest_marker_prefix_len(clean, stop_on_text)
                    )
                    split = len(clean) - hold
                    pending = clean[split:]
                    if split and on_token(token, clean[:split]):
                        return result(4)
                    if stopped:
                        return result(1)
            return result(3 if self.cancelled.is_set() else 2)
        finally:
            self.lock.release()


def respond(session, prompt, *, max_tokens, temperature, top_p, show_stats, stop_on_text=(), **kwargs):
    from ck_chat import _escape_text_for_display

    parts = []

    def emit(token, piece):
        parts.append(piece)
        print(_escape_text_for_display(piece), end="", flush=True)

    try:
        result = session.generate(
            None,
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            on_token=emit,
            stop_on_text=stop_on_text or (),
        )
    except SessionError as exc:
        if exc.status != -1:
            raise
        print(str(exc), file=sys.stderr)
        return ""
    if show_stats:
        print("\n" + json.dumps(result), file=sys.stderr)
    return "".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "serve"))
    parser.add_argument("model", type=Path)
    parser.add_argument("--runtime", choices=("zaya", "sigma"), required=True)
    parser.add_argument("--context-len", type=int, default=512)
    parser.add_argument("--run", type=Path, help="Fresh directory for generated C and IR")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, choices=[0.0], default=0.0)
    parser.add_argument("--generate-visualizer", action="store_true")
    if sys.argv[1:2] == ["run"]:
        parser.add_argument("--prompt")
        parser.add_argument("--memory", action="store_true")
    else:
        parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    if not 0 < args.max_tokens < args.context_len <= 2048:
        parser.error("require 0 < max-tokens < context-len <= 2048")
    checkpoint = args.model.resolve()
    directory = (args.run or Path("build") / f"{args.runtime}-{time.time_ns()}").resolve()
    if args.runtime == "sigma":
        from version.v8.scripts.run_sigma_text_v8 import build_session, pinned_chat_source

        # Fixed replay profile, with a private tail for a partial last block.
        template = pinned_chat_source(checkpoint)
        directory.mkdir(parents=True)
        profile = argparse.Namespace(checkpoint=checkpoint, prompt_capacity=args.context_len,
                                     cache=args.context_len + 8, block=8, steps=16, guidance=1.0,
                                     threads=6, sampler="ddpm", isa="avx2")
        native = build_session(profile, directory, projection_backend="native")
        session = BlockSession(DiffusionBlocks(native, args.context_len), native.tokenizer, template, [2])
        session.renderer_tokens = {"bos_token": "<s>", "eos_token": "</s>"}
    else:
        from tokenizers import Tokenizer
        from scripts.zaya_checkpoint import prepare

        tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        template = (checkpoint / "chat_template.jinja").read_text()
        eos = json.loads((checkpoint / "generation_config.json").read_text())["eos_token_id"]
        print(f"Compiling generated BF16 decoder and Markov circuits in {directory}", file=sys.stderr, flush=True)
        session = BlockSession(prepare(checkpoint, directory, args.context_len), tokenizer, template, eos)
    try:
        if args.generate_visualizer:
            def visualize(folder):
                for src, dest in (
                    ("call.json", "lowered_prefill_call.json"),
                    ("layout.json", "layout_prefill.json"),
                ):
                    (folder / dest).symlink_to(src)
                _generate_visualizer_html(folder)

            from version.v8.scripts.ck_run_v8 import _generate_visualizer_html
            visualize(directory)
            if args.runtime == "zaya":
                visualize(directory / "markov")
                session.engine.on_prefill_build = visualize
        if args.command == "serve":
            import uvicorn
            from version.v8.scripts.ck_serve_v8 import create_app

            app = create_app(
                session,
                model=args.runtime,
                context_length=args.context_len,
                max_tokens=args.max_tokens,
                temperature=0,
                top_p=1,
                chat_template=template,
                renderer_tokens=session.renderer_tokens,
                stop_at_eos=True,
            )
            uvicorn.run(app, host="127.0.0.1", port=args.port)
        elif args.prompt is not None:
            prompt = session.format_chat_prompt(args.prompt)
            if session.count_tokens(prompt) + args.max_tokens > args.context_len:
                parser.error("prompt and output budget must fit context")
            respond(session, prompt, max_tokens=args.max_tokens, temperature=0, top_p=1, show_stats=True)
            print()
        else:
            from ck_chat import chat_loop

            chat_loop(
                session,
                temperature=0,
                max_tokens=args.max_tokens,
                memory_enabled=args.memory,
                generate_fn=respond,
            )
    finally:
        session.close()


if __name__ == "__main__":
    main()
