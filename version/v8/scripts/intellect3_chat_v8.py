"""Publisher text input and stop policy for the direct-mapped INTELLECT-3 CLI."""

import hashlib
import json
import resource
import time

REVISION = "ff39d4a4688989f3f28868923d030c28e1b7d81c"
ASSET_HASHES = {
    "chat_template.jinja": "f78fc4f93cf843b7dc1eb2d0d5f8f681cebc348eb79c2a3d24b6930fcf3a5577",
    "tokenizer.json": "840a2be2f18847f07571118fb785c9bde4726991852229d98469e421bf5d1064",
    "generation_config.json": "3270a74f3d0a19c95174ca40be68303a564419842da5436c4c459df72fe4db98",
}
GGUF_TOKENIZER_FIELDS = {"tokenizer.ggml.tokens", "tokenizer.ggml.add_bos_token",
                         "tokenizer.ggml.add_eos_token", "tokenizer.ggml.bos_token_id",
                         "tokenizer.ggml.eos_token_id"}
MARKERS = {"<|im_start|>": 151333, "<|im_end|>": 151334, "<|endoftext|>": 151329}


class PublisherChat:
    def __init__(self, assets, metadata):
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        data = {}
        for name, expected in ASSET_HASHES.items():
            data[name] = (assets / name).read_bytes()
            if hashlib.sha256(data[name]).hexdigest() != expected:
                raise ValueError(f"INTELLECT-3 publisher asset hash mismatch: {name}")
        self.tokenizer = Tokenizer.from_str(data["tokenizer.json"].decode("utf-8"))
        self.template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
            data["chat_template.jinja"].decode("utf-8"))
        self.stop_ids = frozenset(json.loads(data["generation_config.json"])["eos_token_id"])
        tokens = metadata.get("tokenizer.ggml.tokens", [])
        for marker, token in MARKERS.items():
            if (self.tokenizer.token_to_id(marker) != token or
                    len(tokens) <= token or tokens[token] != marker):
                raise ValueError(f"INTELLECT-3 publisher and GGUF token mapping differs: {marker}")
        if any(metadata.get(f"tokenizer.ggml.add_{kind}_token") for kind in ("bos", "eos")):
            raise ValueError("INTELLECT-3 publisher chat does not add implicit BOS or EOS")
        if (metadata.get("tokenizer.ggml.eos_token_id") not in self.stop_ids
                or metadata.get("tokenizer.ggml.bos_token_id") != 151331):
            raise ValueError("unexpected INTELLECT-3 GGUF BOS/EOS metadata")

    def prepare(self, prompt):
        if not prompt.strip() or any(marker in prompt for marker in MARKERS):
            raise ValueError("expected nonempty user text without chat control markers")
        rendered = self.template.render(messages=[{"role": "user", "content": prompt}],
                                        add_generation_prompt=True)
        return rendered, self.tokenizer.encode(rendered, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=False)


def generate_request(chat, prepared, capacity, budget, get_rows, *,
                     should_cancel=None, on_token=None):
    """Start at position zero; generated attention overwrites the live cache prefix."""
    rendered, prompt_ids = prepared
    if not prompt_ids or budget < 1 or len(prompt_ids) + budget - 1 > capacity:
        raise ValueError("INTELLECT-3 prompt and decode budget exceed cache capacity")
    before = resource.getrusage(resource.RUSAGE_SELF)
    started = time.perf_counter()
    ids = []
    consumed = 0
    reason = "length"
    stop_token = None
    rows = get_rows(prompt_ids, greedy_steps=budget - 1)
    try:
        for _ in prompt_ids:
            if should_cancel is not None and should_cancel():
                break
            row = next(rows)
            consumed += 1
        prefill = time.perf_counter() - started
        if consumed < len(prompt_ids):
            reason = "cancelled"
        else:
            for index in range(budget):
                if should_cancel is not None and should_cancel():
                    reason = "cancelled"
                    break
                if index:
                    row = next(rows)
                    consumed += 1
                    if should_cancel is not None and should_cancel():
                        reason = "cancelled"
                        break
                token = int(row.argmax())
                if token in chat.stop_ids:
                    reason = "stop"
                    stop_token = token
                    break
                ids.append(token)
                if on_token is not None:
                    on_token(token)
    finally:
        rows.close()
    elapsed = time.perf_counter() - started
    after = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "text": chat.decode(ids), "rendered_prompt": rendered, "prompt_ids": prompt_ids,
        "generated_ids": ids,
        "finish_reason": reason, "stop_token_id": stop_token, "context_capacity": capacity,
        "consumed_positions": consumed,
        "prefill_seconds": prefill, "decode_seconds": elapsed - prefill, "elapsed_seconds": elapsed,
        "peak_rss_kib": after.ru_maxrss, "minor_faults": after.ru_minflt - before.ru_minflt,
        "major_faults": after.ru_majflt - before.ru_majflt,
    }
