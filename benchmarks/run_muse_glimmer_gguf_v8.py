"""Experimental CPU benchmark and text bring-up for Unsloth Muse Glimmer 1.5 GGUFs.

Direct GGUF mapping, CKE kernels, single-sequence greedy decoding. This is
independent of the safetensors BF16 circuit and its numerical certification.
"""

import argparse
import ctypes as ct
import datetime
import json
from pathlib import Path

import numpy as np

if __package__:
    from .native_feedback import GreedyTrace
else:
    from native_feedback import GreedyTrace

ROOT = Path(__file__).resolve().parents[1]


# GGML weight type -> CKE provider suffix and activation storage.
PROJECTIONS = {
    "Q4_K": ("q4_k_q8_k", "q8_k"),
    "Q5_K": ("q5_k", "f32"),
    "Q6_K": ("q6_k_q8_k", "q8_k"),
    "Q8_0": ("q8_0_q8_0", "q8_0"),
    "BF16": ("bf16", "f32"),
    **{kind: (kind.lower() + "_ordered", "f32") for kind in ("IQ1_S", "IQ1_M", "Q2_K", "IQ4_XS")},
    "NVFP4": ("nvfp4_q8_0", "q8_0"),
    **{
        kind: (kind.lower() + "_q8_k", "q8_k")
        for kind in ("IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "Q3_K")
    },
}


def bind_engine(path):
    lib = ct.CDLL(str(path))
    ptr, integer, real = ct.c_void_p, ct.c_int, ct.c_float
    for name, signature in {
        "quantize_batch_q8_k": [ptr, ptr, integer, integer],
        "quantize_batch_q8_0": [ptr, ptr, integer, integer],
        "rmsnorm_forward": [ptr] * 4 + [integer] * 3 + [real],
        "swiglu_forward": [ptr, ptr, integer, integer],
        "rope_precompute_cache_llama_cpu": [ptr, ptr, integer, integer, real, integer, ptr, real],
        "rope_forward_qk_pairwise_llama_cpu": [ptr] * 4 + [integer] * 7,
        "attention_gqa_ring_append_f32": [ptr] * 6 + [integer] * 6,
    }.items():
        fn = getattr(lib, name)
        fn.argtypes = signature
        fn.restype = None
    return lib


def check_weights(reader):
    """Check every native kernel's input extent before passing raw pointers."""
    fields = reader.fields
    if fields["general.architecture"].contents() != "muse-glimmer":
        raise ValueError("expected muse-glimmer GGUF")
    meta = {
        k.removeprefix("muse-glimmer."): v.contents()
        for k, v in fields.items()
        if k.startswith("muse-glimmer.")
    }
    for key, expected in {
        "block_count": 52,
        "embedding_length": 6656,
        "feed_forward_length": 19968,
        "attention.head_count": 32,
        "attention.head_count_kv": 2,
        "attention.key_length": 128,
        "attention.value_length": 128,
        "attention.sliding_window": 2048,
        "attention.sliding_window_pattern": [True, True, True, False] * 13,
        "context_length": 1048576,
    }.items():
        if meta.get(key) != expected:
            raise ValueError(f"unsupported Muse Glimmer 1.5 {key}")
    for key in (
        "logit_scale",
        "final_logit_softcapping",
        "rope.freq_base",
        "attention.layer_norm_rms_epsilon",
    ):
        value = meta.get(key)
        if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"invalid Muse Glimmer {key}")
    weights = {t.name: t for t in reader.tensors}

    import gguf

    kinds, scales, arrays = {}, {}, {}

    def require(name, rows, cols=None):
        tensor = weights.get(name + ".weight")
        if tensor is None:
            raise ValueError(f"missing {name}.weight")
        kind = tensor.tensor_type.name
        if cols:
            if name == "token_embd" and kind == "NVFP4":
                raise ValueError("expected Q8_0 embeddings for Muse NVFP4")
            if kind not in PROJECTIONS:
                raise ValueError(f"unsupported {kind} for {name}")
            block, size = gguf.GGML_QUANT_SIZES[tensor.tensor_type]
            shape = (rows, cols // block * size)
            dtype = np.uint8
            kinds[name] = kind
            if kind == "NVFP4":
                scale = weights.get(name + ".scale")
                if (
                    scale is None
                    or scale.data.dtype != np.float32
                    or scale.data.size != 1
                    or not np.isfinite(scale.data.item())
                    or scale.data.item() <= 0
                ):
                    raise ValueError(f"invalid NVFP4 scale for {name}")
                scales[name] = scale.data.item()
        else:
            kind, shape, dtype = "F32", (rows,), np.float32
        # Some Unsloth requants pad every GGML shape to rank four with
        # outer singleton dimensions. Never flatten a transposed matrix.
        data = tensor.data.squeeze()
        if (
            tensor.tensor_type.name != kind
            or data.shape != shape
            or data.dtype != dtype
            or not data.flags.c_contiguous
        ):
            raise ValueError(f"expected {kind} {name}.weight with storage shape {shape}")

        arrays[name] = data

    require("token_embd", 202048, 6656)
    require("output", 202048, 6656)
    require("output_norm", 6656)
    for i in range(52):
        prefix = f"blk.{i}."
        for norm in ("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"):
            require(prefix + norm, 6656)
        for proj in ("attn_k", "attn_q"):
            require(prefix + proj + "_norm", 128)
        for name, rows, cols in (
            ("attn_q", 4096, 6656),
            ("attn_k", 256, 6656),
            ("attn_v", 256, 6656),
            ("attn_gate", 4096, 6656),
            ("attn_output", 6656, 4096),
            ("ffn_gate", 19968, 6656),
            ("ffn_up", 19968, 6656),
            ("ffn_down", 6656, 19968),
        ):
            require(prefix + name, rows, cols)
    return meta, kinds, scales, arrays


class Decoder:
    match_q4 = False

    def __init__(self, reader, lib, capacity, *, match_q4=False):
        self.meta, self.kinds, self.scales, self.w = check_weights(reader)
        if not 1 <= capacity <= self.meta["context_length"]:
            raise ValueError("invalid token budget")
        if match_q4:
            if set(self.kinds.values()) != {"Q4_K"} or capacity > 11008:
                raise ValueError("Q4 replay requires Q4_K matrices and at most 11008 tokens")
            self._bind_replay_q4(lib)
        self.match_q4 = match_q4
        self.lib = lib
        self.capacity = capacity
        self.pos = 0
        self.eps = self.meta["attention.layer_norm_rms_epsilon"]
        self.ones = np.ones(6656, np.float32)
        self.rope = np.empty((2, capacity, 64), np.float32)
        lib.rope_precompute_cache_llama_cpu(
            self.rope[0].ctypes.data,
            self.rope[1].ctypes.data,
            capacity,
            128,
            self.meta["rope.freq_base"],
            128,
            None,
            1.0,
        )
        self.sliding = self.meta["attention.sliding_window_pattern"]
        window = self.meta["attention.sliding_window"]
        self.cache = [
            np.empty((2, 2, min(window, capacity) if swa else capacity, 128), np.float32)
            for swa in self.sliding
        ]

    @staticmethod
    def _bind_replay_q4(lib):
        ptr, integer = ct.c_void_p, ct.c_int
        for name, signature in {
            "rmsnorm_forward_llama_production_parallel_dispatch": [ptr]*4 + [integer]*3 + [ct.c_float],
            "quantize_batch_q8_k_parallel_dispatch": [ptr]*2 + [integer]*2,
            "recurrent_sigmoid_forward_ggml": [ptr]*2 + [integer]*2,
            "swiglu_forward_ggml": [ptr]*2 + [integer]*2,
            "attention_forward_causal_head_major_gqa_flash_strided_f16kv_fp32_workspace":
                [ptr]*4 + [integer]*6 + [ptr, ct.c_size_t],
            "attention_forward_decode_head_major_gqa_flash_f16kv_fp32": [ptr]*4 + [integer]*6,
        }.items():
            fn = getattr(lib, name)
            fn.argtypes = signature
            fn.restype = None

        tiled = lib.attention_forward_causal_head_major_gqa_prefill_append_f16cache_qtile64_window
        tiled.argtypes = [ptr]*4 + [integer]*8
        tiled.restype = integer
        split = lib.ck_attention_decode_f16kv_fp32_partitioned
        split.argtypes = [ptr]*4 + [integer]*6
        split.restype = integer

    def _replay_attention(self, i, q, k, v, gate):
        rows = len(q)
        cache = self.cache[i]
        capacity = cache.shape[2]
        past = min(self.pos, capacity)
        stop = past + rows
        # Keep the preceding window until every query in the append has read
        # its own prefix. Full chunks advance by a multiple of the 64-key tile.
        if stop > capacity:
            live = np.empty((2, 2, stop, 128), np.float32)
            live[:, :, :past] = cache[:, :, :past]
        else:
            live = cache
        keys, values = live
        keys[:, past:stop] = k.reshape(rows, 2, 128).transpose(1, 0, 2)
        values[:, past:stop] = v.reshape(rows, 2, 128).transpose(1, 0, 2)
        if rows >= 64:
            heads = np.ascontiguousarray(q.reshape(rows, 32, 128).transpose(1, 0, 2))
            result = np.empty_like(heads)
            halves = live[:, :, :stop].astype(np.float16, order="C")
            status = self.lib.attention_forward_causal_head_major_gqa_prefill_append_f16cache_qtile64_window(
                heads.ctypes.data, halves[0].ctypes.data, halves[1].ctypes.data, result.ctypes.data,
                32, 2, rows, past, stop, 128, 128, capacity,
            )
            if status:
                raise RuntimeError(f"Q4 tiled attention failed ({status})")
            out = np.ascontiguousarray(result.transpose(1, 0, 2)).reshape(rows, -1)
        elif rows == 1 and self.pos >= 256:
            out = np.empty_like(q)
            start = max(0, stop - capacity)
            status = self.lib.ck_attention_decode_f16kv_fp32_partitioned(
                q.ctypes.data, keys[:, start:].ctypes.data, values[:, start:].ctypes.data,
                out.ctypes.data, 32, 2, stop-start, keys.shape[1], 128, self.pos + 1,
            )
            if status:
                raise RuntimeError(f"Q4 partitioned attention failed ({status})")
        elif past:
            out = np.empty_like(q)
            for j in range(rows):
                end = past + j + 1
                start = max(0, end - capacity)
                self.lib.attention_forward_decode_head_major_gqa_flash_f16kv_fp32(
                    q[j].ctypes.data, keys[:, start:].ctypes.data, values[:, start:].ctypes.data,
                    out[j].ctypes.data, 32, 2, end-start, keys.shape[1], 128, 128,
                )
        else:
            # Only convert the live prefix, never the uninitialized suffix.
            heads = np.ascontiguousarray(q.reshape(rows, 32, 128).transpose(1, 0, 2))
            kh = np.ascontiguousarray(keys[:, :rows])
            vh = np.ascontiguousarray(values[:, :rows])
            result = np.empty_like(heads)
            scratch = np.empty((2, *kh.shape), np.float32)
            self.lib.attention_forward_causal_head_major_gqa_flash_strided_f16kv_fp32_workspace(
                heads.ctypes.data, kh.ctypes.data, vh.ctypes.data, result.ctypes.data,
                32, 2, rows, 128, 128, rows, scratch.ctypes.data, scratch.nbytes,
            )
            out = np.ascontiguousarray(result.transpose(1, 0, 2)).reshape(rows, -1)
        if live is not cache:
            cache[:] = live[:, :, -capacity:]
        sigmoid = np.empty_like(gate)
        self.lib.recurrent_sigmoid_forward_ggml(gate.ctypes.data, sigmoid.ctypes.data, rows, 4096)
        out *= sigmoid
        return out

    def norm(self, x, gamma, eps):
        y = np.empty_like(x)
        width = gamma.size
        norm = (self.lib.rmsnorm_forward_llama_production_parallel_dispatch
                if self.match_q4 else self.lib.rmsnorm_forward)
        norm(
            x.ctypes.data,
            gamma.ctypes.data,
            y.ctypes.data,
            None,
            x.size // width,
            width,
            width,
            eps,
        )
        return y

    def project(self, x, *names):
        rows, width = x.shape
        inputs = {"f32": x}
        outputs = []
        for name in names:
            w = self.w[name]
            kind = self.kinds[name]
            suffix, activation = PROJECTIONS[kind]
            if activation not in inputs:
                # Share a pack across Q/K/V/gate or gate/up, even for mixed weights.
                block, size = (256, 292) if activation == "q8_k" else (32, 34)
                packed = np.empty(x.size // block * size, np.uint8)
                quantize = ("quantize_batch_q8_k_parallel_dispatch" if self.match_q4
                            else "quantize_batch_" + activation)
                getattr(self.lib, quantize)(
                    x.ctypes.data, packed.ctypes.data, rows, width
                )
                inputs[activation] = packed
            data = inputs[activation]
            y = np.empty((rows, w.shape[0]), np.float32)
            vector = rows == 1 and kind in {"BF16", "Q4_K", "Q5_K", "Q6_K", "Q8_0"}
            op = "gemv" if vector else "gemm_nt"
            # Keep one packed weight layout per matrix across prompt chunks.
            # The pairwise provider handles the final 1-3 rows internally.
            if kind == "Q4_K" and not vector:
                suffix += "_pairwise_split_min"
            if vector and self.match_q4:
                suffix += "_repacked"
            fn = getattr(self.lib, f"{op}_{suffix}_parallel_dispatch")
            if fn.argtypes is None:
                fn.argtypes = [ct.c_void_p] * (3 if vector else 4) + [ct.c_int] * (
                    2 if vector else 3
                )
                fn.restype = None
            if vector:
                fn(y.ctypes.data, w.ctypes.data, data.ctypes.data, y.size, width)
            else:
                fn(data.ctypes.data, w.ctypes.data, None, y.ctypes.data, rows, w.shape[0], width)
            if kind == "NVFP4":
                # GGML CPU uses dynamic Q8_0 input scales and a scalar weight scale.
                y *= self.scales[name]
            outputs.append(y)
        return outputs

    def attention(self, i, x):
        p = f"blk.{i}.attn_"
        q, k, v, gate = self.project(x, p + "q", p + "k", p + "v", p + "gate")
        # The GGUF already carries the query multiplier and interleaved Q/K.
        q = self.norm(q, self.w[p + "q_norm"], self.eps)
        k = self.norm(k, self.w[p + "k_norm"], self.eps)
        out = np.empty_like(q)
        if self.sliding[i]:
            for j in range(len(q)):
                pos = self.pos + j
                self.lib.rope_forward_qk_pairwise_llama_cpu(
                    q[j].ctypes.data,
                    k[j].ctypes.data,
                    self.rope[0].ctypes.data,
                    self.rope[1].ctypes.data,
                    32,
                    2,
                    1,
                    128,
                    128,
                    pos,
                    128,
                )
        if self.match_q4:
            return self.project(self._replay_attention(i, q, k, v, gate), p + "output")[0]
        keys, values = self.cache[i]
        self.lib.attention_gqa_ring_append_f32(
            q.ctypes.data, k.ctypes.data, v.ctypes.data,
            keys.ctypes.data, values.ctypes.data, out.ctypes.data,
            len(q), 32, 2, 128, self.pos, keys.shape[1],
        )
        with np.errstate(over="ignore"):
            out /= 1 + np.exp(-gate)
        return self.project(out, p + "output")[0]

    def step(self, tokens, *, logits=True):
        import gguf

        if (
            not tokens
            or self.pos + len(tokens) > self.capacity
            or any(not 0 <= t < 202048 for t in tokens)
        ):
            raise ValueError("token or position out of range")
        if self.match_q4 and (len(tokens) > 256 or (len(tokens) > 1 and self.pos % 256)):
            raise ValueError("Q4 replay expects aligned 256-token chunks, a tail and singleton decode")
        row = gguf.dequantize(
            self.w["token_embd"][tokens], gguf.GGMLQuantizationType[self.kinds["token_embd"]]
        )
        x = self.norm(row.reshape(len(tokens), -1), self.ones, self.eps)
        for i in range(len(self.cache)):
            p = f"blk.{i}."
            # GGUF layer norms already include the centered weight offset.
            a = self.attention(i, self.norm(x, self.w[p + "attn_norm"], self.eps))
            x += self.norm(a, self.w[p + "post_attention_norm"], 1e-8)
            h = self.norm(x, self.w[p + "ffn_norm"], self.eps)
            pair = np.concatenate(self.project(h, p + "ffn_gate", p + "ffn_up"), axis=1)
            act = np.empty((len(tokens), pair.shape[1] // 2), np.float32)
            swiglu = self.lib.swiglu_forward_ggml if self.match_q4 else self.lib.swiglu_forward
            swiglu(pair.ctypes.data, act.ctypes.data, len(tokens), act.shape[1])
            (down,) = self.project(act, p + "ffn_down")
            x += self.norm(down, self.w[p + "post_ffw_norm"], 1e-8)
        self.pos += len(tokens)
        if logits:
            (raw,) = self.project(self.norm(x[-1:], self.w["output_norm"], self.eps), "output")
            cap = self.meta["final_logit_softcapping"]
            scores = cap * np.tanh(raw * self.meta["logit_scale"] / cap)
            if not np.isfinite(scores).all():
                raise FloatingPointError("non-finite Muse logits")
            return scores[0]


def chat_prompt(template, prompt, effort, date):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    # HF generation tags mark assistant spans for training. A single incoming
    # user turn has no such spans. Keep the publisher's escaping and defaults.
    source = template.replace("{%- generation %}", "").replace("{%- endgeneration %}", "")
    return (
        ImmutableSandboxedEnvironment()
        .from_string(source)
        .render(
            messages=[{"role": "user", "content": prompt}],
            reasoning_effort=effort,
            current_date=date,
            add_generation_prompt=True,
        )
    )


def generate(decoder, ids, count, stops):
    last_chunk = (len(ids) - 1) // 256 * 256
    for start in range(0, last_chunk, 256):
        decoder.step(ids[start : start + 256], logits=False)
    ids = ids[last_chunk:]
    sampler = ct.CDLL(str(ROOT / "build/libck_session_v8.so"))
    trace = GreedyTrace(sampler, count, stops)
    logits = decoder.step(ids)
    while (token := trace.advance(logits)) is not None:
        logits = decoder.step([token])
    return trace.result()


def main():
    import gguf
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True, help="Meta 1.5 tokenizer.json")
    parser.add_argument("--engine", type=Path, default=ROOT / "build/libckernel_engine.so")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--match-q4", action="store_true", help="experimental Q4_K flash numerical replay")
    parser.add_argument("--raw", action="store_true", help="skip the embedded chat template")
    parser.add_argument(
        "--reasoning-effort", choices=["low", "medium", "high", "xhigh"], default="xhigh"
    )
    parser.add_argument("--date", default=datetime.date.today().isoformat())
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    reader = gguf.GGUFReader(str(args.model))
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    fields = reader.fields
    bos, eos, eot = [
        fields[f"tokenizer.ggml.{key}_token_id"].contents() for key in ("bos", "eos", "eot")
    ]
    if (
        tokenizer.get_vocab_size() != 202048
        or tokenizer.token_to_id("<|eot|>") != eot
        or tokenizer.token_to_id("<|end_of_text|>") != eos
    ):
        parser.error("expected Meta Muse Glimmer 1.5 tokenizer.json")
    prompt = (
        args.prompt
        if args.raw
        else chat_prompt(
            fields["tokenizer.chat_template"].contents(),
            args.prompt,
            args.reasoning_effort,
            args.date,
        )
    )
    ids = tokenizer.encode(prompt).ids
    if not ids or ids[0] != bos:
        parser.error("tokenizer must prepend the Muse BOS token")
    decoder = Decoder(
        reader, bind_engine(args.engine.resolve()), len(ids) + args.max_new_tokens - 1, match_q4=args.match_q4
    )
    result = generate(decoder, ids, args.max_new_tokens, {eos, eot})
    print(
        json.dumps(
            {
                "prompt_ids": ids,
                "generated_ids": result,
                "text": tokenizer.decode(result, skip_special_tokens=False),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
