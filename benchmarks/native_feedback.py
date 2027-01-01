"""Synchronous Python instrumentation for native greedy replay."""
import ctypes as ct

import numpy as np


def greedy_replay(runtime, seed, steps, decode, stops=()):
    """Run feedback in the shared sampler. Keep callback storage alive across C calls."""
    callback = ct.CFUNCTYPE(ct.c_void_p, ct.c_int, ct.c_void_p)
    replay = runtime.ck_greedy_replay_v8
    replay.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, callback, ct.c_void_p,
                       ct.POINTER(ct.c_int), ct.c_int, ct.POINTER(ct.c_int)]
    replay.restype = ct.c_int
    current = np.ascontiguousarray(seed, dtype=np.float32)
    if current.ndim != 1 or not current.size or not 1 <= steps <= 2147483647:
        raise ValueError("invalid greedy replay")
    vocab = current.size
    tokens = (ct.c_int * steps)()
    errors = []

    @callback
    def advance(token, _):
        nonlocal current
        try:
            current = np.ascontiguousarray(decode(token), dtype=np.float32)
            if current.shape != (vocab,):
                raise ValueError("decoder vocabulary changed")
            return current.ctypes.data
        except BaseException as exc:
            errors.append(exc)
            return None

    stop_ids = (ct.c_int * len(stops))(*sorted(stops))
    size = replay(current.ctypes.data, vocab, steps, advance, None, stop_ids, len(stops), tokens)
    if size < 0:
        if errors:
            raise errors[0]
        raise ValueError("invalid greedy logits")
    return tokens[:size]


class GreedyTrace:
    """Feed diagnostic observations to the native sampler without callbacks."""

    def __init__(self, runtime, steps, stops=()):
        if not 1 <= steps <= 2147483647:
            raise ValueError("invalid greedy replay")
        self.feed = runtime.ck_greedy_feed_v8
        ints = ct.POINTER(ct.c_int)
        self.feed.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ints, ct.c_int, ints, ints]
        self.feed.restype = ct.c_int
        self.stops = (ct.c_int * len(stops))(*sorted(stops))
        self.tokens = (ct.c_int * steps)()
        self.written = ct.c_int()
        self.vocab = None

    def advance(self, logits):
        values = np.ascontiguousarray(logits, dtype=np.float32)
        if values.ndim != 1 or not 1 <= values.size <= 2147483647:
            raise ValueError("invalid greedy logits")
        if self.vocab is not None and values.size != self.vocab:
            raise ValueError("decoder vocabulary changed")
        self.vocab = values.size
        more = self.feed(values.ctypes.data, self.vocab, len(self.tokens), self.stops,
                         len(self.stops), self.tokens, ct.byref(self.written))
        if more < 0:
            raise ValueError("invalid greedy logits or completed trace")
        return self.tokens[self.written.value - 1] if more else None

    def result(self):
        return self.tokens[:self.written.value]
