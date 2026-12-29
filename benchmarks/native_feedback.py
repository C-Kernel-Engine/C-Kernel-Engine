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
