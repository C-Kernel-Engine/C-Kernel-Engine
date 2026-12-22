"""Shared generated-state replay for single-token text graphs."""


def verify_steps(seq, layout, run, tmp_path):
    import ctypes
    import numpy as np
    from tests.test_v8_wide_decoder import fill_miniature
    from tests.wide_decoder_reference import compare
    from version.v8.scripts.validate_generated_entry_v8 import sanitize_entry

    memory = layout["memory"]
    size = memory["arena"]["total_size"]
    raw = ctypes.create_string_buffer(size + 64)
    arena = (ctypes.c_ubyte * size).from_buffer(raw, (-ctypes.addressof(raw)) % 64)
    fill_miniature(memory, arena)
    slots = {
        i["name"]: np.ndarray((i["size"] // 4,), np.int32, buffer=arena, offset=i["abs_offset"])
        for i in memory["activations"]["buffers"]
    }
    state = {}
    for pos, token in enumerate([7, 19, 8, 1]):
        slots["position"][0], slots["token"][0] = pos, token
        before = bytes(arena)
        assert run(arena, size) == 0
        if pos == 3:
            assert sanitize_entry(seq.graph.circuit, tmp_path, before) == bytes(arena)

        def exact(key, native, reference):
            np.testing.assert_array_equal(native.numpy(), reference.numpy(), err_msg=key)

        compare(seq, memory, arena, propagate=True, state=state, capture=exact)
        for old, new in seq.states.items():
            slots[old][:] = slots[new]
    slots["position"][0] = 4
    assert run(arena, size) != 0
