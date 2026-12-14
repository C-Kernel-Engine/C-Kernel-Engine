"""Schedule ZAYA1.5 greedy CPU blocks using the checked decoder's own providers.

BF16 matrices are contiguous native uint16 arrays, as in the checked arena.
Only the returned committed IDs are safe to append to a subsequent prefix.
"""


def stage_block(view, prompt, drafts, cosine, sine, vocab, prefix=0):
    """Stage an initial prompt or a cached block. RoPE tables must cover the 16 mask positions."""
    start = len(prompt)
    rows = start + 23
    if (
        not start
        or len(drafts) != 7
        or vocab <= 4
        or any(type(t) is not int or not 0 <= t < vocab for t in (*prompt, *drafts))
    ):
        raise ValueError("invalid ZAYA token block")
    view("prompt_ids", "int32")[:] = [*prompt, *drafts, *([4] * 16)]
    for name, table in (("cosine", cosine), ("sine", sine)):
        dest = view(name, "uint16")
        dest[:-16] = table[: start + 7]
        dest[-16:] = table[start : start + 16]
    ranges = view("ranges", "int32")
    for i in range(start + 7):
        end = prefix + i + 1
        ranges[i] = (0, end, end, end)
    ranges[-16:] = (0, prefix + start, prefix + start + 7, prefix + rows)


def committed_history(view, layers, prefix, prompt_length, committed):
    """Keep KV through accepted inputs only. The bonus is the next anchor."""
    if not 1 <= len(committed) <= 8 or prompt_length < 1:
        raise ValueError("invalid verified prefix")
    keep = prompt_length + len(committed) - 1
    history = []
    for layer in range(layers):

        def read(name):
            return view(f"layer_{layer}__{name}", "uint16")

        history.append(
            {
                "qk_history": read("qk_padded")[keep : keep + 2].copy(),
                "v_history": read("v_padded")[keep : keep + 1].copy(),
                "prefix_key": read("memory_key" if prefix else "key_rotary")[: prefix + keep].copy(),
                "prefix_value": read("memory_value" if prefix else "v_mixed")[: prefix + keep].copy(),
            }
        )
    return history
