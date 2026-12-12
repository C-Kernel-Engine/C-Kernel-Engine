"""Prepare the position table shared by the ZAYA diagnostic harnesses."""


def rope_tables(torch, start, stop, rotary_dim):
    """Use the publisher's FP32 frequency reciprocal and multiply order."""
    positions = torch.arange(start, stop, dtype=torch.float32)
    powers = torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim
    inverse_frequency = 1.0 / (5000000.0 ** powers)
    angles = positions[:, None] * inverse_frequency[None, :]
    return angles.cos().bfloat16(), angles.sin().bfloat16()
