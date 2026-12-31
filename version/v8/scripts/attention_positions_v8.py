"""Static geometry for fixed-shape attention circuits. No inference runs here."""
import math


def relative_buckets(tokens, buckets=32, distance=128, *, causal=False):
    """Static query/key offsets for logarithmically bucketed attention."""
    if any(type(n) is not int or n <= 0 for n in (tokens, buckets, distance)):
        raise ValueError("invalid bucket geometry")
    count = buckets if causal else buckets // 2
    exact = count // 2
    if not exact or distance <= exact or (not causal and buckets % 2):
        raise ValueError("invalid distance or bucket count")

    def bucket(delta):
        magnitude = max(-delta, 0) if causal else abs(delta)
        if magnitude >= exact:
            # Divide before multiplying, including at exact logarithmic boundaries.
            log_ratio = math.log(magnitude / exact) / math.log(distance / exact)
            magnitude = min(count - 1, exact + int(log_ratio * (count - exact)))
        return magnitude + (count if not causal and delta > 0 else 0)

    offsets = [bucket(i) for i in range(1 - tokens, tokens)]
    return [offsets[i:i+tokens] for i in reversed(range(tokens))]


def alibi_bias(tokens, heads, *, maximum=8.0, scale=1.0):
    """Compile fixed causal linear offsets in [query, key, head] order."""
    if (type(tokens) is not int or tokens < 1 or type(heads) is not int or heads < 1
            or not all(math.isfinite(v) and v > 0 for v in (maximum, scale))):
        raise ValueError("invalid linear attention geometry")
    padded = 1 << (heads - 1).bit_length()
    powers = list(range(1, padded + 1))
    if padded != heads:
        powers = (powers[1::2] + powers[::2])[:heads]
    slopes = [2 ** (-maximum * p / padded) * scale for p in powers]
    offsets = [[delta * m for m in slopes] if delta <= 0 else [-float.fromhex("0x1.fffffep127")] * heads
               for delta in range(1 - tokens, tokens)]
    return [offsets[i:i+tokens] for i in reversed(range(tokens))]


def visibility_ranges(tokens, *, left=None, right=None):
    """Two half-open spans per query for checked attention. None means unlimited."""
    if type(tokens) is not int or not 0 < tokens <= 2**31 - 1:
        raise ValueError("invalid sequence length")
    for radius in (left, right):
        if radius is not None and (type(radius) is not int or radius < 0):
            raise ValueError("invalid visibility radius")
    ranges = []
    for i in range(tokens):
        start = 0 if left is None else max(0, i - left)
        end = tokens if right is None else min(tokens, i + right + 1)
        ranges.append([start, end, end, end])
    return ranges
