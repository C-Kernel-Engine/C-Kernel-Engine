# Live Whisper pause selection

A live recorder can reach its buffer limit while waiting for samples below a fixed silence threshold. The same pause can be quiet on one microphone and exceed the threshold on another. Clients can use `version/v8/scripts/whisper_live_v8.py` as a fallback when their usual silence detector finds no cut. This opt-in helper leaves batch timestamp scheduling unchanged.

For a 16 kHz mono PCM16 buffer with a 28 second cap, compute power on complete 20 ms blocks. Convert to floating point before squaring.

```python
import numpy as np
from whisper_live_v8 import live_pause_block

samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
blocks = samples[:len(samples) // 320 * 320].reshape(-1, 320)
power = np.mean(blocks ** 2, axis=1)
cut = live_pause_block(power, at_limit=len(samples) >= 28 * 16000)
if cut is not None:
    split = cut * 320 * 2
    candidate, remainder = pcm[:split], pcm[split:]
```

Wait for more input if there is no cut and the buffer has space. At capacity, use the original recording for timestamp-based transcription if the helper returns None or the decoder rejects a candidate. Advance only after validating the decode. Retain every byte of the remainder, including incomplete blocks.

The detector looks for sustained low power after speech. It requires at least 12 seconds before the cut and prefers a 360 ms pause. At capacity it also considers 240 ms and 120 ms pauses. This is an energy heuristic. Soft speech and transient noise can affect the result. Verify transcript quality on representative recordings before changing a production default.

Run `python -m pytest -q tests/test_v8_whisper_live.py tests/test_v8_whisper_runner.py` for synthetic boundary and runner coverage.
