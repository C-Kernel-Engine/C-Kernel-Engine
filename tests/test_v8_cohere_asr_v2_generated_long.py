import io
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "version/v8/scripts"))
from run_cohere_asr_v2_generated_long_v8 import compare_reference, wav_chunks
from run_cohere_asr_v2_long_audio_v8 import split_audio_energy


def test_chunk_reader_matches_quiet_boundary_plan_and_preserves_pcm():
    pcm = np.random.default_rng(0).integers(-32768, 32768, 101_003, dtype="<i2")
    audio = io.BytesIO()
    with wave.open(audio, "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        writer.writeframes(pcm.tobytes())
    audio.seek(0)
    with wave.open(audio, "rb") as reader:
        chunks = list(wav_chunks(reader, 16000, 2, 0.5))
    assert [(start, end) for start, end, _ in chunks] == split_audio_energy(
        pcm.astype(np.float32) / 32768, max_seconds=2, boundary_context_seconds=0.5,
    )
    restored = []
    for start, end, data in chunks:
        with wave.open(io.BytesIO(data), "rb") as reader:
            restored.append(reader.readframes(end - start))
    assert b"".join(restored) == pcm.tobytes()


def test_reference_requires_same_audio_and_retains_first_token_divergence():
    request = {"prompt_ids": [5], "language": "en", "transcript_mode": "verbatim"}
    report = {"audio": {"sha256": "clip"}, "request": request,
              "chunks": [{"token_ids": [5, 8, 3]}], "transcript": "hello"}
    ref = {"audio": {"sha256": "clip"}, "request": request,
           "generated_token_ids": [[5, 7, 3, 2]], "transcript": "hello"}
    result = compare_reference(report, ref, 3)
    assert result["exact_chunks"] == 0
    assert result["divergences"][0]["first_token"] == 1
    assert result["transcript_agreement"]["word_errors"] == 0
    ref["transcript"] = ["hello"]
    assert compare_reference(report, ref, 3)["transcript_agreement"]["word_errors"] == 0
    ref["audio"]["sha256"] = "different"
    with pytest.raises(ValueError, match="audio or transcription request differs"):
        compare_reference(report, ref, 3)
