# Linux speech readback on P3 and Ryzen

Kokoro returned a checked WAV for **13 written words in 11.74 seconds** through the warm Linux service. The WAV contains **6.225 seconds of speech**. A separate Ming3 run took **1,713.34 seconds for 100 written words** and produced **48.24 seconds of speech**. The machine-readable record contains the exact text, transcripts, clocks, per-clip hashes, waveform comparisons and playback observations. [Download the measurements](linux_tts_readback_20261130.json).

## What went into each model

**Five-word probe**

> The build passed six tests.

**Thirteen-word reply**

> Pull request forty two is ready. Three tests passed. Switch to window two.

Input lengths count whitespace-separated words. The Whisper scorer treats “forty two” and “42” as the same number, giving the technical reply 12 comparison tokens. All six voices preserved the words and the numbers 42, 3 and 2. On the five-word probe Whisper wrote “past” for “passed” with Ryan and Phonon. A round trip through ASR cannot determine which side caused a homophone substitution.

| Voice | Worker | 5 words, elapsed / audio (s) | 13 words, elapsed / audio (s) | 13 words, elapsed per second of audio | Timing of the 13-word run |
|---|---|---:|---:|---:|---|
| Kokoro | P3 | 4.33 / 2.10 | 11.74 / 6.22 | 1.89 | Warm HTTP service |
| Qwen3-TTS Base | P3 | 55.52 / 2.40 | 173.48 / 5.36 | 32.37 | Three requests in one loaded session, excludes cold load of 146.1 s |
| Qwen3-TTS CustomVoice | P3 | 85.26 / 4.08 | 200.52 / 9.52 | 21.06 | Three requests in one loaded session, excludes cold load of 142.7 s |
| Phonon 31M | Ryzen | 12.18 / 2.32 | 46.73 / 6.80 | 6.87 | Three cold processes, one per phrase |
| Ming3-TTS | P3 | 125.04 / 2.64 | 280.06 / 6.64 | 42.18 | One cold session for all three phrases |
| Drama 3 | Ryzen | 286.43 / 2.18 | 631.30 / 6.18 | 102.21 | One cold session for all three phrases |

P3 used an Intel Core i7-14700T. The other worker used an AMD Ryzen 9 9950X3D. Native Qwen, Phonon and Ming used four threads and Drama used eight. These are single observations on shared machines. Only Kokoro ran through the existing Linux reply service. The other recordings came from their CKE harnesses. All WAVs were checked on the ThinkPad through CKE Whisper Base. The clock column gives the startup and request boundaries needed to interpret each number.

## The 100-word trial

> Today we are testing a native speech system built with C-Kernel-Engine. The computer turns these written sentences into sound using generated code and bounded memory. We will count 3 examples, read 42 words, and check that every sentence reaches the listener. Clear pronunciation matters, but so do reliable cancellation, repeatable results, and recovery after an interrupted request. This trial keeps the original text, generated audio, model identity, and measured timings together for inspection. Please listen for missing words, unexpected repetitions, abrupt joins, and changes in the voice. The final goal is useful, accessible speech that remains honest about its limitations.

Ming3 reached its own end of speech for all seven sentences. Generation accounted for **1,578.48 s**, waveform decoding for **101.99 s**, and loading for **25.78 s**. The joined file scored **2 word edits in 102 normalized tokens**. Whisper wrote “C-Cernel engine” for “C-Kernel-Engine” and “moderate” for “generated.” Scoring the original sentence WAVs independently gave one edit. Both approaches recovered 3 and 42. Hyphens in the project name account for the two extra scorer tokens.

## Runtime changes and what to work on next

- **Qwen3-TTS** feeds successive text tokens to the acoustic model. The two motor sentences that previously exhausted the generation budget finished in 20 and 26 frames. Base finished the five-word probe in 30. All 16 codec IDs per frame matched the upstream greedy reference. CustomVoice Ryan finished the probe in 51 frames and needed a larger waveform decoder than the default 46. The opt-in 64-frame decoder matched all 816 publisher IDs. The Base test used a locally prepared private speaker vector. [Qwen settings and oracle evidence](qwen3_incremental_text_20261130.json).
- **Ming3** publishes complete sentence WAVs atomically and records when each one becomes available. A repeat of the five-word probe produced a byte-identical WAV. Generation dominates the paragraph’s runtime.
- **Phonon and Drama 3** gained an opt-in `--require-eos` check to prevent an unfinished prefix being published as a finished reply. On the Phonon five-word probe, acoustic generation took 0.30 s, compilation 7.76 s and the codec stage 3.81 s. Reusing a compiled Phonon worker is the next experiment. Drama spent 140.17 s inside its waveform codec on the same text.
- **Kokoro playback** is in the companion LinuxUtilities change. On the 13-word reply the installed path produced first signal at 15.78 s. Streaming trials reached first signal at 6.75 and 12.36 s. Ctrl+C stopped the client in 20 ms. A replacement completed and cached replay began in 0.45 s. The replacement had a 3.34 s pause between phrases. These are PipeWire virtual-sink observations. Physical headset latency, voice similarity and Kokoro’s separately pinned waveform tolerance require their own checks. [LinuxUtilities PR 5](https://github.com/antshiv/LinuxUtilities/pull/5).

## Repeating the comparison

Use the exact probe and reply above. Run Kokoro through the summary reader, Qwen through `qwen3_tts_pinned_session.py --runtime-prompts --incremental-text`, Phonon through `run_phonon31m_text_to_wav.py --cached --codec-avx2`, Ming through `run_ming3_paragraph_v8.py` and Drama through `drama3_native_harness.py`. For the 13-word Qwen trial, send the three sentences sequentially to one loaded session with a 64-frame decoder. For Phonon, start a process per sentence. Give Ming the entire text file, and give Drama the three sentences in one session. Record elapsed time, decoded sample count, sample rate and completion reason. Downsample the saved WAV to mono 16 kHz and retain the raw Whisper transcript before scoring.
