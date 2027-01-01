# Compiling a bounded ASR worker

The control plane converts weights, lowers the circuit, resolves kernel maps and builds a native release. The worker runs the shared C HTTP transport, CLI and REPL. Its model assets, input bindings, prompt and optional backend are fixed at packaging time.

| Circuit | Converted package | Execution | Scope |
| --- | --- | --- | --- |
| whisper_audio_frontend | encoder/ and decoder/ | audio_pair | Whisper with timestamp policy |
| zipformer_1s | stream archive | audio_window | TinyASR with explicit language |
| parakeet_tdt | model/ | audio_transducer | Token and duration prediction |
| cohere_transcribe | encoder/ and decoder/ | audio_cross | Separate prompt and cross-attention decoder |
| cohere_asr_v2 | model/ | audio_cached | Nano and full models with automatic language and verbatim prompt |

For the last three profiles, start from converted component directories containing config.json, weights_manifest.json and weights.bump. Keep the processor and tokenizer JSON files for cached decoding. Use separate package roots for each checkpoint. Use the existing safetensors converter for single components. For the split GGUF package use convert_cohere_transcribe_gguf_to_bump_v8.py with the audio_encoder and audio_decoder artifact scopes.

```sh
make worker-v8 PACKAGE="$package" OUT="$release" BUILD_COMPONENTS=1 INPUT_ADAPTER=mp3_pcm16 IR=1
"$release"/worker --verify
"$release"/worker --capabilities
"$release"/worker --audio sample.wav
"$release"/worker --server --port 8080
curl --fail -H 'Content-Type: audio/wav' --data-binary @sample.wav http://127.0.0.1:8080/v1/audio/transcriptions
```

Omit BUILD_COMPONENTS for an already compiled package. The default sequence input is mono PCM16 WAV at 16 kHz. The optional MP3 adapter also accepts supported G.711 WAV. The new sequence profiles accept one bounded clip per request, at most 448000 frames and 1048576 input bytes. They support raw HTTP uploads. Long-file stitching, streaming, arbitrary language prompts, multipart requests and batching are outside these profiles.

The cached profile requires an AVX-512 BF16 CPU, oneDNN 3.12, MKL and SLEEF. Set CK_ONEDNN_LIBRARY and CK_ONEDNN_INCLUDE for compilation. Set CK_WORKER_MATH_DIR to a trusted directory containing the shared libraries listed in stage_math_runtime. Install patchelf on the build host. The packager copies the existing numerical providers and binds MKL and SLEEF as direct ELF dependencies of the generated engine alongside oneDNN. Verify these entries and the relative search path with `readelf -dW runtime/model/libckernel_engine.so`. The cached provider rejects CK_*_LIBRARY overrides. The standalone audio CLI and generated workers use the same component loader with separate encoder and decoder symbol scopes. Keep the package private unless the weights and all dependencies are cleared for distribution. Hashes detect changes to assets under a trusted worker executable. Run on a compatible Linux target with a read-only release. Keep model files, build dependencies and recordings out of Git.

## Validation

Run make v8-kernel-map-contracts and the audio codec and filterbank tests. Provision the existing speech fixtures plus CK_WORKER_TRANSDUCER, CK_WORKER_CROSS and CK_WORKER_CACHED with the package roots above. Run python -m tests.certify_native_speech on a compatible host with strace. Repeat the cached cases with CK_WORKER_CACHED pointing to the other model size. The tests compare HTTP, CLI and repeated REPL output after relocation with an empty executable search path. The WAV test also requires a known phrase. This checks serving parity on the fixtures. Corpus accuracy, full-model numerical certification and arbitrary checkpoints require separate evidence.
