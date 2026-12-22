# C-Kernel-Engine

![C-Kernel-Engine cover](docs/site/assets/cover_image.png)

[![Nightly Tests](https://github.com/C-Kernel-Engine/C-Kernel-Engine/actions/workflows/nightly.yml/badge.svg)](https://github.com/C-Kernel-Engine/C-Kernel-Engine/actions/workflows/nightly.yml)
[![llama.cpp Compatibility](https://github.com/C-Kernel-Engine/C-Kernel-Engine/actions/workflows/llamacpp-rolling-compat.yml/badge.svg)](https://github.com/C-Kernel-Engine/C-Kernel-Engine/actions/workflows/llamacpp-rolling-compat.yml)
[![Documentation](https://github.com/C-Kernel-Engine/C-Kernel-Engine/actions/workflows/docs.yml/badge.svg)](https://github.com/C-Kernel-Engine/C-Kernel-Engine/actions/workflows/docs.yml)

C-Kernel-Engine (CKE) is a declarative, CPU-native numerical compiler and runtime that supports training, inference and serving. Circuits describe the operations. Kernel maps declare which implementations satisfy their requirements. The compiler turns these declarations and model weights into inspectable C.

**Beyond chat:** Read a receipt with [Unlimited-OCR](#document-readers-and-ocr), turn an English document into speech with [Phonon](#additional-model-families), classify a numeric table with [TabPFN](#additional-model-families), or replay a [robot policy on recorded observations](#robotics-and-video). Each entry below links to the setup or the measured result.

**Using CKE?** Start with the [official user documentation](https://cke.antshiv.com/) for Linux setup, your first prompt, and the [model directory](https://cke.antshiv.com/guides/models).

**Adding a model?** Follow [Discovery](#discovery) from the kernel map to the live server.
For Sigma, ZAYA and Bison, see the [pinned first-run examples](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-runbook.html#try-a-pinned-checkpoint).

**Contributing to CKE?** The [contributor documentation on GitHub Pages](https://c-kernel-engine.github.io/C-Kernel-Engine/) covers circuits, IR lowering, kernel selection, X-Ray, and [nightly test results](https://c-kernel-engine.github.io/C-Kernel-Engine/test-report.html). For the project's background, read [What Is the C Kernel Engine?](https://www.shivasnotes.com/blog/5889/What-Is-the-C-Kernel-Engine).

The project is built around a practical thesis:

> A CPU AI system becomes competitive by making the complete model circuit explicit, proving its numerical behavior, and methodically moving every important stage toward the hardware roofline.

CKE is not only a collection of fast GEMMs. It is an attempt to connect model architecture, numerical semantics, code generation, memory planning, threading, parity testing, and profiler evidence into one reproducible system.

![CKE at a glance: one compiler turns GGUF and SafeTensors models into readable generated C runtimes across text, vision, and audio, with measured numerical evidence and per-op X-Ray introspection](docs/site/assets/cke-overview.svg)

## Start Here

Linux is the supported development and profiling environment. The command below
downloads a small GGUF on first use, converts it to BUMP, lowers the selected
circuit and kernel capabilities, compiles generated C, and starts text inference:

```bash
git clone --recurse-submodules https://github.com/C-Kernel-Engine/C-Kernel-Engine.git
cd C-Kernel-Engine

./scripts/setup-dev-env.sh
version/v8/scripts/cks-v8-run run \
  hf://unsloth/gemma-3-270m-it-GGUF/gemma-3-270m-it-Q5_K_M.gguf \
  --context-len 1024 \
  --prompt 'Explain why numerical reduction order matters.' \
  --max-tokens 256 \
  --temperature 0.0 \
  --generate-visualizer
```

`--temperature 0.0` selects greedy decoding and removes sampling randomness (the
default is 0.7). Exact repeatability additionally depends on fixed artifacts and
deterministic runtime execution. Omit `--prompt` for an interactive chat
session.

Use the same command with a local GGUF path or another supported Hugging Face
artifact. For inference, follow the
[v8 runbook](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-runbook.html),
which contains the model-specific text, high-memory safetensors, multimodal,
long-context, and overnight commands. Running the compiler and contract test
suites is not required to start using a supported model.

For an AI coding agent, this two-sentence prompt is sufficient:

> Read the CKE v8 runbook and use its documented command to run `<model>` for inference. Report the exact command, artifact, quantization, context length, detected ISA, and observed prefill/decode throughput; do not claim support beyond the evidence linked by the runbook.

### Run More Models Now

For a first run, choose a small text model from the table below. For images,
recordings, or speech synthesis, see the [user model directory](https://cke.antshiv.com/guides/models)
and the [additional model families](#additional-model-families) below. For other
workflows, see [decision models](#decision-models), [robotics](#robotics-and-video),
and [diffusion](#diffusion-models-and-video-components).

```bash
version/v8/scripts/cks-v8-run run \
  hf://unsloth/gemma-3-270m-it-GGUF/gemma-3-270m-it-Q5_K_M.gguf \
  --context-len 2048 \
  --prompt 'Give me a concise example of safe C code.' \
  --max-tokens 256
```

| Model lane | Artifact or command | Required or recommended options |
|---|---|---|
| Gemma3 270M IT | `hf://unsloth/gemma-3-270m-it-GGUF/gemma-3-270m-it-Q5_K_M.gguf` | `--chat-template auto` |
| **Gemma4 E4B IT** | `hf://unsloth/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-Q4_K_M.gguf` | `--chat-template gemma4 --temperature 0.0`; use `--max-tokens 1024` for a long coherence smoke |
| Qwen2 0.5B Instruct | `hf://Qwen/Qwen2-0.5B-Instruct-GGUF/qwen2-0_5b-instruct-q4_k_m.gguf` | `--chat-template auto` |
| Qwen3 0.6B | `hf://Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf` | `--chat-template auto` |
| Qwen3.5 0.8B | `hf://unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q4_K_M.gguf` | `--context-len 1034` |
| Qwen3.5 35B-A3B | `hf://unsloth/Qwen3.5-35B-A3B-GGUF/Qwen3.5-35B-A3B-Q4_K_M.gguf` | High-memory artifact; follow the v8 runbook's Qwen long-context lane |
| Qwen3.6 27B | `hf://ggml-org/Qwen3.6-27B-GGUF/Qwen3.6-27B-Q4_K_M.gguf` | High-memory artifact; optimized prefill and its parity boundary are documented in the v8 runbook |
| Qwen3.8 27B dense | `hf://ggml-org/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf` | High-memory artifact; use a fresh run directory with `--force-convert --force-compile` and follow the v8 runbook's tested command and evidence boundary |
| Nemotron Nano 9B v2 | `hf://bartowski/nvidia_NVIDIA-Nemotron-Nano-9B-v2-GGUF/nvidia_NVIDIA-Nemotron-Nano-9B-v2-Q4_K_M.gguf` | `--chat-template auto --temperature 0.0` |
| GLM4 9B | `hf://unsloth/GLM-4-9B-0414-GGUF/GLM-4-9B-0414-Q4_K_M.gguf` | `--chat-template glm4 --temperature 0.0` |
| Nanbeige 4.1 3B / Llama-family | `hf://mradermacher/Nanbeige4.1-3B-GGUF/Nanbeige4.1-3B.Q4_K_M.gguf` | `--chat-template auto`; use `--python-tokenizer` when diagnosing an unfamiliar tokenizer |
| Cohere2 Command R | `hf://bartowski/c4ai-command-r7b-12-2024-GGUF/c4ai-command-r7b-12-2024-Q4_K_M.gguf` | `--chat-template auto --temperature 0.0` |
| Cohere North Mini Code | `hf://ji-farthing/North-Mini-Code-1.0-ik-llama-validation-GGUF/North-Mini-Code-1.0-ik_llama-Q4_K_M.gguf` | `--chat-template auto --temperature 0.0`; high-memory MoE lane |
| Cohere Command A+ 218B/25B-active | `hf://CohereLabs/command-a-plus-05-2026-w4a4` | Experimental 160 GB-class NVFP4 SafeTensors lane; use the exact evidence boundary below before quoting support |
| Laguna-XS 2.1 | `hf://ggml-org/Laguna-XS-2.1-GGUF/Laguna-XS-2.1-Q4_K_M.gguf` | `--chat-template auto --thinking-mode suppressed --temperature 0.0` for the shortest smoke |
| Kimi-VL A3B text decoder | `hf://moonshotai/Kimi-VL-A3B-Instruct` | `--chat-template kimi_vl`; current certified scope is text only |
| Muse-Glimmer 30B text decoder | `hf://meta-models/Muse-Glimmer-30B` | BF16 AVX-512 + oneDNN lane; three 128-token trajectories are exact against PyTorch; vision and long context are not yet certified |
| Instella-MoE 16B-A3B | `hf://amd/Instella-MoE-16B-A3B-Think` | BF16 SafeTensors lane; use the exact command in the v8 runbook |
| GPT-2 | `hf://openai-community/gpt2` | Raw continuation model; do not apply an instruction chat template |
| Qwen3-VL 8B | `hf://Qwen/Qwen3-VL-8B-Instruct-GGUF/Qwen3VL-8B-Instruct-Q4_K_M.gguf` | Add `--mmproj hf://Qwen/Qwen3-VL-8B-Instruct-GGUF/mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf`, `--image-path`, and the runbook's vision options |
| Qwen3.6-VL | `hf://ggml-org/Qwen3.6-27B-GGUF/Qwen3.6-27B-Q4_K_M.gguf` | Add `--mmproj hf://ggml-org/Qwen3.6-27B-GGUF/mmproj-Qwen3.6-27B-Q8_0.gguf`; use the separate OCR command in the v8 runbook because text-only execution does not certify vision |
| Whisper Tiny, Base, or Small | `version/v8/scripts/cks-v8-run audio hf://openai/whisper-base --wav recording.wav` | Audio uses the `audio` subcommand; see the v8 runbook for generated artifact directories and language/task options |
| Parakeet TDT 0.6B v3 | [`hf://nvidia/parakeet-tdt-0.6b-v3`](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | Generated-C frontend, encoder, and TDT decoder with a native transcription host; the Python native-kernel session remains a reference path. See the [Parakeet HTML guide](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-parakeet-tdt.html). |
| Cohere Transcribe 2B | [`hf://cstr/cohere-transcribe-03-2026-GGUF/cohere-transcribe.gguf`](https://huggingface.co/cstr/cohere-transcribe-03-2026-GGUF) | Generated-C frontend/encoder and decoder components connected by a native transcription host; externally supplied segments for long audio. See the [Cohere kernels and Transcribe guide](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-cohere-kernels.html). |
| Cohere Transcribe 2 (Nano and full 2B) | [Nano checkpoint](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) · [Full 2B checkpoint](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | BF16 speech-to-text. Both checkpoints match the pinned short English waveform through EOS with generated C for the frontend, encoder, and decoder. See the [Cohere audio guide](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-cohere-kernels.html#cohere-transcribe-2). |

Use `--force-convert --force-compile` when intentionally rebuilding a model.
Qwen3.8 Flash Next remains in the evidence table below rather than this
copy-paste table: the public Unsloth release is a four-shard UD recipe, while
CKE's current evidence belongs to a different 119,150,722,112-byte local GGUF.
The public artifact must be tested independently before it is advertised as a
directly runnable substitute.
The [v8 runbook](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-runbook.html)
is the source of truth for complete commands, artifact prerequisites, current
limitations, vision/audio inputs, and long-context operation.

### Document readers and OCR

| Reader | Input and output | What has been verified |
|---|---|---|
| **Baidu Unlimited-SVG** | Raster image → SVG file | Reconstructed the rasterized CKE favicon at 1024 and 2048 input sizes using five generated BF16 C stages and a Python host. Multiple images per process, one view per image, up to 8,192 output tokens. Repeating the favicon after a diagram reproduced identical SVG bytes. Review reconstructed text before use. [Setup and command](https://c-kernel-engine.github.io/C-Kernel-Engine/model-bringup-guide.html#unlimited-svg) |
| **Baidu Unlimited-OCR** | Image file → decoded text and layout markup | One process read a receipt, a cheque, and the receipt again. Both receipt token sequences matched through EOS. Raw output included an extra year on the receipt and an extra date on the cheque. Python prepares images and drives five generated C stages. [Setup and command](https://c-kernel-engine.github.io/C-Kernel-Engine/model-bringup-guide.html#unlimited-ocr-reader) |
| **IBM Granite Docling V2 500M** | PNG/JPEG page → structured DocLang | The local reader reuses a loaded plan for pages of the same geometry. A receipt still produced the same token sequence after a rejected file and a cheque. Coarse and fine tile routes are selectable; difficult cheque fields can be omitted. [Checkpoint, command and page results](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1433) |
| **Indra Tiny** | Printed Latin images and scanned PDFs → Markdown with HTML tables | All six networks run in generated C with Python page processing. [Run and verify](#indra-tiny-ocr) |
| **OCRia Nano 1.0.0** | Upright Latin text in an image → detected and recognized text | Generated C runs the detector and Latin recognizer. The image runner handles geometry and assembles the text. Coverage is limited to upright Latin images. [Image command and CPU results](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-vision-status.html) |

### Native image REPL and HTTP

Use the [pinned downloads in the bring-up guide](https://c-kernel-engine.github.io/C-Kernel-Engine/model-bringup-guide.html#native-image-readers).
On Linux, install the v8 build dependencies, Python 3.11+, libjson-c-dev, libmicrohttpd-dev and libssl-dev.
Allow 25 GiB free during packaging per checkpoint, plus space for the checkpoint itself.
The sample conversion uses Pillow at build time. Build once on the target CPU. Each output directory must be new.

```bash
make -j2 ck-cli-v8 ck-host-v8
python -m version.v8.scripts.package_unlimited_reader_v8 --task ocr --checkpoint unlimited-ocr-checkpoint --vertical-border 128 --output receipt-reader --ir
python -m version.v8.scripts.package_unlimited_reader_v8 --task svg --checkpoint svg-checkpoint --image-size 1024 --output svg-reader --ir
(cd receipt-reader && sha256sum -c SHA256SUMS)
python -c "from PIL import Image; Image.open('tests/fixtures/nano_vl_ocr/receipt.png').convert('RGB').save('receipt.ppm')"
build/ck-cli-v8 --reader receipt-reader --image receipt.ppm
build/ck-cli-v8 --reader svg-reader
```

Enter one PPM path per line and use `/quit` to exit. Only load trusted packages because they contain executable code.
Python is used during packaging. The native binaries use the generated libraries and system dependencies at runtime.
For page layout use `--task document` with the OCR checkpoint and omit the receipt border.
Export a stage report with `build/ck-cli-v8 --viz svg-reader/prefill > prefill.html`.

```bash
build/ck-host-v8 --reader svg-reader --server --port 8080
# In another terminal
curl -fsS -H 'Content-Type: image/x-portable-pixmap' --data-binary @drawing.ppm http://127.0.0.1:8080/v1/images/read
```

Use either directory with either binary. The loopback server handles one request at a time.
Send raw 8-bit binary P6 PPMs without header comments up to 8 MiB and 4096 pixels per side. JSON includes `task`, `token_ids`, `token_count`, `text` and `stop`.
A budget stop can truncate the result. Treat generated SVG as untrusted text and validate before rendering.
Interface agreement on the receipt and favicon is separate from numerical parity. On the 1024 favicon,
PyTorch agreed with 368 of 386 teacher-forced SVG choices using the same image prefix.

#### Python batch reader

With the pinned Unlimited-OCR checkpoint downloaded and at least 16 GiB free for the work directory, read multiple images in one process from the repository root:

```bash
python -m version.v8.scripts.unlimited_ocr_reader_v8 \
  --checkpoint ./unlimited-ocr-checkpoint --work-dir ./ocr-work receipt.png cheque.png
```

The command writes one JSON line per image. Check the stop reason when consuming the text. A token-budget stop can leave the last field incomplete.

### Additional model families

Some families have a user-facing command or service. Others have a verified
stage that contributors can reproduce. Follow the linked guide or result for
the tested checkpoint and its limits.

| Task | Family | What has run |
|---|---|---|
| Text generation | Inkling 2 Mini Q8_0 and UD-Q3_K_XL | Q8_0 has a generated-C preview and long-context replay. The released mixed-format UD-Q3_K_XL checkpoint matched llama.cpp for eight greedy tokens through generated prefill and cached decode. The run hit its token limit; exact logits and serving are not established. [Inkling guide](https://cke.antshiv.com/guides/inkling) · [Low-bit replay](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1450) |
| Text generation | Qwen4-35B-A3B archived Q4_K_M | Generated C ran raw continuation and a one-turn chat smoke with a normal stop. Two greedy IDs matched llama.cpp, but full logit rows differed. The newer sharded export, long context, and serving remain unverified. [Pinned archive and command](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-runbook.html#qwen4-35b-a3b-bringup) |
| Text generation | Prime Intellect INTELLECT-3 Q3_K_XL and Q4_K_M | Generated C reads the original split GGUF shards directly. The experimental loopback reader streams text; Q4_K_M matched 48 greedy IDs across two prompts. That comparison did not establish completed answers, natural stops, or matched latency. [CLI and loopback runbook](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-runbook.html#intellect3-direct-text) |
| Text and tool use | Ai2 DR-Tulu2-4B BF16 | The generated Qwen3.5 circuit ran text and teacher-forced continuation against CPU PyTorch. A local HTTP trial completed a search tool call and response. [Replay and serving command](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-runbook.html#dr-tulu2-bf16-replay) |
| Numeric table classification | PriorLabs TabPFN v1 | A generated 12-layer classifier accepts new finite numeric tables at the labeled-row and query-row counts chosen at build time. The tested preset covers 1–100 features and 2–10 classes. [Build, prediction and tested datasets](https://c-kernel-engine.github.io/C-Kernel-Engine/model-bringup-guide.html#tabpfn-v1) |
| Text serving | DaisyRose-27B and Arete 27B BF16 | Generated C served pinned short requests. Each checkpoint has its own prompt and reference checks. [DaisyRose serving](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1204) · [Arete acceptance](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1243) |
| Recurrent text generation | RWKV-7 | Short-prompt generation and recurrent-state checks. [RWKV-7 evidence](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1177) |
| Image questions | Nemotron Nano 12B v2 VL | A pinned generated RADIO encoder/projector and decoder read simple images through a local HTTP service. A Pi harness read a user-approved image in a one-shot test. One tile only; broad OCR quality and multi-image serving are not certified. [HTTP evidence](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1230) · [Pi result](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1233) |
| Image questions | Instella-VL-1B | The Python host matched PyTorch on two color fixtures. With `--standalone --generated-vision-dir DIR`, Python prepares one request. Run `cd DIR && ./instella` to replay generated vision, the spatial bridge and native C decoding without Python. One red fixture matched the host prefix and both token IDs. The request uses about 8 GiB on disk. [Color-pair replay](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1162) |
| Transcription | Whisper Large-v3 and Nemotron Streaming ASR | Large-v3 matched 62 speech tokens and the reference transcript on the tested recording. Nemotron transcribed a 2.16-second WAV and matched all 37 reference token and blank events. [Large-v3 recording](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1090) · [Nemotron WAV replay](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1264) |
| Transcription | Cohere Transcribe 2 BF16, Nano and full 2B | Both generated paths covered five minutes of audio; Nano also covered 42 minutes in 79 chunks. An opt-in generated decoder cache preserved the tested token trajectories, not bitwise logits. [Long-audio evidence](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1488) · [Cache replay](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1490) |
| Speech synthesis | Kokoro 82M, Ming3 TTS 0.5B, Qwen3-TTS | Kokoro builds from public weights and speaks from a Linux C application. Ming3 and Qwen3-TTS CustomVoice have produced WAVs. Qwen3-TTS Base separately matched the first frame’s 16 speaker-conditioned codec IDs. [Speech guide](https://cke.antshiv.com/guides/speech) · [Kokoro C application](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1355) · [Ming3 speaker trial](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1212) · [Qwen Base scope](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1213) |
| Document speech | Phonon 31M | A standalone Linux program reads bounded English sentences and writes WAV audio. On a ten-sentence document, Whisper recovered all 107 normalized words in order. [Export and run the reader](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-tts-phonon-bringup.html) |
| Speech generation | Fish Audio Drama 3 | A [text-to-WAV CLI, REPL and speech endpoint](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-runbook.html#drama-speech) use Python to coordinate generated frame and codec calls. [Harness and fixture](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1236) |

### Decision models

These paths score choices or return typed decisions rather than generate chat
continuations. A score replay, a text-to-decision request, and readout training
are separate evidence.

| Family | Verified boundary |
|---|---|
| **Joey-1** | Generated C matched both reference choices on two text questions and reproduced both with a shared prefix. A separate native FP32 readout training run used frozen backbone features. Vision, quantized execution and backbone training remain unverified. [Replay and training commands](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1492) |
| **Strands** | Accepts fresh JSON questions and returns typed answers. [Request harness](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1269) |
| **Cloudflare Clef 2** | Generated FP32 C trained the released decision head on six synthetic feature rows. Four AdamW steps and input gradients passed PyTorch comparison. [Head-only CPU timings and memory](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-clef-decision-head.html#clef2-cpu) |
| **Sage-Decision 1.5 0.8B** | [CPU text and image decision pilot](#sage-decision-15-08b). The publisher runs the BF16 backbone. Generated CKE C scores only the allowed symbol prefix for each question. |
| **Clef-Flash and Karpo** | Clef-Flash scores supplied features and supports head-only training. Karpo trains its readout on features produced from fresh text. [Clef-Flash guide](https://cke.antshiv.com/guides/model-clef-flash-decision-head) · [Karpo training](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1272) |
| **Bison-1, Groundhog-1, and Inkling Decision** | [Bison choice scoring](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-runbook.html#bison-choices) accepts text through a CLI, REPL and loopback endpoint. Groundhog has a bounded BF16 score replay. Inkling Decision has a generated BF16 sliding-attention prefix and a separate confidence-gate replay; this is not a complete decision workflow. [Bison](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1208) · [Groundhog](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1218) · [Inkling Decision](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1293) |

### Robotics and video

These results use recorded observations, prepared inputs, or individual checkpoint components. They measure offline inference. Physical robot control requires separate validation.

| Family | What the generated code does |
|---|---|
| **SmolVLA** | Produces 50 rows of six unnormalized SO100 action values from a prepared visual observation. The recorded replay matched PyTorch postprocessing within 6.11 × 10⁻⁵ maximum absolute error. [SO100 replay](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1417) |
| **Kyutai REKI** | A standalone C process runs the two camera views, positioned text decoder and action schedule for one prepared LIBERO observation. All ten action stages matched the retained trajectory byte for byte. [Replay instructions](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-runbook.html#reki-libero-replay) |
| **Microduck Velstand** | One generated entry maps 61 observation values to 14 action values. All 32 deterministic inputs passed the pinned ONNX Runtime comparison. [Policy and reference results](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1363) |
| **NVIDIA Alpamayo 2 Edge** | Generated FP32 C replays a recorded scene from RGB and history to 64 poses. Reusing unchanged vision features took 26.95 s on the second call after a 47.18 s first call in one i7 trial. [Offline CPU measurements and limits](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-alpamayo2-edge.html#vision-reuse) |
| **NVIDIA Cosmos Policy (DROID)** | The offline runner accepts three RGB views, literal instructions and robot state, then returns a 32-by-8 action chunk. On the pinned diagnostic all action values met the declared bounds, but connected vision latents did not. Synthetic tests verify that mixed instruction lengths can share one arena without changing results. [Recorded replay](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1477) · [Mixed-length regression](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1500) |
| **LingBot-VLA 2.0 (RoboTwin)** | Generated C runs the 36-layer action denoiser for one velocity evaluation with supplied prefix caches. State normalization and action unpacking have a separate exact PyTorch check. A later released replay failed one layer-19 attention bound; native image/text cache generation and the connected denoising schedule are still open. [Denoiser](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1472) · [State/action I/O](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1499) · [Open attention discrepancy](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1502) |

### Diffusion models and video components

| Family | Verified boundary |
|---|---|
| **Zyphra ZAYA1.5-8B-Diffusion** | Experimental [single-forward CPU diffusion and multi-token prediction (MTP)](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-zaya-parity-replay.html) in generated C. The [v8 REPL and HTTP server](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-zaya-parity-replay.html#resident) use resident BF16 weights. Two short Ryzen prompts passed eight full target rows. AVX2 parity and speedup remain open. |
| **Nemotron Sigma-3B BF16** | Native seeded text diffusion and a resident REPL with cancellation recovery. Short DDPM prompts ran; DDIM trajectory parity and broader answer quality remain open. [REPL and numerical limits](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1226) |
| **Black Forest Labs FLUX 3 Action** | Generated C replayed the four-step joint video/action UniPC sampler on supplied velocities against the pinned publisher implementation. The checkpoint is gated; native denoiser and observation-to-action execution are not verified. [Sampler replay](https://github.com/C-Kernel-Engine/C-Kernel-Engine/pull/1459) |
| **Mochi 1 preview** | Generated FP32 T5, asymmetric video transformer, guided flow steps and causal video decoding on CPU. The compact BF16 weight package runs with a native C terminal or CLI after compilation. [Run a small clip and compare to Diffusers](docs/site/v8-runbook.html#mochi-video) · [Kernel oracles](tests/test_v8_mochi.py) |
| **Wan video VAE** | Generated BF16 encoding goes from normalized frames through the down blocks, middle attention and latent mean/log-variance projection. This is encoder evidence, not video generation or a connected policy parity result. [Encoder test](tests/test_v8_wan_video_ingress.py) · [Execution scope](docs/site/_pages/v8-model-execution-ownership.html) |

### Pending model work

| Lane | What is still missing |
|---|---|
| **Nemotron 3.5 Transcribe 30B-A4B IQ4_NL** | Main has generated raw mel, released PEE pre-encoder projection replays, and the first released routed decoder block. The independently generated audio prefix and the stateful full decoder must be connected before CKE can score a WAV-to-transcript run. This is separate from the working Nemotron Streaming ASR lane. [Audio frontend](docs/site/_pages/v8-nemotron35-generated-raw-mel.html) · [Decoder block](docs/site/_pages/v8-nemotron35-transcribe-iq4nl-block.html) |
| **Granite Docling V2 2B** | The page reader above verifies the 500M checkpoint only. The 2B checkpoint needs its own import, page, and DocLang structure checks. |
| **Broader vision serving and OCR** | The tested image bundles and document readers do not certify every family or artifact. Track encoder, decoder, image quality and HTTP/harness evidence separately in the [vision status matrix](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-vision-status.html). |

## Discovery

Run `version/v8/scripts/cks-v8-run discover` from a checkout to print this guide.
Run `version/v8/scripts/cks-v8-run discover deployment` to list independent
deployment checks for the model directory, circuit and regression inventories,
model maps, MTP sources and vision releases. These lists overlap. A listed
source is a test target, not a claim of working inference.

### Inspect inference and training with the IR visualizer

Set `BUILD` to a generated v8 model directory and `RUN` to a training run.
Use either input alone or both together. Choose a new output directory.

```bash
version/v8/scripts/cks-v8-run discover ir --inference "$BUILD" --training "$RUN" --output build/ir-review
version/v8/scripts/cks-v8-run discover ir --inference "$BUILD" --training "$RUN" --output build/ir-review --verify-only
```

Open `inference/ir_report.html` or `training/ir_report.html` under the output
directory in an offline browser. Python prepares the reports on the build host.
The reports embed data that may include private paths, tokenizer samples and
training batches. Review them before sharing.

* **Inference** — choose Graph View in Kernel Flow to follow prefill and decode, compare the selected
  kernels and buffers with Memory Layout, then inspect Data & Tokenizer and X-Ray.
* **Training** — open How Does the Graph Flow? to trace the forward and backward
  graphs against the execution plan. Inspect tensor slots, gradients, optimizer
  state and step timings when the run captured them.
* **Profile** — distinguish measured kernel timings from estimated roofline points.
  Missing profiles or counters mean no measurement was supplied.

`ir-evidence.json` records graph counts and SHA-256 hashes. Recheck it against
the original run before releasing a bundle. The [family report](docs/site/v8-model-execution-ownership.html)
tracks inference and training examples separately. Custom circuits without these
IR files still need their own evidence. An offline report shows what was compiled.
Numerical parity and execution on the target CPU require separate tests.

The nightly fast regression table shows **IR visualizer** for each inference
build. PASS requires a fresh report verified against that build. N/R means no
result was recorded, including older runs and custom circuits. The visualizer
health and vision artifact jobs test the UI and fixtures separately.

### Run a model regression

For a disposable validation checkout, run
`python3 scripts/agent_worktree.py --ref origin/main -- python3 -m pytest -q tests/test_v8_prefill_codegen.py`.
Use a foreground command and keep checkpoints outside the checkout. Write reports
and dumps to `$CK_EVIDENCE_DIR`. The wrapper prints the evidence directory, saves
combined output and exit status, and removes clean detached checkouts after
success or failure. Inspect `run.json` for retained work. Use `--scratch-root`
and `--evidence-root` before `--` to select storage on a shared host.

Start with one checkpoint, a pinned revision and a small reproducible input.
Before calling a model ready for readers, test one or two documented commands
from a clean checkout through a useful answer. Record the CPU, dependencies,
checkpoint revision, command, exit status and actual response. Repeat offline
with the cache populated. Report a prepared bundle or a token replay separately.
See [the launcher tests](tests/test_v8_first_run.py) for examples.
For each step record **passed**, **failed**, **untested** or **inapplicable**
with the command and evidence. A successful replay proves only the exercised path.

1. **Identify the model.** Check this README, `version/v8/model_maps/`, the
   publisher config, tokenizer or media processor, weight index and template.
   Record modality, dtype per component, quantization, CPU ISA, context and
   optional heads. Identify which components a converter skips.
2. **Follow the circuit.** Inspect `version/v8/circuits/` or the model's
   builder in `version/v8/scripts/`. Follow tensor names from input to output
   including branches, persistent state, masks and resets. The DSL compiler in
   `version/v8/dsl_compiler/` lowers operations, binds providers and plans
   memory. Check each stage in `ir_lower_1.py` through `ir_lower_3.py`.
3. **Trace a kernel to C.** A kernel map describes the interface, shapes,
   access, dtype and argument bindings. Inspect `version/v8/kernel_maps/`
   and its registry and source index. For example, follow
   `speculative_prefix_bf16_checked.json` to
   `ck_speculative_prefix_bf16_checked` in `src/kernels/bf16_checked_tensor_ops.c`.
   Verify the selected implementation against an independent numerical oracle.
4. **Inspect the stitched program.** Compare producer outputs to consumer
   inputs, sizes, offsets and lifetimes in the layout and lowered calls.
   For a standard decoder inspect `layout_prefill.json`, `lowered_prefill_call.json`
   and their decode counterparts. Checked bundles emit `circuit.json`,
   `layout.json`, `call.json`, `generated.c` and `build-identity.json`.
   Verify which library actually ran. Use `--generate-visualizer` where supported
   and open `ir_report.html`. List any stages outside the generated program.
5. **Measure numerical parity.** Freeze inputs, cache positions, precision and
   tolerances. Compare full rows with PyTorch or the matching quantized reference.
   Include prefill, cached continuation and boundary cases. For MTP also force
   rejection and acceptance and compare committed history with greedy decoding.
   Run `python scripts/audit_mtp_sources.py --fetch` for the pinned publisher
   configs, indexes and bounded shard headers listed in
   `version/v8/regression/mtp_sources.json`. Omit `--fetch` to replay offline.
   DaisyRose checks a single text draft layer. Drama 3 checks the shared
   speech tower for ten audio codebooks. These modes have different purposes.
   The signature covers sorted draft names, storage types and shapes. A pass
   leaves payload integrity, generated execution and speed unverified.

   Run `version/v8/scripts/cks-v8-run discover mtp` to list the pinned
   draft contracts as JSON lines. Inspect local Safetensors without fetching,
   exporting or compiling with the following command.

   ```sh
   version/v8/scripts/cks-v8-run discover mtp --repo Qwen/Qwen3.5-4B \
     --checkpoint /path/to/checkpoint
   ```

   Listed contracts start as `uninspected`. Local inspection reports
   `detected`, `missing` or `incompatible`. Execution stays `unverified`
   until tested separately. For Qwen GGUF use the converter's standalone
   `--mtp-manifest-out` inspection instead.

   The [Qwen3.5-4B training pilot](docs/site/_pages/v8-mtp-training-pilot.html)
   shows how to capture teacher rows, train a small draft through CKE,
   export it and verify the generated head against the live greedy target.
   This offline experiment leaves serving defaults unchanged.

   To inspect a local Safetensors checkpoint and preserve only the validated
   draft tensors, run the following from the repository root.

   ```sh
   python scripts/audit_mtp_sources.py --repo Qwen/Qwen3.5-4B \
     --checkpoint /path/to/checkpoint --companion-out /path/to/nextn.safetensors
   ```

   Supply the pinned assistant directory for a separate Gemma assistant.
   The input needs config.json and either model.safetensors or the index
   and its shards. The optional export copies the original storage bytes,
   normalizes model.mtp.* to mtp.* for contracts using that prefix, and
   refuses to overwrite files. It leaves base conversion unchanged.
   Without `--companion-out`, missing drafts report `missing` and allow
   base-only use. Requested export fails on missing or incompatible drafts.
   A detected contract and output SHA-256 identify the layout and exported
   file. They do not certify publisher provenance or executable support.
   Run `python scripts/nightly_runner.py --tests v8_mtp_sources --require-executed`
   for the offline regression cases.

   Check the GLM-4.7-Flash and GLM-4.5-Air draft input stages with
   `OMP_NUM_THREADS=2 python -m tests.replay_glm_nextn --fetch`. Omit
   `--fetch` for offline replay. The initial run downloads metadata and
   about 80 MiB of SHA-256 pinned BF16 slices into `build/mtp-sources`.
   Each case uses four embedding rows (position zero masked by the caller)
   and seeded synthetic predecessor states. Generated C and PyTorch both
   use FP32 for the two RMS norms, embedding-first join and bias-free
   projection. Replay checks each intermediate with atol and rtol of 1e-5.
   The draft attention, experts, logits and target verification remain untested.
   Run `python scripts/nightly_runner.py --tests v8_nextn_f32_ingress v8_qwen35_nextn_ingress --require-executed`
   for the small offline arithmetic and transaction tests.

   To compare the single dense Qwen3.5-4B NextN block with the Transformers
   decoder layer, use the complete local checkpoint, tokenizer.json, and
   the companion exported above. Choose a fresh output directory.

   The header embeds the anchor and joins it with the normalized predecessor
   state. The body runs one cached attention and feed-forward layer. The
   footer normalizes and projects to the tied vocabulary before greedy
   selection. The compiler resolves the draft and verifier ports in
   `execution-bindings.json`. Inspect `circuit.json`, `call.json` and
   `generated.c` in each of the `block/` and `verify/` output directories.

   ```sh
   python -m tests.replay_qwen35_nextn_block --checkpoint /path/to/checkpoint \
     --companion /path/to/nextn.safetensors --output build/nextn-replay \
     --prompt 'Explain why a checksum changes when a file changes.'
   ```

   The replay uses raw text and checks that the companion matches the target
   shards. The generated draft expands BF16 weights to FP32 once and reuses
   the tied embedding table for the 4B vocabulary projection. For a dense
   single-layer draft with `tie_word_embeddings=false`, the replay requires
   a separate BF16 `lm_head.weight` with the embedding table's shape. Both
   matrices follow the selected draft storage format. Synthetic full-sequence
   tests cover untied projections across all four storage options. Transformers
   supplies BF16 target hidden states and scores. The generated greedy
   verifier is shared with ZAYA. The draft session retains only the consumed
   prefix and restores accepted inputs with authoritative target states.
   The prefix library links `src/runtime/checked_mtp_session.c` for native
   proposal, verification, commit and cancellation. The host supplies target
   scores, predecessor rows and the count actually consumed. Query
   `ck_mtp_capabilities_v1` on the bound session for draft-only capabilities.
   Target checkpointing and HTTP serving require separate validation.
   See `rows.json` for per-position errors and `summary.json` for acceptance
   and continuation. This offline check does not certify native target cache
   rollback, serving latency or throughput.

   To check packed storage, add `--storage Q4_K`, `--storage Q5_K` or
   `--storage Q8_0` and `--ggml /path/to/libggml-base.so` from the pinned
   llama.cpp build. The replay uses ggml only to pack and independently
   decode the matrices. Generated C uses CKE providers for lookup
   and all projections. The target stays BF16. Compare predictions against
   the same storage oracle first, then compare with F32 for quantization drift.
   Add `--trials 5` to measure repeated one-token proposals at a fixed cache
   position after warmup. Timing includes the host call and excludes packing,
   compilation, target verification, commit and cancellation.
6. **Locate the first divergence with X-Ray.** Compare matching intermediate
   tensors in execution order. Follow the first failing tensor to its producer,
   operands, kernel and allocation. See `version/v8/scripts/xray_operation_bundle_v8.py`
   and `xray_train_activations_v8.py`. Preserve the failing input as a regression.
   For a slowdown at a prefill boundary, capture one prompt with
   `CK_TRACE_POS=1` and save stderr. Run
   `python version/v8/scripts/xray_performance_attribution_v8.py --position-trace trace.log --prompt-tokens 823 --call-ir "$RUN/lowered_prefill_call.json"`
   with your actual token count. Inspect the batched and decoded row counts
   and the layer, operation and provider behind any history restriction.
   A final singleton may use decode. A longer decode span fails when all
   providers support batched continuation. Check numerical parity separately.
   Test backward, optimizer steps, LoRA and QLoRA separately when applicable.
7. **Exercise the user interfaces.** For text, use the Start Here command
   with a prompt and again without it for the REPL (`scripts/ck_chat.py`).
   Send two turns and test stopping. The separate native CLI for compatible
   compiled models is `make ck-cli-v8` then `./build/ck-cli-v8 --bundle DIR`.
   See the [native host preview](#native-text-host-preview) for HTTP and the C REPL.
   Use `cks-v8-run audio --help` for audio. Record the actual frontend used.
8. **Serve and repeat.** For supported decoders run `version/v8/scripts/cks-v8-run serve MODEL --port 8080`.
   Verify `/v1/models`, streamed and ordinary `/v1/chat/completions` and
   `/v1/responses` against the same rendered CLI prompt. Check cancellation,
   request isolation and context overflow. Reuse `server/live.py` for HTTP
   policy. Register regressions in `scripts/nightly_runner.py`. Report warm
   latency and sustained throughput separately from compilation and loading.

9. **Compile once, deploy independently.** Before marking any model family
   independently deployable, [run the isolated Linux gate](version/v8/CONTRACT_POLICY.md#independent-deployment)
   for that exact checkpoint, precision and interface. Publish the report
   with the reference input, expected output and build identity. Record
   untested combinations as unverified. This applies to text, ASR, TTS,
   vision, OCR, video, decision and robotics models, including quantized,
   speculative and training paths. With a trusted `packages/ID/run`,
   optional `packages/ID/assets/` and independent `references/ID/stdin` and
   `references/ID/stdout`, run

   ```sh
   version/v8/scripts/cks-v8-run discover deployment --model family-nemotron-3-5-decision \
     --verify packages references --json
   ```

   Repeat `--model` to select more entries. Omit it to require all entries.
   No code runs during inventory listing. Verification runs trusted programs
   twice in isolated Linux environments with only the declared data files.

### Native text host preview

Build once on Linux with Python, the v8 build prerequisites, pkg-config,
libmicrohttpd and json-c development headers. On Debian or Ubuntu the additional
packages are `pkg-config libmicrohttpd-dev libjson-c-dev`. Set MODEL to a
supported local GGUF and choose a new output directory.

```bash
make ck-host-bundle-v8 CK_HOST_MODEL="$MODEL" CK_HOST_DIR="$PWD/build/text-host" CK_HOST_THINKING=suppressed
cd build/text-host
sha256sum -c SHA256SUMS
./ck-host-v8 --bundle . --prompt "What is the capital of France?"
./ck-host-v8 --bundle .                   # C REPL, independent prompts, /reset, /exit
./ck-host-v8 --viz . > /tmp/cke-ir.html   # copy the compiler's embedded report
./ck-host-v8 --server . --port 8080
```

From another shell, run

```bash
curl http://127.0.0.1:8080/v1/models
curl -H 'Content-Type: application/json' http://127.0.0.1:8080/v1/chat/completions \
  -d '{"model":"local","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64,"temperature":0}'
```

Keep the generated directory together on a compatible Linux CPU with the
required shared libraries. Check `ldd ./ck-host-v8` and `ldd ./libmodel.so`.
Use only trusted local bundles. The checksum list covers the runtime files
and IR report. It does not authenticate their origin. The C host needs no
Python process. Python builds the graph and renders the HTML at compile time.
Changing the compiled thinking mode requires regeneration. The default
`auto` uses the circuit default.

The preview accepts one user turn with an optional preceding system turn,
greedy decoding, up to 1,024 requested tokens within model capacity and a
64 KiB body. It handles requests serially on loopback. Use the existing Python
server for SSE, tools, history, Responses and multimodal requests. The default
`cks-v8-run run` and `serve` commands still use the Python hosts.
For a terminal without HTTP dependencies, use `make ck-cli-v8` and
`./build/ck-cli-v8 --bundle DIR` on an existing generated model.

### Native speech preview

Build with `make ck-cli-v8 ck-host-v8` using the text host dependencies above.
Choose one trusted package per process. Both binaries support the terminal
examples. Only `ck-host-v8` supports HTTP. Run each server in its own terminal.

For Whisper Base, use the generated audio directory containing `encoder/`
and `decoder/`, each with `libmodel.so`, `weights.bump` and `weights_manifest.map`.
See the audio build example above. The REPL accepts one WAV path per line,
`/reset` and `/exit`. The encoder and decoder stay loaded.

```bash
export CK_ASR_PAIR="$HOME/.cache/ck-engine-v8/models/openai--whisper-base--audio"
wav=version/v8/test_assets/parakeet_tdt_0_6b_v3/2086-149220-0033.wav
build/ck-cli-v8 --asr "$CK_ASR_PAIR" --audio "$wav"
build/ck-cli-v8 --asr "$CK_ASR_PAIR"
build/ck-host-v8 --asr "$CK_ASR_PAIR" --server --port 8081
# From a second shell in the repository
curl -fsS -H 'Content-Type: audio/wav' --data-binary @version/v8/test_assets/parakeet_tdt_0_6b_v3/2086-149220-0033.wav \
  http://127.0.0.1:8081/v1/audio/transcriptions
```

HTTP accepts raw mono 16 kHz PCM16 WAV up to 28 seconds and 1 MiB.
It returns JSON with text, generated token count and finish reason.
Multipart uploads, streaming and timestamp options are unsupported.

For [Kokoro](docs/site/v8-tts-kokoro-bringup.html), use a package with
`frontend/native-kokoro-text`, `frontend/us-gold.cklex` and the generated
`bundle/` with its native dispatcher. Each utterance starts a native frontend
with seed 42. Use short phrases in the package dictionary. The REPL writes
numbered WAVs in an existing directory and accepts `/exit`.

```bash
export CK_TTS_PACKAGE=/path/to/complete
out=$(mktemp -d)
build/ck-cli-v8 --tts "$CK_TTS_PACKAGE" --prompt 'Hello there.' --output "$out/hello.wav"
build/ck-cli-v8 --tts "$CK_TTS_PACKAGE" --output-dir "$out"
build/ck-host-v8 --tts "$CK_TTS_PACKAGE" --server --port 8082
# From a second shell
curl -fsS -H 'Content-Type: application/json' -d '{"input":"Hello there."}' \
  http://127.0.0.1:8082/v1/audio/speech -o reply.wav
```

Run `python -m pytest -q -rs tests/test_v8_native_speech_interfaces.py`
with both variables exported. Each missing package skips its own test.
The tests compare the terminal and HTTP results with the existing native
paths, including repeated requests with an empty executable search path.
These checks cover interface consistency. Independent model parity, MTP and
quantization require separate tests.

### Interface regression

For the enabled local text checkpoints in `version/v8/regression/families.json`,
run the Linux interface checks with a fresh report directory. Select individual
entries with repeatable `--family` options. The run directory can reuse prior builds.

```bash
make ck-cli-v8 ck-session-v8
python version/v8/scripts/check_model_interfaces_v8.py --run-root build/interface-models --report-root build/interface-results
```

Build `make ck-host-v8` and append `--native-host "$PWD/build/ck-host-v8"`
to the interface command to require native text, two C REPL turns, the
compiled report and HTTP isolation with an empty executable search path.
The native text tests compare generated IDs and the first logit row hash
against explicit token replay. A successful interface check alone does not
establish answer quality or numerical agreement with an external oracle.

Inspect `report.json` for native token agreement, two REPL turns, embedded IR
operations, HTTP text agreement, answer quality and prompt lookup. The CLI and
server can render different templates. Their text equality is reported separately.
A missing checkpoint or zero proposals leaves the sweep incomplete. Prompt lookup
tests greedy verification only. Provider-trained MTP needs its own numerical replay.
The optional `run --token-trace-json PATH` records prompt IDs and generated text.
Use a new private file for each run.

## Model Support and Evidence

CKE separates coherent execution from sampled numerical agreement, exact token
trajectories, memory-planner capacity, multimodal certification, and performance.
The table records the strongest mainline evidence, not every circuit that happens
to compile.

The runnable table above includes both certified and bring-up lanes. CKE uses three
evidence levels:

- **Bring-up:** real weights convert, compile, and execute coherently. This is not
  numerical certification.
- **Full-model numerical certification:** tokenizer or processor inputs, every
  executed layer and state transition, final logits, and a bounded decode
  trajectory agree with an independent implementation under a declared exact or
  tolerance contract. A 100-token smoke or one matching top-1 token is insufficient.
- **Production certification:** full-model numerical certification plus the
  advertised context or media envelope, repeatability, memory safety, supported
  ISA coverage, application-quality fixtures, and recorded performance.

The exact modality-specific gates are defined in the
[v8 runbook](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-runbook.html).
The [kernel-map guide](https://c-kernel-engine.github.io/C-Kernel-Engine/kernel-maps.html)
explains how every selected provider carries its numerical ownership, and the
[model and kernel matrix](https://c-kernel-engine.github.io/C-Kernel-Engine/model-kernel-matrix.html)
records the strongest evidence for each family.

| Model family and tested artifact | Strongest current evidence | Longest demonstrated boundary | Published CPU/ISA evidence |
|---|---|---:|---|
| Qwen2 0.5B, Qwen3 0.6B, Llama/Nanbeige 3B, GPT-2 | Coherent GGUF end-to-end nightly lanes | 1,024 tokens where recorded | Commodity x86 nightly lanes; provider selected from detected ISA |
| Gemma3 270M IT Q4_K_M and UD-Q4_K_XL | 256/256 complete-vocabulary rows bit-exact to llama.cpp for both artifacts via a circuit-declared numerical schedule | 520-token boundary nearly exact but differs at five rows; longer-context bit-exact certification open | Commodity x86 nightly lanes; schedule contract documented in the numerical-contracts case study |
| Qwen3.5 0.8B Q4_K_M | Coherent hybrid-DeltaNet end-to-end nightly lane | 1,034 tokens | Commodity x86 nightly lanes |
| Qwen3.5 35B-A3B Q4_K_M | Coherent text end to end with quantized provider and trajectory gates | Short-context certification; long-context work remains open | Intel AVX2/AVX-VNNI and AMD Zen 5 development runs |
| Qwen3.6 27B Q4_K_M | Exact provider-level DeltaNet and quantized prefill evidence; model-level 1K logit parity remains open | Kernel and short-prompt boundaries | Intel Ice Lake AVX-512/VNNI x16 measured; AVX2 fallback contracts |
| Qwen3.8 27B dense Q4_K_M | 4,000/4,000 full-vocabulary rows bit-exact to llama.cpp; six complete long-context artifact runs | 4,096-token exact trajectory; 131,072-token execution; 262,144-token planner | Ryzen 9 9950X3D Zen 5 artifact runs |
| Qwen3.8 Flash Next 120B-A6B Q4_K_M | 40-token batched prompt plus 64 full-vocabulary decode comparisons bit-exact to llama.cpp including the prefill row; all-layer X-Ray reported 45,285 exact comparisons with zero value differences | 8,192-token configured capacity (capacity, not consumed-context certification); BF16, long-context, and performance certification open | Ryzen 9 9950X3D Zen 5 artifact runs |
| Qwen3-VL and Qwen3.6-VL | Qwen3-VL is the promoted vision baseline; Qwen3.6-VL has a separate resumable private vision-evaluation lane | 1,024-token text smoke plus image-corpus checkpoints | Intel and AMD x86 vision/parity lanes; exact scope is report-specific |
| Gemma4 E4B IT Q4_K_M and BF16 | Coherent Q4_K_M generation plus safetensors/PyTorch numerical lane; vision bridge is smoke-level | 2,048 tokens | Intel AVX2 and AMD Zen 5 development runs |
| GLM4 9B and Nemotron Nano 9B v2 Q4_K_M | Coherent end-to-end text; partial-RoPE/FP16-KV and Mamba2 contracts respectively | 1,024 tokens | x86 runtime and parity lanes |
| Kimi-VL A3B BF16 text decoder | Repeatable coherent text; first token and top-20 match PyTorch, cosine 0.997696 | 2,048 tokens | Intel AVX2 and Ryzen AVX-512 |
| Muse-Glimmer 30B BF16 text decoder | 384/384 finite full-vocabulary logit rows and all greedy tokens bit-exact to pinned PyTorch eager BF16 | Three 128-token trajectories; window-boundary and long-context certification remain open | Ryzen 9 9950X3D AVX-512 BF16 with oneDNN 3.12 and PyTorch SLEEF |
| Cohere2 Command R7B Q4_K_M | First eight greedy positions agree with llama.cpp | 2,048-token runtime smoke | x86 runtime lane; long trajectory and matched performance open |
| Cohere North Mini Code 30B-A3B Q4_K_M | Coherent, repeatable text plus identical first-logit hash and token sequence across two full-capacity runs | 131,072-token execution | Ryzen 9 9950X3D AVX-512/VNNI; average 71.35 tok/s prefill and 0.65 tok/s full-history decode |
| Cohere Command A+ 218B/25B-active W4A4 | Native packed NVFP4 runtime maps 675/675 required weights, passes leaf parity, and produces coherent short text | 126-token prompt plus 32 decode steps | Ryzen 9 9950X3D short bring-up; full-model and long-context parity open |
| Laguna-XS 2.1 Q4_K_M | Coherent text; exact embedding/RMSNorm and near-exact router replay | 2,048 tokens | Ryzen Zen 5 bring-up; diagnostic llama.cpp oracle |
| Instella-MoE 16B-A3B BF16 | Top-1 PyTorch match and 0.99998 full-logit cosine at the tested checkpoint | 32-token checkpoint | x86 BF16 reference/runtime lane; quantized and long trajectories open |
| Whisper Tiny, Base, and Small FP32 | Token-exact Hugging Face trajectory on public JFK fixtures | JFK fixture; 33-second Base long-form fixture | Generated x86 encoder/decoder runtime |
| Parakeet TDT 0.6B v3 FP32 | Generated-C frontend, encoder and TDT decode under a native host; historical Python reference: exact 50-token/50-duration trajectory and complete 42-minute run | English audio; multilingual speech, concurrent sessions, and diarization remain open | Historical Python reference on Ryzen 9 9950X3D: five-minute 7.25% WER, RTF 0.771; 42-minute RTF 0.847, 3.29 GiB peak RSS. Not generated-runtime benchmarks. |
| Cohere Transcribe 2B mixed FP16/FP32 | Generated-C frontend/encoder and decoder libraries under a native C host; historical Python reference: exact short trajectory and complete 42-minute VAD-sliced run | English audio with externally supplied speech segments; native VAD, independent timestamp accuracy, multilingual and concurrent-session certification remain open | Historical Python reference on Ryzen 9 9950X3D: five-minute RTF 0.220–0.225, about 8.51 GB peak RSS; 42-minute RTF 0.252, 8.75 GB peak RSS. Not generated-runtime benchmarks. |

The [model and kernel matrix](https://c-kernel-engine.github.io/C-Kernel-Engine/model-kernel-matrix.html)
contains per-family commands, formats, open boundaries, and evidence classes. The
[v8 runbook](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-runbook.html)
contains long-context, OCR, audio, engineering-quality, and overnight readiness
commands. Hardware coverage never implies that every model and quantization passed
on every listed ISA; consult the linked report before quoting a result.

### Cohere Portfolio Status

CKE follows Cohere's downloadable model families without treating every model on
the [Cohere overview](https://cohere.com/models-overview) as locally supported.
Hosted Embed, Rerank, and Parse services are outside CKE's local-weight runtime
scope. The larger gated Command A and Aya checkpoints also require their own
real-artifact evidence before promotion.

No Cohere lane currently satisfies CKE's complete production-certification gate.
The rows below deliberately distinguish real-weight bring-up, sampled numerical
evidence, and blocked work from full-model certification.

| Cohere lane | CKE status | Current evidence and boundary |
|---|---|---|
| Command R7B | Sampled numerical support | First eight greedy positions agree with llama.cpp; long-trajectory parity and matched performance remain open. |
| North Mini Code 30B-A3B | Coherent E2E and 128K capacity | Q4_K_M text is coherent and repeatable. Two 131,072-token runs consumed the same hashed input and produced the same first-logit hash and token sequence; practical long-code quality remains a separate gate. |
| North Micro Vision 2.4B | Real-image E2E; corpus certification in progress | A real image produced a coherent field answer through generated encoder, bridge, and decoder runtimes. Private vision task-quality certification remains open; llama.cpp does not currently provide the required Cohere Compass vision oracle. |
| Cohere Transcribe 2B | Generated components with native bounded long-audio host | The mixed FP16/FP32 BUMP path accounts for all 2,104 tensors. Generated-C frontend/48-layer encoder and 8-layer decoder libraries are connected by a native C host; speech segments are supplied externally. The earlier Python native-kernel reference matched the short 32-token trajectory, the five-minute 686-word CrispASR transcript, and completed the 42-minute VAD-sliced recording. Those reference results are not generated-runtime performance or independent timestamp certification. Native VAD, multilingual, concurrent-session, quantized, and optimized execution remain open. |
| Command A+ 218B/25B-active W4A4 | Experimental real-weight text bring-up | The native packed NVFP4 runtime maps 675/675 required weights and produces coherent short text. Leaf parity and bounded X-Ray pass; full-model, long-context, vision, quality, and matched-performance certification remain open. |
| Command A Vision 112B | Planned, not supported | Official 128K dense vision checkpoint; no CKE real-weight encoder, bridge, decoder, or OCR parity claim. |
| Aya Vision 8B and 32B | Planned, not supported | SigLIP2 encoder plus Command R/Aya text backbones; no CKE real-weight multimodal trajectory claim. |
| Command A Translate 111B | Planned, not supported | Official context is 8K input plus 8K output. Model access, tokenizer/protocol validation, full-model parity, and multilingual quality fixtures are required. |
| Aya Expanse and Tiny Aya text | Planned, not supported | Multilingual text support requires exact tokenizer/protocol evidence and language-specific trajectory and quality tests. |

The longer argument behind that direction is documented in [the CPU and smaller-model strategic bet](https://www.shivasnotes.com/blog/5878/Why-I-Stopped-Getting-High-on-the-Newer-AI-Models-And-Why-My-Strategic-Bet-Is-Still-Consistent-CPUs-Smaller-Models-and-Less-Compute-Will-Win) and the project origin story, [Unimporting PyTorch](https://www.shivasnotes.com/blog/5872/Unimporting-PyTorch-How-Constraint-and-Curiosity-Built-a-C-Kernel-Engine).

## AI-Assisted Engineering and Human Accountability

CKE is explicit about how it is built. Much of the early FP32 kernel, training, and runtime foundation was handwritten by the maintainer with AI assistance. As successive GPT-5-generation coding agents became more capable, a growing share of later implementation, testing, performance investigation, numerical-parity diagnosis, and documentation was produced by agents working under human orchestration.

The project has also used MiniMax and other open-model assistants for bounded implementation and research tasks. Claude has been used mainly for visual communication, including early SVG diagrams, rather than as the primary kernel-engineering agent. In the maintainer's experience on this specific repository, Claude generally produced a less favorable cost-to-result ratio for sustained compiler, numerical-parity, and performance work. This is a disclosure of CKE's working history, not a general benchmark or claim about how those systems perform on other projects.

This workflow can sustain bounded profiling sweeps, compiler experiments, tensor-by-tensor comparisons, and overnight debugging investigations at a volume that one developer could not practically execute by hand on the same schedule. That increased throughput does not transfer engineering responsibility to a model. The maintainer defines the mathematical and evidence contracts, chooses the experiments, reviews every proposed pull request, decides what is accepted, and remains accountable for the code merged into CKE.

CKE calls its long-horizon agent workflow **Stamina**. GPT-5.5-era agents can run coordinated investigations across three or four Linux computers, with each host assigned a different model, ISA, compiler, parity boundary, or performance hypothesis. The current evidence fleet spans older and 12th- and 14th-generation Intel Core i7 systems, an AMD Ryzen 9 9950X3D Zen 5 long-context node, 5th-generation Intel Xeon access, and the Arm-class TI TDA4VM. This makes it practical to harden the same code across heterogeneous x86 CPUs and an embedded Arm target while agents collect feedback, run experiments, compare artifacts, and return bounded changes for review. Linux, terminals, reproducible commands, and shared git history are what make that orchestration inspectable rather than a collection of private chat sessions.

### Why CKE Considers Agent-Only Instruction Files Stupid

Human-facing documentation belongs in the HTML documentation site, not new hidden Markdown reports under `docs/logs`, `docs/notes`, or the repository root. Update the relevant `docs/site/*.html` page with the explanation, measured evidence, limitations, and navigation links. Markdown is useful for temporary agent-to-agent handoffs outside tracked documentation; it is not a substitute for publishing the result. Repository entry points, legal/community documents, and the PR template are explicit exceptions. Existing Markdown is migration debt, not a precedent for adding more. See the [documentation policy and cleanup plan](https://c-kernel-engine.github.io/C-Kernel-Engine/contributing.html#documentation-policy).

The maintainer's view is deliberately blunt: agent-only instruction files are stupid. CKE intentionally does not maintain an `AGENTS.md`, `CLAUDE.md`, or a parallel body of agent-only instructions. Agents are not given a reduced, second-class summary of the project. They are expected to read the relevant source, tests, architecture documentation, [scaling thesis](https://c-kernel-engine.github.io/C-Kernel-Engine/scaling.html), [test reports](https://c-kernel-engine.github.io/C-Kernel-Engine/test-report.html), [roadmap](https://c-kernel-engine.github.io/C-Kernel-Engine/version-history.html), and git history before changing code. The project uses an agent's large working context and stamina as engineering leverage, while tests and review guard against imperfect recall or reasoning.

The reason is architectural, not cosmetic. Build commands belong in executable scripts, mathematical and system contracts belong in shared documentation, current decisions belong in git history, observed state belongs in generated reports, and enforcement belongs in tests and CI. If information required to work safely exists only in a special prompt file, the project has hidden an important contract from human contributors and ordinary tooling. Documentation must explain a durable mathematical, architectural, operational, or evidence contract to both humans and agents. It must not become thousands of lines of prompt scaffolding that merely retells readable code.

A useful git history should show what changed, why it changed, what was hardened, and what remains open. When a nightly or end-to-end gate fails, the failing command and artifact are the starting context: the agent must diagnose and repair the source of truth rather than add another narrative file around the failure. If documentation is not comprehensible to a human reviewer, CKE does not consider it good agent context either.

AI output is therefore treated as a candidate change, not as proof. A substantial CKE pull request must leave a durable engineering record that explains:

- The observed problem and a reproducible workload.
- The diagnosis, affected numerical or performance boundary, and rejected hypotheses.
- The exact implementation change and why it belongs in that layer.
- Independent-oracle, regression, compiler, ISA, and end-to-end evidence as applicable.
- Remaining caveats, unsupported hardware, and claims the evidence does not establish.
- The agent or model provenance when it is material and reliably recorded.

These records serve two purposes. They make AI-assisted work reviewable by a human today, and they preserve enough context for a future contributor to challenge or reproduce it. Blogging is therefore a critical part of CKE's understanding thesis, not a separate marketing step. When a change exposes a useful systems lesson, its pull-request evidence is developed into a [ShivasNotes engineering article](https://www.shivasnotes.com/tag/c-kernel-engine) so implementation velocity also produces public human understanding rather than an unexplained accumulation of generated code.

External contributions follow the same evidence contract and retain their authorship and recognition whether or not AI tools helped produce the patch. See the [Contributor Path](https://c-kernel-engine.github.io/C-Kernel-Engine/contributing.html), [CONTRIBUTORS.md](CONTRIBUTORS.md), and [license](LICENSE) for the project rules.

## Why CKE Exists

Modern CPUs provide wide SIMD, large caches, high core counts, mature profiling tools, and inexpensive memory capacity. They are also widely available and straightforward to connect into distributed systems. Much of that capability is lost when a runtime uses the wrong kernel shape, silently changes reduction order, repeatedly materializes intermediates, or schedules heterogeneous cores poorly.

CKE aims to make AI run on commodity hardware people can already get: small
workloads on embedded edge CPUs, larger models on ordinary workstations and
servers, and CPU clusters for HPC. The same compiler and numerical contracts
should carry across those scales, with models and kernels sized for each
machine. Linux CPU execution and ARM edge portability have test evidence;
bare-metal microcontroller deployment and multi-node HPC are roadmap work.

CKE addresses that problem at several levels:

- **Explicit circuits:** Model topology, dimensions, weight policy, position semantics, and required numerical behavior are data, not model-name branches hidden in code generation.
- **Exact kernel resolution:** Kernel maps advertise concrete functions, layouts, dtypes, reductions, threading behavior, and ISA capabilities. Missing or ambiguous providers fail compilation.
- **Generated C:** GraphIR, lowered IR, and call-ready IR preserve the resolved decisions before emitting a standalone model runtime.
- **Numerical evidence:** Leaf kernels, stitched layers, mixed prefill, teacher-forced decode, and end-to-end outputs are compared with independent references such as llama.cpp and PyTorch.
- **Performance evidence:** Linux perf, cross-vendor LIKWID counters, Intel VTune, Intel Advisor roofline analysis, assembly inspection, and focused microbenchmarks identify where cycles and bandwidth are actually spent.
- **One CPU path from kernels to systems:** The long-term direction is efficient single-node execution followed by distributed CPU inference and training without surrendering observability.

For deeper context, read [v8 IR Pipeline Codegen](https://www.shivasnotes.com/blog/5917/v8-IR-Pipeline-Codegen-How-CKE-Hardens-Pure-C-Inference), [Templates Are Circuit Maps](https://www.shivasnotes.com/blog/5934/Templates-Are-Circuit-Maps-How-CKE-Describes-A-Model-Family), and the [architecture documentation](https://c-kernel-engine.github.io/C-Kernel-Engine/architecture.html).

## Scaling Thesis and CKU

CKE separates three questions that are often collapsed into one benchmark number:

1. **Node efficiency:** How close do kernels, memory placement, and scheduling bring one CPU node to its useful roofline?
2. **Cluster efficiency:** How should model stages, tensor work, state, and communication be partitioned across NUMA domains and Linux nodes?
3. **Service capacity:** How much useful model data can the complete system cycle at a stated token rate and concurrency?

The [scaling philosophy](https://c-kernel-engine.github.io/C-Kernel-Engine/scaling.html) develops the project's scale-out hypothesis: large CPU memory capacity makes model placement practical, while pipeline/tensor partitioning, RDMA, NUMA locality, and the network become explicit system constraints. It is a research and engineering direction, not a claim that CPUs always beat highly utilized GPUs on raw peak throughput.

The [CKE Throughput Unit](https://c-kernel-engine.github.io/C-Kernel-Engine/cke-throughput-unit.html) gives that work a system-level measure:

```text
CKU = active_bytes_per_token / seconds_per_token
```

Active bytes include useful weight, activation, cache/state, layout, and communication traffic participating in model math. CKU is not a memory-copy benchmark and does not replace FLOPS, token rate, latency, or power measurements. A valid report identifies the phase and workload shape because prefill, decode, training, and concurrent serving exercise different paths. The 1 PB/s CKU target is a long-horizon aggregate north star for coordinated nodes, not a claimed single-workstation result.

## How It Works

```text
GGUF / safetensors metadata and weights
                 +
       circuit JSON requirements
                 +
      kernel capability maps
                 |
                 v
       fail-closed DSL resolver
                 |
                 v
      GraphIR -> LoweredIR -> Call IR
                 |
                 v
       generated C + weights.bump
                 |
                 v
              libmodel.so
        prefill / decode / backward
```

The ownership boundary is deliberate:

- **Circuits** describe the mathematical graph and required semantics.
- **Kernel maps** describe exact executable capabilities.
- **Kernels** implement and test those capabilities.
- **The DSL** validates, resolves, lowers, and emits. It must not guess model behavior.

This separation is enforced by tests that reject new model-family dispatch in protected compiler paths and reject unsupported or ambiguous numerical contracts.

Inspect the implementation directly:

- [v8 circuits](version/v8/circuits/) define supported model-family graphs and requirements.
- [v8 kernel maps](version/v8/kernel_maps/) bind exact operations to executable capabilities.
- [v8 compiler scripts](version/v8/scripts/) parse, validate, lower, and generate C.
- [C kernels](src/kernels/) implement the numerical and performance primitives.
- The [v7 training runbook](https://c-kernel-engine.github.io/C-Kernel-Engine/v7-runbook.html)
  covers the [frozen archive](version/v7/README.md). Start new work with the [v8 training compiler](version/v8/README.md#training-compiler).
- [Tests](tests/) and [kernel unit tests](unittest/) preserve compiler, circuit, and numerical behavior.

## Current Scope

| Area | Current state |
|---|---|
| v8 text inference | Active GGUF/safetensors conversion, generated runtimes, quantized prefill, KV-cached decode, and model-family regression lanes |
| v8 vision inference | Local document readers for Unlimited-OCR, Granite Docling and OCRia Nano, alongside Qwen3-VL and other artifact-specific image-question lanes |
| v8 training | FP32 forward/backward, optimizer, accumulation and training parity on supported circuits. v7 entry points remain available for legacy workflows. |
| BF16 | Portable storage/rounding contracts are tested; native practical validation is resource-gated to AVX-512 BF16 or AMX-capable machines |
| Audio | Transcription with Whisper, Parakeet, Cohere Transcribe and Nemotron ASR. Speech synthesis includes a standalone Phonon document reader and the model-specific WAV workflows above |
| Decision models | [Text decisions, score replay and readout training](#decision-models), with checkpoint-specific evidence |
| Robotics and diffusion | [Offline policy replay](#robotics-and-video) and [text diffusion, sampler and video-encoder runs](#diffusion-models-and-video-components); not physical robot control or general video generation |
| Distributed CPU | Architectural direction and research target; not yet a completed production runtime |

For the detailed support surface, see the [model and kernel matrix](https://c-kernel-engine.github.io/C-Kernel-Engine/model-kernel-matrix.html), [test report](https://c-kernel-engine.github.io/C-Kernel-Engine/test-report.html), and [roadmap](https://c-kernel-engine.github.io/C-Kernel-Engine/version-history.html).

## Read the Work

The articles explain the motivation and math; the documentation records the supported method; the source shows the current implementation.

| Topic | ShivasNotes | Technical reference | Source |
|---|---|---|---|
| Project overview | [What Is the C Kernel Engine?](https://www.shivasnotes.com/blog/5889/What-Is-the-C-Kernel-Engine) | [Concepts](https://c-kernel-engine.github.io/C-Kernel-Engine/concepts.html) | [Repository](https://github.com/C-Kernel-Engine/C-Kernel-Engine) |
| Compiler and generated C | [v8 IR Pipeline Codegen](https://www.shivasnotes.com/blog/5917/v8-IR-Pipeline-Codegen-How-CKE-Hardens-Pure-C-Inference) | [IR pipeline](https://c-kernel-engine.github.io/C-Kernel-Engine/ir-pipeline.html) | [v8 compiler](version/v8/scripts/) |
| Model circuits | [Templates Are Circuit Maps](https://www.shivasnotes.com/blog/5934/Templates-Are-Circuit-Maps-How-CKE-Describes-A-Model-Family) | [Numerical contracts](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-numerical-contracts.html) | [Circuits](version/v8/circuits/) and [kernel maps](version/v8/kernel_maps/) |
| GGUF and model materialization | [GGUF: The File Format That Made Local LLMs Practical](https://www.shivasnotes.com/blog/5933/GGUF-The-File-Format-That-Made-Local-LLMs-Practical) | [GGUF to BUMP](https://c-kernel-engine.github.io/C-Kernel-Engine/gguf-bump.html) | [Conversion scripts](version/v8/scripts/) |
| Quantized kernels | [K-Quants Deep Dive](https://www.shivasnotes.com/blog/5925/K-Quants-Deep-Dive-Q4-K-Q5-K-Q6-K-Q8-K-And-Mixed-Dot-Products) | [Quant formats](https://c-kernel-engine.github.io/C-Kernel-Engine/quant-formats.html) | [Quantized kernels](src/kernels/) |
| Runtime ownership | [Threadpools and Memory Pools](https://www.shivasnotes.com/blog/5924/Threadpools-And-Memory-Pools-Why-CKE-Needs-Runtime-Ownership-For-CPU-AI-Kernels) | [Thread-pool design](https://c-kernel-engine.github.io/C-Kernel-Engine/threadpool.html) | [Thread pool](src/ck_threadpool.c) and [allocator](src/ckernel_alloc.c) |
| Performance engineering | [CPU Rooflines, Flamegraphs, VTune, and Perf Gates](https://www.shivasnotes.com/blog/5915/CPU-Performance-Engineering-for-AI-Rooflines-Flamegraphs-VTune-and-Perf-Gates) | [Kernel tuning methodology](https://c-kernel-engine.github.io/C-Kernel-Engine/kernel-tuning-methodology.html) | [Benchmarks](benchmarks/) and [profiling scripts](scripts/) |
| Distributed CPU AI | [MPI, RDMA, NUMA, and CKE](https://www.shivasnotes.com/blog/5922/Distributed-CPU-AI-MPI-RDMA-NUMA-and-C-Kernel-Engine) and [Pipeline vs Tensor Parallelism](https://www.shivasnotes.com/blog/5923/Pipeline-vs-Tensor-Parallelism-How-CKE-Splits-AI-Across-CPU-Nodes) | [Scaling architecture](https://c-kernel-engine.github.io/C-Kernel-Engine/scaling.html) | [Scaling roadmap](docs/site/_pages/scaling.html) |
| System throughput | [CPU strategic bet](https://www.shivasnotes.com/blog/5878/Why-I-Stopped-Getting-High-on-the-Newer-AI-Models-And-Why-My-Strategic-Bet-Is-Still-Consistent-CPUs-Smaller-Models-and-Less-Compute-Will-Win) | [CKE Throughput Unit](https://c-kernel-engine.github.io/C-Kernel-Engine/cke-throughput-unit.html) | [CKU definition](docs/site/_pages/cke-throughput-unit.html) |
| Gemma4 architecture | [Four Attention Paths, Shared KV, and Sliding Windows](https://www.shivasnotes.com/blog/5935/Gemma4-In-CKE-Four-Attention-Paths-Shared-KV-And-Sliding-Windows) | [Gemma4 speculative pair](https://c-kernel-engine.github.io/C-Kernel-Engine/gemma4-speculative-pair.html) | [Gemma4 circuit](version/v8/circuits/gemma4.json) |
| Audio roadmap | [How Audio Transformers Work](https://www.shivasnotes.com/blog/5928/How-Audio-Transformers-Work-The-Encoder-Path-Whisper-Timestamps-And-Why-Audio-Is-Not-A-VLM-Patch) | [Execution roadmap](https://c-kernel-engine.github.io/C-Kernel-Engine/version-history.html) | Whisper, Parakeet, and Cohere Transcribe have generated model execution with native hosts; long-audio quality, concurrency, and performance need artifact-specific evidence. |

## Correctness Before Speed

A fast kernel is not eligible if it changes the required mathematics. CKE uses layered validation:

1. Scalar or independent reference for the leaf operation.
2. ISA and threaded implementations against the same numerical contract.
3. Circuit and kernel-map resolution tests.
4. Stitched layer and semantic checkpoint comparison.
5. Mixed-prefill and teacher-forced token parity.
6. Practical end-to-end prompts, images, or audio fixtures.
7. Nightly parity and rolling reference-backend compatibility gates.

When a model diverges, the X-ray workflow moves from sparse checkpoints to the first failing layer and then to the first failing operation. Fixes belong in a circuit, kernel map, or tested kernel, not as a special case in the DSL.

Read the [numerical contract architecture](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-numerical-contracts.html) and [divergence harness guide](https://c-kernel-engine.github.io/C-Kernel-Engine/divergence-harness.html) for the method.

## Reference Backends and Compatibility

CKE uses external runtimes as independent numerical and behavioral references. Compatibility means that a declared boundary is tested against a comparable artifact; it does not imply API compatibility or identical implementation internals.

| Reference | State | What CKE compares |
|---|---|---|
| llama.cpp | Rolling compatibility active | GGUF parsing, quantized leaf kernels, tensor boundaries, logits, token replay, and end-to-end inference behavior |
| PyTorch | Numerical parity active | FP32 training, safetensors/BF16 semantics, gradients, optimizer behavior, and model checkpoints where a matching adapter exists |
| whisper.cpp | Planned with audio inference | Audio frontend, encoder output, decoder logits, timestamps, and transcript behavior for Whisper tiny/base |
| vLLM | Future adapter | Model logits, batching, KV-cache and serving semantics where model, dtype, prompts, and sampling can be aligned |
| SGLang | Future adapter | Structured generation, serving, prefix reuse, and distributed runtime behavior at explicitly comparable boundaries |

Additional adapters must emit the same canonical tensor/checkpoint metadata used by CKE's X-ray tooling. A backend is promoted to a rolling gate only after its fixture, version pin, comparison boundary, and failure policy are reproducible.

## Performance Method

CKE optimization separates kernel throughput from model throughput. The workflow is:

1. Establish numerical parity and a repeatable baseline.
2. Measure prefill and decode independently.
3. Profile the real model path, not only a synthetic loop.
4. Isolate the dominant kernel at a practical shape.
5. Inspect SIMD width, instruction mix, reduction structure, cache behavior, and thread utilization.
6. Change one implementation detail and remeasure both the kernel and end-to-end model.
7. Preserve the gain with numerical and performance evidence.

The goal is not to publish a theoretical peak as an achieved result. The goal is to explain the gap and close it stage by stage. See the [kernel tuning methodology](https://c-kernel-engine.github.io/C-Kernel-Engine/kernel-tuning-methodology.html), [profiling guide](https://c-kernel-engine.github.io/C-Kernel-Engine/profiling.html), and [prefill roadmap](https://c-kernel-engine.github.io/C-Kernel-Engine/prefill-performance-roadmap.html).

The optimization strategy also follows [Amdahl's Law and the Theory of Constraints](https://www.shivasnotes.com/blog/5932/Amdahl-s-Law-Theory-Of-Constraints-And-C-Kernel-Engine-Optimization): improve the measured system constraint, then profile again instead of assuming the previous hotspot still dominates.

## Hardware Evidence Program

CKE is hardened across different CPU classes because one workstation cannot establish portability, numerical stability, or scaling behavior. Current work spans multiple Intel Core i7 generations, a dedicated 14th Gen Core i7-14700T AVX2/AVX-VNNI profiling node, an AMD Ryzen 9 9950X3D Zen 5 node with 160 GB RAM, TI TDA4VM ARM/NEON hardware, and external 2nd, 3rd, and 5th Gen Intel Xeon systems. A Xeon 6 workstation is planned for AVX-512, AMX BF16, memory-channel, NUMA, and distributed experiments.

| Hardware lane | ISA and dtype role | Evidence status |
|---|---|---|
| Intel Core i7, multiple generations | FP32 and quantized commodity x86 compatibility, practical model runs, compiler and regression testing | Active |
| Intel Core i7-14700T | AVX2/FMA/AVX-VNNI FP32 and Q4/Q5/Q6/Q8 profiling with VTune, Advisor, perf, flamegraphs, assembly, thread-pool, and roofline evidence; no native BF16 claim | Active profiling node |
| AMD Ryzen 9 9950X3D | Zen 5 AVX2/AVX-512 model execution, long-context capacity and quality runs, Linux perf/LIKWID/uProf profiling, and high-memory model bring-up on 160 GB RAM | Active long-context and profiling node |
| TI TDA4VM ARM | FP32 and quantized ARM NEON portability under embedded memory and power constraints | Active portability lane |
| Intel Xeon, 2nd/3rd/5th Gen | FP32 and quantized AVX-512/VNNI where available; native BF16/AMX only on hosts that expose those ISA features; larger-memory parity and cross-generation behavior | External validation lanes |
| Intel Xeon 6 | Planned native AMX BF16, AVX-512/VNNI, wider memory/NUMA studies, sustained power, and multi-node scaling | Planned; no results claimed yet |

Hardware coverage does not mean every model, dtype, quantization, and gate has passed on every host. Every published result should identify the CPU, detected ISA flags, storage and compute dtype, memory topology, compiler, CKE commit, model and quantization, prompt or tensor shape, thread/affinity policy, warmup/repeats, and profiler mode. Intel systems use VTune and Advisor where available; Linux perf, flamegraphs, assembly inspection, parity tests, and end-to-end workloads provide the common evidence path across vendors and ISAs.

Future performance articles and release notes should use this matrix, label active versus planned hardware, link raw profiler or benchmark artifacts, and avoid extrapolating one host's result to another CPU generation.

### Support the Hardware Evidence Program

CKE is seeking loaner systems, temporary remote access, components, discounts, engineering collaboration, and financial support for its next hardware lanes. The immediate target is a matched two-node Xeon 6 laboratory for native AMX BF16, AVX-512/VNNI, memory-channel, NUMA, 100GbE, and distributed CPU experiments.

The [hardware support plan](https://c-kernel-engine.github.io/C-Kernel-Engine/support-hardware.html) publishes the staged budget, experiment matrix, evidence contract, disclosure policy, and contribution options. Sponsorship does not purchase a favorable result. Supported hardware is tested under the same reproducibility and limitation-reporting rules as independently purchased equipment.

## Generated Runtime Capabilities

Depending on the circuit and model lane, generated `libmodel.so` runtimes can provide:

- Prompt prefill over full token batches.
- Autoregressive decode with per-layer KV cache.
- Quantized and floating-point kernel paths selected by explicit capability.
- FP32 teacher-forced forward/backward for supported v8 training workflows.
- Bounded semantic tensor exports for parity attribution.
- IR and memory visualizations for inspecting the generated program.

### Sage-Decision 1.5 0.8B

[Shanghai AI Lab's checkpoint](https://huggingface.co/internlm/Sage-Decision-1.5-0.8B)
answers multiple structured questions in a single forward pass. This CPU pilot
uses the pinned publisher harness for tokenization, image processing, the
Transformers BF16 backbone and temperature calibration. Six noncausal full
attention layers share context across fields. Eighteen Gated DeltaNet layers
retain causal recurrence. Ordinary autoregressive Qwen decoding would change
this contract.

CKE generates a C readout for each request shape. It gathers marker predecessor
rows, projects onto the required BF16 symbol prefix and normalizes the FP32
logits over each field's allowed choices. The readout command accepts prepared
inputs. Its JSON reports raw logits and **uncalibrated** probabilities in field
order. It needs the v8 compiler dependencies, including NumPy and jsonschema,
and a C compiler. It runs without PyTorch or the publisher checkout.

To prepare inputs and check the reference, use a separate Python 3.12
environment from the repository root. The comparison command checks the
publisher file hashes before loading the checkpoint's Python code. Image
paths are relative to the repository root.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1
python -m pip install transformers==5.14.1 pillow jsonschema pytest
export CKE_SAGE_08B="$PWD/build/sage-08b"
hf download internlm/Sage-Decision-1.5-0.8B --revision b4a3e6d39d7f358b1f589fad653d6f7b3d0f07a5 --local-dir "$CKE_SAGE_08B"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6 CK_NUM_THREADS=4
python -m tests.replay_sage_decision "$CKE_SAGE_08B" --verify --export build/sage-support \
  tests/fixtures/sage_decision/support.json
python -m tests.replay_sage_decision "$CKE_SAGE_08B" --verify tests/fixtures/sage_decision/receipt.json
python scripts/nightly_runner.py --tests decision_sage_readout --require-executed
```

The comparison emits typed, calibrated answers. Verification requires exact
BF16 candidate logits, matching winners and calibrated probabilities within
1e-6 absolute error. The optional checkpoint test also covers a 63-option
question alongside a single-option question.

Use a new directory for each verified export. Keep it private because it holds
input activations and checkpoint weights. The manifest `readout.json` records
the model revision, positions, option counts and SHA-256 digests for the two
little-endian BF16 matrices, `hidden.bf16` and `weights.bf16`. To score the
export in the CKE environment, run

```sh
python version/v8/decision/run_sage_decision.py build/sage-support
```

This measures readout parity for the 0.8B checkpoint. Accuracy on independent
decision benchmarks and other checkpoint sizes remains unverified.

#### Experimental generated backbone

The `tests.replay_sage_native` diagnostic runs generated BF16 vision, positioned
feature prefill and candidate scoring. Python prepares requests, binds arrays,
formats answers and builds the shape-specific readout. C computes the
temperature-adjusted probabilities. This is a diagnostic path. On Ryzen the
portable tiled attention provider diverges from the publisher CPU SDPA
result. Use `tests.replay_sage_decision` for verified scores.

Use the pinned environment above on the **same CPU** for conversion and
verification. The exponential of the recurrent decay parameters can differ
by one FP32 step across builds. Verification checks those parameters before
execution. Use a CKE engine built for AVX-512 with OpenMP oneDNN and MKL
vision RoPE support. Set `CK_MKL_LIBRARY` and `CK_SLEEF_LIBRARY` to libraries
exporting the required math functions. The measured run used oneDNN 3.7.1
and the pinned CPU libtorch math exports. A SYCL-only oneDNN build is
incompatible. Only use locally generated libraries from a trusted build.

```bash
mkdir -p build/sage/{text,vision}
for kind in text vision; do
  arch=qwen35
  if [ "$kind" = vision ]; then arch=qwen3_vl_vision; fi
  dir=build/sage/$kind
  python version/v8/scripts/convert_safetensors_to_bump_v8.py \
    --checkpoint "$CKE_SAGE_08B" --arch "$arch" --output "$dir/weights.bump" \
    --manifest-out "$dir/weights_manifest.json" --config-out "$dir/config.json"
done
python -m version.v8.decision.build_sage_backbone \
  build/sage/text/weights_manifest.json build/sage/native --context 1024 \
  --vision build/sage/vision --image tests/fixtures/nano_vl_ocr/receipt.png
python -m tests.replay_sage_native "$CKE_SAGE_08B" \
  build/sage/text build/sage/native --vision build/sage/vision --verify --repeat 3 \
  tests/fixtures/sage_decision/support.json tests/fixtures/sage_decision/receipt.json
```

Use a separate directory per checkpoint and vision geometry. One still image
is supported. Omit both vision build arguments and the runtime vision option
for text. The JSON separates decision agreement, hidden errors, exact logits
and probability error. Verification returns nonzero after the sweep if any
active logit differs, any winner changes or probability error exceeds 1e-6.
A repeat count above one adds one warmup. Compare text backbone timings
only. Native timings omit vision encoding and readout compilation. The
publisher image timing includes vision.

To isolate packed candidate arithmetic, run the following with the
`libggml-base.so` built from the repository's pinned llama.cpp checkout.

```bash
python -m tests.check_sage_precision "$CKE_SAGE_08B" \
  "$GGML_BASE_SO" tests/fixtures/sage_decision/{support,receipt}.json
```

The replay holds publisher features fixed. It checks Q4_K, Q5_K, Q6_K
and Q8_0 generated projections against ggml-dequantized weights with an
independent FP64 dot product and BF16 output rounding. It reports the
difference from BF16 separately. Full quantized backbones remain unverified.
[Checkpoint pins](version/v8/decision/sage_checkpoints.json) include the
2B, 4B and 9B assets. The 9B output table is untied. Asset registration
alone does not establish execution or parity.

## Licensing

CKE does not currently publish a root software licence. Public source access
does not itself grant broad permission to copy, modify, redistribute, or sell
CKE, and third-party component licences do not establish the licence for CKE's
original code. Read the current [licensing status and release gates](LICENSING.md)
before reusing the project or contributing code.

## Contributing

CKE is deep, but a first contribution does not require understanding the entire compiler or solving multimodal numerical parity. Choose the smallest level that matches the evidence you can produce:

| Level | Contribution surface | Good first result |
|---|---|---|
| 1 | Documentation, distribution compatibility, and build fixes | Reproduce one workflow on a named Linux distribution and repair or document the exact failure |
| 2 | Reproducible benchmarks and profiling adapters | Add a perf, flamegraph, VTune, Advisor, or distribution-specific profiling path with a captured artifact |
| 3 | Reference tests and numerical fixtures | Compare one operation or tensor boundary against PyTorch, llama.cpp, SciPy, or another independent oracle |
| 4 | Kernel implementation and optimization | Add or tune one kernel while preserving parity, supported-ISA dispatch, and benchmark evidence |
| 5 | Compiler, DSL, multimodal parity, and distributed execution | Change cross-layer architecture with explicit contracts, regression coverage, and end-to-end evidence |

See the [Contributor Path](https://c-kernel-engine.github.io/C-Kernel-Engine/contributing.html) for bounded starter tasks, the pull-request evidence contract, contribution-rights diagram, Discord onboarding, and the complete contribution ladder. The [contributors record](CONTRIBUTORS.md) preserves recognition for merged community work, while [LICENSING.md](LICENSING.md) records the separate legal status. Small, well-supported improvements are welcome; unresolved core research is not an onboarding requirement.

Useful contributions include:

- A numerically justified kernel capability and independent oracle test.
- A circuit definition that introduces no compiler model-name branch.
- llama.cpp or PyTorch parity adapters at a canonical tensor boundary.
- Reproducible VTune, Advisor, perf, assembly, or cache-analysis evidence.
- Model fixtures and regression cases that expose a real failure mode.
- Documentation that clearly separates measured support from planned work.

Run the repository hooks before opening a pull request:

```bash
./scripts/setup-hooks.sh
```

The pre-commit hook runs scoped staged regressions. The pre-push hook runs the heavier build, parity, inference, and training gates when relevant.

## Engineering and Consulting

CKE is also a working laboratory for CPU AI systems engineering. If your team needs help with:

- CPU inference or training architecture.
- Quantized GEMM/GEMV, attention, or fusion kernels.
- Numerical parity and first-divergence attribution.
- Model conversion, generated runtimes, or deterministic memory planning.
- Thread-pool, SIMD, cache, NUMA, or roofline optimization.
- Intel VTune/Advisor or Linux perf investigation.
- Building an evidence-backed CPU deployment or distributed-compute plan.

Open a focused [GitHub issue](https://github.com/C-Kernel-Engine/C-Kernel-Engine/issues) for reproducible project work. For CPU AI feasibility, C/Linux performance investigation, kernel engineering, numerical correctness, or model evaluation consulting, use [Work With Us on ShivasNotes](https://www.shivasnotes.com/work-with-us) or connect through [antshiv.com](https://antshiv.com/).

To contribute hardware, remote lab access, components, or funding, see [Support the CKE Hardware Lab](https://c-kernel-engine.github.io/C-Kernel-Engine/support-hardware.html).

## Project Principles

- Evidence over benchmark theater.
- Correctness before optimization.
- Exact contracts instead of silent fallback.
- Generated code that engineers can inspect.
- Practical model shapes instead of toy-only claims.
- Performance changes must survive end-to-end testing.
- Planned work is labeled as planned.

The cover image was generated with Google Gemini.

### Native greedy draft replay

`ck_mtp_decode` in `include/ck_mtp_decode.h` coordinates a target and
either a hidden-conditioned draft or an independent decoder sharing the
target tokenizer. A conditioned draft starts with the second prompt token
and the preceding target state. Depth zero runs the target alone. The
driver compares exact greedy IDs, replays accepted input pairs with target
states, and overwrites rejected append-only KV suffixes on the next step.
It runs one target call per output token. This is a correctness baseline
for fixed token counts, without sampling, EOS handling or batched speedup.
Run `python scripts/nightly_runner.py --tests v8_mtp_decode --require-executed`
to force prefix mismatches, bonus tokens, bounds failures and callback errors.

### Build a standalone MiMo replay

Use the complete BF16 [MiMo-7B-Base checkpoint](https://huggingface.co/XiaomiMiMo/MiMo-7B-Base/tree/c47ff18753ada0c9e0c8c0dfe73233d75c4f77aa).
The build requires the v8 Python environment, Safetensors, NumPy and a
Linux compiler with static libc. Allow about 37 GB for the expanded FP32
arenas in addition to the checkpoint. Choose a new output directory.

```sh
python -m version.v8.scripts.build_mtp_pair_v8 /path/to/checkpoint build/mimo-pair --capacity 128
cd build/mimo-pair
sha256sum -c SHA256SUMS
./decode 0 4 9707 11 1879
./decode 2 4 9707 11 1879
./decode --batch 2 4 9707 11 1879
```

For weight-only quantization add `--packed` to the builder and the optional
MiMo oracle below. This packs embeddings and unbiased projections in Q8_0,
with FP32 biases, biased projections, router logits and activations. Routed
gate/up banks use Q4_K and down banks use Q8_0. The builder converts each
checkpoint slice before writing it. Incomplete quantization blocks fail.
The original full-precision path remains the default. Compare greedy IDs
within each precision, since repacking can change predictions. DeepSeek
repacking from decoded FP8 weights does not simulate FP8 activations.

Add `--packed --q8-activations` at build time to use nearest-even Q8_0
activation packing for checked Q8_0 projections. This changes the numerical
contract. Biased projections, attention, routing and mixed expert inputs
retain their existing precision. The optional MiMo replay accepts the
same flags. It checks target IDs with PyTorch and uses an independent
ordered block reduction for the draft because a rounding boundary can
change subsequent quantized activations. Four-row AVX2/FMA/F16C tiles
reuse weight blocks on eligible projections. Other CPUs retain the scalar
or existing dispatched path.

The optional `--batch` decoder switch processes the prompt before its last
token in packets of up to 16 target rows, including at depth zero. Draft
prefill uses the preceding authoritative target state. The final prompt
token anchors decoding. The same switch verifies an anchor and its draft
suffix in one native packet. The generated target groups contiguous linear
projections across positions and appends attention rows in causal order.
On rejection only the processed prefix survives. Later appends overwrite
speculative rows. This requires append-only caches with position-bounded
reads. The verifier allocates private activation storage proportional to
the packet length. Rejected suffixes still consume compute.

The executable uses only the two local arena files. Verify their hashes
before use. The arguments are proposal depth, output count and prompt IDs.
The prompt and output together can use at most capacity plus one IDs.
Use at least two prompt IDs for conditioned decoding. Both runs must emit
the same IDs. The draft joins normalized predecessor first and embedding
second, as in the [publisher layer](https://huggingface.co/XiaomiMiMo/MiMo-7B-Base/blob/c47ff18753ada0c9e0c8c0dfe73233d75c4f77aa/modeling_mimo.py).
Draft positions start at zero for the second input token, a uniform shift
under relative RoPE. The offline `v8_mimo_mtp` suite uses small deterministic
weights and an independent full-prefix NumPy oracle for both graphs.

### Finding slow MTP packet operations

Build a fresh native pair. From the repository root, run the following with
a matching vocabulary and a CPU list inside the current affinity mask.

```sh
lscpu -e=CPU,CORE,CACHE,MAXMHZ
taskset -pc $$
PAIR=build/mimo-pair
CPUS=0,2,4,6
(cd "$PAIR" && CK_NUM_THREADS=4 taskset -c "$CPUS" ./decode --profile-ops --batch 3 6 9190 5612 551 419) > packet.json
python benchmarks/report_mtp_packet.py "$PAIR/target/call.json" packet.json
cc -std=c11 -O3 -march=native -fopenmp -Iinclude benchmarks/bench_projection_geometry.c -o build/geometry
OMP_NUM_THREADS=4 OMP_PROC_BIND=true taskset -c "$CPUS" build/geometry 4096 4096
```

Use the same build's call IR. The two packet timing arrays index its
operations in execution order. They sum elapsed nanoseconds across prefix
and verification packets separately. Serial steps, draft calls, packet
setup and cleanup are outside the arrays. Depth zero uses serial target
steps after the prefix. Use ordinary `--profile` for speed comparisons
to exclude per-operation clock reads. Check IDs and transaction counts
before comparing times.

The report groups projections by provider and shape. Logical weight GB/s
counts the matrix once per evaluated target row, including rejected rows.
For routed projections it counts selected experts only. Cache hits and
packet reuse can raise this rate above physical memory bandwidth. Validation
passes and repeated reads can also increase traffic. The calibration reads
512 MiB with a standalone OpenMP benchmark and reports the median of seven
warm runs. The time to stream a matrix once is a reference for that CPU
set. It excludes math, unpacking, activations and synchronization. FP8
payload excludes scale metadata. Formats with incomplete blocks are marked
unaligned. The native pair itself uses CKE's pool.

Compare masks spanning one cache domain, all physical cores, then SMT.
Repeat with the same token IDs and reverse the trial order. Use
`perf stat -e task-clock,cycles,instructions,cache-misses,cpu-migrations`
around the native command, and `top -H -p PID` for worker occupancy.
High occupancy can include spin waits. Check elapsed time and completed
rows alongside CPU use.

### GLM draft replay

Use `OPENBLAS_NUM_THREADS=4 python -m tests.replay_glm_mtp CHECKPOINT FRESH_OUTPUT`
with the pinned GLM-4.7-Flash or GLM-4.5-Air Safetensors directory. This
checks three consecutive positions with synthetic predecessor states. The
reference consumes the original packed rows and individual experts.
Generated C uses split-half rotary coordinates, FP32 weights, FP64 sums of
FP32 squares for RMSNorm and a full expert bank with identity slot mapping.
Flash expands compressed keys and values before caching. Air uses biased
GQA projections with partial RoPE. Each draft starts with the second token
paired with the first target state. There is no dummy position-zero row.

Add `--packed` to the replay command for a mixed Q8_0 and Q4_K draft.
The independent NumPy reference reconstructs representable weights from
the original checkpoint rows before the builder's layout transforms. It
uses FP64 dot products and FP64 sums of FP32 squares. Both precision
paths check the same feedback and logit tolerances and exact greedy IDs
against their own reference. The packed draft arenas at capacity eight
are about 1.16 GB for Flash, 3.28 GB for Air and 10.63 GB for DeepSeek-V3.
These figures exclude source checkpoints and conversion workspace.

The `v8_glm_mtp` suite checks both architectures on small synthetic weights.
The standalone builder also accepts complete GLM checkpoints. A paired
build defaults to FP32 expansion and can require hundreds of GB. Draft
parity alone does not establish full target parity or speedup.

To validate a complete weight-only pair, use a full publisher checkpoint
with its original index and all shards. The output must contain the matching
target and draft bundles, static CLI, weight arenas and hash manifest.

```sh
python -m version.v8.scripts.build_mtp_pair_v8 CHECKPOINT PAIR --packed --capacity 160
OPENBLAS_NUM_THREADS=4 python -m tests.replay_glm_mtp CHECKPOINT PAIR --packed \
  --verify-pair --prompt 1 2 3 --count 3 --depth 2
```

This checks serial, target-only and batched greedy IDs, then evaluates
full causal prefixes from the original checkpoint. The reference inspects
each block's attention residual and output, routed expert indices and
weights, final feedback and logits. The conditioned draft consumes reference
target states. The first failed trace identifies a position and buffer.
For GLM Flash and Air, add `--q8-activations` to **both** commands to
check packed projections with quantized inputs. This reference simulates
eight-lane FMA reduction from original tensors. By default, expert banks use
mixed weight-only arithmetic. Add `--q8-experts` to both the packed build
and pair replay to select the separate routed SwiGLU contract. This packs
hidden rows to Q8_K for the Q4_K gate and up projections and the SiLU
products to Q8_0 for the Q8_0 down projection. Router inputs stay FP32.
The activation oracle targets the x86 AVX2/FMA/F16C reduction order.
Compare each pair against its own reference before measuring speed. The DeepSeek
pair oracle covers FP32 and weight-only packing. Use the native sweep
separately for same-precision token comparisons across depths.

### Practical long-context MTP replay

Use a matching raw tokenizer and a pair with room for the prompt and
generation. For example, a capacity of 4352 allows 4096 prompt IDs and
256 generated IDs. Choose a supported capacity when building the pair.

```sh
python -m tests.replay_mtp_workload PAIR CHECKPOINT/tokenizer.json results/summary-4096 \
  --task summary --prompt-tokens 4096 --count 96 --threads 16 --depths 1 --profile-ops
python -m tests.replay_mtp_workload PAIR CHECKPOINT/tokenizer.json results/code-8192 \
  --task code --prompt-tokens 8192 --count 256 --threads 16 --depths 1 3 --trials 3
```

The summary embeds three release notes in real project material. The
`code` and `docs` cases ask for a C test or a developer guide using the
native MTP header. The task request stays at the end of the input.
`--prompt-tokens` is the input length alone. A 32K model window cannot
fit a 32K input plus a multi-token continuation. Use a compatible larger
window for 32768 or 65536 input IDs. The Linux driver records the CPU
mask. Use `--placement physical` for one logical CPU per allowed core or
`--placement largest-l3` for the largest visible group sharing an L3.
Omit `--threads` to match the selected CPU count. Use taskset to compare
other groups. These choices constrain scheduling without ranking cores.

For work completion measurements, pass the checkpoint's complete list
of stop IDs, e.g. `--eos 151643` for MiMo-7B-Base. Only committed target
tokens stop generation. The ID remains in the parity trace and is excluded
from decoded content and its rate. Without stop IDs this is a fixed-budget
runtime test and can count tokens after end of text.

Add `--adaptive` to compare each fixed depth with native cost control.
Each trial first measures target-only decode nanoseconds per emitted ID.
After at least eight new committed tokens the native loop halves depth
if its elapsed time per token exceeds that budget. Depth zero retires
the draft for this request. This cannot recover draft prefill cost.
Rebuild the standalone binary before using the new options.

The offline driver uses the tokenizers package. The native executable
processes bounded token budgets without chat wrapping, stop-string handling
or a server. The run saves the exact IDs, decoded text, timings, transaction
counts and hashes. Each depth must match batched target-only IDs. Only
trust a run with the `complete` marker. Compare end-to-end time separately
from generation throughput because draft prefill has a cost. The driver
never executes generated C text. Review answer quality separately.

### DeepSeek-V3 NextN replay

The same `python -m tests.replay_glm_mtp CHECKPOINT FRESH_OUTPUT` command
accepts the pinned DeepSeek-V3 checkpoint. Allow about 56 GB for the FP32
draft arena. Import decodes E4M3FN weights with the published 128 by 128
inverse scales. Execution keeps FP32 activations throughout. This measures
a weight-expanded reference path and does not reproduce FP8 activation
quantization. The draft uses a YaRN frequency ramp and scales the query
projection for the attention temperature. Zero-padded value channels keep
the existing cached attention ABI. The router ranks groups by their top
two corrected scores and mixes the selected experts with unbiased scores.

Use `python scripts/nightly_runner.py --tests v8_deepseek_mtp v8_glm_mtp v8_mimo_mtp --require-executed`
for reduced geometries, direct provider checks and cross-family replay.

### Compare an independent draft with a generated v8 target

Build a native host for trusted local v8 model directories. Each directory
must contain its generated `libmodel.so`, matching CKE runtime libraries,
weights and manifest. The host uses the native v8 CLI loader to validate the decoder ABI and has no
Python or inference-server dependency. It accepts raw token IDs.

```sh
mkdir -p build
cc -std=c11 -O2 -Iinclude -DCK_CLI_V8_NO_MAIN -ffunction-sections -fdata-sections \
  -c version/v8/src/ck_cli_v8.c -o build/mtp-loader.o
cc -std=c11 -O2 -Iinclude build/mtp-loader.o -Wl,--gc-sections src/runtime/checked_mtp_external.c \
  src/runtime/checked_mtp_decode.c -ldl -lm -o build/mtp-external
build/mtp-external TARGET_DIR lookup 0 6 1 42 32 42 32
build/mtp-external TARGET_DIR lookup 3 6 1 42 32 42 32
build/mtp-external TARGET_DIR DRAFT_DIR 3 6 1 42 32 42 32
```

Depth zero is target-only. The lookup assistant proposes continuations
from matching suffixes in the current token history. A separate draft
library must expose identical vocabulary offsets and string bytes. Only
use a trusted pair with matching token semantics. The host replays the
committed prefix after a rejected suffix if the draft needs a rewind.
This reset-based compatibility path can be expensive. Compare the exact
token arrays across runs. Acceptance counts measure proposal agreement,
not model quality. The `v8_mtp_external` suite uses small ABI fixtures
and checks rejection of incompatible tables and nonfinite logits.

To verify a complete MiMo pair against the original checkpoint, retain
the build directory and run this optional PyTorch gate from the repo root.

```sh
OMP_NUM_THREADS=3 python -m tests.replay_mimo_mtp /path/to/checkpoint build/mimo-pair \
  --prompt 9707 11 1879 --count 3 --depth 2
```

Add `--batch --trials 3` to the replay command to rotate the order of the
three modes, check deterministic token IDs and acceptance statistics, and
record process wall time including prompt processing. Use `--packed` for
a packed bundle. These timings include startup and page faults.

The gate checks the local bundle manifest, executes target-only and assisted
decoding in separate empty environments, then runs an independent full-prefix
reference. It checks every emitted ID against the target, including corrections,
and compares cached draft feedback, vocabulary logits and greedy IDs using
the reference predecessor states. Only the optional oracle requires PyTorch.
An untrusted manifest cannot establish the origin of a binary. Use a locally
built or independently authenticated bundle.


### Native MTP context and depth gate

Use a trusted local pair built with the current CLI. The sweep takes raw
token IDs from one vocabulary and runs each requested prefix against
serial target-only decoding. Supply enough IDs for the longest prefix.

```sh
python -m tests.sweep_mtp_pair build/mimo-pair --contexts 4 8 --depths 1 3 7 \
  --count 16 --threads 6 --trials 3 --serial --prompt 9707 11 1879 0 358 2776 13 198
```

The gate verifies the three file hashes and checks every output ID and
transaction count. It always includes serial and batched depth zero.
`--serial` also checks each assisted depth with serial verification.
`./decode --profile --batch DEPTH COUNT TOKEN...` exposes the same native
counters. Prefix time includes both graphs before the anchor. Target and
draft time cover their remaining calls, including corrections. Wall time
includes process startup. Compare target rows with the output count to
measure rejected work. Each JSON line identifies the manifest, raw input,
requested threads, counters and timings. A failed invocation invalidates
the sweep even if earlier records passed. Use matched hardware and multiple
trials for performance comparisons.

### Indra Tiny OCR

Use [Datalab's Apache-2.0 Tiny checkpoint](https://huggingface.co/datalab-to/indra-tiny)
for printed Latin text. The six ONNX models weigh 975,039 bytes in total.
CKE reads the pinned `.onnx` files as data. Neither the ONNX Python package
nor ONNX Runtime is needed for import, compilation, inference or verification.
CKE generates C for orientation, detection, recognition, reading order and
both table networks. Python still handles image and PDF preparation, text
decoding and Markdown assembly.

Use a dedicated Python 3.12 environment on Linux with a C compiler. The
publisher wheel declares ONNX Runtime for its own inference entry point.
Install just its page helpers and their dependencies as shown below. In
this environment `pip check` will flag the unused publisher requirement.
Avoid installing this configuration over a regular Indra installation.

```sh
python3.12 -m venv .venv-indra
. .venv-indra/bin/activate
python -m pip install numpy opencv-python-headless pypdfium2 huggingface_hub jsonschema
python -m pip install --no-deps indra-ocr==1.3.1
python version/v8/scripts/run_indra_tiny_v8.py --download --verify --json \
  tests/fixtures/nano_vl_ocr/receipt.png
python version/v8/scripts/run_indra_tiny_v8.py scan.pdf > scan.md
```

Expect `backbone=cke-generated-c`, a per-network call count and a NORTH
MARKET table with a 13.39 total. The first use of each new input shape
compiles a checked circuit, so processing a document with many line widths
can take minutes. Pass multiple paths together to reuse compiled shapes.
Omit `--download` to require local assets. Use `--assets DIR` to select a
folder containing all eight files. Each file is checked against its SHA-256
before use.

The external backend has been removed. `--verify` compares the generated
recognizer’s frame IDs and logits against a separately folded CKE projection
on the same features. The page regression checks the complete Markdown
against nine frozen publisher outputs. These checks measure agreement with
the reference, including any OCR mistakes.

For the optional published-model test, install pytest and Pillow, then run

```sh
CKE_INDRA_TINY=build/indra-tiny/3ad0f39b22b21028792139f257a80986b51ea51b \
  python scripts/nightly_runner.py --tests v8_indra_tiny --require-executed
```
