# V8 Local Inference Server

## Python serving is frozen for decommissioning

All new server work, including bug fixes, security hardening, HTTP routes,
tool parsing, caching, scheduling and multimodal support, belongs in the
[native C worker](../version/v8/src/ck_http_v8.c) and its native dependencies.
Keep Python for compilation, packaging, control, test clients and parity
verification. Never move request handling into those directories.

Run `make server-discover` for contributor commands and
`make test-python-server-freeze` before submitting. PR and nightly checks
compare Python serving files with `server/python-serving-freeze.json`.
Do not refresh hashes. When native parity is certified for a path, retire its
Python files and remove only the corresponding entries in the same PR.
Keep the compatibility server available for outstanding parity checks.
Starting a legacy app prints a migration warning on stderr. Existing clients can continue during migration. Use the indicated native command with a compatible generated package.
The same gate scans Python source across the repository, including clients
and tests, for server framework imports and listener calls. Existing uses
in fixtures, visualizers, launchers and ZIP workers are counted by path and
symbol in `server/python-listener-sites.json`. Remove retired uses from the
inventory. Adding new allowances is prohibited. Client connections and
TestClient imports remain supported. Static analysis cannot detect every
dynamic import or a change in behavior behind an unchanged listener.
The Native serving workflow runs the freeze and launcher checks on every
PR base and merge group. It builds the C host and checks the running
executable, HTTP responses and streaming with a deterministic fixture.

## Native launch policy

Build `make ck-host-v8` with libmicrohttpd and json-c development packages.
Run `version/v8/scripts/cks-v8-run serve BUNDLE --port 8080` for a trusted
local text bundle. The command executes `build/ck-host-v8 --server` directly
after source integrity checks. A GGUF source goes through the existing build
pipeline first. Python exits before the worker accepts any connections.
The worker listens on loopback and reports model ID `local`. It rejects
unsupported launch flags and incompatible packages without a Python fallback.

The Sigma and ZAYA first-run `--serve` aliases require a prepared native
text bundle via `--checkpoint`. Raw resident checkpoints retain offline chat.
For a prepared decision package use `build/ck-host-v8 --decision DIR --server`.
The frozen compatibility code remains available for parity testing.

The v8 server loads one generated CKE runtime and exposes the supported subset
of the OpenAI Responses API. A Chat Completions compatibility route serves
clients such as Qwen Code through the same Responses implementation.

For verified local text bundles, start with the [native C worker](#native-c-worker). The Python compatibility server has the following limits.

- stores are process-local and non-durable;
- ordinary serving admits one generation at a time; an experimental opt-in
  two-slot path is available only for generated KV-only batch-capable models;
- there is no authentication or durable request queue;
- the Chat Completions route intentionally rejects options it cannot preserve.

FastAPI owns the Python HTTP/session lifecycle. Both workers use the native C session ABI.

## Native C worker

Use [the model release guide](../docs/site/serving.html#native-release) for
`make ck-host-release-v8`. It packages the existing model-specific IR report
inside the worker and stages the read-only C ZeroMQ adapter separately.
Use `make stage-host-release-v8 CK_HOST_DIR=...` for a completed host bundle.

Build with `make ck-host-v8` and run `make test-native-responses-v8` with
libmicrohttpd, json-c and libcrypto development headers installed. Run
`build/ck-host-v8 --server BUNDLE --port 8080` for a trusted local client.
CLI and REPL use the same binary with `--bundle BUNDLE` and an optional
`--prompt TEXT`. See [streaming and resident replay](../docs/site/serving.html#native-streams)
for API limits, cancellation, storage and deployment boundaries. Use a [verified native tool protocol](#check-tool-prompt-parity-before-debugging-generation) for tool dialogs. Keep Python available for unsupported templates, modalities and schedules.

For transcription, WAV synthesis and OCR, see the [native media migration guide](../docs/site/serving.html#native-media).
Check the worker's `GET /v1/models/local` response for the `cke_media` contract.
Use `--asr PAIR --server`, `--tts PACKAGE --server` or `--reader PACKAGE --server`.
For multiple Whisper pairs, use `--asr-catalog FILE --server`. Check `cke_media.stream_endpoint` for natural speech streaming.

### Restore a resident branch point

Use a single serial resident slot with a generated sequence checkpoint
contract. The optional byte limit covers the full numerical checkpoint.
Allow additional memory for token IDs, weights and the active arena.

```sh
CK_NATIVE_RESIDENT_SLOTS=1 CK_NATIVE_ROLLBACK_BYTES=1073741824 \
  build/ck-host-v8 --server "$BUNDLE" --port 8080
```

The first successful request for an owner establishes one in-memory
checkpoint at the evaluated token boundary. The active sequence can
advance while that checkpoint stays fixed. A divergent branch must share
every saved ID and leave at least one suffix ID to regenerate logits.
A longer usable resident prefix wins. Any owner change replaces the saved
branch point on successful completion. Give distinct conversations distinct
identities. A user label alone provides no authentication.

Inspect `performance.prefix_cache.checkpoint_restored`, `checkpoint_bytes`,
`previous_request_id`, `reused_tokens` and `suffix_tokens` on Responses.
A failed restore or cursor mismatch invalidates the saved history and
replays the full input. This switch requires a generated checkpoint ABI,
rejects batching and multiple slots, and leaves no disk checkpoint.
A full state copy and integrity check can cost more than replaying a
short prompt. Measure the workload before enabling this option.

## Native runtime boundary

The stable host boundary is `include/ck_session_v8.h`, implemented by
`build/libck_session_v8.so`. Build it with:

```bash
make ck-session-v8
```

A Python prototype may load that library with `ctypes` or `cffi`; a Rust server
may bind the same C ABI. The host opens one generated model session, then calls
`ck_session_v8_generate`. For the live server, the selected Jinja sidecar
renders the conversation and the session consumes that raw prompt. CKE then
performs native tokenization, model execution, generated stop policy, and
native detokenization. The callback receives each token ID and its UTF-8 bytes, which
the HTTP layer can translate into response or SSE events.

Sampling values such as `temperature` and `top_p` belong to each request. They
do not select the tokenizer. The generated model declares tokenizer, chat,
stop-token, and modality capabilities at compile time. Session requests reset
KV/recurrent state by default; callers must explicitly set
`CK_SESSION_REQUEST_CONTINUE_STATE` to continue an existing sequence.

The current session ABI deliberately fails closed when a generated model lacks
the required tokenizer or chat capability. It does not infer a tokenizer or
chat template from the model name.

For local runs without a serving bundle, display decoding may hide special
tokens. The renderer can recover a hidden spelling from the added tokens in
`tokenizer.json` only when the loaded native vocabulary maps it back to the
manifest ID. Ambiguous or unverified spellings stay unresolved. The same
lookup prevents a duplicate leading BOS when the encoder adds it automatically.

## Experimental two-request HTTP decode

The opt-in flags, delivery limits, failure behavior and certification boundary
are documented in the
[v8 serving runbook](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-runbook.html#experimental-batch-http).

## Qwen Code profiles

The historical validated pilot used Qwen Code 0.21.5 and the Qwen3.8 27B Q4_K_M artifact.
CKE provides separate settings profiles for short interactive work and large,
unattended artifact generation. They are loaded as Qwen Code system settings
and do not overwrite `~/.qwen/settings.json`.

Generate the runtime capacity required by the selected profile. This example is
the 16K interactive runtime:

```bash
CK_NUM_THREADS=16 OMP_NUM_THREADS=1 \
version/v8/scripts/cks-v8-run serve \
  hf://ggml-org/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_M.gguf \
  --run /path/to/qwen38-agent-runtime \
  --context-len 16384 \
  --force-compile \
  --port 8080
```

For subsequent launches pass the compiled directory as the model argument
with `--no-build`. Recompile from source to change the context or template.
The native host requires compiled chat and stop-token capabilities.
The native template's `qwen_xml` protocol recognizes
`<tool_call><function=...><parameter=...>` output. The Qwen Code compatibility
variant declares `qwen_code_xml` for the two XML envelopes observed in actual
Qwen Code runs. Other bundles must declare their actual tool protocol; a
template mentioning tools does not enable tool calls automatically. Supported
choices are `tagged_json`, `qwen_xml`, `qwen_code_xml`, and `bare_json`.
A `tool_protocol.json` sidecar records the choice with schema
`cke.v8.tool_protocol.v1`, `protocol`, and the SHA-256 of the selected
`chat_template.jinja` (or selected `additional_chat_templates/tool_use.jinja`)
as `template_sha256`. A mismatched sidecar fails startup. Serving a converted
bundle needs its BUMP, generated libraries, tokenizer, and template sidecars;
the source GGUF is not needed for `--no-build`.

For the pinned Qwen3.8 tool workload, see the
[v8 serving runbook](https://c-kernel-engine.github.io/C-Kernel-Engine/v8-runbook.html#converted-jinja-serving)
for the dedicated bundle setup, hash-bound Jinja variant, commands, nightly
gates, and remaining native-tokenizer mismatch.

Tool output is parsed only under the selected protocol. A template render
error returns an explicit failure instead of silently switching prompt format.
Tool-bearing streamed responses buffer model text until it can be validated;
the connection receives keep-alives while generation runs. This favors tool
correctness over live token display for these requests. Thinking deltas still
stream live while tools are attached.

User-facing serving instructions and modality limits are maintained in the
[v8 HTML runbook](../docs/site/_pages/v8-runbook.html#serve).

Point Qwen Code at the local server and begin with a read-only, bounded task:

```bash
CKE_ROOT=$(pwd)
OPENAI_API_KEY=cke-local-only \
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 \
OPENAI_MODEL=qwen38-27b-q4km \
QWEN_CODE_MAX_OUTPUT_TOKENS=2048 \
QWEN_CODE_SYSTEM_SETTINGS_PATH="$CKE_ROOT/server/qwen-code/interactive.settings.json" \
qwen --bare \
  --auth-type openai-responses \
  --system-prompt 'Use read_file exactly once when asked, then answer without another tool call.' \
  --allowed-tools read_file \
  --exclude-tools edit,notebook_edit,run_shell_command,get_goal,update_goal \
  --max-tool-calls 1 \
  --model qwen38-27b-q4km
```

Qwen Code bare mode ignores `--core-tools`, so the command explicitly
removes the other bare-mode tools. The interactive profile declares 16,384
context tokens, a 2,048-token output allowance, and a 30-minute wall deadline.
The cached real-model pilot completed a server-issued `read_file` call and a
separate bounded `read_file` → `edit` task. A `write_file` request failed because
that tool was absent from Qwen Code's advertised tool set; the server rejected
the unknown call. Shell execution, file creation, and concurrent sessions
require separate permission and reliability validation.

For a generated runtime with 262,144-token capacity, select the overnight
profile instead:

```bash
CKE_ROOT=$(pwd)
OPENAI_API_KEY=cke-local-only \
OPENAI_BASE_URL=http://127.0.0.1:8080/v1 \
OPENAI_MODEL=qwen38-27b-q4km \
QWEN_CODE_MAX_OUTPUT_TOKENS=32768 \
QWEN_CODE_SYSTEM_SETTINGS_PATH="$CKE_ROOT/server/qwen-code/overnight.settings.json" \
qwen --bare \
  --allowed-tools read_file \
  --exclude-tools edit,notebook_edit,run_shell_command,get_goal,update_goal \
  --max-wall-time 18h \
  --model qwen38-27b-q4km \
  --output-format stream-json \
  --prompt "$(cat /path/to/reviewed-task.txt)" \
  > /path/to/task-events.jsonl
```

The overnight profile declares 262,144 context tokens and reserves up to 32,768
tokens for output. It does not provide mid-generation resume, a durable server
queue, or permission to publish, commit, or deploy results. Use an external
task ledger to retry whole tasks after interruption and retain outputs for
review.
On Qwen Code 0.24.6, the explicit output-cap environment variable is needed
for this local endpoint: the older settings profile alone did not constrain
the request in the bounded probe. Confirm the effective prompt and output
allowance against the generated runtime before an overnight task.

`GET /v1/models/{model}` reports `cke_context_length` and
`cke_default_max_output_tokens`. Before native execution, the server tokenizes
the fully rendered request and rejects prompt plus output reservations that
exceed the loaded runtime capacity. The Qwen Code profile must not advertise a
larger context than the generated runtime.

Chat Completions responses include a CKE extension named `cke_performance`.
For streaming requests it appears on the terminal chunk. The extension retains
native prompt/output token counts and prefill/decode timings, then adds
`request_total_ms` and `non_native_ms` for the complete server request. Client
tool execution occurs between requests and is not included, so measure that
interval separately when profiling an agent task.

Run the schema tests with:

```bash
python3 -m pip install -r server/requirements.txt
make test-server-schema
```

`make test-v8-serve-native-jinja` checks the pinned Jinja request and
continuation contract. Its scope and the model-backed nightly gate are
explained in the v8 serving runbook linked above.

Use `cks-v8-run serve` as the model lifecycle entry point rather than adding
server flags to `ck_chat.py` or `ck_run_v8.py`.

### Gemma 4 serving checks

Use a local snapshot of [Google's Gemma 4 E4B IT processor](https://huggingface.co/google/gemma-4-E4B-it)
with its original template, tokenizer and processor configuration. The optional
test runs Transformers offline. It compares both prompts crossing the HTTP
boundary with the publisher processor's rendering, including the initial BOS
and tool-result continuation. A scripted session isolates serving from generation.

```sh
CK_GEMMA4_PROCESSOR=/path/to/snapshot HF_HUB_OFFLINE=1 python -m pytest -q server/tests/test_gemma_tool_protocol.py -k publisher_processor
```

For the live agent check, use the resolved Gemma 4 tools profile with a
256-token request output cap. Run the existing SDK test in an environment
with google-antigravity 0.1.20. Supply the expected hashes from the build
and use a fresh workspace and report path.

```sh
python -m server.gemma_antigravity_acceptance --endpoint http://127.0.0.1:8000/v1 --model "$MODEL" \
  --expected-serving-identity "$SERVING_SHA" --expected-session-library-sha256 "$SESSION_SHA" \
  --workspace build/gemma-sdk-work --output build/gemma-sdk.json
```

A tool task outcome measures the combined agent, model and server. Check
the identity, actual calls and result handling before attributing a failure.
Neither check establishes numerical parity.

### Native versus Python text replay

Run the C worker with a freshly generated bundle in default templated mode.
In another process on the builder with the Python server dependencies and
httpx installed, use the same bundle, CPU placement, and worker count.

```sh
make ck-session-v8
python -m server.native.parity "$BUNDLE" --port 8080 --threads 8
```

This loads another copy of the model for the Python reference. The twelve
checks compare greedy output hashes, completion status and token counts for
single-turn, bounded generation and a follow-up across Responses and Chat Completions. Responses streams pass through
the existing localhost SSE schema validator. Chat streams require a consistent ID,
a final usage chunk and the completion marker. The command exits nonzero on
a difference. These are functional checks. Measure latency separately.

### Native scheduler acceptance

Use the [native scheduler guide](../docs/site/serving.html#native-scheduling)
to choose a resident or two-row worker. Rebuild the model's init, prefill
and decode IR before generating C. Updating the host alone cannot add a
missing model entry. Test with `make test-native-responses-v8` and the
twelve live checks above for every selected schedule.

For a resident worker, send A, unrelated B, then an extension of A. Verify
the previous request ID and evaluated token count. Change system instructions
and require a miss. For two-row execution, overlap a long response with two
successive shorter responses. Verify output against isolated requests and
positive symmetric per-peer step counts. A mixed step must be observed to
certify prompt/decode overlap. Repeat after cancellation. A 200 response
alone provides no evidence of sharing.

The Python server remains supported. Deprecation requires equivalent
tool and harness workflows, conversation APIs, supported sampling controls,
modality coverage, admission and cancellation behavior, and verified deployment.
For optional bearer authentication on loopback build with pkg-config and
libcrypto development files. Configure `CK_NATIVE_KEYS_FILE` according to
[local principals](../docs/site/serving.html#native-principals). Without it
use one trusted client. Shared capacity, timing, rate limits and transport
security still require deployment controls.

See [native conversation items](../docs/site/serving.html#native-conversation-api)
for item storage limits and sampling controls. Cache tests should vary one of
user, conversation ID, safety identifier and prompt cache key at a time.
Reusing an exact prefix under a changed identity is a regression. This rule
does not secure the process-local history against other clients.

### Bound concurrent native text requests

Set `CK_NATIVE_QUEUE_DEPTH=2` to let two additional Chat or Responses
requests wait for a free generation lane. Values 0 (default) through 4
are supported. The oldest waiting request gets the next free lane.
The server returns HTTP 429 on overflow or a 30 second wait timeout.
Allow for this delay in client first-byte timeouts. Waiting clients
receive no SSE keep-alives. Each holds an HTTP connection and request
body within the existing limits. Control endpoints bypass the queue
but share the eight-connection limit. Local unauthenticated workers
expose `queued_requests` on `GET /v1/cke/native-progress`.

Waiting requests own no model scratch, resident tickets or batch slots.
The producer releases its lane after generation and history commit or
cleanup. Cancellation never reassigns an active lane mid-prefill.
This applies to serial and two-lane text serving. It adds no compute
parallelism. Image and speech endpoints retain their existing behavior.

### Reuse a changed tool history

Enable serial reuse with `CK_NATIVE_RESIDENT_SLOTS=1`. Rebuild a combined
bundle to expose `ck_model_rewind_kv_prefix` when the compiler recognizes
full, position-indexed FP32 KV stores, causal prefill and bounded decode.
The server compares actual rendered token IDs within the same owner.
A user label alone provides no authentication.

On divergence the worker validates the slot generation and old position,
then moves both token and rotary cursors back. Attention cannot read the
discarded suffix. Decode overwrites it without copying the cache. Repeated
or shortened prompts replay at least the final token to produce logits.
Inspect `performance.prefix_cache.rewound_tokens` for rows discarded and
`usage.prompt_tokens_details.cached_tokens` in Chat for rows retained.
Equivalent text can tokenize differently across tool turns. Compare cold
and resumed logits before certifying a new bundle or arithmetic schedule.

Legacy bundles and recurrent or windowed state still
require an exact extension. No inverse recurrent update is attempted.

### Combine prefix reuse and two-slot execution

Set all three environment variables on the worker. Replay selects the longest
exact prefix among idle slots with matching identity fields. Rewinding also
requires the generated KV rewind entry point. Otherwise the new prompt must
strictly extend the committed history. A fresh ticket protects the resumed
request from cancellation using an earlier request ID. A busy state
cannot serve a second request. A miss takes the least recently used idle
arena. The HTTP lane number is independent of the chosen physical slot.

```sh
CK_NATIVE_BATCH2=replay CK_NATIVE_RESIDENT_SLOTS=2 CK_NATIVE_STATE_BYTES=1073741824 \
  build/ck-host-v8 --server "$BUNDLE" --port 8080
python -m server.native.parity "$BUNDLE" --batch-replay-bytes 1073741824
```

Budget two state arenas, the batch workspace and two FP32 vocabulary rows.
The startup diagnostic reports their combined size for a supported bundle.
Check waiting requests via `pending_requests` on `GET /v1/cke/batch-observation`.
This snapshot can change between admission and slot observation.

Run the Python command on the builder. Also compare without the replay
flag to check the original prefill schedule. Replay uses generated decode
arithmetic for every prompt row. It can make a cold request slower. On
Gemma 3, switching from cached decode to prefill-phase history changed
a trailing newline versus cold prefill. That combination is rejected.
A successful replay comparison says nothing about task quality or
equivalence across all possible prompts.

On a separate disposable worker, run the edited-history and queue probe.
Use an artifact that exports both two-row decode and KV rewind. Adjust the
byte budget to the artifact. Omit `--expect-rewind` to require a cold miss
on a bundle without rewind support. Run the client in a second terminal.

```sh
CK_NATIVE_RAW_RESPONSES=1 CK_NATIVE_QUEUE_DEPTH=4 CK_NATIVE_BATCH2=replay \
  CK_NATIVE_RESIDENT_SLOTS=2 CK_NATIVE_STATE_BYTES=6442450944 \
  build/ck-host-v8 --server "$BUNDLE" --port 8080
python -m server.native.batch_replay --port 8080 --expect-rewind
```

The probe requires actual shared decode during the edit, compares greedy
responses to isolated owners and checks four concurrent requests. An early
EOS can prevent overlap. Use the session certifier for KV and logit comparisons.
For a rewind-capable worker, run the following separately on the builder.
It replaces the last evaluated row and checks both slots against isolated
execution for exact KV, logit and position agreement.

```sh
python version/v8/scripts/certify_batch_session_v8.py --bundle "$BUNDLE" \
  --session-library build/libck_session_v8.so --max-extra-bytes 6442450944 --rewind
```

### Check tool prompt parity before debugging generation

Regenerate the library with the exact publisher template in the bundle.
The DSL compiler records the selected protocol and serving ABI in the
tokenizer initialization operation. The normal v8 build links the generated
adapter into libmodel.so. Tool-enabled builds need the json-c development
headers and library on the builder and a compatible json-c library at runtime.
The adapter and HTTP worker share json-c objects in process.

The generated adapter owns tool prompt rendering, replay syntax, parsing,
private channel handling and protocol stops. The shared C worker owns HTTP,
request validation, tool choice, IDs, storage, SSE and cancellation. Python
and Jinja provide offline reference behavior. The client executes tools.
A legacy protocol string alone cannot enable tool requests. Regenerate old
tool-enabled bundles before deploying this worker. Plain text can still run
without an adapter. Both the native CLI and worker require a runtime descriptor.
The CLI also uses the generated chat formatter for templated turns.

| Circuit | Wire protocol | Scope |
|---|---|---|
| qwen3 | chatml_json_v1 | Pinned ChatML templates |
| qwen38 | qwen_xml | Suppressed thinking, XML function and parameter tags |
| qwen38 | qwen_code_xml_raw_v2 or qwen_code_xml | Pinned operator tool template with one invocation |
| nemotron_h | nemotron_toolcall_v1 | TOOLCALL JSON array, explicit /think and /no_think |
| muse_glimmer_text | muse_atem_v1 | Recipient and invocation must agree, nondeferred namespaces on Responses |
| gemma4 | gemma4_dsl_v1 | Pinned text template, suppressed thinking, tokenizer-owned BOS, scalar fields and a single invocation |

The circuit pins the template digest. The offline builder checks profile
bindings and extracts fixed prompt spans into
`version/v8/dsl_compiler/serving_spans.json`. Run `python -m server.native.protocol_codegen` after
reviewing any change to those templates. Regenerate serving coverage,
run `make test-native-responses-v8` and run the two-turn probe below.
Use `CK_NATIVE_REQUIRE_TOOLS=1` on a normal templated worker to reject
an unsupported bundle at startup.

New tagged JSON grammars can select `tagged_json_v1` in a resolved chat
contract and provide a `tool_grammar` object with the six string fields in
`version/v8/dsl_compiler/tagged_json.json`. The instructions must describe
the selected delimiters. The compiler rejects empty, ambiguous or incomplete
marker sets. New grammars that need different parsing semantics must add a
reusable compiler provider and differential tests. Keep HTTP independent
of protocol names and syntax. The Generated serving workflow checks the
worker binary, host source, template drift, unsupported bindings, synthetic
delimiters, tool choices and replay against the frozen reference fixtures.
This check covers the tested text subset. It does not certify all Python
endpoints, strict schemas or live model output.

Both endpoints accept automatic, disabled, required and named function
choices. The worker checks completed calls against the selector before
emitting any tool events. A missing required call fails the request.
Chat supports up to
eight calls. Responses accepts one pending call. The worker buffers through
EOS before releasing a structured call. It rejects unknown functions,
duplicate argument keys and trailing text as executable calls. Keep
argument validation and permission checks in the client. For Muse Responses,
nondeferred namespaces render as qualified recipients. Return the separate
namespace and function name with the same call ID when replaying history.
The Nemotron tool adapter suppresses prompt-opened reasoning through
`</think>`. A length stop inside reasoning yields no visible answer and
no call. Use the publisher's `/no_think` directive for short tool budgets.
Deferred tools, strict JSON Schema and arbitrary preambles are outside this gate. Muse prompts with an explicit
reasoning-effort override are unsupported. Gemma tool requests use the serving profile's
`<|tool_response>` marker. They stop before generating the tool result.
Only a complete call becomes executable. The final sampled marker token
does not advance the resident cursor. Keep nested declarations, multiple
calls per turn and visible reasoning on the Python path.

To opt into the Qwen Code compatibility template before generating C,
keep the pinned publisher chat template and stage the exact bytes from
`server/tests/fixtures/qwen_code_xml_compat.jinja` under
`additional_chat_templates/tool_use.jinja`. Supply `tool_protocol.json`
with schema `cke.v8.tool_protocol.v1`, the selected `protocol` and the
secondary file's `template_sha256`. Regenerate in suppressed thinking mode.
A changed digest or unsupported dialect cannot silently select the publisher
parser. Verify both prompts with the live probe below.

Raw v2 preserves edit whitespace and literal entities. A short plain
introduction may precede a terminal envelope after a blank line. Legacy
XML accepts the five predefined entities and requires a standalone
envelope. Both native variants support one invocation. Numeric character
references, nested protocol delimiters and general XML require a different
client format. The client remains responsible for approving tool effects.

Run the coding fixture against a disposable local worker. Keep each
prompt variant as a separate result. All use the same strict edit, test
tool, independent retest and final answer checks.

```sh
CK_NATIVE_RESIDENT_SLOTS=1 CK_NATIVE_REQUIRE_TOOLS=1 build/ck-host-v8 --server "$BUNDLE" --port 8080
# In another terminal with OpenCode installed
python -m server.opencode_acceptance --model local --context 8192 --output 384 --stepwise
python -m server.opencode_acceptance --model local --context 8192 --output 384 --stepwise --exact-status
python -m server.opencode_acceptance --model local --context 8192 --output 384 --stepwise --no-think
```


Start an isolated test worker with no other clients. Raw Responses mode
is for this comparison only. Omit the tool preflight and batch flags.

```sh
CK_NATIVE_RAW_RESPONSES=1 CK_NATIVE_RESIDENT_SLOTS=1 build/ck-host-v8 --server "$BUNDLE" --port 8080
# On the builder, in another shell
python -m server.native.tool_parity "$BUNDLE" --port 8080
make bringup-checklist MODEL=qwen38 ACTION=verify \
  BRINGUP_ARGS="--native-tool-bundle $BUNDLE --native-tool-port 8080"
```

The probe sends a native Chat request with a one-token output budget.
It then sends the reference prompt plus X through raw Responses with
the same owner. Both paths use the worker tokenizer. Require the previous
request ID, every original prompt ID reused, and one new token. Repeat
after a synthetic call and result. A tokenizer that merges the probe
character across the boundary needs a different probe. A mismatch can
also indicate a stale bundle or incorrect worker settings.

The HTTP fixture compares UTF-8 bytes including JSON spacing, ordered keys,
escaped strings and grouped results. The tool parser accepts a literal
closing tag inside a JSON string and rejects a verdict after the call.
These checks cover selected histories. Reasoning history, other template
variants and actual tool choices require separate acceptance tests.

### Live native tool acceptance

Use a disposable loopback worker with the generated Qwen3 tool contract.
Set `CK_NATIVE_REQUIRE_TOOLS=1` when launching it. The versioned publisher
template must match the circuit. Check the actual context capacity before
starting Qwen Code. The client sends several thousand tokens of schemas.

```sh
make test-native-responses-v8
make test-native-agent-clients-v8 NATIVE_AGENT_PORT=8080 NATIVE_AGENT_CONTEXT=8192 \
    NATIVE_AGENT_RUN="$(mktemp -d)/run" NATIVE_QWEN_VERSION=0.25.1
```

The second target runs both installed coding clients and fails on either
failure. Use a disposable test account and workspace. Clients execute tools.
The native worker only returns structured calls. The OpenCode verifier
requires an actual edit, passing test tool and final status. Qwen Code
also requires artifact identity for certification.
Supply independent digests through `NATIVE_AGENT_IDENTITY` and `NATIVE_SESSION_SHA256`.
For Linux builds with libcrypto, prepare independent pins on the trusted
builder. Use the exact staged binary, including any stripping.

```sh
python -m server.native.identity "$BUNDLE" build/ck-host-v8 > pins.json
export NATIVE_AGENT_IDENTITY="$(jq -r .serving_identity pins.json)"
export NATIVE_SESSION_SHA256="$(jq -r .session_library_sha256 pins.json)"
LD_LIBRARY_PATH="$BUNDLE:${LD_LIBRARY_PATH:-/usr/lib}" CK_NATIVE_MEASURE_IDENTITY=1 \
  CK_NATIVE_REQUIRE_TOOLS=1 build/ck-host-v8 --server "$BUNDLE" --port 8080
```

Pass both pins to the client test in a separate shell. Never take expected
values from the running endpoint. The local harness reads
`GET /v1/cke/loaded-identity` before and after the task. Without opt-in or
with bearer keys enabled this internal endpoint returns 404.

The native method `native_ordered_assets_v1` hashes compact JSON of the
SHA-256 values in builder order for the model, engine and tokenizer libraries,
weights, weights manifest map and tokenizer JSON. This digest differs from a
Python serving.json identity. The session code is linked into ck-host-v8,
so the session digest covers that executable. On startup the worker checks
the executable mappings of the three libraries against device and inode,
checks file metadata across initialization and hashing, and records a new
instance ID. Allow for one full read of the weights. Keep trusted assets
immutable. This startup snapshot provides no continuous integrity monitoring,
signatures or isolation from untrusted native code. Keep Python serving
available until the coding and modality checks pass.

The HTTP fixture covers one call per turn, streamed and nonstreamed, stored
and explicit histories, bad result IDs, invalid definitions and token limits.
It uses scripted logits and does not certify model reasoning or task success.

Chat also accepts complete groups of up to eight calls. A malformed member
prevents the entire group from becoming executable calls. Results are
paired by ID and replayed in declaration order. Set `parallel_tool_calls`
to false when your client cannot manage dependencies between calls.
Responses currently supports one call per turn.
