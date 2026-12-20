# DeepSeek Harness with a local CKE bundle

The [pinned Harness provider guide](https://github.com/deepseek-ai/deepseek-harness/blob/9e7a0955611d0ce6ad198b8b750cbb90ee1d120b/docs/user/guide/providers.md)
supports a custom OpenAI Chat Completions route through the bundled
`llm-pi-ai` plugin. Use that route with CKE. No extra server plugin is required.

## Start the loopback server

Use the v8 build environment, text server requirements and a downloaded
`Qwen3-0.6B-Q8_0.gguf` from Qwen/Qwen3-0.6B-GGUF. Run from the repository root.
The first command converts weights and compiles the 8192-token model. The
second opens the prepared directory. Keep the generated libraries, template,
tokenizer and manifests together. The server does not need the source GGUF.

```sh
python version/v8/scripts/ck_run_v8.py run "$GGUF" --run "$PWD/build/q8k" --context-len 8192 --temperature 0 --max-tokens 16 --prompt 'Reply with Paris only. /no_think'
CK_NUM_THREADS=4 python -m version.v8.scripts.ck_serve_v8 "$PWD/build/q8k" --run "$PWD/build/q8k" --no-build --model-name cke-local --port 18418 --max-tokens 160 --tool-protocol tagged_json
```

Use the tagged JSON option only with a template and checkpoint that actually
produce this protocol. For the pinned client, pi-ai 1.10.0 reserves at least
4096 tokens when computing the response budget. A short plan can silently
reduce a requested 128-token generation to one token. A lone opening tool tag
then correctly fails validation. Rebuild with sufficient context and report
the actual capacity in the provider config.

## Test the adapter

In a second terminal at the repository root, use Node 24 and npm. These
dependencies belong to the isolated test client. This exercises the published
adapter directly. It does not launch the full Harness agent or grant it any
filesystem or shell tools. Use `--overload` only on an idle test server.
It submits ten streams, requires HTTP 429, aborts the clients, respects the
server retry interval, then checks recovery.

```sh
tmp=$(mktemp -d)
cp examples/deepseek-harness/accept.mjs "$tmp/"
npm install --prefix "$tmp" --ignore-scripts --no-audit --no-fund @deepseek-ai/dsh-llm-pi-ai@0.3.0-rc.4 @earendil-works/pi-ai@1.10.0 tsx@4.23.16
(cd "$tmp" && node --import tsx accept.mjs "$OLDPWD/build/q8k" --overload)
```

Expect Paris, a red lookup and a blue lookup, with the corresponding codes
K482 and N713 in the final answers. The harness checks arguments and call
IDs before supplying either fixture. Output includes local file hashes,
usage, finish reason, elapsed milliseconds and a digest of each turn.
Call IDs vary. The hashes describe the supplied directory. Run with the
same directory passed to the server.

## Reuse a running server

Check the existing loopback service before loading another copy. A second
27B model process can exhaust shared host memory during prefill even if
initial loading succeeds. Use the developer-owned test service and its
matching bundle. Avoid the overload test on a shared endpoint.

```sh
curl -fsS "http://127.0.0.1:$PORT/v1/models"
(cd "$tmp" && CK_HARNESS_PORT="$PORT" CK_HARNESS_MODEL="$MODEL" node --import tsx accept.mjs "$BUNDLE")
```

Set `PORT` to the local service port, `MODEL` to the returned ID and
`BUNDLE` to the absolute serving directory. The client checks the ID and
context before hashing files or sending prompts. This check cannot
authenticate the server's weights. Keep the server's existing tool template
and parser. The Qwen3.8 27B 32K service used its own tool-use template.

## Use the provider interactively

In a separate test profile, merge this entry into the existing
`llm-pi-ai` providers in `$DSH_HOME/profiles/<profile>/cordis.patch.yml`.
Preserve other providers. Set `CKE_LOCAL_KEY=local` for this local client.
The server has no authentication. Keep it on loopback.

```yaml
- id: llm-pi-ai
  config:
    providers:
      cke:
        apiKeyEnv: CKE_LOCAL_KEY
        api: openai-completions
        baseURL: http://127.0.0.1:18418/v1
        compat:
          maxTokensField: max_tokens
          supportsDeveloperRole: false
          supportsStore: false
        models:
          - id: cke-local
            contextWindow: 8192
            maxTokens: 160
```

Select the CKE route and ask for the capital of France. The interactive
profile still requires separate verification. Stop the server
with Ctrl+C. Remove the test profile entry, unset CKE_LOCAL_KEY and discard
the temporary npm directory when finished.
