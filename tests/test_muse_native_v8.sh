#!/bin/sh
# Opt-in integration with the generated Muse 1.5 Q4_K_XL bundle. Run from repo root.
set -eu
bundle=$(cd "${1:?supply a generated bundle directory}" && pwd)
port=${CK_TEST_PORT:-19479}
url=http://127.0.0.1:$port
tmp=$(mktemp -d)
pid=
cleanup() {
    if [ -n "$pid" ]; then
        kill "$pid" 2>/dev/null || :
        wait "$pid" || :
    fi
    rm -rf "$tmp"
}
trap cleanup EXIT
trap 'exit 1' INT TERM
export CK_EXPERIMENTAL_Q4_X8_DECODE_REUSE=1 CK_EXPERIMENTAL_Q4_X8_TAIL_REUSE=1
export CK_EXPERIMENTAL_TRANSIENT_Q4_TAIL=1
cc -O2 -std=c11 -Iinclude benchmarks/timed_decoder_v8.c version/v8/src/ck_sampler_v8.c \
    "$bundle/libmodel.so" -Wl,-rpath,"$bundle" -lm -o "$tmp/decoder"
{ echo 200000; seq 951 981; } >"$tmp/ids"
PATH=/no-python "$tmp/decoder" "$bundle/weights.bump" 256 9 <"$tmp/ids" >"$tmp/timing"
cat "$tmp/timing"
test "$(awk '$1 == "token" {print $2}' "$tmp/timing" | paste -sd ' ' -)" = \
    '368 629 220 29 26 14588 368 954 12048'

if curl --noproxy '*' --max-time 2 -s "$url/health" >/dev/null; then
    echo "Test port already in use" >&2
    exit 1
fi
CK_NATIVE_REQUIRE_TOOLS=1 PATH=/no-python build/ck-host-v8 --server "$bundle" --port "$port" &
pid=$!
for i in $(seq 1 180); do
    kill -0 "$pid"
    if curl --noproxy '*' --max-time 2 -fs "$url/health" | jq -e '.ready and .inference' | grep -qx true; then
        break
    fi
    sleep 1
done
kill -0 "$pid"
curl --noproxy '*' -fsS --max-time 300 -H 'Content-Type: application/json' \
    -d '{"model":"local","messages":[{"role":"user","content":"What is the capital of France? Answer in one word."}],"temperature":0,"max_tokens":64}' \
    "$url/v1/chat/completions" -o "$tmp/response"
jq -e '.choices[0].message.content == "Paris" and .choices[0].finish_reason == "stop"' "$tmp/response"
jq '.usage' "$tmp/response"
