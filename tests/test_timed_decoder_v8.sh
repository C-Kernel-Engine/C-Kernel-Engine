#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
${CC:-cc} -std=c11 -Wall -Wextra -Werror -Iinclude benchmarks/timed_decoder_v8.c \
    version/v8/src/ck_sampler_v8.c tests/test_timed_decoder_v8.c -lm -o "$tmp/run"
awk 'BEGIN {for (i=0;i<257;i++) print 1}' >"$tmp/ids"
"$tmp/run" fixture 256 5 "$tmp/text" <"$tmp/ids" >"$tmp/out"
test "$(cat "$tmp/text")" = ok
test "$(cut -f1,2 "$tmp/out" | tr '\t\n' ' ')" = 'prefill 256 prefill 1 token 1 decode 1 token 2 '
for invalid in '' 3 0 -1 99999999999999999999 1x; do
    if echo "$invalid" | "$tmp/run" fixture 256 1 >/dev/null 2>&1; then exit 1; fi
done
if "$tmp/run" fixture 256 6 <"$tmp/ids" >/dev/null 2>&1; then exit 1; fi
for pair in "1 1" "2 5"; do
    set -- $pair
    echo "$1" | "$tmp/run" fixture 256 "$2" >"$tmp/out"
    test "$(wc -l <"$tmp/out")" -eq 2
    test "$(tail -1 "$tmp/out" | cut -f2)" = "$1"
done
