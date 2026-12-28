#!/bin/sh
# Run from the checkout root with a compiler targeting the execution host.
set -eu
make build/libckernel_tokenizer.so
"${CC:-cc}" -O3 -std=c11 -Wall -Wextra -Werror -fPIC -shared -Wl,-z,defs \
    benchmarks/lingsante/session.c -o build/ling-session.so
