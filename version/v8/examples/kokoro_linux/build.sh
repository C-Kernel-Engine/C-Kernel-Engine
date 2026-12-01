#!/bin/sh
set -eu
cd "$(dirname "$0")"
cc -std=c11 -O2 -Wall -Wextra -Werror -fPIC -shared readback.c -o libreadback.so
cc -std=c11 -O2 -Wall -Wextra -Werror say.c -L. -lreadback '-Wl,-rpath,$ORIGIN' -o say
