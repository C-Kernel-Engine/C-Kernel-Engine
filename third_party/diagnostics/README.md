# Runtime diagnostics

Keep upstream gitlinks in `third_party/oracles/<runtime>`. Put CKE-owned
helpers in `third_party/diagnostics/<runtime>` so updates leave sources clean.

Run `make check-oracle ORACLE=pytorch` after initializing its submodule.
The same check accepts vllm, sglang, ktransformers and llama.cpp once pinned.
It checks HEAD and tracked changes, then tests top-level `*.patch` files
in lexical order in a disposable clone. With no patches it checks the pin only.
Use `make stage-oracle ORACLE=llama.cpp` to keep a patched copy under build/
with revision and patch hashes. Staging fails if there are no active patches.
Use only trusted patches and remove old diagnostic builds when finished.

Only [llama.cpp](llama.cpp/README.md) currently has an instrumented build
and a trace replay. Runtime identity checks alone cannot prove hook execution.
The historical llama.cpp debug diff in archive/ no longer applies. The CKE
AVX-512 diff in cke/ is historical and malformed. Neither is an active hook.
