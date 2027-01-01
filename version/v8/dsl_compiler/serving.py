"""Lower resolved, template-pinned serving contracts to a model-local C ABI."""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
PROVIDERS = json.loads((HERE / "serving_codecs.json").read_text())


def _literal(value):
    # Use byte escapes for control characters, UTF-8 and C trigraphs.
    if not isinstance(value, str) or not value or "\0" in value or len(value.encode()) > 65536:
        raise ValueError("invalid serving literal")
    return '"' + ''.join(chr(b) if 32 <= b < 127 and b not in (34, 63, 92)
                         else f'\\{b:03o}' for b in value.encode()) + '"'


def serving_protocol(contract):
    if not contract or not contract.get("turn_prefix") or not contract.get("assistant_generation_prefix"):
        return ""
    allowed = contract.get("tool_thinking_modes")
    mode = str(contract.get("thinking_mode_default") or "").strip()
    if allowed is not None and (not isinstance(allowed, list) or mode not in allowed):
        return ""
    return str(contract.get("tool_protocol") or "")


def generate_serving_adapter(protocol, contract):
    if not protocol:
        return ""
    provider = PROVIDERS.get(protocol)
    tagged = json.loads((HERE / "tagged_json.json").read_text())
    stop = "NULL"
    if protocol == "tagged_json_v1":
        spec = contract.get("tool_grammar")
        if not isinstance(spec, dict) or spec.keys() != tagged.keys():
            raise ValueError("expected complete tagged_json_v1 tool_grammar")
        for value in spec.values():
            _literal(value)
        markers = [spec[k] for k in spec if k not in ("before", "after")]
        if any(a.startswith(b) for i, a in enumerate(markers) for j, b in enumerate(markers) if i != j):
            raise ValueError("ambiguous serving delimiters")
        tagged = spec
    if not isinstance(provider, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", provider):
        raise ValueError(f"unregistered serving provider {protocol!r}")
    before, after = tagged["before"], tagged["after"]
    if provider != "CHATML_JSON":
        entry = json.loads((HERE / "serving_spans.json").read_text())[protocol]
        if isinstance(entry, dict):
            stop = _literal(entry["stop_after"])
        else:
            before, after = entry
    # Scope the host imports to the generated codec, including shared validation.
    slots = (HERE.parents[2] / "include/ck_serving_json_v8.def").read_text().splitlines()
    names = [re.fullmatch(r"CK_JSON_FN\((json_\w+)\)", slot)[1] for slot in slots]
    imports = "\n".join(f"#define {name} (ck_json_host->{name})" for name in names)
    cleanup = "\n".join(f"#undef {name}" for name in names)
    return f"""
#ifdef CK_BUILD_SERVING_V1
#include <stdatomic.h>
#include "ck_serving_json_v8.h"
/* Multiple sessions may share a DSO. Publish one immutable host per load. */
static _Atomic(const struct CKServingJsonV1 *) ck_json_host;
static int ck_bind_json(const struct CKServingJsonV1 *host, size_t size) {{
    if (!host || size != sizeof(*host)) return 0;
#define CK_JSON_FN(name) if (!host->name) return 0;
#include "ck_serving_json_v8.def"
#undef CK_JSON_FN
    const struct CKServingJsonV1 *expected = NULL;
    return atomic_compare_exchange_strong(&ck_json_host, &expected, host) || expected == host;
}}
{imports}
#define CK_SELECTED_CODEC {provider}
static const char ck_tools_before[] = {_literal(before)};
static const char ck_tools_after[] = {_literal(after)};
static const char ck_call_open[] = {_literal(tagged['call_open'])};
static const char ck_call_close[] = {_literal(tagged['call_close'])};
static const char ck_result_open[] = {_literal(tagged['result_open'])};
static const char ck_result_close[] = {_literal(tagged['result_close'])};
#include "serving/codec.h"
{cleanup}
CK_EXPORT const CKServingV1 *ck_model_serving_v1(void) {{
    static const CKServingV1 adapter = {{
        1, sizeof(CKServingV1), {_literal(protocol)}, CK_SELECTED_CODEC == MUSE_ATEM,
        {stop}, ck_render_tools, ck_finish_tools, ck_bind_json,
        CK_SELECTED_CODEC == MUSE_ATEM ? muse_visible_text : NULL
    }};
    return &adapter;
}}
#undef CK_SELECTED_CODEC
#endif
"""
