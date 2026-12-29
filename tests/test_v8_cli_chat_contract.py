"""No model download or Python inference required for native prompt policy tests."""
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

from version.v8.scripts import generate_legacy_cli_chat_v8 as gen


def check_shared_code(source):
    # Preserve quoted literals including URLs. Ignore prose in comments.
    source = re.sub(r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|//[^\n]*|/\*.*?\*/',
                    lambda m: m[1] or " ", source.replace("\\\n", ""), flags=re.S)
    source = re.sub(r'"\s*"', '', source)
    stems = {re.split("[0-9_]", p.stem)[0] for p in (gen.ROOT / "circuits").glob("*.json")}
    names = "|".join(sorted(stems - {"audio", "text", "vision", "decision"}))
    found = re.search(r"(?<![a-z])(?:" + names + r")(?![a-z])"
                      r"|\beos_ids\s*\[[^]]+\]\s*=\s*[0-9]|<\|im_start\|>|<start_of_turn>", source, re.I)
    if found:
        raise ValueError(f"Move {found[0]} out of shared CLI code into a generated contract")


class CliChatTests(unittest.TestCase):
    def test_generated_data_and_dispatch(self):
        doc = json.loads((gen.ROOT / "contracts/legacy_cli_chat.json").read_text())
        self.assertEqual(gen.HEADER.read_bytes(), gen.generate(doc).encode())
        for name in ("ck_cli_v8.c", "ck_legacy_chat_v8.h"):
            check_shared_code((gen.ROOT / "src" / name).read_text())
        check_shared_code('/* whisper */ int generic(void); // qwen')
        for example in ('if (!strcmp(path, "whis" "per"))', 'strstr(path, "qwen4")', 'case CHAT_TEMPLATE_LLAMA:', 'opt->eos_ids[0] = 123;'):
            with self.assertRaises(ValueError):
                check_shared_code(example)
        doc["profiles"].reverse()
        with self.assertRaisesRegex(ValueError, "shadowed"):
            gen.generate(doc)

    def test_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "cli-policy"
            subprocess.run(["cc", "-std=c11", "-ffunction-sections", "-fdata-sections",
                            "-Wl,--gc-sections", "-Iinclude", "-Iversion/v8/src", "-x", "c", "-",
                            "-o", binary, "-lm"], cwd=gen.ROOT.parents[1], input=FIXTURE, text=True, check=True)
            subprocess.run([binary], check=True)


FIXTURE = r"""
#define CK_CLI_V8_NO_MAIN
#include "ck_cli_v8.c"
#include <assert.h>

static void check(const char *path, const char *system, const char *expected) {
    const LegacyChat *t = legacy_chat_select(path);
    char *rendered = legacy_chat_render(t, system, "Hi");
    assert(rendered && !strcmp(rendered, expected));
    free(rendered);
    for (size_t split = 0; split < strlen(t->stop); ++split) {
        LegacyStop state = {0};
        char out[256] = {0};
        size_t n = 0;
        snprintf(state.text, sizeof state.text, "literal im_end %.*s", (int)split, t->stop);
        assert(!legacy_chat_filter(&state, t->stop, output_append, out, &n));
        assert(state.length == split);
        strcpy(state.text + state.length, t->stop + split);
        assert(legacy_chat_filter(&state, t->stop, output_append, out, &n));
        assert(!state.length && !strcmp(out, "literal im_end "));
    }
}
static int32_t probe(const char *text) { (void)text; return 9; }
static int eos(void) { return 5; }
static int is_stop(int32_t id) { return id == 42; }

int main(void) {
    check("QWEN3", "S", "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
    check("Gemma-4", "S", "<|turn>system\nS<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n");
    check("gemma", "S", "<start_of_turn>user\nS\n\nHi<end_of_turn>\n<start_of_turn>model\n");
    check("mistral", NULL, "[INST] Hi [/INST]");
    check("llama", "S", "[INST] <<SYS>>\nS\n<</SYS>>\n\nHi [/INST] ");
    check(NULL, NULL, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n");
    char path[4096];
    memset(path, 'x', sizeof path);
    strcpy(path + 4000, "gemma_4");
    assert(!strcmp(legacy_chat_select(path)->name, "gemma4"));
    ModelAPI api = { .has_descriptor = true, .lookup_token = probe, .get_eos_token_id = eos };
    CLIOptions opt = {0};
    configure_cli_stops(&api, &opt, true, 200000);
    assert(opt.eos_count == 1 && is_eos_token(&api, &opt, 5));
    assert(!is_eos_token(&api, &opt, 9) && !is_eos_token(&api, &opt, 151643));
    api.is_stop_token = is_stop;
    assert(is_eos_token(&api, &opt, 42) && !is_eos_token(&api, &opt, 5));
    assert(parse_eos_ids("7", &opt));
    configure_cli_stops(&api, &opt, true, 200000);
    assert(!is_eos_token(&api, &opt, 42) && is_eos_token(&api, &opt, 7));
    opt.ignore_eos = true;
    assert(!is_eos_token(&api, &opt, 7));
    return 0;
}
"""
