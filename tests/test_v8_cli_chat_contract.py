"""No model download or Python inference required for native prompt policy tests."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from version.v8.scripts.audit_native_host_v8 import ROOT, check


class CliChatTests(unittest.TestCase):
    def test_legacy_text_entry_points_warn_only_in_interactive_mode(self):
        with tempfile.TemporaryDirectory() as td:
            for name in ("ck_chat.py", "ck_chat_validated.py"):
                for flags in ([], ["--prompt", "hi"], ["--help"]):
                    with self.subTest(script=name, flags=flags):
                        run = subprocess.run(
                            [sys.executable, ROOT / "scripts" / name, "--model-dir", td, *flags],
                            input="", capture_output=True, text=True, timeout=30)
                        marker = "Python text REPL is decommissioned"
                        self.assertNotIn(marker, run.stdout)
                        self.assertEqual(run.stderr.count(marker), int(not flags), run.stderr)
                        if not flags:
                            self.assertEqual(run.returncode, 2)
                            self.assertEqual(run.stdout, "")
                            self.assertIn("ck-cli-v8 --bundle", run.stderr)

    def test_repl_preserves_only_complete_turns(self):
        with tempfile.TemporaryDirectory() as td:
            binary = Path(td) / "repl"
            subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-Iinclude",
                            "-Iversion/v8/src", "version/v8/src/ck_repl_v8.c", "-x", "c", "-",
                            "-o", binary], input=REPL_FIXTURE, text=True, check=True, cwd=ROOT)
            run = subprocess.run([binary], env={"PATH": td}, cwd=td, capture_output=True,
                                 input=REPL_INPUT, text=True, timeout=10)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("Timing enabled", run.stdout)
            self.assertIn("Conversation unchanged", run.stderr)
            self.assertIn("Conversation cleared", run.stdout)

    def test_repository(self):
        check()

    def test_ad_hoc_dispatch_and_new_listeners(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "version/v8/src"
            src.mkdir(parents=True)
            (src.parent / "kernel_maps").mkdir()
            (src.parent / "kernel_maps/KERNEL_REGISTRY.json").write_text(
                '{"kernels":[{"impl":{"function":"custom_projection","sources":["impl.c"]}}]}')
            (src.parent / "circuits").mkdir()
            (src.parent / "circuits/qwen3.json").touch()
            (src / "ck_cli_v8.c").write_text('#include "helper.h"')
            helper = src / "helper.h"
            helper.write_text('/* qwen */ int generic(void); // listen()')
            check(root)
            templates = src / "ck_http_tool_templates_v8.h"
            templates.write_text("int injected(void) { return 1; }")
            with self.assertRaisesRegex(ValueError, "Tool template data"):
                check(root)
            templates.unlink()
            for example in ('strstr(path, "qw" "en4")', 'if (strcmp(model_name, "future"))',
                            'opt->eos_ids[0] = 123;', 'detect_chat_template(path)'):
                helper.write_text(example)
                with self.subTest(example=example), self.assertRaisesRegex(ValueError, "helper.h"):
                    check(root)
            for code in ("void *f = &custom_projection;", "return custom_projection(x);",
                         "float y = cosf /* moved */ (x);", "png_image_begin_read_from_memory(&p,b,n);",
                         "for (int i=0;i<n;i++) samples[i] = input[i] / 32768.0f;"):
                helper.write_text(code)
                with self.subTest(code=code), self.assertRaisesRegex(ValueError, "helper.h"):
                    check(root)
            helper.unlink()
            (root / "include").mkdir()
            (root / "include/private.h").write_text('if (strcmp(model_id, "future")) return 1;')
            (src / "ck_cli_v8.c").write_text('#include <private.h>')
            with self.assertRaisesRegex(ValueError, "private.h"):
                check(root)
            (src / "ck_cli_v8.c").write_text("")

            new_host = src / "another_name.c"
            new_host.write_text('if (strcmp(model, "future")) return 1;')
            with self.assertRaisesRegex(ValueError, "another_name.c"):
                check(root)
            new_host.unlink()
            for example in ('MHD_start_daemon(0)', 'listen /* new */ (fd, 10)', 'zmq_bind(s, address)'):
                (root / "unrelated.cpp").write_text(example)
                with self.subTest(example=example), self.assertRaisesRegex(ValueError, "unregistered"):
                    check(root)
            (root / "unrelated.cpp").write_text('#include /* private */ "../src/ck_session_internal_v8.h"')
            with self.assertRaisesRegex(ValueError, "private session layout"):
                check(root)
            (root / "unrelated.cpp").unlink()
            (src / "ck_http_v8.c").write_text('MHD_start_daemon(0); MHD_start_daemon(1);')
            with self.assertRaisesRegex(ValueError, "unregistered"):
                check(root)

    def test_memory_rejects_prompt_file_before_model_load(self):
        cli = ROOT / "build/ck-cli-v8"
        if not cli.is_file():
            subprocess.run(["make", "ck-cli-v8"], cwd=ROOT, check=True)
        for flags in (["--memory", "--prompt-file", "prompt.txt"],
                      ["--prompt-file", "prompt.txt", "--memory"]):
            result = subprocess.run([cli, "--lib", "missing.so", "--weights", "unused", *flags],
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("--memory requires an interactive text chat template", result.stderr)

    def test_missing_descriptor_fails_before_initialization(self):
        if not (ROOT / "build/ck-cli-v8").is_file():
            subprocess.run(["make", "ck-cli-v8"], cwd=ROOT, check=True)
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / "libmodel.so"
            weights = lib.with_name("weights.bump")
            weights.touch()
            for partial in ("", "unsigned ck_model_get_abi_version(void){return 8;}"):
                code = """#include <stdlib.h>
int ck_model_init(const char *path) { abort(); }
void ck_model_forward(void) {}
void ck_model_decode(void) {}
void ck_model_embed_tokens(void) {}
""" + partial
                subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", lib],
                               text=True, input=code, check=True)
                for flags in ([], ["--no-chat-template"], ["--require-generated-abi"]):
                    result = subprocess.run([ROOT / "build/ck-cli-v8", "--lib", lib, "--weights",
                                             weights, "--prompt", "test", *flags],
                                            capture_output=True, text=True, timeout=10)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn("Recompile the model", result.stderr)

    def test_state_module_links_without_cli_or_transport(self):
        # No model, loader, HTTP library or CLI translation unit in this link.
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "session-state"
            subprocess.run(["cc", "-std=c11", "-pthread", "-Wall", "-Wextra", "-Werror",
                            "-Iinclude", "-Iversion/v8/src", "version/v8/src/ck_session_state_v8.c",
                            "-x", "c", "-", "-o", binary], cwd=ROOT, input=STATE_FIXTURE,
                           text=True, check=True)
            subprocess.run([binary], check=True, timeout=10)

    def test_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "cli-policy"
            subprocess.run(["cc", "-std=c11", "-ffunction-sections", "-fdata-sections",
                            "-Wl,--gc-sections", "-Iinclude", "-Iversion/v8/src", "-x", "c", "-",
                            "-o", binary, "-lm"], cwd=ROOT, input=FIXTURE, text=True, check=True)
            subprocess.run([binary], check=True)


FIXTURE = r"""
#define CK_CLI_V8_NO_MAIN
#include "ck_cli_v8.c"
#include <assert.h>

static int32_t probe(const char *text) { (void)text; return 9; }
static int formatter(const char *s, const char *u, char *o, int n) { return 0; }
static int absent(void) { return 0; }
static int eos(void) { return 5; }
static int is_stop(int32_t id) { return id == 42; }

int main(void) {
    char buf[128] = {0};
    size_t len = 0;
    output_token(buf, &len, "im_end");
    output_token(buf, &len, "<|im_end|>");
    assert(!strcmp(buf, "im_end<|im_end|>"));
    ModelAPI api = { .lookup_token = probe, .get_eos_token_id = eos };
    CLIOptions opt = {0};
    api.format_chat = formatter;
    assert(!has_generated_chat(&api));
    api.descriptor.capabilities = CK_MODEL_CAP_CHAT_FORMAT;
    assert(has_generated_chat(&api));
    api.has_chat_template = absent;
    assert(!has_generated_chat(&api));
    configure_cli_stops(&api, &opt, 200000);
    assert(opt.eos_count == 1 && is_eos_token(&api, &opt, 5));
    assert(!is_eos_token(&api, &opt, 9) && !is_eos_token(&api, &opt, 151643));
    api.is_stop_token = is_stop;
    assert(is_eos_token(&api, &opt, 42) && !is_eos_token(&api, &opt, 5));
    assert(parse_eos_ids("7", &opt));
    configure_cli_stops(&api, &opt, 200000);
    assert(!is_eos_token(&api, &opt, 42) && is_eos_token(&api, &opt, 7));
    opt.ignore_eos = true;
    assert(!is_eos_token(&api, &opt, 7));
    return 0;
}
"""


STATE_FIXTURE = r"""
#include "ck_session_internal_v8.h"
#include <assert.h>

int main(void) {
    CKSessionV8 session = {0};
    size_t bytes = 1, alignment = 0;
    assert(pthread_mutex_init(&session.generation_lock, NULL) == 0);
    session.api.descriptor.capabilities = CK_MODEL_CAP_SEQUENCE_CHECKPOINT |
        CK_MODEL_CAP_SEQUENCE_STATE_SWITCH | CK_MODEL_CAP_BATCH_DECODE_TWO_ROWS;
    /* A capability bit alone cannot authorize a missing generated callback. */
    assert(ck_session_v8_batch2_enable(&session, 4096, &bytes) == CK_SESSION_V8_ERROR_CAPABILITY);
    assert(bytes == 0 && !session.batch_enabled);
    assert(ck_session_v8_checkpoint_requirements(&session, &bytes, &alignment) ==
           CK_SESSION_V8_ERROR_CAPABILITY);
    session.extra_states = 1;
    assert(ck_session_v8_batch2_enable(&session, 4096, &bytes) == CK_SESSION_V8_ERROR_BUSY);
    session.extra_states = 0;
    session.batch_enabled = 1;
    assert(ck_session_v8_checkpoint_requirements(&session, &bytes, &alignment) ==
           CK_SESSION_V8_ERROR_BUSY);
    assert(pthread_mutex_trylock(&session.generation_lock) == 0);
    assert(pthread_mutex_unlock(&session.generation_lock) == 0);
    assert(pthread_mutex_destroy(&session.generation_lock) == 0);
    return 0;
}
"""

REPL_INPUT = "/stats\nfirst\nline\n/send\ncancel\n/\nnext\n/\n/reset\nfresh\n/\nQUIT\nignored\n/\n"
REPL_FIXTURE = r"""
#include "ck_repl_v8.h"
#include <assert.h>
#include <string.h>

static int generate(void *opaque, const CKReplV8 *options, const char *const *turns,
                    int n, ck_session_token_callback_v8 capture, void *data) {
    int call = (*(int *)opaque)++;
    assert(options->timing && capture && data);
    if (call == 0 || call == 3) {
        assert(n == 1 && !strcmp(turns[0], call ? "fresh" : "first\nline"));
    } else {
        assert(n == 3 && !strcmp(turns[0], "first\nline"));
        assert(!strcmp(turns[1], "résumé"));
        assert(!strcmp(turns[2], call == 1 ? "cancel" : "next"));
    }
    assert(capture(data, 1, "r\xc3", 2, 0) == 0);
    if (call == 1) return 1;
    assert(capture(data, 2, "\xa9sum\xc3\xa9", 6, 1) == 0);
    return 0;
}
int main(void) {
    volatile sig_atomic_t done = 0;
    int calls = 0;
    CKReplV8 options = {.memory=true, .multiline_input=true, .exit_requested=&done,
                        .generate=generate};
    assert(ck_repl_run_v8(options, &calls) == 0);
    assert(done && calls == 4);
    return 0;
}
"""
