"""Build generated v8 C and exercise the linked session without a model download."""
import shutil
import subprocess

from tests.test_v8_native_bridge_host import ROOT, _generate_tiny_decoder_runtime


def test_static_session_relocation(tmp_path):
    source = tmp_path / "generated"
    source.mkdir()
    model, weights, manifest = _generate_tiny_decoder_runtime(
        source, include_tokenizer_contract=True, thinking_mode="suppressed",
    )
    model.rename(source / "model_v8.c")
    subprocess.run(["make", "v8-static-chat", f"BUNDLE={source}"], cwd=ROOT, check=True)
    package = tmp_path / "moved package"
    package.mkdir()
    for path in (source / "ck-chat-static", weights, manifest):
        shutil.copy2(path, package)
    shutil.rmtree(source)
    binary = package / "ck-chat-static"
    headers = subprocess.check_output(["readelf", "-Wld", binary], env={"LC_ALL": "C"})
    assert b"LOAD" in headers
    assert not any(key in headers for key in (b"INTERP", b"DYNAMIC", b"NEEDED"))

    def invoke(data):
        return subprocess.run([binary], cwd=package, input=data, env={}, capture_output=True, timeout=60)

    for invalid in (b"", b"\n\n", b"\nHello", b"\nHello\nextra\n", b"\nHe\x00llo\n",
                    b"\n" + b"x" * 65536 + b"\n"):
        result = invoke(invalid)
        assert result.returncode == 2 and not result.stdout
    for _ in range(2):
        result = invoke(b"\nHello\n")
        assert result.returncode == 0, result.stderr
        # The all-zero fixture chooses the first vocabulary row on each tie.
        assert result.stdout == b"<|pad|>" * 32
    (package / manifest.name).unlink()
    result = invoke(b"\nHello\n")
    assert result.returncode != 0 and not result.stdout

def test_static_link_rejects_live_loader(tmp_path):
    # Exercise the linker policy, including when unused sections are collected.
    (tmp_path / "model_v8.c").write_text(
        '#include <dlfcn.h>\n'
        'int ck_model_init(const char *path) { return dlopen(path, RTLD_NOW) ? 0 : -1; }\n'
    )
    result = subprocess.run(["make", "v8-static-chat", f"BUNDLE={tmp_path}"],
                            cwd=ROOT, capture_output=True)
    assert result.returncode != 0
    assert b"__wrap_dlopen" in result.stderr
