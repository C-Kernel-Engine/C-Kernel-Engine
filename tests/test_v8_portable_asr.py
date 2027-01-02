"""Contract checks independent of checkpoint availability."""
from pathlib import Path
import subprocess

import pytest

from version.v8.scripts import compile_worker_v8 as worker
from version.v8.scripts.bf16_targets_v8 import TARGETS, target_flags

ROOT = Path(__file__).resolve().parents[1]


def test_portable_projection():
    for backend in TARGETS:
        binding = worker.resolve_projection({"portable_projection": "gemm_nt_bf16"}, backend)
        assert binding["symbol"] == "gemm_nt_bf16_parallel_dispatch"
    with pytest.raises(ValueError):
        worker.resolve_projection({"portable_projection": "gemm_nt_bf16"}, "unknown")
    with pytest.raises(ValueError):
        worker.resolve_projection({"portable_projection": "audio_torch_cpu_randn_f32"}, next(iter(TARGETS)))
    with pytest.raises(ValueError):
        target_flags("avx2", "aarch64")
    with pytest.raises(ValueError):
        target_flags("arm64", "x86_64")


def test_padded_attention(tmp_path):
    # Two queries select opposite keys. Padding would make a dense read
    # of the second query select the wrong key. The second KV row also
    # contains poison values beyond the live dimension.
    source = tmp_path / "probe.c"
    source.write_text(r"""
#include <stddef.h>
#include <stdlib.h>
extern size_t attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace_bytes(int,int,int);
extern int attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace(
    const float*,const float*,const float*,float*,int,int,int,int,int,int,int,void*,size_t);
int main(void) {
    float q[] = {32,0,90,90, 0,32,90,90};
    float k[] = {1,0,90,90, 0,1,90,90};
    float v[] = {2,3,90,90, 7,8,90,90};
    float out[8] = {0}, expected[] = {2,3,0,0,7,8,0,0};
    size_t n = attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace_bytes(2,2,2);
    void *scratch = malloc(n);
    if (!n || !scratch) return 1;
    for (int ok=0; ok<=1; ++ok) {
        int status = attention_forward_cross_head_major_gqa_pytorch_eager_bf16_storage_workspace(
            q,k,v,out,1,1,2,2,2,4,2,scratch,n-1+ok);
        if (status != ok) return 2;
    }
    free(scratch);
    for (int i=0; i<8; ++i) if (out[i]!=expected[i]) return 3;
    return 0;
}
""")
    exe = tmp_path / "probe"
    subprocess.run(["gcc", "-O2", "-DCK_PORTABLE_BF16", "-Iinclude", "-ffunction-sections",
                    "-Wl,--gc-sections", str(source), "src/kernels/attention_kernels.c",
                    "src/kernels/gemm_kernels_bf16.c", "src/ckernel_strict.c", "src/ck_threadpool.c",
                    "-lm", "-lpthread", "-o", str(exe)], cwd=ROOT, check=True)
    subprocess.run([str(exe)], check=True)
