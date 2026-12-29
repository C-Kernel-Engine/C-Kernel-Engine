from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/'version/v8/src'
sys.path.insert(0, str(ROOT/'version/v8/scripts'))
from codegen_prefill_v8 import emit_prefill_weight_prepare_function


def execute(tmp_path, source):
    c = tmp_path/'test.c'
    c.write_text(source)
    subprocess.run(['cc','-std=gnu11','-O2','-ffunction-sections','-Wl,--gc-sections',
                    '-I'+str(SRC),'-I'+str(ROOT/'include'),str(c),'-o',str(tmp_path/'check')],check=True)
    subprocess.run([str(tmp_path/'check')], cwd=tmp_path, check=True)


def test_nested_limits(tmp_path):
    root = tmp_path/'cg'
    leaf = root/'parent'/'worker'
    leaf.mkdir(parents=True)
    for d, limit, used in ((root,'max',1000),(leaf.parent,800,730),(leaf,500,200)):
        (d/'memory.max').write_text(str(limit)+'\n')
        (d/'memory.current').write_text(str(used)+'\n')
    execute(tmp_path, r'''
#include "ckernel_model_load_v8.c"
#include <assert.h>
int main(void) {
    int found;
    assert(ck_v2_headroom("cg","/parent/worker",&found)==70 && found);
    assert(ck_v2_headroom("cg","/",&found)==UINT64_MAX && found);
    FILE *f=fopen("cg/parent/worker/memory.current","w");
    fputs("510", f); fclose(f);
    assert(ck_v2_headroom("cg","/parent/worker",&found)==0);
    unlink("cg/parent/worker/memory.current");
    assert(ck_v2_headroom("cg","/parent/worker",&found)==0);
}
''')


def test_generated_map_and_x16_share_headroom(tmp_path):
    def op(name):
        return dict(function='gemm_nt_q4_k_q8_k',args=[
            dict(name='B',expr=name),dict(name='N',expr='9'),dict(name='K',expr='256')],
            call_abi=dict(weight_preparation=dict(function='ck_q4k_prepare_vnni_x8_weight',
                arguments=dict(B='B',N='N',K='K'), prepared_bytes='(N / 8) * (K / 256) * 1192',
                max_total_bytes=2384)))
    generated = emit_prefill_weight_prepare_function([op('a'),op('a'),op('b')])
    execute(tmp_path, '''
#include "ckernel_model_load_v8.h"
#include <assert.h>
typedef int CKModel;
static int a,b,x8,x16,fail;
static size_t budget;
size_t ck_model_preparation_budget(size_t cap,size_t reserve) {
    return cap && cap<budget ? cap : budget;
}
static int ck_q4k_prepare_vnni_x8_weight(int w,int n,int k){++x8;return !fail;}
static int ck_q4k_prepare_vnni_x16_weight(int w,int n,int k){++x16;return 1;}
''' + generated + '''
int main(void) {
    CKModel m;
    assert(ck_model_q4_panel_bytes(9,256,1,8,1)==2384);
    assert(ck_model_q4_panel_bytes(9,256,2,8,2)==7152);
    assert(ck_model_q4_panel_bytes(9,257,1,8,1)==0);
    assert(ck_model_q4_panel_bytes(INT32_MAX,256,2,8,2)==0);
    budget=2383; ck_prepare_prefill_weights(&m); assert(x8==0 && x16==0);
    budget=2384; ck_prepare_prefill_weights(&m); assert(x8==1 && x16==0);
    budget=4768; ck_prepare_prefill_weights(&m); assert(x8==2 && x16==1);
    fail=1; ck_prepare_prefill_weights(&m); assert(x8==4 && x16==3);
}
''')
