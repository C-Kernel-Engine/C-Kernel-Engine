import platform
import os
import subprocess

import pytest

from benchmarks.q4_serial_profile import render
from benchmarks.runtime_ledger import host


def fixture():
    return dict(scope=dict(cpu='CPU', affinity=[2], builds=dict(cke=dict(library='a'*64))),
                decisions=[dict(shape=[64, 1024, 1024], status='panel_candidate',
                                predicted='panel', fastest='panel', repeats=3,
                                qualified=3, worst_ratio=1.02)])


def test_profile_requires_complete_qualification():
    profile = fixture()
    with pytest.raises(ValueError, match='wrong calibration'):
        render(profile, 'b'*64)
    for change in [dict(predicted='control'), dict(fastest='control'), dict(repeats=2),
                   dict(qualified=2), dict(worst_ratio=1.051), dict(status='scheduler_ineligible')]:
        profile = fixture()
        profile['decisions'][0].update(change)
        with pytest.raises(ValueError, match='no eligible'):
            render(profile, 'a'*64)
    profile = fixture()
    profile['scope']['cpu'] = 'bad"\n'
    with pytest.raises(ValueError, match='CPU brand'):
        render(profile, 'a'*64)


@pytest.mark.skipif(platform.system() != 'Linux' or platform.machine() != 'x86_64',
                    reason='profile uses Linux affinity and x86 CPUID')
def test_compiled_profile_matches_only_pinned_shape(tmp_path):
    cpus = sorted(os.sched_getaffinity(0))
    profile = fixture()
    profile['scope'].update(cpu=host()['cpu'], affinity=[cpus[0]])
    source = tmp_path/'route.c'
    binary = tmp_path/'route'
    source.write_text(render(profile, 'a'*64) + """
int main(int argc, char **argv) {
    int accepted = ck_q4_serial_profile_v1(64, 1024, 1024, 1);
    return accepted != (argc == 1) ||
        ck_q4_serial_profile_v1(32, 1024, 1024, 1) ||
        ck_q4_serial_profile_v1(64, 1088, 1024, 1) ||
        ck_q4_serial_profile_v1(64, 1024, 2048, 1) ||
        ck_q4_serial_profile_v1(64, 1024, 1024, 2);
}
""")
    subprocess.run(['cc', '-std=c11', '-O2', '-o', binary, source], check=True)
    subprocess.run(['taskset', '-c', str(cpus[0]), binary], check=True)
    if len(cpus) > 1:
        subprocess.run(['taskset', '-c', str(cpus[1]), binary, 'reject'], check=True)
        subprocess.run([binary, 'reject'], check=True)
