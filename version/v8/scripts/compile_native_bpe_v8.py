"""Compile a pinned tokenizer and optional fixed-question text adapter into CKE."""
import hashlib
import json
from pathlib import Path
import subprocess

from version.v8.scripts.true_bpe_v8 import NEMOTRON_TOKENIZER_SHA256

ROOT = Path(__file__).resolve().parents[3]


def literal(value):
    # Octal escaping also prevents trigraphs and C source injection.
    return '"' + ''.join(f'\\{b:03o}' for b in value) + '"'


def compile_text(tokenizer, output, *, plan=None, static=False):
    data = tokenizer.read_bytes()
    if hashlib.sha256(data).hexdigest() != NEMOTRON_TOKENIZER_SHA256:
        raise ValueError("unverified tokenizer")
    model = json.loads(data)
    vocab = model["model"]["vocab"]
    strings, offsets = bytearray(), []
    for i, (name, token) in enumerate(sorted(vocab.items(), key=lambda x: x[1])):
        if i != token:
            raise ValueError("non-contiguous token IDs")
        offsets.append(len(strings))
        strings.extend(name.encode() + b'\0')
    output.mkdir(parents=True, exist_ok=True)
    header = output / 'text_data.h'
    with header.open('w') as f:
        def array(name, values):
            print(f'static const int32_t {name}[] = {{', file=f)
            for i in range(0, len(values), 24):
                print(','.join(map(str, values[i:i+24])) + ',', file=f)
            print('};', file=f)

        print('static const char strings[] =', file=f)
        for pos in range(0, len(strings), 512):
            print(literal(strings[pos:pos+512]), file=f)
        print(';', file=f)
        array('offsets', offsets)
        array('merges', [vocab[s] for a, b in model['model']['merges'] for s in (a, b, a+b)])
        array('added', [t['id'] for t in model['added_tokens']])
        array("reserved", [t["id"] for t in model["added_tokens"] if t["special"]])
        if plan:
            prefix, suffixes, manifest = plan
            print('#define DECISION 1', file=f)
            print('static const char prefix[] = ' + literal(prefix.encode()) + ';', file=f)
            array('suffix', [t for row in suffixes for t in row])
            array('lengths', list(map(len, suffixes)))
            for key in ('identity', 'library_sha256', 'arena_sha256'):
                print(f'static const char {key}[] = ' + literal(manifest[key].encode()) + ';', file=f)
            for key in ('arena_bytes', 'rows', 'questions', 'vocab'):
                print(f'#define PLAN_{key} {int(manifest[key])}ULL', file=f)
            print(f'#define PLAN_labels {len(manifest["labels"])}', file=f)
            for key in ('token_rows', 'positions', 'full_ranges', 'answer_rows', 'scores'):
                print(f'#define AT_{key} {int(manifest["offsets"][key])}ULL', file=f)
    cc = ['cc', '-O2', '-fPIC', '-I', str(ROOT/'include'), '-I', str(output.resolve())]
    src = ROOT / 'version/v8/src'
    files = [ROOT/'src/tokenizer'/f'{s}.c' for s in ('true_bpe', 'hash_table', 'murmurhash3', 'memory_pool')]
    subprocess.run(cc + ['-c', src/'ck_text_input_v8.c', '-o', output/'text.o'], check=True)
    objects = [output/'text.o', *files]
    if plan:
        lib = output/'text.so'
        subprocess.run(cc + ['-shared', '-Wl,-Bsymbolic', *objects, '-o', lib], check=True)
        manifest['text_sha256'] = hashlib.sha256(lib.read_bytes()).hexdigest()
    subprocess.run(cc + [src/'ck_text_main_v8.c', *objects, '-ldl', '-lm', '-o', output/'ck-text'], check=True)
    if static:
        extra = []
        if plan:
            record = json.loads((output/'build-identity.json').read_text())
            obj = output/'generated.o'
            if (record.get("embedded_runtime_build_identity") != "VERIFIED" or
                    record.get("build_identity_sha256") != manifest["identity"] or
                    record.get("object_sha256") != hashlib.sha256(obj.read_bytes()).hexdigest()):
                raise ValueError("unverified model object")
            extra = [obj]
        from version.v8.scripts.certify_independent_deployment_v8 import STATIC_LINK_FLAGS, check_static
        binary = output/'ck-text-static'
        subprocess.run(cc + [*STATIC_LINK_FLAGS, '-DCK_STATIC_MODEL',
                             src/'ck_text_main_v8.c', *objects, *extra, '-pthread', '-lm',
                             '-o', binary], check=True)
        check_static(binary)
    (output/'text.o').unlink()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tokenizer', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument("--static", action="store_true")
    args = parser.parse_args()
    compile_text(args.tokenizer, args.output, static=args.static)
