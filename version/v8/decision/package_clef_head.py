"""Offline packaging of a bounded generated Clef head; no reference arithmetic.

CLI imports safetensors/numpy for weight and feature preparation.
The deployed worker requires neither. Inputs are supplied backbone features.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

# Existing authoring modules are also executable scripts with sibling imports.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from version.v8.decision.build_clef_flash_complete_head_circuit import build_circuit
from version.v8.scripts.compile_checked_bundle_v8 import compile_native_graph

ROOT=Path(__file__).resolve().parents[3]
INPUTS=('hidden','input_ids','question_spans','option_spans','global_span','option_counts','question_type_ids')

def sha(raw):return hashlib.sha256(raw).hexdigest()
def canonical(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def effective_weights(graph, raw):
    """Split packed QKV and convert effective weights to FP32; no inference arithmetic."""
    result=dict(raw)
    for i in range(4):
        for attention in ('self_attn','multihead_attn'):
            stem=f'layers.{i}.{attention}'
            w=raw[stem+'.in_proj_weight']; b=raw[stem+'.in_proj_bias']; width=w.shape[1]
            for j,axis in enumerate(('q','k','v')):
                result[f'{stem}.{axis}_proj.weight']=w[j*width:(j+1)*width].copy()
                result[f'{stem}.{axis}_proj.bias']=b[j*width:(j+1)*width].copy()
    for i in range(2):
        stem=f'evidence_layers.{i}.attention'
        if stem+'.in_proj_weight' in raw:
            w=raw[stem+'.in_proj_weight']; b=raw[stem+'.in_proj_bias']; width=w.shape[1]
            for j,axis in enumerate(('q','k','v')):
                result[f'{stem}.{axis}_proj.weight']=w[j*width:(j+1)*width].copy()
                result[f'{stem}.{axis}_proj.bias']=b[j*width:(j+1)*width].copy()
    needed={v for block in graph['block_types'].values()
            for op in block.get('header',[])+block.get('body',{}).get('ops',[])+block.get('footer',[])
            for v in op.get('weight_refs',{}).values()}
    return {k:np.ascontiguousarray(result[k],dtype='f4') for k in sorted(needed)}


def build_package(folder,raw,artifacts,model,*,heads,provenance):
    """Compile once, serialize weight spans and registered supplied-feature inputs.

    artifacts: [{id, inputs: numpy arrays, question_index, candidate_ids}].
    Parity is never inferred here; the HTTP evidence remains NOT_TESTED.
    """
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    first=artifacts[0]['inputs'];tokens,channels=first['hidden'].shape
    graph=build_circuit(tokens=tokens,questions=len(first['question_spans']),options=len(first['option_spans']),channels=channels,width=raw['question_projection.weight'].shape[0],heads=heads,feedforward=raw['layers.0.linear1.weight'].shape[0],vocabulary=len(raw['output_embedding.weight']))
    weights=effective_weights(graph,raw);entries=[];payload=bytearray()
    for name,value in sorted(weights.items()):
        payload.extend(b'\0'*((-len(payload))&63));offset=len(payload)
        data=np.ascontiguousarray(value,dtype='<f4').tobytes();payload.extend(data)
        entries.append(dict(name=name,dtype='fp32',shape=list(value.shape),file_offset=offset,size=len(data),sha256=sha(data)))
    (folder/'weights.bin').write_bytes(payload)
    integer_names=set(INPUTS)-{'hidden'}|{'option_row_indices','option_question_indices'}
    source=dict(config=dict(model=graph['name'],arch=graph['name'],num_layers=1,embed_dim=channels,num_heads=1,num_kv_heads=1,head_dim=channels,intermediate_size=channels,context_length=tokens,max_seq_len=tokens,vocab_size=len(raw['output_embedding.weight']),epsilon=1e-5,activation_buffer_dtypes={n:'i32' for n in integer_names}),entries=entries,quant_summary={},template=graph)
    (folder/'circuit.json').write_bytes(canonical(graph))
    layout,calls,library,loaded,execute=compile_native_graph(folder,source,graph)
    if calls['errors']:raise ValueError('compiler rejected package')
    planned={e['name']:e for e in layout['memory']['weights']['entries']}
    weight_spans=[dict(name=e['name'],arena_offset=planned[e['name']]['abs_offset'],file_offset=e['file_offset'],size=e['size']) for e in entries]
    acts={e['name']:e for e in layout['memory']['activations']['buffers']}
    inputs={n:dict(offset=acts[n]['abs_offset'],shape=graph['activation_buffers'][n]['shape'],dtype='fp32' if n=='hidden' else 'i32') for n in INPUTS}
    records=[]
    for i,artifact in enumerate(artifacts):
        data=bytearray();spans=[]
        if set(artifact['inputs'])!=set(INPUTS):raise ValueError('input names mismatch')
        for name,spec in inputs.items():
            array=artifact['inputs'][name]
            if list(array.shape)!=spec['shape'] or array.dtype!=np.dtype('f4' if name=='hidden' else 'i4'):raise ValueError('input shape/dtype mismatch')
            encoded=np.ascontiguousarray(array,dtype='<f4' if name=='hidden' else '<i4').tobytes()
            spans.append(dict(name=name,file_offset=len(data),size=len(encoded)));data.extend(encoded)
        filename=f'features-{i}.bin';(folder/filename).write_bytes(data)
        record=dict(id=artifact['id'],file=filename,sha256=sha(data),spans=spans,question_index=artifact['question_index'],candidate_ids=artifact['candidate_ids'])
        record['input_sha256']=sha(canonical(record));records.append(record)
    files={key:dict(file=filename,sha256=sha((folder/filename).read_bytes())) for key,filename in [('library','generated.so'),('layout','layout.json'),('ir','call.json'),('circuit','circuit.json'),('weights','weights.bin'),('build_identity','build-identity.json'),('generated_source','generated.c')]}
    manifest=dict(schema='cke.decision.head-package.v1',model=model,cke_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),tokenizer_revision=None,provenance=provenance,files=files,function=graph['native_entry']['function'],arena_bytes=layout['memory']['arena']['total_size'],weight_spans=weight_spans,inputs=inputs,output=dict(offset=acts['option_logits']['abs_offset'],count=len(first['option_spans'])),vocabulary=len(raw['output_embedding.weight']),artifacts=records)
    encoded=canonical(manifest);(folder/'package.json').write_bytes(encoded)
    return sha(encoded)


def compact_output_rows(checkpoint, token_ids):
    """Return FP32 rows and int32 local IDs for a shared collection of records.

    Supply all records' original token IDs together to keep one stable vocabulary.
    The input shape is preserved in the local IDs. Hidden states still come from
    the backbone using original token IDs.
    """
    ids = np.asarray(token_ids)
    if ids.dtype.kind not in "iu" or not ids.size:
        raise ValueError("expected nonempty integer token IDs")
    root = Path(checkpoint)
    fixture = ROOT / "tests/fixtures/decision/clef2"
    pin = json.loads((fixture / "identity.json").read_text())
    index = (root / "model.safetensors.index.json").read_bytes()
    if hashlib.sha256(index).hexdigest() != pin["backbone_index_sha256"]:
        raise ValueError("Clef 2 checkpoint index mismatch")
    shard = json.loads(index)["weight_map"]["lm_head.weight"]
    with (root / shard).open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= 1024 * 1024:
            raise ValueError("invalid output shard header length")
        header = stream.read(length)
        if hashlib.sha256(header).hexdigest() != pin["output_shard_header_sha256"]:
            raise ValueError("Clef 2 output shard header mismatch")
        table = json.loads(header)["lm_head.weight"]
        vocab, width = table["shape"]
        if ids.min() < 0 or ids.max() >= vocab:
            raise ValueError("token ID outside output vocabulary")
        unique, local = np.unique(ids, return_inverse=True)
        if len(unique) > 65536:
            raise ValueError("compact vocabulary exceeds head limit")
        start = 8 + length + table["data_offsets"][0]
        rows = np.empty((len(unique), width), dtype=np.float32)
        for i, token in enumerate(unique):
            stream.seek(start + int(token) * width * 2)
            raw = stream.read(width * 2)
            if len(raw) != width * 2:
                raise ValueError("truncated output embedding")
            rows[i] = (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
            if not np.isfinite(rows[i]).all():
                raise ValueError("nonfinite output embedding")
    return rows, local.reshape(ids.shape).astype(np.int32)


def load_clef2_head(payload, embedding, revision):
    """Decode only the pinned BF16 head. No publisher Python executes here."""
    from version.v8.decision.training_package import weight_shapes

    fixture = ROOT / "tests/fixtures/decision/clef2"
    identity = json.loads((fixture / "identity.json").read_text())
    if revision != identity["revision"] or sha(payload) != identity["joint_head_weights_sha256"]:
        raise ValueError("Clef 2 head or revision mismatch")
    config = json.loads((fixture / "joint_head_config.json").read_text())
    if (embedding.ndim != 2 or embedding.shape[1] != config["hidden_size"]
            or not 1 <= len(embedding) <= 65536 or embedding.dtype != np.float32
            or not np.isfinite(embedding).all()):
        raise ValueError("expected compact finite FP32 output embedding rows")
    geometry = dict(channels=config["hidden_size"], width=config["width"],
                    heads=config["heads"], feedforward=config["feedforward"],
                    vocabulary=len(embedding))
    shapes = weight_shapes(geometry)
    raw = {"output_embedding.weight": embedding}
    from safetensors import deserialize
    for name, tensor in deserialize(payload):
        if (name in raw or name not in shapes or tensor["dtype"] != "BF16"
                or tuple(tensor["shape"]) != shapes[name]):
            raise ValueError("unexpected Clef 2 tensor: " + name)
        bits = np.frombuffer(tensor["data"], dtype="<u2").astype(np.uint32)
        raw[name] = (bits << 16).view(np.float32).reshape(shapes[name])
    if set(raw) != set(shapes):
        raise ValueError("incomplete Clef 2 head")
    return raw, geometry


def prepare_clef2_training(output, raw, geometry, dataset, revision):
    """Bind supplied feature records to the released head and validate before publishing."""
    import shutil
    import tempfile
    from version.v8.decision.training_package import load_package, sha as file_sha
    from version.v8.decision.training_limits import MAX_DATA_BYTES, MAX_MANIFEST_BYTES, MAX_RECORDS

    if output.exists() or dataset.stat().st_size > MAX_MANIFEST_BYTES:
        raise ValueError("expected a new output directory and bounded dataset manifest")
    doc = json.loads(dataset.read_text())
    if set(doc) != {"geometry", "records", "backbone_id", "backbone_revision", "tokenizer_revision"}:
        raise ValueError("unexpected Clef 2 dataset fields")
    if set(doc["geometry"]) != {"tokens", "questions", "options"} or not 2 <= len(doc["records"]) <= MAX_RECORDS:
        raise ValueError("invalid Clef 2 dataset geometry or record count")
    model = dict(id="clef-2-head", revision=revision, feature_provenance="supplied",
                 backbone_id=doc["backbone_id"], backbone_revision=doc["backbone_revision"],
                 tokenizer_revision=doc["tokenizer_revision"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        total = 0
        for i, record in enumerate(doc["records"]):
            asset = record["asset"]
            name = asset["file"]
            source = dataset.parent / name
            if (Path(name).name != name or not name.endswith(".npz")
                    or source.is_symlink() or not source.is_file()):
                raise ValueError("expected local feature archive")
            total += source.stat().st_size
            if total > MAX_DATA_BYTES:
                raise ValueError("feature archives exceed dataset budget")
            asset["file"] = f"record-{i}.npz"
            shutil.copyfile(source, stage / asset["file"])
        weights = stage / "weights.npz"
        np.savez(weights, **raw)
        package = dict(schema="cke.clef.training-package.v1", model=model,
                       geometry={**geometry, **doc["geometry"]}, records=doc["records"],
                       weights=dict(file=weights.name, sha256=file_sha(weights)))
        manifest = stage / "package.json"
        manifest.write_bytes(canonical(package))
        digest = file_sha(manifest)
        load_package(manifest, digest)
        stage.rename(output)
    return digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--head',type=Path,required=True);p.add_argument('--head-sha256',required=True)
    p.add_argument('--embedding',type=Path,required=True);p.add_argument('--embedding-sha256',required=True)
    p.add_argument('--clef2', action='store_true', help='Require pinned Clef 2 BF16 tensors and compact FP32 embedding rows')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--training-data', type=Path, help='Prepare a Clef 2 training package from supplied labelled features')
    mode.add_argument('--registrations',type=Path,help='Local JSON list: id, npz, question_index, candidate_ids')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--revision',required=True);p.add_argument('--heads',type=int,default=16)
    args=p.parse_args()
    from safetensors.numpy import load_file
    if sha(args.head.read_bytes())!=args.head_sha256 or sha(args.embedding.read_bytes())!=args.embedding_sha256:raise ValueError('weight identity mismatch')
    embedding = np.load(args.embedding, allow_pickle=False)
    if args.training_data and not args.clef2:
        p.error("--training-data requires --clef2")
    if args.clef2:
        raw, geometry = load_clef2_head(args.head.read_bytes(), embedding, args.revision)
        if args.heads != geometry["heads"]:
            p.error("Clef 2 requires 16 attention heads")
        if args.training_data:
            digest = prepare_clef2_training(args.output, raw, geometry, args.training_data, args.revision)
            print(json.dumps(dict(package_sha256=digest, implementation_stage="supplied_feature_training")))
            return
    else:
        raw = load_file(str(args.head))
        raw["output_embedding.weight"] = embedding
    artifacts=[]
    for item in json.loads(args.registrations.read_text()):
        with np.load(item['npz'],allow_pickle=False) as data:inputs={n:data[n].copy() for n in INPUTS}
        artifacts.append(dict(id=item['id'],inputs=inputs,question_index=item['question_index'],candidate_ids=item['candidate_ids']))
    digest=build_package(args.output,raw,artifacts,dict(id='clef-2-head' if args.clef2 else 'clef-flash-head',revision=args.revision),heads=args.heads,provenance=dict(head_weights_sha256=args.head_sha256,embedding_file_sha256=args.embedding_sha256,features='supplied',embedding='supplied'))
    print(json.dumps(dict(package_sha256=digest,implementation_stage='head_only',parity='NOT_TESTED')))
if __name__=='__main__':main()
