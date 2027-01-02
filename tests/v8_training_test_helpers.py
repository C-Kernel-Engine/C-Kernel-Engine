"""Shared test-only certification; CKE arithmetic and updates stay native."""
import ctypes
import hashlib
import json
from itertools import accumulate
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'version/v8/scripts'))
import codegen_train_runtime_v8 as codegen
import generate_train_layout_v8 as planner


def order_fixture_providers(registry, names):
    """Keep fault injection targets last without shadowing registered providers."""
    maps = {item["id"]: item for item in registry["kernels"]}
    if len(maps) != len(registry["kernels"]) or len(set(names)) != len(names):
        raise ValueError("duplicate training provider")
    selected = [maps.pop(name) for name in names]
    registry["kernels"] = [*maps.values(), *selected]


def certify_training(self, ir, registry, values, trainable, forward, *, integer_inputs=None, loss_function=None, finite_difference=True, precision_label="FP32", fresh_process=False, checked_runtime=False, check_evaluation=False, extra_sources=(), probe_parameter="up", gradient_check=None, token_ids=None, target_ids=None, output_tensor="act.score", loss_ratio=.2, learning_rate=.03, updates=40, gradient_floor=1e-5, initialization_evidence=None, optimizer_factory=None, verify_build=False, replay_adamw=False, match_step_inputs=False, stitch_oracle=None):
    try:
        import numpy as np
        import torch
    except ImportError as exc:
        self.skipTest('independent PyTorch gradient comparison unavailable: ' + str(exc))
    sys.path.insert(0, str(ROOT / 'version/v8/scripts'))
    import run_training_workflow_v8 as workflow
    engine = ROOT / 'build/libckernel_engine.so'
    if not engine.exists():
        self.skipTest('build/libckernel_engine.so is required for native training')
    if updates < 2:
        raise ValueError('training certification requires at least two updates')
    resume_at = updates // 2
    evaluation_steps = {0, resume_at, updates - 1, *range(20, updates, 20)}
    torch.set_num_threads(1)
    ids = np.ascontiguousarray(np.arange(4) if token_ids is None else token_ids, dtype='int32')
    targets = np.ascontiguousarray(ids if target_ids is None else target_ids, dtype='int32')
    self.assertEqual(ids.shape, targets.shape)
    count = len(ids)
    manifest = {'config': ir['config']}
    layout = planner.build_layout(ir, manifest, 64, strict=True)
    plan = None
    if stitch_oracle is not None:
        from version.v8.scripts.generate_train_exec_plan_v8 import _build_plan
        from version.v8.scripts.xray_numerical_parity_v8 import capture_training_stitch, compare_training_stitch
        from version.v8.scripts.xray_train_activations_v8 import ActivationTrace, Observer
        from types import SimpleNamespace
        plan = _build_plan(ir, threads=1, mode="deterministic")
    source, summary = codegen.generate_c(ir, registry, manifest=manifest, layout=layout, exec_plan=plan)
    self.assertEqual(summary['skipped_ops'], [])
    with tempfile.TemporaryDirectory(prefix='cke-selective-training-') as tmp:
        path = Path(tmp)
        (path / 'train.c').write_text(source)
        library = path / 'train.so'
        checked_flags = (['-DCK_TRAIN_XRAY=1', '-DCK_RUNTIME_CANARY_CHECKS=1', '-DCK_RUNTIME_BOUNDS_ASSERT=1',
                          '-Werror=incompatible-pointer-types'] if checked_runtime else [])
        if stitch_oracle is not None:
            checked_flags.append("-DCK_TRAIN_XRAY=1")
        build_digest = None
        if verify_build:
            builder = workflow._load_module('cke_test_train_builder', ROOT / 'version/v8/scripts/train_runtime_v8.py')
            sources = set(builder._resolve_training_provider_sources(summary, registry, engine))
            sources.update(ROOT / name for name in extra_sources)
            build = builder._compile_train_runtime_with_identity(
                path / 'train.c', library, lib_ck=engine, cflags=checked_flags,
                defines={'CK_NUM_TOKENS': count}, extra_sources=sorted(sources),
                relocatable=True, optimization='-O2', compiler='cc')
            build_digest = build['build_identity_sha256']
            self.assertEqual(workflow._sha256(library), build['output_library_sha256'])
        else:
            subprocess.run([os.environ.get('CC', 'cc'), '-DCK_NUM_TOKENS=' + str(count), '-O2',
                            '-shared', '-fPIC', '-I' + str(ROOT / 'include'), *checked_flags,
                            str(path / 'train.c'), *[str(ROOT / name) for name in extra_sources],
                            str(engine), '-Wl,-rpath,' + str(engine.parent),
                            '-lm', '-o', str(library)], check=True)
        lib = ctypes.CDLL(str(library))
        if stitch_oracle is not None:
            lib.ck_train_set_observer.argtypes = [Observer]
            lib.ck_train_set_observer.restype = None
            self.assertTrue(workflow.CERT._contract_check(lib, summary['runtime_contract_sha256'])['passed'])
        if build_digest is not None:
            self.assertTrue(workflow.CERT._build_identity_check(lib, build_digest)['passed'])
            self.assertTrue(workflow.CERT._contract_check(lib, summary['runtime_contract_sha256'])['passed'])
        fp = ctypes.POINTER(ctypes.c_float)
        ip = ctypes.POINTER(ctypes.c_int32)
        ptr = lambda a: a.ctypes.data_as(fp)
        lib.ck_train_init.argtypes = [fp, ip, ctypes.c_int]
        lib.ck_train_step_ex.argtypes = [ip, ip, ctypes.c_int, fp, ctypes.c_float]
        workflow._configure(lib)
        lib.ck_set_strict_parity(1)
        ordered = summary['init_weight_order']
        packed = np.concatenate([values[n].ravel() for n in ordered])
        sizes = np.array(summary['init_weight_numel'], dtype='int32')
        offsets = dict(zip(ordered, accumulate(map(int, sizes[:-1]), initial=0), strict=True))
        frozen = set(values) - set(trainable)
        self.assertEqual(lib.ck_train_init(ptr(packed), sizes.ctypes.data_as(ip), len(sizes)), len(sizes))
        params = {n: torch.tensor(v, requires_grad=n in trainable) for n, v in values.items()}
        opt = (optimizer_factory(params, trainable, learning_rate) if optimizer_factory else
               torch.optim.AdamW([params[n] for n in sorted(trainable)], lr=learning_rate, weight_decay=.01, foreach=False))
        metadata_inputs = np.ascontiguousarray(integer_inputs, dtype='int32') if integer_inputs is not None else None
        if metadata_inputs is None:
            native_step = lib.ck_train_step_ex
            native_batch = lib.ck_train_set_batch_ex
        else:
            self.assertEqual(metadata_inputs.size, summary['integer_input_count'])
            lib.ck_train_step_with_i32_ex.argtypes = [ip, ip, ctypes.c_int, ip, ctypes.c_size_t, fp, ctypes.c_float]
            lib.ck_train_set_batch_with_i32_ex.argtypes = [ip, ip, ctypes.c_int, ip, ctypes.c_size_t]
            def native_step(ids, targets, count, loss, lr):
                return lib.ck_train_step_with_i32_ex(ids, targets, count, metadata_inputs.ctypes.data_as(ip), metadata_inputs.size, loss, lr)
            def native_batch(ids, targets, count):
                return lib.ck_train_set_batch_with_i32_ex(ids, targets, count, metadata_inputs.ctypes.data_as(ip), metadata_inputs.size)
        if replay_adamw:
            if optimizer_factory:
                raise ValueError("gradient replay requires AdamW")
            replay = {n: params[n].detach().clone().requires_grad_() for n in sorted(trainable)}
            replay_opt = torch.optim.AdamW(list(replay.values()), lr=learning_rate,
                                           weight_decay=.01, foreach=False)
        labels = torch.from_numpy(targets.astype('int64'))
        criterion = loss_function or (lambda logits: torch.nn.functional.cross_entropy(logits, labels))
        losses = []
        errors = dict(gradient=0.0, weight=0.0, moment=0.0)
        config = dict(dtype='fp32', optimizer='AdamW', lr=learning_rate, weight_decay=.01,
                      beta1=.9, beta2=.999, eps=1e-8, grad_accum=1)
        if optimizer_factory:
            config.update(optimizer="Muon+AdamW", muon_parameters=summary["muon_parameters"])
        if precision_label != "FP32":
            config["precision_policy"] = precision_label
        metadata = dict(runtime_contract_sha256=summary['runtime_contract_sha256'],
                        training_config=config, training_config_sha256=workflow._json_sha256(config),
                        dataset_sha256=workflow._sha256_bytes(ids.tobytes() + targets.tobytes() + packed.tobytes() + (metadata_inputs.tobytes() if metadata_inputs is not None else b'')),
                        next_microstep=resume_at, total_microsteps=updates, grad_accum=1)

        def snapshot(kind, count):
            out = np.empty(count, dtype='float32')
            fn = getattr(lib, 'ck_train_export_' + kind + '_snapshot')
            fn.argtypes = [fp, ctypes.c_int]
            self.assertEqual(fn(ptr(out), count), count)
            return out

        try:
            if checked_runtime:
                # Fixed-capacity rejection must not advance AdamW or alter weights.
                rejected_loss = ctypes.c_float()
                self.assertLess(native_step(ids.ctypes.data_as(ip), targets.ctypes.data_as(ip),
                    count - 1, ctypes.byref(rejected_loss), learning_rate), 0)
                self.assertEqual(lib.ck_train_get_opt_step(), 0)
                np.testing.assert_array_equal(snapshot('weight', len(packed)), packed)
                # Reject a bad master operand before any optimizer update, then
                # reuse this loaded runtime after explicit reinitialization.
                bad = packed.copy()
                offset = offsets[probe_parameter]
                bad[offset] = np.nan
                lib.ck_train_import_weight_snapshot.argtypes = [fp, ctypes.c_int]
                self.assertEqual(lib.ck_train_import_weight_snapshot(ptr(bad), len(bad)), len(bad))
                self.assertLess(native_step(ids.ctypes.data_as(ip), targets.ctypes.data_as(ip),
                    count, ctypes.byref(rejected_loss), learning_rate), 0)
                self.assertEqual(lib.ck_train_get_opt_step(), 0)
                self.assertEqual(snapshot('weight', len(bad)).tobytes(), bad.tobytes())
                self.assertEqual(lib.ck_train_import_weight_snapshot(ptr(packed), len(packed)), len(packed))
            for step in range(updates):
                opt.zero_grad()
                logits = forward(params)
                loss = criterion(logits)
                if check_evaluation and step in evaluation_steps:
                    # Same declared entry must work for ordinary decoder CE and
                    # grouped decision loss without executing optimizer updates.
                    lib.ck_train_eval_step.argtypes = [fp]
                    before_weights = snapshot('weight', summary['weight_snapshot_floats'])
                    before_moments = workflow._array_export(lib, 'optimizer_state')
                    before_step = lib.ck_train_get_opt_step()
                    self.assertGreater(native_batch(ids.ctypes.data_as(ip), targets.ctypes.data_as(ip), count), 0)
                    evaluated = ctypes.c_float()
                    self.assertGreater(lib.ck_train_eval_step(ctypes.byref(evaluated)), 0)
                    if hasattr(forward, "slots"):
                        activations = workflow.CERT._activation_snapshot(lib, summary)
                        for name, expected_slot in getattr(forward, "slots", {}).items():
                            self.assertIn(name, activations, "missing named oracle checkpoint")
                            np.testing.assert_allclose(activations[name], expected_slot, atol=3e-5, rtol=3e-4, err_msg=f'step={step} {name}')
                    self.assertAlmostEqual(evaluated.value, loss.item(), delta=3e-5)
                    np.testing.assert_array_equal(snapshot('weight', summary['weight_snapshot_floats']), before_weights)
                    np.testing.assert_array_equal(workflow._array_export(lib, 'optimizer_state'), before_moments)
                    self.assertEqual(lib.ck_train_get_opt_step(), before_step)
                loss.backward()
                if gradient_check is not None:
                    gradient_check(step, params)
                # Grouped objectives can converge to a zero gradient; preserve
                # the existing decoder assertion for its original trajectory.
                if loss_function is None or step == 0:
                    self.assertGreater(float(params[probe_parameter].grad.abs().max()), gradient_floor)
                if checked_runtime and step == 0:
                    from version.v8.scripts.xray_train_activations_v8 import Observer
                    events = []
                    observer = Observer(lambda phase, op_id, *_: events.append((phase, op_id)))
                    lib.ck_train_set_observer.argtypes = [Observer]
                    lib.ck_train_set_observer.restype = None
                    lib.ck_train_set_observer(observer)
                native_loss = ctypes.c_float()
                if stitch_oracle is not None:
                    observer = ActivationTrace(ir, layout)
                    lib.ck_train_set_observer(observer.callback)
                self.assertGreater(native_step(ids.ctypes.data_as(ip), targets.ctypes.data_as(ip),
                                                       count, ctypes.byref(native_loss), learning_rate), 0)
                if checked_runtime and step == 0:
                    lib.ck_train_set_observer(Observer())
                self.assertAlmostEqual(native_loss.value, loss.item(), delta=3e-5, msg=str(step))
                if stitch_oracle is not None:
                    lib.ck_train_set_observer(Observer())
                    observed = capture_training_stitch(
                        ir, summary, workflow.CERT._activation_snapshot(lib, summary),
                        snapshot("accum", summary["accum_snapshot_floats"]), native_loss.value)
                    oracle = stitch_oracle(params, loss)
                    trace = compare_training_stitch(ir, observed, oracle)
                    self.assertTrue(trace["passed"], (step, trace["first_divergence"], trace["checkpoints"]))
                    # Observe each producer and every saved read inside native execution.
                    reference = {"forward": {k: v for k, v in oracle.items() if k.startswith("act.")},
                                 "gradients": {k[9:]: v for k, v in oracle.items() if k.startswith("grad.act.")}}
                    retention = observer.report(reference, workflow.CERT._compare_tensor,
                        SimpleNamespace(logits_abs_tol=3e-5, logits_rel_tol=3e-4,
                                        gradient_abs_tol=3e-5, gradient_rel_tol=3e-4))
                    self.assertTrue(retention["passed"], retention)
                    summary["last_training_xray"] = dict(
                        trace, retention=retention, step=step,
                        runtime_contract_sha256=summary["runtime_contract_sha256"])
                actual = snapshot('weight', summary['weight_snapshot_floats'])
                for n in frozen:
                    offset = offsets[n]
                    self.assertEqual(actual[offset:offset+values[n].size].tobytes(), values[n].tobytes())
                self.assertEqual(summary['parameter_gradient_order'], sorted(trainable))
                grads = snapshot('parameter_gradient', summary['parameter_gradient_snapshot_floats'])
                expected = np.concatenate([params[n].grad.numpy().ravel() for n in summary['parameter_gradient_order']])
                errors['gradient'] = max(errors['gradient'], float(np.max(np.abs(grads - expected))))
                np.testing.assert_allclose(grads, expected, atol=3e-5, rtol=3e-4, err_msg=f'step={step} gradients')
                if step == 0 and finite_difference:
                    # Independent central difference at an upstream parameter:
                    # detaching the frozen middle would lose this derivative.
                    double = {n: p.detach().double().clone() for n, p in params.items()}
                    def evaluate(delta):
                        w = double[probe_parameter].clone()
                        w[0, 0] += delta
                        z = forward(dict(double, **{probe_parameter:w}))
                        return criterion(z).item()
                    finite_difference = (evaluate(1e-5) - evaluate(-1e-5)) / 2e-5
                    self.assertAlmostEqual(float(grads[sum(values[n].size for n in sorted(trainable)[:sorted(trainable).index(probe_parameter)])]), finite_difference, delta=1e-6)
                opt.step()
                moments = snapshot('optimizer_state', summary['optimizer_state_snapshot_floats'])
                expected_moments = np.concatenate([
                    opt.state[params[n]][kind].numpy().ravel()
                    for kind in ('exp_avg', 'exp_avg_sq') for n in sorted(trainable)])
                errors['moment'] = max(errors['moment'], float(np.max(np.abs(moments - expected_moments))))
                np.testing.assert_allclose(moments, expected_moments, atol=3e-6, rtol=3e-4, err_msg=f'step={step}; errors={errors}')
                actual = snapshot('weight', summary['weight_snapshot_floats'])
                expected = np.concatenate([params[n].detach().numpy().ravel() for n in ordered])
                errors['weight'] = max(errors['weight'], float(np.max(np.abs(actual - expected))))
                if replay_adamw:
                    # Keep the free-running PyTorch model for every forward,
                    # gradient and moment check. At tiny gradients AdamW can
                    # amplify differences well inside the gradient tolerance.
                    # Bound cumulative drift for each independent tensor and
                    # also check every weight against identical-gradient AdamW.
                    cursor = 0
                    for name, tensor in replay.items():
                        size = tensor.numel()
                        start = offsets[name]
                        ref = expected[start:start + size]
                        drift = np.linalg.norm(actual[start:start + size] - ref)
                        self.assertLessEqual(drift, 3e-5 + 3e-4 * np.linalg.norm(ref),
                                             f"step={step} independent {name}")
                        tensor.grad = torch.from_numpy(grads[cursor:cursor + size].copy()).view_as(tensor)
                        cursor += size
                    self.assertEqual(cursor, grads.size)
                    replay_opt.step()
                    expected = np.concatenate([
                        (replay[n] if n in replay else params[n]).detach().numpy().ravel()
                        for n in ordered])
                    errors['matched_weight'] = max(errors.get('matched_weight', 0.0),
                                                   float(np.max(np.abs(actual - expected))))
                    np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-5,
                                               err_msg=f"step={step} matched-gradient AdamW")
                else:
                    np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=3e-4, err_msg=f'step={step} weights')
                if match_step_inputs:
                    # Compare the next VJP at the same FP32 master values. A one-ULP
                    # optimizer difference can put two BF16 casts on opposite sides
                    # of a midpoint. Only synchronize after checking this step's
                    # weights, gradients and moments. Native state is never changed.
                    with torch.no_grad():
                        for name in trainable:
                            param = params[name]
                            start = offsets[name]
                            chunk = actual[start:start + param.numel()]
                            param.copy_(torch.from_numpy(chunk).view_as(param))
                losses.append(native_loss.value)
                if step + 1 == resume_at:
                    checkpoint = workflow._checkpoint_write(path, f'step{resume_at}', lib, metadata)
            self.assertLess(losses[-1], losses[0] * loss_ratio)
            final_weights = snapshot('weight', summary['weight_snapshot_floats'])
            final_moments = snapshot('optimizer_state', summary['optimizer_state_snapshot_floats'])
            # Reset the native runtime before restoring; no Python weight updates.
            lib.ck_train_free()
            self.assertEqual(lib.ck_train_init(ptr(packed), sizes.ctypes.data_as(ip), len(sizes)), len(sizes))
            with self.assertRaisesRegex(RuntimeError, 'dataset_sha256 mismatch'):
                workflow._checkpoint_load(checkpoint, lib, dict(metadata, dataset_sha256='wrong'))
            workflow._checkpoint_load(checkpoint, lib, metadata)
            for step in range(resume_at, updates):
                native_loss = ctypes.c_float()
                self.assertGreater(native_step(ids.ctypes.data_as(ip), targets.ctypes.data_as(ip),
                                                       count, ctypes.byref(native_loss), learning_rate), 0)
                self.assertEqual(native_loss.value, losses[step])
            np.testing.assert_array_equal(snapshot('weight', len(final_weights)), final_weights)
            np.testing.assert_array_equal(snapshot('optimizer_state', len(final_moments)), final_moments)
            if fresh_process:
                result_path = path / 'fresh-result.json'
                request = dict(library=str(path/'train.so'),
                    library_sha256=hashlib.sha256((path/'train.so').read_bytes()).hexdigest(),
                    sizes=sizes.tolist(), tokens=count, token_ids=ids.tolist(), target_ids=targets.tolist(),
                    integer_inputs=[] if metadata_inputs is None else metadata_inputs.tolist(),
                    checkpoint=str(checkpoint), metadata=metadata, remaining_steps=updates - resume_at,
                    learning_rate=learning_rate, result=str(result_path))
                request_path=path/'fresh-request.json'
                request_path.write_text(json.dumps(request))
                subprocess.run([sys.executable, str(ROOT/'tests/clef_training_resume_worker.py'), str(request_path)],check=True)
                resumed=json.loads(result_path.read_text())
                self.assertEqual(resumed['losses'], losses[resume_at:])
                self.assertEqual(resumed['optimizer_step'], updates)
                for kind, array in (('weight', final_weights), ('optimizer_state', final_moments)):
                    self.assertEqual(resumed[kind+'_sha256'], hashlib.sha256(array.astype('<f4').tobytes()).hexdigest())
            # Reload the trained weights for forward-only execution.
            lib.ck_train_free()
            self.assertEqual(lib.ck_train_init(ptr(final_weights), sizes.ctypes.data_as(ip), len(sizes)), len(sizes))
            self.assertGreater(native_batch(ids.ctypes.data_as(ip), targets.ctypes.data_as(ip), count), 0)
            self.assertGreater(lib.ck_train_forward_step(), 0)
            activations = workflow.CERT._activation_snapshot(lib, summary)
            expected_logits = forward(params)
            np.testing.assert_allclose(activations[output_tensor].reshape(tuple(expected_logits.shape)),
                                       expected_logits.detach().numpy(), atol=3e-5, rtol=3e-4)
            self.assertEqual(lib.ck_train_get_opt_step(), 0)
            if fresh_process:
                weights_path = path / 'inference-weights.bin'
                weights_path.write_bytes(final_weights.astype('<f4').tobytes())
                request.update(mode='inference', weights=str(weights_path),
                    weights_sha256=hashlib.sha256(weights_path.read_bytes()).hexdigest(),
                    summary=summary, output_tensor=output_tensor)
                request_path.write_text(json.dumps(request))
                subprocess.run([sys.executable, str(ROOT/'tests/clef_training_resume_worker.py'), str(request_path)], check=True)
                inferred = json.loads(result_path.read_text())
                self.assertEqual(inferred['optimizer_step'], 0)
                self.assertEqual(inferred['weight_sha256'], request['weights_sha256'])
                np.testing.assert_array_equal(inferred['logits'], activations[output_tensor].tolist())
            if checked_runtime and summary["emitted_training_maps"]:
                from version.v8.scripts.lowered_consumers_v8 import training_observation
                sys.audit("cke.training.certified", *training_observation(
                    ir, events, library, summary["emitted_training_maps"]))
            print('%s native %s: loss %.8f -> %.8f; %d gradient/update comparisons' % (precision_label, config["optimizer"], losses[0], losses[-1], updates))
            print(json.dumps(dict(initialization=initialization_evidence or {"seed":837}, torch_version=torch.__version__, max_abs_errors=errors,
                                  runtime_contract_sha256=summary['runtime_contract_sha256'],
                                  generated_c_sha256=hashlib.sha256(source.encode()).hexdigest(),
                                  engine_sha256=hashlib.sha256(engine.read_bytes()).hexdigest(),
                                  native_training='PASS', full_clef_training='NOT_TESTED'), sort_keys=True))
        finally:
            lib.ck_train_free()
    return summary, build_digest
