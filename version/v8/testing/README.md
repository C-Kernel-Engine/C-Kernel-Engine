# v8 Capability Cases

`capability_cases.json` records how a model capability reaches executable
evidence. The registration audit verifies that circuits, evidence files,
model catalog entries, Make targets, and required nightly routes remain
reachable. Registration alone does not claim that evidence passed.

The nightly runner maps the Make and Python entry points it actually executes
onto `cke.v8.capability_evidence_report`. Each current-run case is reported as
`pass`, `fail`, `error`, `timeout`, or `not_tested`. A skipped, unavailable, or
unselected case is always `not_tested`; historical evidence cannot satisfy a
current-commit result.

Existing X-Ray, vision, audio, and long-context runners continue to own their
specialized semantics. The shared envelope reports selection and outcome
without replacing their numerical acceptance criteria.

## Cross-modality component sweep

```sh
make test-v8-capability-cases
python scripts/nightly_runner.py --capability-components --json build/components.json
```

This selects all Python entries from the manifest. Each requires its exact
suite, arguments, and one passing pytest or unittest identity in the current
run. A skipped, absent or duplicated identity cannot pass. Inspect
`capability_evidence.cases` for the result and `results[].sub_tests` for
additional coverage gaps. Add `--require-executed` to fail on any skipped
sibling as well. The Make lanes are separate and remain untested in this run.

For programmatically generated circuits the circuit field points to the
Python authoring source. The oracle applies only to the named operation.
`pytorch_fixture` uses stored rounding vectors. Generated execution alone
provides no independent numerical comparison. These cases cover components,
including synthetic fixtures, and cannot certify a released checkpoint,
complete pipeline, serving harness or throughput.
