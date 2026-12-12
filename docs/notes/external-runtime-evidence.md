# External runtime dependency review

Run this review when a PR adds a third-party library to a shipped inference or training path, makes an accelerator mandatory, or starts using an existing external backend for another provider. Base the decision on the best available native CKE implementation on each target for which the change claims a benefit. Until the comparison exists, record the path as experimental. Do not advertise it as native or promote it to the default. Historical dependencies are not evidence for new uses.

## Questions for the author and reviewer

1. **Where does the dependency enter?** Identify the model, operation, phase, CPU/ISA, provider selected at runtime, and whether the library is needed to build, prepare weights, start a session, tokenize, or execute a request. Include version, distribution cost, threading runtime and behavior when the library is absent.
2. **Where does native CKE spend its time?** Attach a native profile with symbols and the fraction of request time in the candidate kernel. On Linux start with `perf stat` and `perf record`; Intel VTune/Advisor and AMD uProf are alternatives. Include commands, thread affinity, and counter limitations. If hardware counters are inaccessible, use sampling and a calibrated throughput or bandwidth microbenchmark. A vendor peak specification or a screenshot of total wall time does not establish a bottleneck.
3. **How much room remains?** Measure arithmetic intensity and a roofline using sustainable compute and memory bandwidth for that CPU, dtype and thread count. For latency-, synchronization-, or dispatch-bound work, give an appropriate measured ceiling such as operations/s or calls/s and explain the limiting resource. Report achieved and attainable rates in the same units. Explain idle time, cache misses, packing, conversion and thread scaling where they affect the result. High utilization of one kernel alone says little about end-to-end headroom.
4. **What native improvements did you actually try?** Identify the baseline revision, best native provider, alternatives tested, their measurements, and the most promising untried improvement. Explain why implementing it is unlikely to close the observed gap. If the native implementation is missing or obviously untuned, keep the performance exception open.
5. **Does the library improve the user workload at comparable quality?** Compare identical weights, shape, cache policy, prompt or batch, output length, numerical tolerance and thread budget. Record cold start separately; include packing, conversion and synchronization in steady-state request cost. Interleave runs, preserve raw timings and report variability. For promoted configurations, both runs must show a median request-time gain larger than the sum of the two median absolute deviations. This is a noise screen, not a confidence interval. Three repeats is a CI floor; collect more when the difference is close to noise. Include a parity result from the same workload and evaluate regressions on affected fallback paths.
6. **What exactly gets approved?** Name the measured scope and whether dispatch is opt-in. A reviewer should reject promotion if the apparent gain is noise, the native baseline leaves a credible improvement unexplored, or the deployment cost outweighs the benefit. No fixed speedup ratio establishes this judgment.

Existing CKE tools include [the prefill perf-stat comparison](../../scripts/perf_stat_v8_prefill_compare.py) and [the prefill roofline driver](../../scripts/profile_v8_prefill_roofline.sh).

## Evidence pack

Add a JSON record at `version/v8/reports/external-runtime/<descriptive-name>.json`. Store compact, scrubbed evidence as separate tracked files, for example in a subdirectory beside the record. Each target CPU/workload combination needs its own measurements. To see missing coverage on your committed branch run `python3 scripts/check_external_runtime_evidence.py origin/main HEAD`.

| Field | Contents |
| --- | --- |
| `classification`, `covers` | Use `external_runtime` and an array containing the exact path-and-signal strings printed by CI. For an indirectly introduced dependency that CI did not detect, describe the location in this array and submit the pack for review. |
| `dependency`, `scope`, `native_provider`, `external_provider` | Library/version, affected execution paths and actual selected implementations. |
| `hardware`, `workload`, `controls`, `reproduce` | CPU, ISA, workload dimensions, matching controls, build revisions and runnable commands. |
| `hotspot`, `bottleneck`, `native_trials`, `remaining_headroom` | Answers to questions 2–4 with measured quantities. |
| `native_ceiling` | Object with positive numeric `achieved` and `attainable` rates and their common `unit`. |
| `target_cpus`, `approved_cores` | Exact CPU names as captured on the hosts. Map each CPU to the core counts eligible for temporary adoption. Include both Ryzen and Core i7 P3 when claiming a benefit on both. |
| `workload_manifest`, `workload_sha256` | Tracked manifest and its SHA-256. Include input and weight hashes, dtype, shapes, prompt/decode lengths, seed, warmup policy, build commands, compiler flags, backend versions and relevant environment. |
| `series`, `independent_series` | Arrays of paths to raw collector records from the author and independent rerunner. Each set covers 1, 2 and 8 physical cores per target for native and candidate. CI recomputes the end-to-end medians and requires a gain for every approved core count. Retain losses at other core counts. |
| `comparators` | Objects keyed by `llama.cpp`, `oneDNN`, `MKL`, and `PyTorch`. Each has a measured `backend` series label or an `inapplicable_reason`, e.g. no equivalent operator or numerical contract. |
| `owner`, `reviewer`, `expires`, `native_followup` | Accountable owner, trusted independent signer, ISO date within 90 days, and next native optimization or removal criterion. The daily audit flags expired approvals; it does not edit deployment configuration. |
| `artifacts` | Object mapping **every** evidence file path, including both sets of measurements, to the SHA-256 of its committed bytes. |
| `numerical_check` | Object with `metric`, measured `max_error`, and the existing parity `limit` for the comparison. |
| `parity`, `deployment_cost`, `fallback` | Observed numerical outcome, footprint and cold start changes, and the tested outcome with the library absent. |
| `profile_artifact`, `headroom_artifact`, `timing_artifact`, `parity_artifact` | Repository paths to nonempty evidence files from these runs. |

The Change Metadata job compares first-party source/build signals and v8 map declarations against the merge base. It checks new per-file loader, known backend/import, link, CMake discovery, declared dependencies, and literal references to registered external providers in v8 circuits, TTS, decision and other v8 paths. Reviewers must also check indirect or transitive dependencies, computed or indirect dispatch to existing providers, and packaged artifacts. Source inspection cannot establish the loaded runtime closure.

A reference oracle, build-only converter, or CKE-owned shared object can trigger a source signal. For those cases use `classification: no_new_runtime_dependency` with `covers`, `scope`, `reason`, `reproduce` and a `verification_artifact` showing the deployed path runs without the alleged new dependency or uses the same existing runtime. Reviewers verify this classification. A newly declared external map dependency always needs the full pack. Existing OpenMP restrictions continue to apply.

## Reproduce and attest

On a clean Linux checkout, an operator runs the benchmark command under the collector. The benchmark must report the backend it actually selected and print one JSON object with `backend`, `kernel_ms`, and `request_ms` on stdout. Keep informational logs on stderr. Pick logical CPU IDs corresponding to distinct physical cores; on a hybrid CPU identify P/E cores in the controls. Repeat with identical affinity for each backend. Example invocation, substituting the real workload and executable:

```sh
python3 scripts/collect_runtime_benchmark.py --backend native --cpus 0,2 \
  --workload-manifest /bench/workload.json --repeats 7 -- \
  /bench/run-kernel-and-request --provider native > /bench/native-2.json
```

The collector records its argument vector, CPU/ISA, kernel, Git revision, affinity, thread environment, per-run elapsed process time, reported kernel/request time and stdout digest. It cannot independently establish that an arbitrary benchmark reports honest internal timings. Review the executable, compare process-level costs, inspect counters and repeat the experiment. CI never executes commands copied out of a submitted pack.

The independent operator checks the benchmark revision and workload, reproduces the sweep on the claimed hardware, inspects raw artifacts and signs the **final pack bytes**. Copy the evidence into the repository before signing. For a source-only classification the signer checks the clean deployment evidence. Configure the repository Actions variable `CK_PERF_ALLOWED_SIGNERS` with SSH allowed-signers records (`reviewer-id ssh-ed25519 PUBLIC_KEY`). Keep private keys outside PR jobs. To sign locally:

```sh
ssh-keygen -Y sign -f ~/.ssh/perf-review -n cke-runtime-evidence version/v8/reports/external-runtime/NAME.json
```

Commit the resulting sibling `.json.sig`. CI rejects missing/untrusted signatures or altered referenced artifacts. A signed record identifies the reviewer who attests to reproduction. It cannot prevent collusion or replace protection of reviewer keys, the workflow and the default branch.
