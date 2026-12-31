# Requirements

Every requirement has an ID, a verifiable acceptance criterion, a milestone and a status.
Commits, pull requests and tests reference requirements by ID (`Refs: FR-06`), giving
requirement → code → test traceability.

**Status values:** `Planned` · `In progress` · `Verified` (an automated test or a documented check proves the criterion) · `Deferred` (moved to a later version, with reason)

## Functional requirements

| ID | Requirement | Acceptance criterion | Milestone | Status | Verified by |
| --- | --- | --- | --- | --- | --- |
| FR-01 | The simulator generates chassis-centred telemetry for a configurable fleet (braking, vehicle dynamics, steering, tyres, simplified powertrain, fault codes): physics at 10 Hz, aggregated periodic messages every 10 s (mean/min/max/last) plus immediate event messages. See `docs/simulator-spec.md` | 100 vehicles; every message validated against the generated schema; 10 s cadence respected (tests) | M1 | Verified | `tests/slow/test_fleet_run.py` (`make test-24h`), `tests/unit/simulator/test_aggregator.py` |
| FR-02 | The simulator injects scripted, reproducible anomalies | Scenario selectable by configuration; fixed random seed yields identical data on every run | M1 | Verified | `tests/unit/simulator/test_cli.py`, `tests/unit/simulator/test_determinism.py`, `tests/unit/simulator/test_scenario_signatures.py` |
| FR-03 | The simulator publishes to Kinesis locally and to IoT Core in the demo environment | Target selected by configuration, no code change | M1, M7 | In progress | |
| FR-04 | The pipeline ingests the Kinesis stream through a Lambda function | Integration test on LocalStack: published message is found in storage | M2 | Verified | `tests/integration/test_ingestion_end_to_end.py`, `tests/integration/test_local_ingestion_stack.py` |
| FR-05 | Measurements are stored in DynamoDB keyed by vehicle and timestamp | Latest N measurements of one vehicle retrieved in a single query | M2 | Verified | `tests/integration/test_latest_measurements_query.py`, `tests/unit/pipeline/test_latest_measurements.py` |
| FR-06 | The Lambda detects anomalies with rules (thresholds, persistence over a window) | Each FR-02 scenario produces exactly the expected anomaly; a normal stream produces none | M3 | Planned | |
| FR-07 | Anomalies are stored with their context and published as a CloudWatch metric | Anomaly table entry and metric visible after a scenario run | M3 | Planned | |
| FR-08 | A synthetic technical documentation corpus is indexed in Qdrant | Idempotent ingestion script; vehicle model and component metadata present | M4 | Planned | |
| FR-09 | Document search filters by vehicle model and component | A test shows a filter excludes out-of-scope documents | M4 | Planned | |
| FR-10 | The agent answers natural-language questions about a vehicle or an anomaly | Correct answers on the reference question set (threshold set in M6) | M5 | Planned | |
| FR-11 | The agent has three read-only tools: vehicle data lookup, documentation search, fleet anomaly statistics | Traces show the right tools called for each question type | M5 | Planned | |
| FR-12 | Every answer cites its sources (documents and measurements used) | No answer without references in the evaluation set | M5 | Planned | |
| FR-13 | The agent produces a structured diagnostic alert for an anomaly (finding, reference, recommendation) | Output validated against a schema | M5 | Planned | |
| FR-14 | A Streamlit interface lets users ask questions and see recent anomalies | Usable without a command line; shown in the demo video | M5 | Planned | |
| FR-15 | The agent provides a fleet-wide view: anomaly counts and per-vehicle rates by type, vehicle model and production batch over a period, computed by the tool, not by the LLM | The "batch defect" scenario surfaces the affected batch; per-vehicle rates exact (unit test); the base-rate evaluation question is answered correctly | M5 | Planned | |
| FR-16 | A YAML signal catalogue (name, unit, range, resolution, source ECU, invalid value) is the single source of truth for the telemetry schema | Schema generated from the catalogue; a test checks every emitted value against it | M1 | Verified | `tests/unit/simulator/test_schema.py`, `tests/unit/simulator/test_serialise.py`, `tests/unit/simulator/test_aggregator.py` |
| FR-17 | Telemetry carries a per-vehicle sequence counter; the transport injects gaps, duplicates and out-of-order delivery; ingestion is idempotent | Duplicates never create a second measurement; gaps detectable from the counter (integration test) | M1, M2 | Verified | `tests/integration/test_ingestion_idempotence.py`, `tests/integration/test_kinesis_publisher.py`, `tests/unit/pipeline/test_handler.py`, `tests/unit/pipeline/test_latest_measurements.py` |
| FR-18 | Each fault code carries a subset of the UDS DTC status bits (testFailed, pendingDTC, confirmedDTC, warningIndicatorRequested) with a cycle-based debounce, managed by a simulator fault manager; codes and status are stored by the pipeline and returned by the vehicle data tool; no UDS services are simulated | A fault present in one cycle is pending, not confirmed; present in N cycles it becomes confirmed (unit tests). Last item of M1; moves to v1.1 if M1 exceeds its time box | M1, M2, M5 | In progress | |
| FR-19 | The pipeline handles processing errors without blocking the stream: partial batch failure reporting, capped retries, and a dead-letter queue (SQS) for records that keep failing | A malformed record ends in the dead-letter queue while the following records are processed (integration test on LocalStack; behaviour checked again in the AWS smoke test) | M2 | Verified | `tests/integration/test_ingestion_errors.py`, `tests/integration/test_local_ingestion_stack.py`, `tests/unit/pipeline/test_handler.py` |
| FR-20 | In demo mode, each vehicle authenticates to IoT Core with its own X.509 certificate; the IoT policy restricts each vehicle to its own client ID and its own topic; no shared key | Publishing on another vehicle's topic is rejected (demo test); private keys never committed | M7 | Planned | |

## Non-functional requirements

| ID | Area | Requirement | Verification | Milestone | Status |
| --- | --- | --- | --- | --- | --- |
| NFR-01 | Cost | €0 AWS spend during development; each real demo under €5; monthly total under €35 | AWS budget alerts at €10/€20/€30; actual demo cost reported in COST.md | M7 | Planned |
| NFR-02 | Cost | LLM API spend capped at €10 per provider | Spend limit configured in each provider console | M6 | Planned |
| NFR-03 | Security | No secrets in the repository, history included | gitleaks in pre-commit and CI | M0 | Verified |
| NFR-04 | Security | Least privilege: one IAM role per Lambda, scoped to its own resources | Checkov without critical findings; policies reviewed in the relevant ADR | M2 | In progress |
| NFR-05 | Security | Distroless images, no critical CVE, running as non-root | hadolint + Trivy in CI | M1 | Verified |
| NFR-06 | Reproducibility | From `git clone` to a running local stack in under 15 minutes | SETUP.md replayed on a clean environment before v1.0 | M7 | Planned |
| NFR-07 | Reproducibility | All versions pinned (Python, dependencies, Terraform, providers, images) | `uv.lock`, `.terraform.lock.hcl`, explicit image tags | M0, M1, M2 | In progress |
| NFR-08 | Quality | Test coverage ≥ 80 % on domain logic (simulator, anomaly rules, agent tools) | pytest-cov report in CI | M3 | Planned |
| NFR-09 | Quality | Lint and formatting clean | ruff, `terraform fmt`, tflint in pre-commit and CI | M0 | Verified |
| NFR-10 | Observability | Every agent request traced end to end (LLM calls, retrieval, tools) | Traces visible in Phoenix | M6 | Planned |
| NFR-11 | Observability | Agent latency, throughput and error rate exposed as metrics | Grafana dashboard versioned in the repository | M6 | Planned |
| NFR-12 | Performance | Agent latency measured at p50 and p95 on the 8 GB GPU; p95 target set after the M6 benchmark | Benchmark report in `docs/evaluation/` | M6 | Planned |
| NFR-13 | Performance | Measurement visible in storage under 5 s after publication, locally | Timed integration test | M2 | Verified |
| NFR-14 | Portability | LLM provider and model switched by configuration, without code changes | Benchmark run on at least 3 models with the same code | M6 | Planned |
| NFR-15 | Fidelity | Simulated data is physically plausible and internally consistent (couplings between speed, wheel speeds, yaw rate, lateral acceleration, braking and temperatures) | Property-based invariant tests; 100 vehicles × 24 simulated hours yield zero anomalies; expert review of a simulated vehicle-day plot | M1 | Verified |

## Status notes

- **FR-01:** the 100-vehicle run (`tests/slow/test_fleet_run.py`) validates every delivered message against the
  committed schema, generated from the catalogue (FR-16), and the 10 s cadence is checked per vehicle by
  `tests/unit/simulator/test_aggregator.py` (the schema also bounds `window_s` to 10 s). In CI, the Simulator
  fleet run job runs the same test cut at 09:00 on every pull request (passed in run
  [45631793296](https://github.com/Gikaze/vehicle-telemetry-diagnostic-agent/actions/runs/45631793296),
  2026-11-25, a manual run of the branch); the Simulator 24 h workflow runs the whole day weekly once on `main`.
  Event messages are covered by unit tests (a normal stream sends none). Fault codes are now carried: every
  periodic message has `dtcs` (an empty list without codes) and a change of a code's status bits sends a DTC
  event (FR-18); the fleet run test fails on any event or code in a run without a fault scenario. Full day run
  locally with `make test-24h` on 2026-11-29: 100 vehicles, one full simulated day, every message with `dtcs`,
  no invalid message, no anomaly, no tracked changes.
- **FR-02:** both parts of the criterion are tested. Selection: a scenario is chosen with `--scenario` or
  `SIM_SCENARIOS`, and a refused selection exits before any message (`tests/unit/simulator/test_cli.py`).
  Reproducibility: the same seed gives the same data, with and without a scenario
  (`tests/unit/simulator/test_determinism.py`, `tests/unit/simulator/test_scenario_signatures.py`), on the same
  machine and numpy build, with no claim across machines ([simulator spec](simulator-spec.md), section 5). Each
  scenario's expected signature, and only that one, is checked on the emitted stream by the provisional stream
  check (`test_scenario_signatures.py`); the FR-06 rules (M3) will judge them in the pipeline.
- **FR-18:** the simulator side is done: the P0117 monitor, the fault manager with the cycle-based debounce
  (pending at one failed cycle, confirmed with the warning at `confirmation_cycles`, a clean cycle clearing
  pending only) and the four status bits in periodic and event messages
  (`tests/unit/simulator/test_diagnostics.py`, `test_fleet_state.py`, `test_scenario_signatures.py`).
  The pipeline stores the codes and their status bits: each periodic item keeps its `dtcs` as published, and
  each DTC event is stored under `E#<window_start>#dtcs#<code>`. Checked on LocalStack by
  `tests/integration/test_ingestion_end_to_end.py` (passed in the Integration tests job of run
  [49356744927](https://github.com/Gikaze/vehicle-telemetry-diagnostic-agent/actions/runs/49356744927),
  2026-12-14, a manual run of the branch) and by `tests/unit/pipeline/test_message_keys.py`. Remaining: their
  return by the vehicle data tool (M5).
- **FR-03:** `vtda-simulator` selects stdout, a file or Kinesis by configuration, Kinesis against a local
  emulator only. M2 adds no target: the pipeline reads the Kinesis stream that `vtda-simulator` publishes to.
  Remaining: IoT Core and the per-vehicle policy (FR-20), both in M7.
- **FR-04:** `make up` creates the table `vtda-telemetry`, the function `vtda-ingest` and its Kinesis trigger
  (`tests/integration/test_local_ingestion_stack.py`). Every message the simulator publishes to the stream is
  found in the table under the key of its identity, with the SHA-256 of its published bytes
  (`tests/integration/test_ingestion_end_to_end.py`). Both passed in the Integration tests job of run
  [49356744927](https://github.com/Gikaze/vehicle-telemetry-diagnostic-agent/actions/runs/49356744927)
  (2026-12-14, a manual run of the branch, LocalStack 2026.9.1). A record that can never be stored
  is not in the table: it goes to the dead-letter queue with its bytes, and the records after it are still
  processed (FR-19).
- **FR-05:** `pipeline.query.latest_measurements` sends one `Query` on the vehicle's partition: sort key prefix
  `M#`, newest first, `Limit` N. The request is unit-tested (`tests/unit/pipeline/test_latest_measurements.py`)
  and the result is checked on LocalStack (`tests/integration/test_latest_measurements_query.py`, same run). Key
  design and trade-offs: [ADR-003](decisions/003-telemetry-storage.md).
- **FR-17:** the per-vehicle sequence counter and the transport defects (gaps, duplicates, reordering) are in
  place. Ingestion is idempotent, with one conditional `PutItem` per record. A record whose identity is already
  stored with the same bytes is skipped as a duplicate; with other bytes it is a conflict: the stored item stays
  (the first write wins), the function logs both hashes and sends the conflicting record to the dead-letter
  queue (`tests/unit/pipeline/test_handler.py`). On LocalStack, records published twice and out of order leave
  the items of one in-order publication, a conflicting record leaves the stored item unchanged, and a dropped
  message shows as a missing `seq` (`pipeline.query.missing_seqs`)
  (`tests/integration/test_ingestion_idempotence.py`, same run). The same test now also finds the conflicting
  record in the queue, with reason `conflict`, its bytes and the stored hash; that check passed in the run cited
  under FR-19. `seq` alone is not a key across runs (message identity, [simulator spec](simulator-spec.md),
  section 5); one table holds one fleet history, with no run identifier
  ([ADR-003](decisions/003-telemetry-storage.md)).
- **FR-19:** each part of the requirement, and what shows it:
  - *Dead-letter queue.* The function sends a record that can never be stored to `vtda-ingest-dlq`, with its
    bytes and the reason, at the first attempt, and processes the next one.
    `tests/integration/test_ingestion_errors.py` publishes a malformed record between valid ones: every valid
    record is stored, and the queue holds one message with the malformed bytes.
  - *Partial batch failure reporting.* On an error that may pass, the function stops at that record and returns
    its sequence number (`tests/unit/pipeline/test_handler.py`, stubbed clients). The mapping has
    `ReportBatchItemFailures` (`tests/integration/test_local_ingestion_stack.py`).
  - *Capped retries.* Five retries, then Lambda sends its failure record to the same queue. This is
    configuration, checked by `test_local_ingestion_stack.py`; no integration test exercises the retries.

  Both integration test files passed in the Integration tests job of run
  [52826755258](https://github.com/Gikaze/vehicle-telemetry-diagnostic-agent/actions/runs/52826755258)
  (2026-12-30, a manual run of the branch, LocalStack 2026.9.1). This is shown on LocalStack only: the AWS smoke
  test later in M2 checks the behaviour again. Permanent and retryable errors, and the accepted limits:
  [ADR-004](decisions/004-ingestion-error-handling.md).
- **NFR-03:** gitleaks scans staged changes in pre-commit and the PR or push commit range in CI, and the full
  history on the weekly schedule and on manual runs. First full-history scan in CI: 2026-10-08, run
  [37809150845](https://github.com/Gikaze/vehicle-telemetry-diagnostic-agent/actions/runs/37809150845)
  (manual run: 2 commits scanned, the whole history at the time; no leaks found).
- **NFR-04:** `vtda-ingest` has its own role, trusted by `lambda.amazonaws.com` only, with one inline policy
  (`infra/modules/lambda/iam.tf`), reviewed action by action in [ADR-003](decisions/003-telemetry-storage.md);
  `tests/unit/test_decision_records.py` keeps the ADR's tables equal to the policy. The policy's fourth
  statement allows `sqs:SendMessage` on the dead-letter queue only; it serves the function and the mapping's
  on-failure destination. Checkov 3.4.13 runs as a pre-commit hook, so in `make lint` and the CI Lint job: zero
  failed checks, and each skip is an inline comment with its reason, in `infra/modules/`. The open-source Checkov
  CLI reports no severity, so "without critical findings" is applied as zero failed checks. LocalStack does not
  enforce IAM. Remaining: the AWS smoke test later in M2 checks the policy on real AWS.
- **NFR-05:** hadolint runs in pre-commit and in the CI Lint job; the Simulator image job builds the image and
  fails on any CRITICAL vulnerability found by Trivy (passed in run
  [45631793296](https://github.com/Gikaze/vehicle-telemetry-diagnostic-agent/actions/runs/45631793296),
  2026-11-25, a manual run of the branch). The image is distroless (`cc-debian13:nonroot`) and runs as UID
  65532. Policy and trade-offs: [ADR-002](decisions/002-simulator-container-image.md).
- **NFR-07:** pinned in M0: Python, dev dependencies (`uv.lock`), pre-commit hook revs, the tflint image, GitHub
  Actions (commit SHAs) and CI tool versions. Pinned in M1: the LocalStack image used by `make up`
  (`localstack/localstack-pro:2026.9.1`) and the `lstk` CLI (1.3.0, release checksum verified in
  `docs/SETUP.md`), then the simulator image's base images, uv and CPython patch release (`simulator.Dockerfile`)
  and the Trivy image in CI. Pinned in M2: Terraform `= 1.16.5` (`required_version` of `infra/envs/local`;
  CI and `docs/SETUP.md` agree, unit test), `hashicorp/aws` `= 6.74.0` with the committed
  `infra/envs/local/.terraform.lock.hcl` (read-only init in `make up` and CI), and the tflint AWS ruleset
  0.50.0. Also pinned in M2: `hashicorp/archive` `= 2.8.1` in the same lock file, the Checkov hook rev of
  `.pre-commit-config.yaml`, and lstk in CI (`LSTK_VERSION` of `.github/workflows/ci.yml`, release checksum
  checked); unit tests check each of these pins. One deliberate exception: the ingest function uses the boto3 of
  the AWS `python3.12` runtime, which AWS manages; the zip holds the pipeline code only, and the function logs
  the boto3 and botocore versions at each cold start. Remaining: the `aws-demo` environment and its lock file
  (M2).
- **NFR-13:** `tests/integration/test_ingestion_latency.py` times one message from just before its publication
  until a consistent read returns it, after an untimed warm-up message; the limit is 5 s, with a hard stop at
  30 s, both fixed before any measurement. The timing is on LocalStack: it passed in the Integration tests job of
  run [49356744927](https://github.com/Gikaze/vehicle-telemetry-diagnostic-agent/actions/runs/49356744927) and
  locally with `make test-int`. The AWS smoke test later in M2 measures it again. Measured times go in the pull
  request, not here.
- **NFR-15:** property-based invariant tests (Hypothesis) in `tests/unit/simulator/`. Vehicle-day plot
  `docs/assets/m1-vehicle-day.png` (seed 42, VAN-001, `make vehicle-day`) reviewed on 2 November 2026 by the
  author, chassis engineering background: no model change; one open item,
  [#8](https://github.com/Gikaze/vehicle-telemetry-diagnostic-agent/issues/8) (v2). 100 vehicles × 24 simulated
  hours with zero anomalies: `make test-24h`, 2026-11-29 (see FR-01). Zero anomalies is the
  provisional definition of `simulator/plausibility.py`; the FR-06 rules (M3) replace it.
