# ADR-003: Store telemetry in DynamoDB, on demand, keyed by vehicle and message

- **Status:** Accepted
- **Date:** 2026-12-14
- **Milestone:** M2
- **Related requirements:** FR-04, FR-05, FR-17, FR-18, NFR-01, NFR-04

## Context

The ingest function `vtda-ingest` writes every message of the `vtda-telemetry` stream to storage. The store must
serve these access patterns:

- the latest N measurements of one vehicle, in one query (FR-05);
- one write per message, keyed by its identity (`vehicle_id`, `message_type`, `window_start`, plus the trigger of
  an event; `docs/simulator-spec.md`, section 5). The write is idempotent: a duplicate from a transport, Kinesis or
  Lambda retry is skipped, and a record with a known identity but other bytes is a conflict that keeps the first
  write and is logged (FR-17);
- the missing sequence numbers of a vehicle, computed in code from its stored items (`missing_seqs` in
  `pipeline/src/pipeline/query.py`);
- the fault codes and their status, stored with the periodic measurement (FR-18).

Development costs €0 (NFR-01), and between demos the store sits idle, so its cost when idle matters more than its
cost under load. Everything runs locally on LocalStack's Hobby plan first (ADR-001).

Facts checked on 2026-12-14:

- DynamoDB is included in the Hobby plan; RDS only in Base and Ultimate; Timestream (LiveAnalytics) only in
  Ultimate. Sources:
  - [LocalStack DynamoDB](https://docs.localstack.cloud/aws/services/dynamodb/)
  - [LocalStack RDS](https://docs.localstack.cloud/aws/services/rds/)
  - [LocalStack Timestream](https://docs.localstack.cloud/aws/services/timestream-query/)
- LocalStack has no page for Timestream for InfluxDB: `docs.localstack.cloud/aws/services/timestream-influxdb/`
  answers 404.
- Amazon Timestream for LiveAnalytics is closed to new customers, effective 6/20/25, and AWS points new customers to
  Timestream for InfluxDB
  ([availability change](https://docs.aws.amazon.com/timestream/latest/developerguide/AmazonTimestreamForLiveAnalytics-availability-change.html)).
  It is therefore not an option.

## Decision drivers

- The latest N measurements of one vehicle in one query
- An idempotent write per message without a read before it; on a conflict the first write is kept and the
  conflict logged (FR-17)
- No compute billed while the store is idle (NFR-01)
- Emulated on the LocalStack Hobby plan (ADR-001)
- An access policy limited to the function's own resources (NFR-04)

## Options considered

### Option A — DynamoDB, on-demand capacity
- Pros:
  - **The key design serves the main read.** Partition key `vehicle_id`; sort key `sk`, which is `M#<window_start>`
    for a periodic message, `E#<window_start>#<signal>` for an event and `E#<window_start>#dtcs#<code>` for a DTC
    event. `window_start` has one fixed-width form, ISO 8601 UTC in whole milliseconds such as
    `2026-01-05T06:00:37.000Z` (`docs/simulator-spec.md`, section 5), so within one prefix the lexical order of a
    vehicle's keys is their time order. Across prefixes it is not: every `E#` key sorts before every `M#` key. The
    query therefore stays inside the `M#` prefix, and the latest N measurements are one `Query`:
    `begins_with(sk, "M#")`, descending order, `Limit` N (`latest_measurements`).
  - **Duplicates and conflicts are decided in one call.** A conditional `PutItem` (`attribute_not_exists` on the
    partition key) with `ReturnValuesOnConditionCheckFailure = ALL_OLD` returns the stored item when the identity
    exists: the same payload SHA-256 means a duplicate, another one a conflict.
    `tests/integration/test_ingestion_idempotence.py` checks it on LocalStack 2026.9.1; it passed in CI run
    49356744927.
  - **No idle compute.** On-demand mode is billed per read or write request, with no idle capacity to pay for
    ([on-demand capacity mode](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/on-demand-capacity-mode.html)).
    Stored data is billed per GB-month ([DynamoDB on-demand pricing](https://aws.amazon.com/dynamodb/pricing/on-demand/)).
  - Included in the Hobby plan.
- Cons:
  - **No query across vehicles.** The key cannot serve one, such as every vehicle with a confirmed code; it would
    take a scan or a global secondary index.
  - No SQL and no server-side aggregation: counts and rates are computed in code.
  - Numbers are stored as DynamoDB numbers and read back as `Decimal`.

### Option B — Amazon RDS for PostgreSQL
- Pros:
  - SQL, including queries across vehicles and aggregations.
  - A unique key on the message identity gives the same idempotence.
- Cons:
  - Billed on DB instance hours while the instance exists, whether or not data arrives
    ([DB instance billing](https://docs.aws.amazon.com/AmazonRDS/latest/UserGuide/User_DBInstanceBilling.html)).
  - Not in the Hobby plan, so it cannot be tested locally.

### Option C — Amazon Timestream for InfluxDB
- Pros: a managed time-series engine, open to new customers. It offers InfluxDB 2 on DB instances
  ([Timestream for InfluxDB](https://docs.aws.amazon.com/timestream/latest/developerguide/timestream-for-influxdb.html))
  and InfluxDB 3, Core or Enterprise, on clusters
  ([Timestream for InfluxDB 3](https://docs.aws.amazon.com/timestream/latest/developerguide/influxdb3.html)).
- Cons:
  - **Billed by the hour on both versions.** InfluxDB 2 on DB instance hours and InfluxDB 3 on DB cluster node
    hours, in 1-second increments with a minimum of 10 minutes (the two pages above).
  - **No LocalStack page.**
  - **The first write is not protected, on both versions.** A point written twice with the same identity
    (measurement or table, tag set and timestamp) is merged into the stored point:
    - InfluxDB 2 keeps the new value of every field written twice
      ([duplicate points, v2](https://docs.influxdata.com/influxdb/v2/write-data/best-practices/duplicate-points/));
    - InfluxDB 3 Core does not guarantee which value is kept
      ([line protocol, "Duplicate points"](https://docs.influxdata.com/influxdb3/core/reference/line-protocol/)).

    A conflicting record could therefore silently replace the first write, against FR-17.

## Decision

We choose **Option A**. It is the only option that:
- serves the latest N measurements of a vehicle in one query;
- writes each message idempotently in one call, keeping the first write and logging a conflict;
- bills no compute while idle;
- runs on the Hobby plan.

The accepted trade-off is that a query across vehicles is not served by the key.

### Access policy of `vtda-ingest` (NFR-04 review)

The function has its own role, trusted by `lambda.amazonaws.com` only, with one inline policy
(`infra/modules/lambda/iam.tf`). Each action is scoped to the function's own log group, the stream, the
table or the dead-letter queue.

| Action | Resource | Why it is needed |
| --- | --- | --- |
| `logs:CreateLogStream` | the function's log group, `:log-stream:*` | Lambda writes each execution environment's logs to a stream of its own |
| `logs:PutLogEvents` | the function's log group, `:log-stream:*` | writing the log lines, the Embedded Metric Format counts included |
| `kinesis:DescribeStream` | the stream | required for a Kinesis event source mapping ([Lambda and Kinesis](https://docs.aws.amazon.com/lambda/latest/dg/services-kinesis-create.html)) |
| `kinesis:DescribeStreamSummary` | the stream | same page |
| `kinesis:GetRecords` | the stream | same page |
| `kinesis:GetShardIterator` | the stream | same page |
| `kinesis:ListShards` | the stream | same page |
| `dynamodb:PutItem` | the table | the conditional write, the only DynamoDB call the function makes |
| `sqs:SendMessage` | the dead-letter queue | the function sends each record it rejects, and Lambda sends the mapping's failure records with the function's role ([on-failure destinations](https://docs.aws.amazon.com/lambda/latest/dg/kinesis-on-failure-destination.html)) |

| Action | Basis |
| --- | --- |
| `kinesis:SubscribeToShard` | Its resource type is a consumer, for enhanced fan-out ([Kinesis actions](https://docs.aws.amazon.com/service-authorization/latest/reference/list_amazonkinesis.html)); the project has no such consumer |
| `kinesis:ListStreams` | The Lambda and Kinesis page says event source mappings do not need it; it takes no resource, so it could only be granted on `*` |
| `logs:CreateLogGroup` | Terraform creates the log group. The [Lambda logging page](https://docs.aws.amazon.com/lambda/latest/dg/monitoring-cloudwatchlogs.html) lists this action among the permissions to upload logs, so leaving it out is a choice that the AWS smoke test checks |
| `kms:Decrypt` | The stream is encrypted with the AWS managed key, which needs no custom IAM permission ([Kinesis and KMS](https://docs.aws.amazon.com/streams/latest/dev/permissions-user-key-KMS.html)) |
| `dynamodb:GetItem` | The [DynamoDB actions](https://docs.aws.amazon.com/service-authorization/latest/reference/list_amazondynamodb.html) list no other action for PutItem; the stored item comes back in the PutItem error |
| `sqs:GetQueueAttributes` | The on-failure destinations page asks only for `sqs:SendMessage` on an SQS queue; the AWS smoke test checks it |
| `sqs:GetQueueUrl` | Same page; the queue's URL is configuration |

The item that `ALL_OLD` returns is the function's own data, from the table it may already write. Checkov checks the
Terraform in `make lint` and the CI Lint job. LocalStack does not enforce IAM; the AWS smoke test later in M2
checks this policy on real AWS.

## Consequences

- **Positive:**
  - One DynamoDB call per record, with no read before it.
  - No request cost while idle: only the stored data is billed.
  - The same code and the same table definition run on LocalStack and on AWS.
- **Negative / accepted trade-offs:**
  - **No query across vehicles.** One, such as every vehicle with a confirmed code, needs a scan or a global
    secondary index.
  - **One table holds one fleet history, with no run identifier.** A rerun with the same dates gives duplicates,
    and sequence gaps are per vehicle, not per session.
  - **On a conflict the first write wins** and the function logs the conflict. The conflicting record also
    goes to the dead-letter queue ([ADR-004](004-ingestion-error-handling.md)).
- **Follow-up:**
  - The AWS smoke test later in M2: the policy above, `logs:CreateLogGroup` included.
  - Processing errors and conflicting records (FR-19): [ADR-004](004-ingestion-error-handling.md).
  - The vehicle data tool (M5) reads through `latest_measurements`.

## Business view

While no vehicle sends data, the store costs only the data it holds, billed per GB-month, and it costs nothing on a
developer's laptop. Each message is stored once, even when the network delivers it twice. The price is that
fleet-wide questions, such as which vehicles have a confirmed fault, will need extra work when they are asked.

## Revisit when

- A run or session identifier (ECU start, counter back to 0) is needed for a real use, such as gaps per session or
  several runs side by side for a demo.
- A query across vehicles is needed that the key design cannot serve.
