# ADR-004: Reject permanent ingestion errors in the function, retry the others a limited number of times

- **Status:** Accepted
- **Date:** 2026-12-30
- **Milestone:** M2
- **Related requirements:** FR-04, FR-17, FR-19, NFR-01, NFR-04

## Context

The function `vtda-ingest` receives the records of the `vtda-telemetry` stream in batches, through a Kinesis event
source mapping. With the mapping's default settings, failed records are retried until they expire
([mapping parameters](https://docs.aws.amazon.com/lambda/latest/dg/services-kinesis-parameters.html)). One record that
can never be stored would therefore hold up every later record of its shard. FR-19 asks for the opposite: the bad
record ends in a dead-letter queue and the following records are processed.

What AWS documents, checked on 2026-12-30:

- With partial batch responses, the lowest sequence number the function returns is the checkpoint, and Lambda
  retries every record from there. Any result that is not a success is a complete failure, and the batch is retried
  ([partial batch response](https://docs.aws.amazon.com/lambda/latest/dg/services-kinesis-batchfailurereporting.html)).
- When the error handling measures fail, Lambda discards the records and continues with the next batches. It sends
  an SQS destination the metadata of the failed invocation only, and an S3 destination the whole invocation record
  ([on-failure destinations](https://docs.aws.amazon.com/lambda/latest/dg/kinesis-on-failure-destination.html)).

What these pages do not document:

- which records are discarded when the retries run out: the failed one alone, or everything from the checkpoint on;
- whether a partial failure uses up the retry quota;
- a delay or a backoff between retries. Comments in the code samples of the partial batch response page say only that
  Lambda "will immediately begin to retry".

What was observed on LocalStack 2026.9.1, which describes LocalStack only:

- everything from the checkpoint on is discarded when the retries run out, records never tried included;
- a partial failure uses up the retry quota, and the failure record then reaches the queue with a null
  `functionError`;
- the shard then moves on to the next records.

## Decision drivers

- A bad record neither stops its shard nor takes its neighbours with it (FR-19)
- The bytes of a rejected record are kept, and there is no loss without a trace
- Testable on the LocalStack Hobby plan (ADR-001)
- An access policy limited to the function's own resources (NFR-04)
- Nothing billed for error handling while there is no error (NFR-01)

## Options considered

### Option A — Mapping settings only, with batch bisection
- Pros:
  - No code: capped retries, `BisectBatchOnFunctionError` and an SQS destination are settings.
  - Bisection isolates a bad record, and splitting a batch does not consume the retry quota
    ([on-failure destinations](https://docs.aws.amazon.com/lambda/latest/dg/kinesis-on-failure-destination.html)).
- Cons:
  - The queue receives metadata only. The bytes must be read from the stream before they expire.
  - A record that can never be stored is still retried, although the result cannot change.
  - A conflict (FR-17) is not a function error, so it would not reach the queue.
  - LocalStack lists bisection as not implemented
    ([Lambda event source mappings](https://docs.localstack.cloud/aws/services/lambda/#behaviour-coverage)), so no
    local test could show it.

### Option B — The function rejects permanent errors, the mapping handles the rest
- Pros:
  - The queue receives each rejected record with its bytes and the reason.
  - The next record is processed in the same invocation, with no retry of the bad one.
  - Both paths run on LocalStack.
- Cons:
  - Code to write and maintain, and a list of permanent errors that must be right.
  - The function itself calls SQS, one more service it depends on.

### Option C — An S3 failure destination
- Pros: Lambda keeps the whole invocation record, without code in the function.
- Cons:
  - It keeps an invocation, not a record: finding the bad record is left to the reader.
  - It needs a bucket, and `s3:PutObject` and `s3:ListBucket` in the role
    ([on-failure destinations](https://docs.aws.amazon.com/lambda/latest/dg/kinesis-on-failure-destination.html)).
  - It is not the SQS queue that FR-19 asks for.

## Decision

We choose **Option B**. It is the only option that keeps the bytes of the bad record together with the reason, lets
the following records through without a retry, and can be tested on the Hobby plan.

### Permanent errors

The same bytes would fail every time. The function sends the record to the queue `vtda-ingest-dlq` and goes on with
the next one. There are exactly three reasons:

| Reason | When |
| --- | --- |
| `invalid_record` | the record fails parsing, an ingestion check or the conversion of its numbers |
| `refused_by_dynamodb` | `PutItem` answers `ValidationException`, for an item above the size limit for example |
| `conflict` | the identity is already stored with other bytes; the stored item stays unchanged (ADR-003) |

A duplicate, with the same bytes, is a success and is never sent to the queue. `invalid_record` also covers:

- **Numbers.** Any decimal error while a number is parsed or converted, and an integer too long for Python to read.
- **Nesting.** Values nested more than 32 levels deep, or too deep for the JSON parser. The message object is level 0,
  and a list or a map that is the value of a top-level attribute is level 1. AWS documents the limit of 32 levels
  ([DynamoDB limits](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/Constraints.html)) but not which
  level counts as the first.
- **Text.** A string or an object key that cannot be encoded in UTF-8. DynamoDB documents its strings as UTF-8
  ([data types](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/HowItWorks.NamingRulesDataTypes.html));
  what it does with a lone surrogate is undocumented.

Item size, key length and the range of the numbers that convert are left to DynamoDB, so they give
`refused_by_dynamodb`.

### Retryable errors

Everything else may pass on a retry: throttling, a service error, a missing permission, an unexpected exception, a
failed `SendMessage`. The function stops at that record and returns its sequence number in `batchItemFailures`. The
mapping retries 5 times. Five is a choice, not a calculation: the SDK already retries each call inside an invocation.

### Queue message

One JSON object per rejected record: `reason`, `detail` (the failed check or the error code, never the payload),
`event_id`, `sequence_number`, `partition_key`, `approximate_arrival`, `payload_sha256`, `payload_base64`, and
`stored_sha256` for a conflict. The bytes are in Base64 because a malformed record may not be text that SQS accepts.
If the body would exceed 1 MiB, the largest SQS message
([message quotas](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/quotas-messages.html)),
`payload_base64` is null and `payload_bytes` gives the size.

The queue also receives Lambda's own failure records, when the mapping gives up. The function's messages have a
`reason`; Lambda's have a `KinesisBatchInfo` and a `condition`. `functionError` does not tell them apart, since it can
be null.

### No batch bisection

`BisectBatchOnFunctionError` stays off. The function isolates bad records itself, so bisection would mainly help on a
crash or a timeout. It could not be tested locally either: LocalStack accepts the setting and returns it (observed on
2026.9.1), but lists it as not implemented
([Lambda event source mappings](https://docs.localstack.cloud/aws/services/lambda/#behaviour-coverage)).

## Consequences

- **Positive:**
  - A malformed record ends in the queue with its bytes, and the valid records around it are stored
    (`tests/integration/test_ingestion_errors.py`).
  - A conflicting record is kept in the queue as well as logged
    (`tests/integration/test_ingestion_idempotence.py`).
  - Each metrics line counts the rejected records (`Rejected`) and says whether the invocation stopped on a retryable
    error (`Failed`).
- **Negative / accepted trade-offs:**
  - **Delivery to the queue is at least once.** After a crash or a timeout the same record may be sent again, with the
    same `sequence_number`.
  - **A long outage loses records from the table.** If DynamoDB stays unavailable longer than the retries last, or if
    a permission or the table is missing, records are skipped. The queue then holds only their sequence range, and
    they can be read from the stream until its retention ends, 24 hours by default
    ([Kinesis retention](https://docs.aws.amazon.com/streams/latest/dev/kinesis-extended-retention.html)).
  - **A permanent error missing from the list is retried in vain.** The valid records behind it in the batch may then
    be skipped with it. The fix is to add the error to the list.
  - **A wrongly configured table rejects everything.** `ValidationException` has several causes
    ([DynamoDB errors](https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/Programming.Errors.html)). A
    table with other keys would send every record to the queue, with its bytes, and `Rejected` would rise.
  - **A connection that hangs is not a partial failure.** The SDK waits 60 seconds by default, to connect and to read
    ([botocore configuration](https://docs.aws.amazon.com/botocore/latest/reference/config.html)); the function's
    timeout is 30 seconds. Lambda stops the function before the SDK raises an error, so there is no `failed` line, no
    metrics line and no sequence number, and the whole batch is retried within the same limit. On a retry the records
    already stored are duplicates, and those already rejected are sent to the queue again. This follows from the two
    settings; it was not observed in a run. A refused connection is different: once the SDK's own retries are used
    up, it is an ordinary retryable error.
- **Follow-up:**
  - The AWS smoke test later in M2 checks the `sqs:SendMessage` permission, the number of invocations and the range of
    records discarded when the retries run out.
  - Replaying messages from the queue and raising alarms on it are not part of this decision.

## Business view

One corrupt message no longer holds up or erases the messages of other vehicles: it is set aside for 14 days, with the
reason, for a person to examine. The queue has no minimum fee and is billed per request
([SQS pricing](https://aws.amazon.com/sqs/pricing/)). The remaining risk is a long outage of the database: the
messages of that period must then be recovered from the stream before they expire.

## Revisit when

- Timeouts or crashes of the function appear in its logs: shorter SDK timeouts come first, then batch bisection.
- A `failed` log line shows a permanent error that is not in the list.
- The AWS smoke test shows retries or discarded records that differ from what LocalStack showed.
- Messages have to be replayed from the queue regularly.
