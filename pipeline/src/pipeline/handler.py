"""The Lambda handler: Kinesis records to DynamoDB items, idempotently.

Each record is checked and keyed (message.py), then written with one PutItem under the condition
attribute_not_exists(vehicle_id), asking for the stored item if the condition fails
(ReturnValuesOnConditionCheckFailure = ALL_OLD; boto3 puts it in the error response's "Item"). A
failed condition is then:

- a duplicate if the stored payload_sha256 equals the record's: a transport, Kinesis or Lambda
  retry, skipped without error;
- a conflict otherwise: the stored item stays as it is (the first write wins), and one structured
  JSON line logs the identity and both hashes.

Errors are of two kinds (FR-19):

- permanent, the same bytes fail every time: a record that fails parsing, a check or the conversion
  of its numbers (invalid_record), one that PutItem answers with ValidationException
  (refused_by_dynamodb), and a conflict. The record goes to the dead-letter queue (DLQ_URL) with its
  bytes, and the next record is processed;
- retryable, everything else, a failed SendMessage included. The function stops at that record and
  returns its sequence number in batchItemFailures; Lambda retries from there. A record may
  therefore reach the queue more than once, with the same sequence_number.

Neither the message's detail field nor a log line holds the payload or the text of a service's
error, which may quote it. Each invocation logs its counts as one CloudWatch Embedded Metric Format
line in the VTDA/Pipeline namespace, after a retryable error too.

The function uses the boto3 of its runtime and logs its version once per cold start. Each client is
created on its first use, never at import, with the endpoint of AWS_ENDPOINT_URL when it is set
(LocalStack sets it in the function's environment) and the default endpoint otherwise.
"""

import base64
import datetime
import functools
import hashlib
import json
import os
import sys
import time
import traceback
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from decimal import DecimalException
from pathlib import Path
from typing import Any, Literal, TextIO

import boto3
import botocore
from boto3.dynamodb.types import TypeSerializer
from botocore.exceptions import ClientError

from pipeline.message import InvalidRecord, check, ingested_at_now, item, parse

NAMESPACE = "VTDA/Pipeline"
CONDITION = "attribute_not_exists(vehicle_id)"
CONDITION_FAILED = "ConditionalCheckFailedException"
REFUSED = "ValidationException"
# The largest message SQS takes, and the queue's max_message_size (infra/modules/sqs).
MAX_MESSAGE_BYTES = 1_048_576
PACKAGE = Path(__file__).parent


def cold_start_line() -> dict[str, str]:
    """The SDK versions of the runtime, logged once per cold start (D4)."""
    return {"event": "cold_start", "boto3": boto3.__version__, "botocore": botocore.__version__}


print(json.dumps(cold_start_line()), flush=True)


@dataclass
class Counts:
    """One invocation's counts. `rejected` leaves out the conflicts, which have their own count;
    `failed` is 1 if the invocation stopped on a retryable error."""

    ingested: int = 0
    duplicates: int = 0
    conflicts: int = 0
    rejected: int = 0
    failed: int = 0


def decide(received_sha256: str, stored_item: dict[str, Any]) -> Literal["duplicate", "conflict"]:
    """A failed condition's outcome, from the stored item (typed attribute values)."""
    if stored_item["payload_sha256"]["S"] == received_sha256:
        return "duplicate"
    return "conflict"


def conflict_line(stored: dict[str, Any], received: dict[str, Any]) -> dict[str, Any]:
    """The log line of a conflict: the identity, the stored and the received hashes."""
    return {
        "event": "conflict",
        "vehicle_id": received["vehicle_id"],
        "message_type": received["message_type"],
        "window_start": received["window_start"],
        "sk": received["sk"],
        "stored_sha256": stored["payload_sha256"]["S"],
        "received_sha256": received["payload_sha256"],
    }


def queue_message(
    record: dict[str, Any], data: bytes, reason: str, detail: str, stored_sha256: str | None = None
) -> str:
    """The dead-letter queue's message for a rejected record, `data` being its bytes as received.

    Over the queue's limit, payload_base64 is null and payload_bytes gives the size: the record can
    still be read from the stream by its sequence number."""
    kinesis = record["kinesis"]
    message = {
        "reason": reason,
        "detail": detail,
        "event_id": record["eventID"],
        "sequence_number": kinesis["sequenceNumber"],
        "partition_key": kinesis["partitionKey"],
        "approximate_arrival": kinesis["approximateArrivalTimestamp"],
        "payload_sha256": hashlib.sha256(data).hexdigest(),
        "payload_base64": base64.b64encode(data).decode("ascii"),
    }
    if stored_sha256 is not None:
        message["stored_sha256"] = stored_sha256
    body = json.dumps(message)  # ASCII: SQS takes every character, and len() is the size in bytes
    if len(body) > MAX_MESSAGE_BYTES:
        body = json.dumps({**message, "payload_base64": None, "payload_bytes": len(data)})
    return body


def failure_line(record: dict[str, Any], error: Exception) -> dict[str, Any]:
    """The log line of a retryable error: its class, the AWS error code and operation if it has
    them, and the last line of this package it went through. Never its message, which may quote
    the payload."""
    aws = error if isinstance(error, ClientError) else None
    frames = traceback.extract_tb(error.__traceback__)
    last = [frame for frame in frames if Path(frame.filename).is_relative_to(PACKAGE)][-1]
    return {
        "event": "failed",
        "sequence_number": record["kinesis"]["sequenceNumber"],
        "error": error.__class__.__name__,
        "code": aws and aws.response.get("Error", {}).get("Code"),
        "operation": aws and aws.operation_name,
        "location": f"{Path(last.filename).name}:{last.lineno}",
    }


def emf_line(counts: Counts, function_name: str, timestamp_ms: int) -> dict[str, Any]:
    """The counts of one invocation as an Embedded Metric Format document."""
    return {
        "_aws": {
            "Timestamp": timestamp_ms,
            "CloudWatchMetrics": [
                {
                    "Namespace": NAMESPACE,
                    "Dimensions": [["FunctionName"]],
                    "Metrics": [
                        {"Name": "Ingested", "Unit": "Count"},
                        {"Name": "Duplicates", "Unit": "Count"},
                        {"Name": "Conflicts", "Unit": "Count"},
                        {"Name": "Rejected", "Unit": "Count"},
                        {"Name": "Failed", "Unit": "Count"},
                    ],
                }
            ],
        },
        "FunctionName": function_name,
        "Ingested": counts.ingested,
        "Duplicates": counts.duplicates,
        "Conflicts": counts.conflicts,
        "Rejected": counts.rejected,
        "Failed": counts.failed,
    }


def attribute_values(received: dict[str, Any], serializer: TypeSerializer) -> dict[str, Any]:
    """The item as DynamoDB's typed attribute values; InvalidRecord if a number does not convert
    (more than 38 significant digits, or an exponent out of boto3's range)."""
    try:
        return {name: serializer.serialize(value) for name, value in received.items()}
    except DecimalException as error:
        raise InvalidRecord(f"a number does not convert: {error.__class__.__name__}") from None


class Ingestor:
    """Writes the records of one invocation to `table`, and those that can never be stored to the
    queue at `queue_url`."""

    def __init__(
        self,
        dynamodb: Any,
        sqs: Any,
        table: str,
        queue_url: str,
        now: Callable[[], datetime.datetime] | None = None,
        out: TextIO | None = None,
    ):
        self.dynamodb = dynamodb
        self.sqs = sqs
        self.table = table
        self.queue_url = queue_url
        self.now = now or (lambda: datetime.datetime.now(datetime.UTC))
        self.out = out or sys.stdout
        self.serializer = TypeSerializer()

    def ingest(self, records: Iterable[dict[str, Any]]) -> tuple[Counts, str | None]:
        """The counts, and the sequence number of the record a retryable error stopped at."""
        counts = Counts()
        for record in records:
            try:
                self._ingest(record, counts)
            except Exception as error:  # whatever is not known to be permanent may pass on a retry
                counts.failed = 1
                self._log(failure_line(record, error))
                return counts, record["kinesis"]["sequenceNumber"]
        return counts, None

    def _ingest(self, record: dict[str, Any], counts: Counts) -> None:
        """Store one record or reject it; an exception is a retryable error. A count goes up only
        once the record is dealt with, so a failed send leaves it to the retry."""
        data = base64.b64decode(record["kinesis"]["data"])
        try:
            message = parse(data)
            check(message)
            received = item(message, data, ingested_at_now(self.now()))
            values = attribute_values(received, self.serializer)
        except InvalidRecord as error:
            self._reject(record, data, "invalid_record", str(error))
            counts.rejected += 1
            return
        try:
            self.dynamodb.put_item(
                TableName=self.table,
                Item=values,
                ConditionExpression=CONDITION,
                ReturnValuesOnConditionCheckFailure="ALL_OLD",
            )
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code")
            if code == REFUSED:
                self._reject(record, data, "refused_by_dynamodb", code)
                counts.rejected += 1
                return
            if code != CONDITION_FAILED:
                raise
            if "Item" not in error.response:
                raise RuntimeError(
                    "the condition failed without the stored item: "
                    "ReturnValuesOnConditionCheckFailure is not supported here"
                ) from error
            stored = error.response["Item"]
            if decide(received["payload_sha256"], stored) == "duplicate":
                counts.duplicates += 1
                return
            self._log(conflict_line(stored, received))  # first: it stays visible if the send fails
            self._reject(record, data, "conflict", code, stored["payload_sha256"]["S"])
            counts.conflicts += 1
        else:
            counts.ingested += 1

    def _reject(
        self,
        record: dict[str, Any],
        data: bytes,
        reason: str,
        detail: str,
        stored_sha256: str | None = None,
    ) -> None:
        """Send the record to the dead-letter queue, then log it without its payload."""
        body = queue_message(record, data, reason, detail, stored_sha256)
        self.sqs.send_message(QueueUrl=self.queue_url, MessageBody=body)
        self._log(
            {
                "event": "rejected",
                "reason": reason,
                "detail": detail,
                "event_id": record["eventID"],
                "sequence_number": record["kinesis"]["sequenceNumber"],
                "payload_sha256": hashlib.sha256(data).hexdigest(),
            }
        )

    def _log(self, line: dict[str, Any]) -> None:
        print(json.dumps(line), file=self.out, flush=True)


@functools.cache
def client(service: str) -> Any:
    """The function's client for `service`, created on first use and reused by the container."""
    return boto3.client(service, endpoint_url=os.environ.get("AWS_ENDPOINT_URL") or None)


def handler(event: dict[str, Any], context: Any) -> dict[str, list[dict[str, str]]]:
    """The entry point (pipeline.handler.handler): ingest the event's Kinesis records. The answer
    is the event source mapping's partial batch response; an empty list is a full success."""
    ingestor = Ingestor(
        client("dynamodb"), client("sqs"), os.environ["TABLE_NAME"], os.environ["DLQ_URL"]
    )
    counts, failed = ingestor.ingest(event.get("Records", []))
    line = emf_line(counts, context.function_name, int(time.time() * 1000))
    print(json.dumps(line), flush=True)
    return {"batchItemFailures": [] if failed is None else [{"itemIdentifier": failed}]}
