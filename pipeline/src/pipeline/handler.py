"""The Lambda handler: Kinesis records to DynamoDB items, idempotently (D8).

Each record is checked and keyed (message.py), then written with one PutItem under the condition
attribute_not_exists(vehicle_id), asking for the stored item if the condition fails
(ReturnValuesOnConditionCheckFailure = ALL_OLD; boto3 puts it in the error response's "Item"). A
failed condition is then:

- a duplicate if the stored payload_sha256 equals the record's: a transport, Kinesis or Lambda
  retry, skipped without error;
- a conflict otherwise: the stored item stays as it is (the first write wins), and one structured
  JSON line logs the identity and both hashes.

Any other error, and a record that fails a check, raises: until partial batch failure reporting
(FR-19), the whole batch fails and is retried. Each invocation logs its counts (ingested,
duplicates, conflicts) as one CloudWatch Embedded Metric Format line in the VTDA/Pipeline namespace.

The function uses the boto3 of its runtime and logs its version once per cold start. The client is
created on the first call, never at import, with the endpoint of AWS_ENDPOINT_URL when it is set
(LocalStack sets it in the function's environment) and the default endpoint otherwise.
"""

import base64
import datetime
import functools
import json
import os
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from decimal import DecimalException
from typing import Any, Literal, TextIO

import boto3
import botocore
from boto3.dynamodb.types import TypeSerializer
from botocore.exceptions import ClientError

from pipeline.message import InvalidRecord, check, ingested_at_now, item, parse

NAMESPACE = "VTDA/Pipeline"
CONDITION = "attribute_not_exists(vehicle_id)"
CONDITION_FAILED = "ConditionalCheckFailedException"


def cold_start_line() -> dict[str, str]:
    """The SDK versions of the runtime, logged once per cold start (D4)."""
    return {"event": "cold_start", "boto3": boto3.__version__, "botocore": botocore.__version__}


print(json.dumps(cold_start_line()), flush=True)


@dataclass
class Counts:
    ingested: int = 0
    duplicates: int = 0
    conflicts: int = 0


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
                    ],
                }
            ],
        },
        "FunctionName": function_name,
        "Ingested": counts.ingested,
        "Duplicates": counts.duplicates,
        "Conflicts": counts.conflicts,
    }


def attribute_values(received: dict[str, Any], serializer: TypeSerializer) -> dict[str, Any]:
    """The item as DynamoDB's typed attribute values; InvalidRecord if a number does not convert
    (more than 38 significant digits, or an exponent out of boto3's range)."""
    try:
        return {name: serializer.serialize(value) for name, value in received.items()}
    except DecimalException as error:
        raise InvalidRecord(f"a number does not convert: {error.__class__.__name__}") from None


class Ingestor:
    """Writes the records of one invocation to `table` with `client`."""

    def __init__(
        self,
        client: Any,
        table: str,
        now: Callable[[], datetime.datetime] | None = None,
        out: TextIO | None = None,
    ):
        self.client = client
        self.table = table
        self.now = now or (lambda: datetime.datetime.now(datetime.UTC))
        self.out = out or sys.stdout
        self.serializer = TypeSerializer()

    def ingest(self, records: Iterable[dict[str, Any]]) -> Counts:
        counts = Counts()
        for record in records:
            data = base64.b64decode(record["kinesis"]["data"])
            message = parse(data)
            check(message)
            received = item(message, data, ingested_at_now(self.now()))
            values = attribute_values(received, self.serializer)
            try:
                self.client.put_item(
                    TableName=self.table,
                    Item=values,
                    ConditionExpression=CONDITION,
                    ReturnValuesOnConditionCheckFailure="ALL_OLD",
                )
            except ClientError as error:
                if error.response.get("Error", {}).get("Code") != CONDITION_FAILED:
                    raise
                if "Item" not in error.response:
                    raise RuntimeError(
                        "the condition failed without the stored item: "
                        "ReturnValuesOnConditionCheckFailure is not supported here"
                    ) from error
                stored = error.response["Item"]
                if decide(received["payload_sha256"], stored) == "duplicate":
                    counts.duplicates += 1
                else:
                    counts.conflicts += 1
                    print(json.dumps(conflict_line(stored, received)), file=self.out, flush=True)
            else:
                counts.ingested += 1
        return counts


@functools.cache
def dynamodb_client() -> Any:
    """The function's DynamoDB client, created on the first call and reused by the container."""
    return boto3.client("dynamodb", endpoint_url=os.environ.get("AWS_ENDPOINT_URL") or None)


def handler(event: dict[str, Any], context: Any) -> None:
    """The entry point (pipeline.handler.handler): ingest the event's Kinesis records."""
    counts = Ingestor(dynamodb_client(), os.environ["TABLE_NAME"]).ingest(event.get("Records", []))
    line = emf_line(counts, context.function_name, int(time.time() * 1000))
    print(json.dumps(line), flush=True)
