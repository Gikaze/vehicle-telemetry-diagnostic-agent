"""The ingestion handler: one conditional PutItem per record. On a failed condition the stored item
decides between a duplicate (same payload SHA-256, skipped) and a conflict (another SHA-256: the
stored item stays, one structured line is logged).

Errors (FR-19, issue #22). A permanent error (an invalid record, a ValidationException, a conflict)
sends the record to the dead-letter queue and the next record is processed. Any other error stops
the invocation at its record, whose sequence number is returned in batchItemFailures. Each
invocation logs its counts as one Embedded Metric Format line; the clients are created on the first
call, never at import.

AWS calls are stubbed with botocore's Stubber on clients built without any profile or ~/.aws file.
A call without a stub raises inside the handler, which reports it as a retryable error: so each test
compares the failed sequence number and the calls made, and does not expect an exception. Expected
requests, messages and lines are written here from the issues and the EMF specification; the item
sent is compared by value (Decimal), not by number text.
"""

import base64
import contextlib
import datetime
import hashlib
import io
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import boto3
import botocore
import botocore.session
import pytest
from boto3.dynamodb.types import TypeDeserializer
from botocore.exceptions import EndpointConnectionError
from botocore.stub import ANY, Stubber

from pipeline import handler as handler_module
from pipeline.handler import (
    Counts,
    Ingestor,
    cold_start_line,
    decide,
    emf_line,
    queue_message,
)

TABLE = "vtda-telemetry"
QUEUE_URL = "https://sqs.eu-central-1.amazonaws.com/000000000000/vtda-ingest-dlq"
ARRIVAL = 1765357686.987
NOW = datetime.datetime(2026, 12, 10, 9, 8, 7, 123000, tzinfo=datetime.UTC)
PERIODIC = (
    b'{"message_type":"periodic","schema_version":1,"vehicle_id":"VAN-003","seq":12,'
    b'"window_start":"2026-01-05T06:00:37.000Z","window_s":10.0,'
    b'"signals":{"coolant_temp":{"mean":88.5,"min":88.0,"max":89.0,"last":0.1}},'
    b'"dtcs":[{"code":"P0117","ecu":"ecm","test_failed":true,"pending":true,"confirmed":false,'
    b'"warning_indicator":false,"failed_cycles":1,"first_failed":"2026-01-05T06:00:31.200Z"}]}'
)
# The same identity with other bytes (one statistic changed).
OTHER_BYTES = PERIODIC.replace(b'"mean":88.5', b'"mean":88.6')
EXPECTED_ITEM = {
    "message_type": "periodic",
    "schema_version": Decimal(1),
    "vehicle_id": "VAN-003",
    "seq": Decimal(12),
    "window_start": "2026-01-05T06:00:37.000Z",
    "window_s": Decimal("10.0"),
    "signals": {
        "coolant_temp": {
            "mean": Decimal("88.5"),
            "min": Decimal("88.0"),
            "max": Decimal("89.0"),
            "last": Decimal("0.1"),
        }
    },
    "dtcs": [
        {
            "code": "P0117",
            "ecu": "ecm",
            "test_failed": True,
            "pending": True,
            "confirmed": False,
            "warning_indicator": False,
            "failed_cycles": Decimal(1),
            "first_failed": "2026-01-05T06:00:31.200Z",
        }
    ],
    "sk": "M#2026-01-05T06:00:37.000Z",
    "payload_sha256": hashlib.sha256(PERIODIC).hexdigest(),
    "ingested_at": "2026-12-10T09:08:07.123Z",
}
CONDITIONAL = {
    "TableName": TABLE,
    "Item": ANY,
    "ConditionExpression": "attribute_not_exists(vehicle_id)",
    "ReturnValuesOnConditionCheckFailure": "ALL_OLD",
}


def aws_client(service: str) -> Any:
    """A client with dummy settings only: no profile, no config or credentials file."""
    session = botocore.session.Session(session_vars={"profile": (None, None, None, None)})
    session.set_config_variable("config_file", os.devnull)
    session.set_config_variable("credentials_file", os.devnull)
    return boto3.session.Session(botocore_session=session).client(
        service,
        region_name="eu-central-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )


def sequence_number(position: int) -> str:
    return f"4959033827149025660855969253836157109592157598913658{position:04d}"


def record(data: bytes, position: int = 1) -> dict[str, Any]:
    """The Kinesis record at `position` (from 1) of a Lambda event, as the event source mapping
    delivers it."""
    return {
        "kinesis": {
            "kinesisSchemaVersion": "1.0",
            "partitionKey": "VAN-003",
            "sequenceNumber": sequence_number(position),
            "data": base64.b64encode(data).decode("ascii"),
            "approximateArrivalTimestamp": ARRIVAL,
        },
        "eventSource": "aws:kinesis",
        "eventID": f"shardId-000000000000:{sequence_number(position)}",
    }


def valid(seq: int) -> bytes:
    """A valid message, told apart by its seq."""
    return PERIODIC.replace(b'"seq":12', b'"seq":%d' % seq)


def expected_message(
    data: bytes, position: int, reason: str, detail: str, **more: Any
) -> dict[str, Any]:
    """The queue message of issue #22 (D4) for the record at `position`."""
    return {
        "reason": reason,
        "detail": detail,
        "event_id": f"shardId-000000000000:{sequence_number(position)}",
        "sequence_number": sequence_number(position),
        "partition_key": "VAN-003",
        "approximate_arrival": ARRIVAL,
        "payload_sha256": hashlib.sha256(data).hexdigest(),
        "payload_base64": base64.b64encode(data).decode("ascii"),
        **more,
    }


def line_of(call: str) -> str:
    """The place of the only line of handler.py that holds `call`, read from the file's text."""
    path = Path(handler_module.__file__)
    found = [n for n, line in enumerate(path.read_text().splitlines(), start=1) if call in line]
    assert len(found) == 1, f"{call} is on lines {found}"
    return f"handler.py:{found[0]}"


def stored(data: bytes) -> dict[str, Any]:
    """The item stored for `data`, as DynamoDB returns it (typed attribute values)."""
    return {
        "vehicle_id": {"S": "VAN-003"},
        "sk": {"S": "M#2026-01-05T06:00:37.000Z"},
        "payload_sha256": {"S": hashlib.sha256(data).hexdigest()},
        "ingested_at": {"S": "2026-12-01T00:00:00.000Z"},
    }


class Harness:
    """An Ingestor with both clients stubbed; `sent` and `messages` hold the requests it made."""

    def __init__(self) -> None:
        self.dynamodb = aws_client("dynamodb")
        self.sqs = aws_client("sqs")
        self.table = Stubber(self.dynamodb)
        self.queue = Stubber(self.sqs)
        self.sent: list[dict[str, Any]] = []
        self.messages: list[str] = []
        self.put_raises: dict[int, Exception] = {}
        self.dynamodb.meta.events.register("provide-client-params.dynamodb.PutItem", self._put)
        self.sqs.meta.events.register("provide-client-params.sqs.SendMessage", self._send)
        self.out = io.StringIO()
        self.ingestor = Ingestor(
            self.dynamodb, self.sqs, TABLE, QUEUE_URL, now=lambda: NOW, out=self.out
        )

    def _put(self, params: dict[str, Any], **_: Any) -> None:
        self.sent.append(params)
        if len(self.sent) in self.put_raises:
            raise self.put_raises[len(self.sent)]

    def _send(self, params: dict[str, Any], **_: Any) -> None:
        self.messages.append(params["MessageBody"])

    def stores(self, times: int = 1) -> None:
        for _ in range(times):
            self.table.add_response("put_item", {}, CONDITIONAL)

    def put_fails(self, code: str, message: str = "", **modeled_fields: Any) -> None:
        self.table.add_client_error(
            "put_item",
            service_error_code=code,
            service_message=message,
            http_status_code=400,
            expected_params=CONDITIONAL,
            modeled_fields=modeled_fields or None,
        )

    def condition_fails(self, stored_item: dict[str, Any]) -> None:
        self.put_fails("ConditionalCheckFailedException", Item=stored_item)

    def queues(self) -> None:
        expected = {"QueueUrl": QUEUE_URL, "MessageBody": ANY}
        self.queue.add_response("send_message", {"MessageId": "1"}, expected)

    def send_fails(self, code: str = "AccessDenied", message: str = "") -> None:
        self.queue.add_client_error(
            "send_message",
            service_error_code=code,
            service_message=message,
            http_status_code=403,
            expected_params={"QueueUrl": QUEUE_URL, "MessageBody": ANY},
        )

    @contextlib.contextmanager
    def active(self) -> Iterator[None]:
        with self.table, self.queue:
            yield

    def ingest(self, *data: bytes) -> tuple[Counts, str | None]:
        with self.active():
            return self.ingestor.ingest(
                [record(one, position) for position, one in enumerate(data, start=1)]
            )

    def sent_seqs(self) -> list[int]:
        return [int(request["Item"]["seq"]["N"]) for request in self.sent]

    def queued(self) -> list[dict[str, Any]]:
        return [json.loads(body) for body in self.messages]

    def lines(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self.out.getvalue().splitlines()]


def values(item: dict[str, Any]) -> dict[str, Any]:
    deserializer = TypeDeserializer()
    return {name: deserializer.deserialize(value) for name, value in item.items()}


@pytest.fixture
def harness() -> Harness:
    return Harness()


def test_a_new_record_is_written_once_under_the_condition(harness: Harness) -> None:
    harness.stores()
    counts, failed = harness.ingest(PERIODIC)
    assert failed is None
    assert counts == Counts(ingested=1, duplicates=0, conflicts=0, rejected=0, failed=0)
    assert [values(request["Item"]) for request in harness.sent] == [EXPECTED_ITEM]
    assert harness.lines() == []


def test_a_duplicate_is_skipped_without_error(harness: Harness) -> None:
    """Not a failure, and never sent to the queue."""
    harness.condition_fails(stored(PERIODIC))
    counts, failed = harness.ingest(PERIODIC)
    assert harness.messages == []
    assert failed is None
    assert counts == Counts(ingested=0, duplicates=1, conflicts=0, rejected=0, failed=0)
    assert harness.lines() == []


CONFLICT_LINE = {
    "event": "conflict",
    "vehicle_id": "VAN-003",
    "message_type": "periodic",
    "window_start": "2026-01-05T06:00:37.000Z",
    "sk": "M#2026-01-05T06:00:37.000Z",
    "stored_sha256": hashlib.sha256(PERIODIC).hexdigest(),
    "received_sha256": hashlib.sha256(OTHER_BYTES).hexdigest(),
}


def test_a_conflict_keeps_the_stored_item_and_queues_the_record(harness: Harness) -> None:
    harness.condition_fails(stored(PERIODIC))
    harness.queues()
    harness.stores()
    counts, failed = harness.ingest(OTHER_BYTES, valid(13))
    # One PutItem per record: nothing tries to replace the stored item.
    assert harness.sent_seqs() == [12, 13]
    assert harness.queued() == [
        expected_message(
            OTHER_BYTES,
            1,
            "conflict",
            "ConditionalCheckFailedException",
            stored_sha256=hashlib.sha256(PERIODIC).hexdigest(),
        )
    ]
    assert failed is None
    assert counts == Counts(ingested=1, duplicates=0, conflicts=1, rejected=0, failed=0)
    assert harness.lines()[0] == CONFLICT_LINE


def test_a_conflict_that_cannot_be_queued_is_still_logged(harness: Harness) -> None:
    """It is retried, so it is not counted as a conflict yet."""
    harness.condition_fails(stored(PERIODIC))
    harness.send_fails()
    counts, failed = harness.ingest(OTHER_BYTES, valid(13))
    assert harness.lines()[0] == CONFLICT_LINE
    assert counts == Counts(ingested=0, duplicates=0, conflicts=0, rejected=0, failed=1)
    assert failed == sequence_number(1)
    assert harness.sent_seqs() == [12]


def with_window_s(value: bytes) -> bytes:
    return PERIODIC.replace(b'"window_s":10.0', b'"window_s":' + value)


INVALID = {
    "not-utf8": (b"\xff not JSON", "the record is not readable JSON: UnicodeDecodeError"),
    "not-json": (b"{not JSON", "the record is not readable JSON: JSONDecodeError"),
    "bad-seq": (
        PERIODIC.replace(b'"seq":12', b'"seq":-1'),
        "seq must be a non-negative integer",
    ),
    "39-digits": (with_window_s(b"1" * 39), "a number does not convert: Inexact"),
    "1e999": (with_window_s(b"1e999"), "a number does not convert: Overflow"),
    "exponent-python-cannot-read": (
        with_window_s(b"1e99999999999999999999"),
        "the record is not readable JSON: InvalidOperation",
    ),
    "4301-digit-integer": (
        with_window_s(b"1" * 4301),
        "the record is not readable JSON: ValueError",
    ),
    "33-levels": (
        with_window_s(b"[" * 33 + b"]" * 33),
        "values are nested more than 32 levels deep",
    ),
    "lone-surrogate": (
        with_window_s(b'"\\ud800"'),
        "a string of the record is not valid UTF-8",
    ),
}


@pytest.mark.parametrize(("data", "detail"), INVALID.values(), ids=INVALID)
def test_an_invalid_record_is_queued_and_the_next_one_is_stored(
    harness: Harness, data: bytes, detail: str
) -> None:
    harness.queues()
    harness.stores()
    counts, failed = harness.ingest(data, valid(13))
    assert harness.queued() == [expected_message(data, 1, "invalid_record", detail)]
    assert harness.sent_seqs() == [13]
    assert failed is None
    assert counts == Counts(ingested=1, duplicates=0, conflicts=0, rejected=1, failed=0)


def test_a_record_dynamodb_refuses_is_queued_and_the_next_one_is_stored(harness: Harness) -> None:
    """The detail is the error code: the service's message may quote the item."""
    harness.put_fails("ValidationException", "SECRET: item size has exceeded the maximum")
    harness.queues()
    harness.stores()
    counts, failed = harness.ingest(PERIODIC, valid(13))
    assert harness.queued() == [
        expected_message(PERIODIC, 1, "refused_by_dynamodb", "ValidationException")
    ]
    assert harness.sent_seqs() == [12, 13]
    assert failed is None
    assert counts == Counts(ingested=1, duplicates=0, conflicts=0, rejected=1, failed=0)


RETRYABLE_CODES = [
    "ProvisionedThroughputExceededException",
    "ThrottlingException",
    "ResourceNotFoundException",
    "AccessDeniedException",
    "InternalServerError",
    "ConditionalCheckFailedException",  # without the stored item: neither duplicate nor conflict
]
RETRYABLE_EXCEPTIONS = [
    EndpointConnectionError(endpoint_url="http://localhost:4566"),
    RecursionError("raised by the client, not by json.loads"),
]


@pytest.mark.parametrize(
    "error",
    [*RETRYABLE_CODES, *RETRYABLE_EXCEPTIONS],
    ids=[*RETRYABLE_CODES, *(type(error).__name__ for error in RETRYABLE_EXCEPTIONS)],
)
def test_a_retryable_error_stops_at_its_record(harness: Harness, error: str | Exception) -> None:
    """Record 3 of 4: the first two stay stored, nothing is called for the fourth."""
    harness.stores(2)
    if isinstance(error, str):
        harness.put_fails(error)
    else:
        harness.put_raises[3] = error
    counts, failed = harness.ingest(valid(1), valid(2), valid(3), valid(4))
    assert failed == sequence_number(3)
    assert harness.sent_seqs() == [1, 2, 3]
    assert harness.messages == []
    assert counts == Counts(ingested=2, duplicates=0, conflicts=0, rejected=0, failed=1)


def test_a_failed_send_is_retryable(harness: Harness) -> None:
    """No silent loss: the record is not counted as rejected, and the next one waits."""
    harness.stores()
    harness.send_fails()
    counts, failed = harness.ingest(valid(1), b"{not JSON", valid(3))
    assert failed == sequence_number(2)
    assert harness.sent_seqs() == [1]
    assert counts == Counts(ingested=1, duplicates=0, conflicts=0, rejected=0, failed=1)


def test_a_rejected_record_is_logged_without_its_payload(harness: Harness) -> None:
    harness.queues()
    harness.ingest(b"{not JSON")
    assert harness.lines() == [
        {
            "event": "rejected",
            "reason": "invalid_record",
            "detail": "the record is not readable JSON: JSONDecodeError",
            "event_id": f"shardId-000000000000:{sequence_number(1)}",
            "sequence_number": sequence_number(1),
            "payload_sha256": hashlib.sha256(b"{not JSON").hexdigest(),
        }
    ]


def test_a_failed_put_is_logged_with_its_operation_and_place(harness: Harness) -> None:
    """Never the exception's message, which may quote the item."""
    harness.put_fails("ResourceNotFoundException", "SECRET")
    harness.ingest(PERIODIC)
    assert harness.lines() == [
        {
            "event": "failed",
            "sequence_number": sequence_number(1),
            "error": "ResourceNotFoundException",
            "code": "ResourceNotFoundException",
            "operation": "PutItem",
            "location": line_of(".put_item("),
        }
    ]


def test_a_failed_send_is_logged_with_its_operation_and_place(harness: Harness) -> None:
    harness.send_fails("AccessDenied", "SECRET")
    harness.ingest(b"{not JSON")
    assert harness.lines() == [
        {
            "event": "failed",
            "sequence_number": sequence_number(1),
            "error": "ClientError",
            "code": "AccessDenied",
            "operation": "SendMessage",
            "location": line_of(".send_message("),
        }
    ]


def test_a_connection_error_is_logged_without_code_and_operation(harness: Harness) -> None:
    harness.put_raises[1] = EndpointConnectionError(endpoint_url="http://localhost:4566")
    harness.ingest(PERIODIC)
    assert harness.lines() == [
        {
            "event": "failed",
            "sequence_number": sequence_number(1),
            "error": "EndpointConnectionError",
            "code": None,
            "operation": None,
            "location": line_of(".put_item("),
        }
    ]


def test_a_message_over_the_queue_limit_leaves_the_payload_out() -> None:
    """1,048,576 bytes is the largest body SQS takes, and the queue's maximum message size."""
    data = b"\x00" * 700_000
    empty = len(json.dumps(expected_message(data, 1, "invalid_record", "")))
    largest = "x" * (1_048_576 - empty)

    body = queue_message(record(data), data, "invalid_record", largest)
    assert json.loads(body) == expected_message(data, 1, "invalid_record", largest)
    assert len(body.encode()) == 1_048_576

    body = queue_message(record(data), data, "invalid_record", largest + "x")
    assert json.loads(body) == {
        **expected_message(data, 1, "invalid_record", largest + "x"),
        "payload_base64": None,
        "payload_bytes": 700_000,
    }


def test_a_message_is_ascii_whatever_the_partition_key() -> None:
    """SQS refuses some characters; escaped in JSON, every one of them passes."""
    received = record(PERIODIC)
    received["kinesis"]["partitionKey"] = "\x01\u00e9\uffff"
    body = queue_message(received, PERIODIC, "invalid_record", "detail")
    assert body.isascii()
    assert json.loads(body)["partition_key"] == "\x01\u00e9\uffff"


def test_counts_cover_a_mixed_batch(harness: Harness) -> None:
    """Three stored, a conflict, an invalid record, one DynamoDB refuses, then a throttled write
    that stops the batch before its last record."""
    harness.stores(3)
    harness.condition_fails(stored(PERIODIC))
    harness.queues()  # the conflict
    harness.queues()  # the invalid record
    harness.put_fails("ValidationException")
    harness.queues()
    harness.put_fails("ThrottlingException")
    counts, failed = harness.ingest(
        valid(1), valid(2), valid(3), OTHER_BYTES, b"{not JSON", valid(6), valid(7), valid(8)
    )
    assert counts == Counts(ingested=3, duplicates=0, conflicts=1, rejected=2, failed=1)
    assert failed == sequence_number(7)


def test_decide_compares_the_payload_hashes() -> None:
    same = hashlib.sha256(PERIODIC).hexdigest()
    other = hashlib.sha256(OTHER_BYTES).hexdigest()
    assert decide(same, stored(PERIODIC)) == "duplicate"
    assert decide(other, stored(PERIODIC)) == "conflict"


def test_emf_line_follows_the_embedded_metric_format() -> None:
    counts = Counts(ingested=7, duplicates=2, conflicts=1, rejected=3, failed=4)
    line = emf_line(counts, "vtda-ingest", 1765357687123)
    assert line == {
        "_aws": {
            "Timestamp": 1765357687123,
            "CloudWatchMetrics": [
                {
                    "Namespace": "VTDA/Pipeline",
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
        "FunctionName": "vtda-ingest",
        "Ingested": 7,
        "Duplicates": 2,
        "Conflicts": 1,
        "Rejected": 3,
        "Failed": 4,
    }


def test_cold_start_line_names_the_sdk_versions() -> None:
    assert cold_start_line() == {
        "event": "cold_start",
        "boto3": boto3.__version__,
        "botocore": botocore.__version__,
    }


EVENT = {"Records": [record(valid(1), 1), record(valid(2), 2)]}
CONTEXT = SimpleNamespace(function_name="vtda-ingest")


@pytest.fixture
def deployed(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> Harness:
    """The harness behind the entry point, with the function's environment."""
    monkeypatch.setenv("TABLE_NAME", TABLE)
    monkeypatch.setenv("DLQ_URL", QUEUE_URL)
    clients = {"dynamodb": harness.dynamodb, "sqs": harness.sqs}
    monkeypatch.setattr(handler_module, "client", clients.__getitem__)
    return harness


def test_handler_ingests_the_event_and_logs_one_emf_line(
    deployed: Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    deployed.stores(2)
    with deployed.active():
        result = handler_module.handler(EVENT, CONTEXT)
    assert result == {"batchItemFailures": []}
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(lines) == 1
    assert lines[0]["_aws"]["CloudWatchMetrics"][0]["Namespace"] == "VTDA/Pipeline"
    assert (lines[0]["Ingested"], lines[0]["Failed"]) == (2, 0)


def test_handler_reports_the_failed_record_and_still_logs_the_counts(
    deployed: Harness, capsys: pytest.CaptureFixture[str]
) -> None:
    deployed.stores()
    deployed.put_fails("ThrottlingException")
    with deployed.active():
        result = handler_module.handler(EVENT, CONTEXT)
    assert result == {"batchItemFailures": [{"itemIdentifier": sequence_number(2)}]}
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line.get("event", "metrics") for line in lines] == ["failed", "metrics"]
    assert (lines[1]["Ingested"], lines[1]["Failed"]) == (1, 1)


def test_handler_sends_a_rejected_record_to_the_configured_queue(deployed: Harness) -> None:
    deployed.queues()
    with deployed.active():
        result = handler_module.handler({"Records": [record(b"{not JSON")]}, CONTEXT)
    assert result == {"batchItemFailures": []}
    assert len(deployed.messages) == 1


@pytest.fixture
def created(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, Any]]]:
    """The clients the handler creates, from an empty cache."""
    calls: list[dict[str, Any]] = []

    def client(service: str, **kwargs: Any) -> object:
        calls.append({"service": service, **kwargs})
        return object()

    monkeypatch.setattr(handler_module.boto3, "client", client)
    handler_module.client.cache_clear()
    yield calls
    handler_module.client.cache_clear()


def test_each_client_is_created_on_the_first_call_and_reused(
    created: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://localhost:4566")
    for service in ("dynamodb", "sqs", "dynamodb", "sqs"):
        handler_module.client(service)
    assert created == [
        {"service": "dynamodb", "endpoint_url": "http://localhost:4566"},
        {"service": "sqs", "endpoint_url": "http://localhost:4566"},
    ]


def test_without_an_endpoint_the_clients_use_the_default(
    created: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    handler_module.client("sqs")
    assert created == [{"service": "sqs", "endpoint_url": None}]


def test_import_needs_no_region() -> None:
    """Importing the handler creates no client, so it works without any AWS setting (no region,
    no profile; config and credentials files pointed at os.devnull, so ~/.aws is never read)."""
    environ = {
        name: value
        for name, value in os.environ.items()
        if name not in {"AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE", "AWS_DEFAULT_PROFILE"}
    }
    environ["AWS_CONFIG_FILE"] = os.devnull
    environ["AWS_SHARED_CREDENTIALS_FILE"] = os.devnull
    result = subprocess.run(
        [sys.executable, "-I", "-c", "import pipeline.handler"],
        env=environ,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[0])["event"] == "cold_start"
