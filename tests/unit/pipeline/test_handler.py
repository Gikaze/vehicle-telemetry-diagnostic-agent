"""The ingestion handler (D8): one conditional PutItem per record; on a failed condition the stored
item decides between a duplicate (same payload SHA-256, skipped) and a conflict (another SHA-256:
the stored item stays, one structured line is logged); each invocation logs its counts as one
Embedded Metric Format line; the DynamoDB client is created on the first call, never at import.

AWS calls are stubbed with botocore's Stubber on a client built without any profile or ~/.aws file.
Expected requests and lines are written here from the issue (D7, D8) and the EMF specification;
the item sent is compared by value (Decimal), not by number text.
"""

import base64
import datetime
import hashlib
import io
import json
import os
import subprocess
import sys
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import boto3
import botocore
import botocore.session
import pytest
from boto3.dynamodb.types import TypeDeserializer
from botocore.exceptions import ClientError
from botocore.stub import ANY, Stubber

from pipeline import handler as handler_module
from pipeline.handler import Counts, Ingestor, cold_start_line, decide, emf_line
from pipeline.message import InvalidRecord

TABLE = "vtda-telemetry"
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


def dynamodb_client() -> Any:
    """A DynamoDB client with dummy settings only: no profile, no config or credentials file."""
    session = botocore.session.Session(session_vars={"profile": (None, None, None, None)})
    session.set_config_variable("config_file", os.devnull)
    session.set_config_variable("credentials_file", os.devnull)
    return boto3.session.Session(botocore_session=session).client(
        "dynamodb",
        region_name="eu-central-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )


def record(data: bytes) -> dict[str, Any]:
    """A Kinesis record of a Lambda event, as the event source mapping delivers it."""
    return {"kinesis": {"data": base64.b64encode(data).decode("ascii"), "partitionKey": "VAN-003"}}


def stored(data: bytes) -> dict[str, Any]:
    """The item stored for `data`, as DynamoDB returns it (typed attribute values)."""
    return {
        "vehicle_id": {"S": "VAN-003"},
        "sk": {"S": "M#2026-01-05T06:00:37.000Z"},
        "payload_sha256": {"S": hashlib.sha256(data).hexdigest()},
        "ingested_at": {"S": "2026-12-01T00:00:00.000Z"},
    }


class Harness:
    def __init__(self) -> None:
        self.client = dynamodb_client()
        self.stubber = Stubber(self.client)
        self.sent: list[dict[str, Any]] = []
        self.client.meta.events.register("provide-client-params.dynamodb.PutItem", self._capture)
        self.out = io.StringIO()
        self.ingestor = Ingestor(self.client, TABLE, now=lambda: NOW, out=self.out)

    def _capture(self, params: dict[str, Any], **_: Any) -> None:
        self.sent.append(params)

    def condition_fails(self, stored_item: dict[str, Any]) -> None:
        self.stubber.add_client_error(
            "put_item",
            service_error_code="ConditionalCheckFailedException",
            service_message="The conditional request failed",
            http_status_code=400,
            expected_params=CONDITIONAL,
            modeled_fields={"Item": stored_item},
        )

    def lines(self) -> list[dict[str, Any]]:
        return [json.loads(line) for line in self.out.getvalue().splitlines()]


def values(item: dict[str, Any]) -> dict[str, Any]:
    deserializer = TypeDeserializer()
    return {name: deserializer.deserialize(value) for name, value in item.items()}


@pytest.fixture
def harness() -> Harness:
    return Harness()


def test_a_new_record_is_written_once_under_the_condition(harness: Harness) -> None:
    harness.stubber.add_response("put_item", {}, CONDITIONAL)
    with harness.stubber:
        counts = harness.ingestor.ingest([record(PERIODIC)])
        harness.stubber.assert_no_pending_responses()
    assert counts == Counts(ingested=1, duplicates=0, conflicts=0)
    assert len(harness.sent) == 1
    assert values(harness.sent[0]["Item"]) == EXPECTED_ITEM
    assert harness.lines() == []


def test_a_duplicate_is_skipped_without_error(harness: Harness) -> None:
    harness.condition_fails(stored(PERIODIC))
    with harness.stubber:
        counts = harness.ingestor.ingest([record(PERIODIC)])
        harness.stubber.assert_no_pending_responses()
    assert counts == Counts(ingested=0, duplicates=1, conflicts=0)
    assert harness.lines() == []


def test_a_conflict_keeps_the_stored_item_and_logs_both_hashes(harness: Harness) -> None:
    harness.condition_fails(stored(PERIODIC))
    with harness.stubber:
        counts = harness.ingestor.ingest([record(OTHER_BYTES)])
        # One PutItem only: nothing tries to replace the stored item.
        harness.stubber.assert_no_pending_responses()
    assert len(harness.sent) == 1
    assert counts == Counts(ingested=0, duplicates=0, conflicts=1)
    assert harness.lines() == [
        {
            "event": "conflict",
            "vehicle_id": "VAN-003",
            "message_type": "periodic",
            "window_start": "2026-01-05T06:00:37.000Z",
            "sk": "M#2026-01-05T06:00:37.000Z",
            "stored_sha256": hashlib.sha256(PERIODIC).hexdigest(),
            "received_sha256": hashlib.sha256(OTHER_BYTES).hexdigest(),
        }
    ]


def test_counts_cover_a_mixed_batch(harness: Harness) -> None:
    harness.stubber.add_response("put_item", {}, CONDITIONAL)
    harness.condition_fails(stored(PERIODIC))
    harness.condition_fails(stored(PERIODIC))
    with harness.stubber:
        counts = harness.ingestor.ingest([record(PERIODIC), record(PERIODIC), record(OTHER_BYTES)])
    assert counts == Counts(ingested=1, duplicates=1, conflicts=1)


def test_another_service_error_is_raised(harness: Harness) -> None:
    harness.stubber.add_client_error(
        "put_item",
        service_error_code="ProvisionedThroughputExceededException",
        http_status_code=400,
        expected_params=CONDITIONAL,
    )
    with harness.stubber, pytest.raises(ClientError):
        harness.ingestor.ingest([record(PERIODIC)])


def test_a_failed_condition_without_the_stored_item_raises(harness: Harness) -> None:
    """D8: without the old item there is no duplicate-or-conflict decision; no workaround."""
    harness.stubber.add_client_error(
        "put_item",
        service_error_code="ConditionalCheckFailedException",
        http_status_code=400,
        expected_params=CONDITIONAL,
    )
    with harness.stubber, pytest.raises(RuntimeError, match="without the stored item"):
        harness.ingestor.ingest([record(PERIODIC)])


def test_an_invalid_record_raises_before_any_call(harness: Harness) -> None:
    bad = PERIODIC.replace(b'"seq":12', b'"seq":-1')
    with harness.stubber, pytest.raises(InvalidRecord, match="seq"):
        harness.ingestor.ingest([record(bad)])
    assert harness.sent == []


def test_decide_compares_the_payload_hashes() -> None:
    same = hashlib.sha256(PERIODIC).hexdigest()
    other = hashlib.sha256(OTHER_BYTES).hexdigest()
    assert decide(same, stored(PERIODIC)) == "duplicate"
    assert decide(other, stored(PERIODIC)) == "conflict"


def test_emf_line_follows_the_embedded_metric_format() -> None:
    line = emf_line(Counts(ingested=7, duplicates=2, conflicts=1), "vtda-ingest", 1765357687123)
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
                    ],
                }
            ],
        },
        "FunctionName": "vtda-ingest",
        "Ingested": 7,
        "Duplicates": 2,
        "Conflicts": 1,
    }


def test_cold_start_line_names_the_sdk_versions() -> None:
    assert cold_start_line() == {
        "event": "cold_start",
        "boto3": boto3.__version__,
        "botocore": botocore.__version__,
    }


def test_handler_ingests_the_event_and_logs_one_emf_line(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("TABLE_NAME", TABLE)
    monkeypatch.setattr(handler_module, "dynamodb_client", lambda: harness.client)
    harness.stubber.add_response("put_item", {}, CONDITIONAL)
    with harness.stubber:
        result = handler_module.handler(
            {"Records": [record(PERIODIC)]}, SimpleNamespace(function_name="vtda-ingest")
        )
        harness.stubber.assert_no_pending_responses()
    assert result is None
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(lines) == 1
    assert lines[0]["_aws"]["CloudWatchMetrics"][0]["Namespace"] == "VTDA/Pipeline"
    assert (lines[0]["Ingested"], lines[0]["Duplicates"], lines[0]["Conflicts"]) == (1, 0, 0)


def test_the_client_is_created_on_the_first_call_and_reused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[dict[str, Any]] = []

    def client(service: str, **kwargs: Any) -> object:
        created.append({"service": service, **kwargs})
        return object()

    monkeypatch.setattr(handler_module.boto3, "client", client)
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://localhost:4566")
    handler_module.dynamodb_client.cache_clear()
    try:
        first = handler_module.dynamodb_client()
        second = handler_module.dynamodb_client()
    finally:
        handler_module.dynamodb_client.cache_clear()
    assert first is second
    assert created == [{"service": "dynamodb", "endpoint_url": "http://localhost:4566"}]


def test_without_an_endpoint_the_client_uses_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[dict[str, Any]] = []
    monkeypatch.setattr(
        handler_module.boto3, "client", lambda service, **kwargs: created.append(kwargs)
    )
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    handler_module.dynamodb_client.cache_clear()
    try:
        handler_module.dynamodb_client()
    finally:
        handler_module.dynamodb_client.cache_clear()
    assert created == [{"endpoint_url": None}]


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
