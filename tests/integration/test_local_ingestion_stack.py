"""The table, the ingest function, its log group, role policy and trigger that make up creates on
LocalStack from infra/envs/local (D6, D10, D11), and the vehicle registry of the integration tests.

Run after make up (make test-int). The expected values are written here from issue #20, not read
from the modules: keys vehicle_id and sk, on-demand capacity, no stream, no index; python3.12 on
x86_64, 128 MB, 30 s, TABLE_NAME only; 7-day log retention; the mapping from TRIM_HORIZON with
batch 100, no batching window and parallelization 1; the three statements of the access policy.
LocalStack does not enforce IAM: this checks the policy as created, not its effect.
"""

import itertools
import json
import urllib.parse
from pathlib import Path
from typing import Any

import pytest
from ingestion import VEHICLES_BY_TEST, client

pytestmark = pytest.mark.integration

ACCOUNT_REGION = "eu-central-1:000000000000"
FUNCTION = "vtda-ingest"
TABLE = "vtda-telemetry"
STREAM_ARN = f"arn:aws:kinesis:{ACCOUNT_REGION}:stream/vtda-telemetry"
TABLE_ARN = f"arn:aws:dynamodb:{ACCOUNT_REGION}:table/vtda-telemetry"
LOG_GROUP = "/aws/lambda/vtda-ingest"
LOG_STREAMS = f"arn:aws:logs:{ACCOUNT_REGION}:log-group:/aws/lambda/vtda-ingest:log-stream:*"
POLICY = {
    "WriteOwnLogStreams": ({"logs:CreateLogStream", "logs:PutLogEvents"}, {LOG_STREAMS}),
    "ReadTelemetryStream": (
        {
            "kinesis:DescribeStream",
            "kinesis:DescribeStreamSummary",
            "kinesis:GetRecords",
            "kinesis:GetShardIterator",
            "kinesis:ListShards",
        },
        {STREAM_ARN},
    ),
    "PutTelemetryItems": ({"dynamodb:PutItem"}, {TABLE_ARN}),
}


def as_set(value: str | list[str]) -> set[str]:
    return {value} if isinstance(value, str) else set(value)


def test_make_up_creates_the_telemetry_table(outputs: dict[str, Any], dynamodb: Any) -> None:
    assert outputs["table_name"] == TABLE
    assert outputs["table_arn"] == TABLE_ARN
    table = dynamodb.describe_table(TableName=TABLE)["Table"]
    assert {(k["AttributeName"], k["KeyType"]) for k in table["KeySchema"]} == {
        ("vehicle_id", "HASH"),
        ("sk", "RANGE"),
    }
    assert {(a["AttributeName"], a["AttributeType"]) for a in table["AttributeDefinitions"]} == {
        ("vehicle_id", "S"),
        ("sk", "S"),
    }
    assert table["BillingModeSummary"]["BillingMode"] == "PAY_PER_REQUEST"
    assert not table.get("StreamSpecification", {}).get("StreamEnabled", False)
    assert not table.get("GlobalSecondaryIndexes")
    assert not table.get("LocalSecondaryIndexes")


def test_make_up_creates_the_ingest_function_and_its_log_group(outputs: dict[str, Any]) -> None:
    assert outputs["function_name"] == FUNCTION
    configuration = client("lambda").get_function_configuration(FunctionName=FUNCTION)
    assert configuration["Runtime"] == "python3.12"
    assert configuration["Architectures"] == ["x86_64"]
    assert configuration["Handler"] == "pipeline.handler.handler"
    assert configuration["Environment"]["Variables"] == {"TABLE_NAME": TABLE}
    assert configuration["MemorySize"] == 128
    assert configuration["Timeout"] == 30
    groups = client("logs").describe_log_groups(logGroupNamePrefix=LOG_GROUP)["logGroups"]
    assert [(g["logGroupName"], g.get("retentionInDays")) for g in groups] == [(LOG_GROUP, 7)]


def test_make_up_triggers_the_function_from_the_stream(outputs: dict[str, Any]) -> None:
    mappings = client("lambda").list_event_source_mappings(FunctionName=FUNCTION)[
        "EventSourceMappings"
    ]
    assert len(mappings) == 1, mappings
    mapping = mappings[0]
    assert mapping["UUID"] == outputs["event_source_mapping_uuid"]
    assert mapping["EventSourceArn"] == STREAM_ARN
    assert mapping["StartingPosition"] == "TRIM_HORIZON"
    assert mapping["BatchSize"] == 100
    assert mapping["MaximumBatchingWindowInSeconds"] == 0
    assert mapping["ParallelizationFactor"] == 1
    assert mapping["State"] == "Enabled"


def test_the_function_role_has_the_three_scoped_statements_only() -> None:
    document = client("iam").get_role_policy(RoleName=FUNCTION, PolicyName=f"{FUNCTION}-access")[
        "PolicyDocument"
    ]
    if isinstance(document, str):
        document = json.loads(urllib.parse.unquote(document))
    statements = {
        s["Sid"]: (s["Effect"], as_set(s["Action"]), as_set(s["Resource"]))
        for s in document["Statement"]
    }
    assert statements == {
        sid: ("Allow", actions, resources) for sid, (actions, resources) in POLICY.items()
    }


def test_the_vehicle_registry_is_disjoint_and_names_existing_tests() -> None:
    """No two integration tests publish the same vehicle, and none publishes VAN-001."""
    for (a, va), (b, vb) in itertools.combinations(VEHICLES_BY_TEST.items(), 2):
        assert not set(va) & set(vb), f"{a} and {b} share {set(va) & set(vb)}"
    for name, vehicles in VEHICLES_BY_TEST.items():
        assert "VAN-001" not in vehicles, name
        assert (Path(__file__).parent / f"{name}.py").is_file(), name
