"""The latest-measurements query (FR-05) and the missing sequence numbers of a vehicle (FR-17).

The query is stubbed: one Query on the vehicle's partition, periodic items only (sort key prefix
M#), newest first, at most N items. Expected requests are written here from the issue (D3, D13).
"""

import os
from typing import Any

import boto3
import botocore.session
import pytest
from botocore.stub import Stubber

from pipeline.query import latest_measurements, missing_seqs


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


def test_latest_measurements_is_one_query_newest_first() -> None:
    client = dynamodb_client()
    items = [
        {"vehicle_id": {"S": "VAN-031"}, "sk": {"S": "M#2030-01-21T06:20:00.000Z"}},
        {"vehicle_id": {"S": "VAN-031"}, "sk": {"S": "M#2030-01-21T06:19:50.000Z"}},
    ]
    with Stubber(client) as stubber:
        stubber.add_response(
            "query",
            {"Items": items, "Count": 2},
            {
                "TableName": "vtda-telemetry",
                "KeyConditionExpression": "vehicle_id = :v AND begins_with(sk, :m)",
                "ExpressionAttributeValues": {":v": {"S": "VAN-031"}, ":m": {"S": "M#"}},
                "ScanIndexForward": False,
                "Limit": 5,
            },
        )
        result = latest_measurements(client, "vtda-telemetry", "VAN-031", 5)
        stubber.assert_no_pending_responses()
    assert result == items


@pytest.mark.parametrize("n", [0, -1])
def test_latest_measurements_needs_a_positive_count(n: int) -> None:
    with pytest.raises(ValueError, match="at least 1"):
        latest_measurements(dynamodb_client(), "vtda-telemetry", "VAN-031", n)


@pytest.mark.parametrize(
    ("seqs", "missing"),
    [
        ([0, 1, 3, 4, 7], [2, 5, 6]),
        ([7, 0, 4, 1, 3, 3], [2, 5, 6]),
        ([2], [0, 1]),
        ([0, 1, 2], []),
        ([0], []),
        ([], []),
    ],
)
def test_missing_seqs_lists_the_gaps_below_the_highest(seqs: list[int], missing: list[int]) -> None:
    assert missing_seqs(seqs) == missing
