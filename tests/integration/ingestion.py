"""Shared helpers of the ingestion integration tests: the vehicles each test owns, guarded
LocalStack clients, the simulated runs a test publishes, reads of a vehicle's items of one start
date, and the dead-letter queue's messages about one record.

Isolation: the table persists across tests and reruns, and a vehicle's `seq` restarts at 0 on every
run. Each test file therefore publishes only its own vehicles (VEHICLES_BY_TEST, disjoint, checked
in test_local_ingestion_stack.py) and reads only their items of its own start date. The idempotence,
latency and errors tests, which must see new items on every run, take a new start date each time
(run_date) and check first that none of their items is stored yet; the end-to-end and
latest-measurements tests use fixed dates, so a rerun finds their items already stored, as
duplicates of the same bytes. The queue persists too: a test takes only the messages about bytes it
published on this run (take_messages), and never purges the queue.

Expected keys are written here from the message identity of the simulator spec (section 5) and the
key design of issue #20 (D3), not imported from the pipeline package under test.
"""

import dataclasses
import datetime
import json
import os
import time
from collections.abc import Callable, Sequence
from decimal import Decimal
from typing import Any

import boto3
import botocore.session
from boto3.dynamodb.types import TypeDeserializer

from simulator import stream
from simulator.catalogue import catalogue
from simulator.clock import StepClock
from simulator.fleet import Vehicle, load_fleet
from simulator.fleet_state import FleetSimulation, PlanDay
from simulator.profile.day_plan import DayPlan
from simulator.publishers import KinesisPublisher, credentials, local_endpoint
from simulator.scenarios import Scenario, VehicleTargets, load_scenario
from simulator.serialise import Payload, Serialiser
from simulator.transport import TransportRates

SEED = 42
STREAM_NAME = "vtda-telemetry"
TABLE_NAME = "vtda-telemetry"
REGION = "eu-central-1"
STEPS_PER_SECOND = 10
# The highest vehicle number any test uses; load_fleet numbers vans 1..size.
FLEET_SIZE = 51

# The vehicles each test file publishes, used by no other test. VAN-001 is left to manual runs.
VEHICLES_BY_TEST: dict[str, tuple[str, ...]] = {
    "test_ingestion_end_to_end": ("VAN-011", "VAN-012", "VAN-013"),
    "test_ingestion_idempotence": ("VAN-021", "VAN-022"),
    "test_latest_measurements_query": ("VAN-031",),
    "test_ingestion_latency": ("VAN-041",),
    "test_ingestion_errors": ("VAN-051",),
}

ENVIRON = {
    "AWS_ENDPOINT_URL": os.environ.get("AWS_ENDPOINT_URL", "http://localhost:4566"),
    "AWS_REGION": REGION,
    "AWS_ACCESS_KEY_ID": "test",
    "AWS_SECRET_ACCESS_KEY": "test",
}

DESERIALIZER = TypeDeserializer()


def run_date(base_year: int) -> datetime.date:
    """A start date that changes every minute, within 10 years after 1 January of `base_year`.
    Tests that use it take distinct base years at least 10 years apart."""
    minutes = time.time_ns() // 60_000_000_000
    return datetime.date(base_year, 1, 1) + datetime.timedelta(days=minutes % 3650)


def client(service: str) -> Any:
    """A client of `service` on LocalStack with the dummy credentials of ENVIRON only: the endpoint
    must be local, the session has no profile and reads no config or credentials file (the
    pattern of simulator.publishers.kinesis_client)."""
    endpoint = local_endpoint(ENVIRON["AWS_ENDPOINT_URL"])
    access_key, secret_key = credentials(ENVIRON)
    session = botocore.session.Session(session_vars={"profile": (None, None, None, None)})
    session.set_config_variable("config_file", os.devnull)
    session.set_config_variable("credentials_file", os.devnull)
    return boto3.session.Session(botocore_session=session).client(
        service,
        endpoint_url=endpoint,
        region_name=REGION,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
    )


def vans(test: str) -> tuple[Vehicle, ...]:
    """The vehicles of `test`, taken out of the configured fleet by ID. A vehicle's data depends on
    the root seed and its own ID only, so leaving the other vans out changes nothing."""
    owned = VEHICLES_BY_TEST[test]
    chosen = tuple(v for v in load_fleet(size=FLEET_SIZE) if v.id in owned)
    assert tuple(v.id for v in chosen) == owned, f"{test}: vehicles {owned} not all in the fleet"
    return chosen


def shift_start(vehicle_id: str, start: float = 6 * 3600.0) -> float:
    """VAN-<n> starts its shift n * 37 s after `start` (s after midnight)."""
    return start + 37.0 * int(vehicle_id.split("-")[1])


def plans(durations: Sequence[float], breaks: Sequence[float]) -> PlanDay:
    """The same trips every day for every vehicle, from shift_start (the short_plans of
    tests/unit/simulator/driven.py)."""

    def plan(root_seed: int, vehicle_id: str, day: int) -> DayPlan:
        begin = shift_start(vehicle_id)
        return DayPlan(
            vehicle_id=vehicle_id,
            day=day,
            shift_start=begin,
            shift_end=begin + sum(durations) + sum(breaks),
            trip_durations=tuple(durations),
            breaks=tuple(breaks),
            lunch_after_trip=1 if len(durations) > 1 else 0,
        )

    return plan


def on(name: str, vehicles: Sequence[str], start_step: int) -> Scenario:
    """The committed scenario `name`, its parameters kept, acting on `vehicles` from
    `start_step`."""
    return dataclasses.replace(
        load_scenario(name),
        targets=VehicleTargets(tuple(vehicles)),
        start_step=start_step,
        end_step=None,
    )


def run(
    vehicles: tuple[Vehicle, ...],
    start_date: datetime.date,
    plan_day: PlanDay,
    scenarios: Sequence[Scenario] = (),
) -> list[Payload]:
    """Day 0 of `vehicles` from `start_date`, seed 42, without transport defects, as published."""
    sim = FleetSimulation(SEED, vehicles, plan_day, scenarios)
    serialiser = Serialiser(catalogue(), StepClock(start_date))
    return list(stream.payloads(sim, 1, TransportRates(), serialiser))


def published_fields(data: bytes) -> dict[str, Any]:
    """The message's own fields, numbers as the published decimals."""
    return json.loads(data, parse_float=Decimal)


def expected_sk(doc: dict[str, Any]) -> str:
    """The sort key of a message (D3): M#<window_start> for a periodic message,
    E#<window_start>#<signal> for an event, E#<window_start>#dtcs#<code> for a DTC event."""
    if doc["message_type"] == "periodic":
        return f"M#{doc['window_start']}"
    signal = doc["trigger"]["signal"]
    if signal == "dtcs":
        return f"E#{doc['window_start']}#dtcs#{doc['trigger']['dtc']['code']}"
    return f"E#{doc['window_start']}#{signal}"


def publish(payloads: Sequence[Payload]) -> None:
    """One publish call to the telemetry stream: a later call gets later sequence numbers."""
    publisher = KinesisPublisher(STREAM_NAME, ENVIRON)
    try:
        publisher.publish(payloads)
    finally:
        publisher.close()


def wait_for(
    predicate: Callable[[], bool], timeout: float, what: str, interval: float = 0.5
) -> None:
    """Polls `predicate` until it holds; fails after `timeout` seconds, naming `what`."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError(f"not seen within {timeout} s: {what}")
        time.sleep(interval)


def deserialize(item: dict[str, Any]) -> dict[str, Any]:
    return {name: DESERIALIZER.deserialize(value) for name, value in item.items()}


def query_prefix(dynamodb: Any, vehicle_id: str, prefix: str) -> list[dict[str, Any]]:
    """Every item of `vehicle_id` whose sort key starts with `prefix`, consistent reads, all
    pages."""
    items: list[dict[str, Any]] = []
    arguments: dict[str, Any] = {
        "TableName": TABLE_NAME,
        "KeyConditionExpression": "vehicle_id = :v AND begins_with(sk, :p)",
        "ExpressionAttributeValues": {":v": {"S": vehicle_id}, ":p": {"S": prefix}},
        "ConsistentRead": True,
    }
    while True:
        response = dynamodb.query(**arguments)
        items += [deserialize(item) for item in response["Items"]]
        if "LastEvaluatedKey" not in response:
            return items
        arguments["ExclusiveStartKey"] = response["LastEvaluatedKey"]


def stored(dynamodb: Any, vehicle_id: str, date: datetime.date) -> dict[str, dict[str, Any]]:
    """The items of `vehicle_id` whose window starts on `date`, by sort key."""
    day = date.isoformat()
    items = query_prefix(dynamodb, vehicle_id, f"M#{day}")
    items += query_prefix(dynamodb, vehicle_id, f"E#{day}")
    return {item["sk"]: item for item in items}


def take_messages(sqs: Any, queue_url: str, payload_sha256: str) -> list[dict[str, Any]]:
    """The bodies of every queue message about the record with this hash. Reads the whole queue,
    deletes these messages only and makes the others visible again; never purges. Lambda's own
    failure records have no payload_sha256, so they never match and stay in the queue."""
    taken: list[dict[str, Any]] = []
    others: list[str] = []
    while True:
        messages = sqs.receive_message(
            QueueUrl=queue_url, MaxNumberOfMessages=10, VisibilityTimeout=60, WaitTimeSeconds=1
        ).get("Messages", [])
        if not messages:
            break
        for message in messages:
            body = json.loads(message["Body"])
            if body.get("payload_sha256") == payload_sha256:
                sqs.delete_message(QueueUrl=queue_url, ReceiptHandle=message["ReceiptHandle"])
                taken.append(body)
            else:
                others.append(message["ReceiptHandle"])
    for handle in others:
        sqs.change_message_visibility(QueueUrl=queue_url, ReceiptHandle=handle, VisibilityTimeout=0)
    return taken
