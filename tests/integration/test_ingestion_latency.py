"""NFR-13 against LocalStack: a message is visible in storage less than 5 s after it is published.

Run after make up (make test-int; add -s to see the measured time). VAN-041 belongs to this test
only (ingestion.VEHICLES_BY_TEST). The start date changes on every run (run_date, base 2040), and
the test first checks that the timed item is not stored yet, so the time measured is never that of
an item stored by an earlier run. One untimed message first takes the function's cold start; the
next message is timed from just before its publication until a consistent GetItem returns it,
polled every 0.1 s, with a hard stop at 30 s. The limits are fixed here, before any measurement.
"""

import time
from typing import Any

import pytest
from ingestion import TABLE_NAME, expected_sk, plans, publish, published_fields, run, run_date, vans

pytestmark = pytest.mark.integration

TEST = "test_ingestion_latency"
VEHICLE = "VAN-041"
PASS_LIMIT_S = 5.0
HARD_STOP_S = 30.0
POLL_INTERVAL_S = 0.1
WARM_UP_TIMEOUT_S = 30.0


def visible(dynamodb: Any, sk: str) -> bool:
    key = {"vehicle_id": {"S": VEHICLE}, "sk": {"S": sk}}
    return "Item" in dynamodb.get_item(TableName=TABLE_NAME, Key=key, ConsistentRead=True)


def test_a_message_is_visible_in_storage_within_five_seconds(dynamodb: Any) -> None:
    payloads = run(vans(TEST), run_date(2040), plans([60.0], []))
    assert len(payloads) >= 2, f"{len(payloads)} messages"
    warm_up, timed = payloads[0], payloads[1]
    warm_up_sk = expected_sk(published_fields(warm_up.data))
    timed_sk = expected_sk(published_fields(timed.data))
    # Precondition: neither item is stored yet.
    assert not visible(dynamodb, warm_up_sk), warm_up_sk
    assert not visible(dynamodb, timed_sk), timed_sk

    publish([warm_up])
    deadline = time.monotonic() + WARM_UP_TIMEOUT_S
    while not visible(dynamodb, warm_up_sk):
        assert time.monotonic() < deadline, f"warm-up not stored within {WARM_UP_TIMEOUT_S} s"
        time.sleep(POLL_INTERVAL_S)

    t0 = time.monotonic()
    publish([timed])
    while not visible(dynamodb, timed_sk):
        assert time.monotonic() - t0 < HARD_STOP_S, f"not stored within {HARD_STOP_S} s"
        time.sleep(POLL_INTERVAL_S)
    elapsed = time.monotonic() - t0

    print(f"NFR-13: visible after {elapsed:.3f} s")
    assert elapsed < PASS_LIMIT_S
