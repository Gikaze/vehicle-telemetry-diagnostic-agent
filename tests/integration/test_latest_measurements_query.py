"""FR-05 against LocalStack: the latest N measurements of one vehicle come back newest first in one
query.

Run after make up (make test-int). VAN-031 belongs to this test only (ingestion.VEHICLES_BY_TEST)
and every run publishes the same date, 2030-01-21. The query under test has no date filter by
design, so the test first checks that all of VAN-031's periodic items carry that date: then its
latest items are this test's. The expected window starts are computed here from the published
documents.
"""

import datetime
from typing import Any

import pytest
from ingestion import (
    TABLE_NAME,
    deserialize,
    expected_sk,
    plans,
    publish,
    published_fields,
    query_prefix,
    run,
    stored,
    vans,
    wait_for,
)

from pipeline.query import latest_measurements

pytestmark = pytest.mark.integration

TEST = "test_latest_measurements_query"
VEHICLE = "VAN-031"
START_DATE = datetime.date(2030, 1, 21)
N = 5
WAIT_S = 60.0


def test_the_latest_measurements_come_newest_first_in_one_query(dynamodb: Any) -> None:
    payloads = run(vans(TEST), START_DATE, plans([400.0], []))
    docs = [published_fields(p.data) for p in payloads]
    windows = sorted(d["window_start"] for d in docs if d["message_type"] == "periodic")
    # Precondition, counted: more periodic messages than N.
    assert len(windows) > N, f"{len(windows)} periodic messages"

    publish(payloads)
    keys = {expected_sk(d) for d in docs}
    wait_for(
        lambda: set(stored(dynamodb, VEHICLE, START_DATE)) >= keys,
        WAIT_S,
        "every published key in the table",
    )
    # Precondition: every periodic item of the vehicle is of this test's date.
    every = query_prefix(dynamodb, VEHICLE, "M#")
    assert every and all(i["sk"].startswith(f"M#{START_DATE.isoformat()}") for i in every)

    queries: list[str] = []

    def count(model: Any, **_: Any) -> None:
        queries.append(model.name)

    dynamodb.meta.events.register("before-call.dynamodb.Query", count)
    try:
        items = latest_measurements(dynamodb, TABLE_NAME, VEHICLE, N)
    finally:
        dynamodb.meta.events.unregister("before-call.dynamodb.Query", count)

    assert queries == ["Query"]
    latest = [deserialize(item) for item in items]
    assert [i["window_start"] for i in latest] == windows[::-1][:N]
    assert all(i["sk"].startswith("M#") and i["message_type"] == "periodic" for i in latest)
