"""FR-04 and FR-18 (storage) against LocalStack: every message the simulator publishes to the stream
is stored by the ingest function, under the key of its identity, with the SHA-256 of its bytes, its
own fields as published (numbers as the published decimals), its fault codes in the periodic
measurement and its DTC events under their E#…#dtcs#<code> keys.

Run after make up (make test-int). Vehicles VAN-011..013 and start date 2030-01-07 belong to this
test only (ingestion.VEHICLES_BY_TEST); every read is scoped to them and that date. A rerun
publishes the same bytes, which the function skips as duplicates, so the stored items stay those
of the first run and still match. coolant_sensor_short acts on VAN-013 mid trip 1: P0117 becomes
pending there and confirmed at the first step of trip 2 (simulator spec, section 6), so two trips.
"""

import datetime
import hashlib
import re
from typing import Any

import pytest
from ingestion import (
    STEPS_PER_SECOND,
    expected_sk,
    on,
    plans,
    publish,
    published_fields,
    run,
    shift_start,
    stored,
    vans,
    wait_for,
)

pytestmark = pytest.mark.integration

TEST = "test_ingestion_end_to_end"
START_DATE = datetime.date(2030, 1, 7)
FAULTED = "VAN-013"
# 200.5 s into VAN-013's first trip, mid trip and mid window.
SHORT_START = round(shift_start(FAULTED) * STEPS_PER_SECOND) + 2005
WAIT_S = 60.0
INGESTED_AT = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z")
ADDED = {"sk", "payload_sha256", "ingested_at"}


def test_every_published_message_is_stored_once_with_its_codes(dynamodb: Any) -> None:
    vehicles = vans(TEST)
    payloads = run(
        vehicles,
        START_DATE,
        plans([400.0, 400.0], [60.0]),
        (on("coolant_sensor_short", [FAULTED], SHORT_START),),
    )
    docs = [published_fields(p.data) for p in payloads]

    # Preconditions, counted on what is published.
    dtc_events = [
        d
        for d in docs
        if d["vehicle_id"] == FAULTED
        and d["message_type"] == "event"
        and d["trigger"]["signal"] == "dtcs"
        and d["trigger"]["dtc"]["code"] == "P0117"
    ]
    assert len(dtc_events) >= 2, f"{len(dtc_events)} P0117 events of {FAULTED} published"
    assert any(d["message_type"] == "periodic" and d["dtcs"] for d in docs)
    assert {d["vehicle_id"] for d in docs} == {v.id for v in vehicles}

    expected: dict[str, dict[str, bytes]] = {v.id: {} for v in vehicles}
    for payload, doc in zip(payloads, docs, strict=True):
        expected[doc["vehicle_id"]][expected_sk(doc)] = payload.data
    assert sum(map(len, expected.values())) == len(payloads), "two messages share one key"

    publish(payloads)
    wait_for(
        lambda: all(
            set(stored(dynamodb, vehicle, START_DATE)) >= set(keys)
            for vehicle, keys in expected.items()
        ),
        WAIT_S,
        "every published key in the table",
    )

    for vehicle, keys in expected.items():
        items = stored(dynamodb, vehicle, START_DATE)
        assert set(items) == set(keys), vehicle
        for sk, data in keys.items():
            item = items[sk]
            assert item["payload_sha256"] == hashlib.sha256(data).hexdigest(), sk
            assert INGESTED_AT.fullmatch(item["ingested_at"]), item["ingested_at"]
            own = {name: value for name, value in item.items() if name not in ADDED}
            assert own == published_fields(data), sk
            if item["message_type"] == "periodic":
                assert "dtcs" in item, sk

    faulted = stored(dynamodb, FAULTED, START_DATE)
    for doc in dtc_events:
        sk = f"E#{doc['window_start']}#dtcs#P0117"
        assert faulted[sk]["trigger"] == doc["trigger"], sk
