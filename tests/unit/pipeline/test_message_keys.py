"""Item keys and content (D3, D7): the sort key of each message kind, distinct keys for events at
one step, lexical order of periodic keys as time order, and the fields added to the stored item.

Expected keys are written here from the simulator spec (section 5, message identity) and the issue's
key design: M#<window_start>, E#<window_start>#<trigger.signal>, E#<window_start>#dtcs#<code>.
"""

import datetime
import hashlib
import json
from decimal import Decimal

import pytest

from pipeline.message import ingested_at_now, item, parse, sort_key

PERIODIC = (
    b'{"message_type":"periodic","schema_version":1,"vehicle_id":"VAN-003","seq":12,'
    b'"window_start":"2026-01-05T06:00:37.000Z","window_s":10.0,'
    b'"signals":{"vehicle_ref_speed":{"mean":12.5,"min":0.1,"max":20.3,"last":19.9},'
    b'"abs_active":{"last":false,"count":0}},"dtcs":[]}'
)
ABS_EVENT = (
    b'{"message_type":"event","schema_version":1,"vehicle_id":"VAN-003","seq":13,'
    b'"window_start":"2026-01-05T06:00:41.300Z","window_s":0.1,'
    b'"trigger":{"signal":"abs_active","value":true}}'
)
ESC_EVENT = (
    b'{"message_type":"event","schema_version":1,"vehicle_id":"VAN-003","seq":14,'
    b'"window_start":"2026-01-05T06:00:41.300Z","window_s":0.1,'
    b'"trigger":{"signal":"esc_active","value":true}}'
)
DTC_EVENT = (
    b'{"message_type":"event","schema_version":1,"vehicle_id":"VAN-003","seq":15,'
    b'"window_start":"2026-01-05T06:00:41.300Z","window_s":0.1,'
    b'"trigger":{"signal":"dtcs","dtc":{"code":"P0117","ecu":"ecm","test_failed":true,'
    b'"pending":true,"confirmed":false,"warning_indicator":false,"failed_cycles":1,'
    b'"first_failed":"2026-01-05T06:00:41.300Z"}}}'
)


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (PERIODIC, "M#2026-01-05T06:00:37.000Z"),
        (ABS_EVENT, "E#2026-01-05T06:00:41.300Z#abs_active"),
        (DTC_EVENT, "E#2026-01-05T06:00:41.300Z#dtcs#P0117"),
    ],
    ids=["periodic", "event", "dtc-event"],
)
def test_sort_key_of_each_message_kind(data: bytes, expected: str) -> None:
    assert sort_key(parse(data)) == expected


def test_events_at_the_same_step_have_distinct_keys() -> None:
    keys = {sort_key(parse(data)) for data in (ABS_EVENT, ESC_EVENT, DTC_EVENT)}
    assert keys == {
        "E#2026-01-05T06:00:41.300Z#abs_active",
        "E#2026-01-05T06:00:41.300Z#esc_active",
        "E#2026-01-05T06:00:41.300Z#dtcs#P0117",
    }


def test_lexical_order_of_periodic_keys_is_time_order() -> None:
    """Window starts across a millisecond, second, hour, day, month and year boundary, written in
    time order."""
    starts = [
        "2026-12-31T23:59:59.900Z",
        "2026-12-31T23:59:59.999Z",
        "2027-01-01T00:00:00.000Z",
        "2027-01-01T00:00:10.000Z",
        "2027-01-01T09:59:50.000Z",
        "2027-01-01T10:00:00.000Z",
        "2027-01-02T00:00:00.000Z",
        "2027-02-01T00:00:00.000Z",
    ]
    keys = []
    for start in starts:
        message = json.loads(PERIODIC)
        message["window_start"] = start
        keys.append(sort_key(message))
    assert sorted(keys) == keys
    assert len(set(keys)) == len(keys)


def test_item_holds_the_message_the_key_the_hash_and_the_ingestion_time() -> None:
    stored = item(parse(PERIODIC), PERIODIC, "2026-12-10T09:08:07.123Z")
    assert stored == {
        "message_type": "periodic",
        "schema_version": 1,
        "vehicle_id": "VAN-003",
        "seq": 12,
        "window_start": "2026-01-05T06:00:37.000Z",
        "window_s": Decimal("10.0"),
        "signals": {
            "vehicle_ref_speed": {
                "mean": Decimal("12.5"),
                "min": Decimal("0.1"),
                "max": Decimal("20.3"),
                "last": Decimal("19.9"),
            },
            "abs_active": {"last": False, "count": 0},
        },
        "dtcs": [],
        "sk": "M#2026-01-05T06:00:37.000Z",
        "payload_sha256": hashlib.sha256(PERIODIC).hexdigest(),
        "ingested_at": "2026-12-10T09:08:07.123Z",
    }


def test_dtc_event_item_keeps_the_code_and_its_status() -> None:
    stored = item(parse(DTC_EVENT), DTC_EVENT, "2026-12-10T09:08:07.123Z")
    assert stored["trigger"]["dtc"] == {
        "code": "P0117",
        "ecu": "ecm",
        "test_failed": True,
        "pending": True,
        "confirmed": False,
        "warning_indicator": False,
        "failed_cycles": 1,
        "first_failed": "2026-01-05T06:00:41.300Z",
    }
    assert stored["sk"] == "E#2026-01-05T06:00:41.300Z#dtcs#P0117"


def test_ingestion_time_is_utc_in_milliseconds() -> None:
    now = datetime.datetime(2026, 12, 10, 9, 8, 7, 123987, tzinfo=datetime.UTC)
    assert ingested_at_now(now) == "2026-12-10T09:08:07.123Z"
    paris = datetime.timezone(datetime.timedelta(hours=1))
    assert ingested_at_now(now.astimezone(paris)) == "2026-12-10T09:08:07.123Z"
