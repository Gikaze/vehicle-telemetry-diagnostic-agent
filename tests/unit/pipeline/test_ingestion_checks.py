"""Ingestion checks (D9) and number parsing (D7).

The function checks only the fields it needs to build the key and the item; each check refuses a
bad value with InvalidRecord naming the field. Numbers are read as their published decimal values,
never as binary floats. Full schema validation stays in the simulator tests.
"""

import copy
from decimal import Decimal
from typing import Any

import pytest
from boto3.dynamodb.types import TypeSerializer

from pipeline.message import InvalidRecord, check, parse

PERIODIC: dict[str, Any] = {
    "message_type": "periodic",
    "schema_version": 1,
    "vehicle_id": "VAN-003",
    "seq": 0,
    "window_start": "2026-01-05T06:00:37.000Z",
    "window_s": Decimal("10.0"),
    "signals": {},
    "dtcs": [],
}
EVENT: dict[str, Any] = {
    "message_type": "event",
    "schema_version": 1,
    "vehicle_id": "VAN-003",
    "seq": 1,
    "window_start": "2026-01-05T06:00:41.300Z",
    "window_s": Decimal("0.1"),
    "trigger": {"signal": "abs_active", "value": True},
}
DTC_EVENT: dict[str, Any] = {
    **EVENT,
    "trigger": {"signal": "dtcs", "dtc": {"code": "P0117", "ecu": "ecm"}},
}
MISSING = object()


def changed(message: dict[str, Any], path: tuple[str, ...], value: object) -> dict[str, Any]:
    """A copy of `message` with the field at `path` set to `value`, or removed for MISSING."""
    result = copy.deepcopy(message)
    target = result
    for key in path[:-1]:
        target = target[key]
    if value is MISSING:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return result


@pytest.mark.parametrize("message", [PERIODIC, EVENT, DTC_EVENT], ids=["periodic", "event", "dtc"])
def test_a_valid_message_of_each_kind_passes(message: dict[str, Any]) -> None:
    check(message)


REFUSED = [
    ("message_type", PERIODIC, ("message_type",), "status"),
    ("message_type", PERIODIC, ("message_type",), MISSING),
    ("schema_version", PERIODIC, ("schema_version",), 2),
    ("schema_version", PERIODIC, ("schema_version",), Decimal("1.0")),
    ("schema_version", PERIODIC, ("schema_version",), True),
    ("schema_version", PERIODIC, ("schema_version",), "1"),
    ("vehicle_id", PERIODIC, ("vehicle_id",), ""),
    ("vehicle_id", PERIODIC, ("vehicle_id",), 3),
    ("vehicle_id", PERIODIC, ("vehicle_id",), MISSING),
    ("seq", PERIODIC, ("seq",), -1),
    ("seq", PERIODIC, ("seq",), True),
    ("seq", PERIODIC, ("seq",), Decimal("1.5")),
    ("seq", PERIODIC, ("seq",), MISSING),
    ("window_start", PERIODIC, ("window_start",), "2026-01-05T06:00:37Z"),
    ("window_start", PERIODIC, ("window_start",), "2026-01-05T06:00:37.000+00:00"),
    ("window_start", PERIODIC, ("window_start",), "2026-01-05 06:00:37.000Z"),
    ("window_start", PERIODIC, ("window_start",), "x2026-01-05T06:00:37.000Z"),
    ("window_start", PERIODIC, ("window_start",), 1767592837000),
    ("window_start", PERIODIC, ("window_start",), MISSING),
    ("trigger", EVENT, ("trigger",), MISSING),
    ("trigger", EVENT, ("trigger",), "abs_active"),
    ("trigger.signal", EVENT, ("trigger", "signal"), MISSING),
    ("trigger.signal", EVENT, ("trigger", "signal"), ""),
    ("trigger.signal", EVENT, ("trigger", "signal"), 7),
    ("trigger.dtc", DTC_EVENT, ("trigger", "dtc"), MISSING),
    ("trigger.dtc.code", DTC_EVENT, ("trigger", "dtc", "code"), MISSING),
    ("trigger.dtc.code", DTC_EVENT, ("trigger", "dtc", "code"), ""),
]


@pytest.mark.parametrize(
    ("field", "message", "path", "value"),
    REFUSED,
    ids=[f"{field}={value!r}" for field, _, _, value in REFUSED],
)
def test_each_check_refuses_a_bad_field(
    field: str, message: dict[str, Any], path: tuple[str, ...], value: object
) -> None:
    with pytest.raises(InvalidRecord, match=rf"\b{field}\b"):
        check(changed(message, path, value))


@pytest.mark.parametrize("data", [b"[1, 2]", b'"text"', b"{not json", b"\xff\xfe"])
def test_a_record_that_is_not_a_json_object_is_refused(data: bytes) -> None:
    with pytest.raises(InvalidRecord):
        parse(data)


@pytest.mark.parametrize("data", [b'{"x":NaN}', b'{"x":Infinity}', b'{"x":-Infinity}'])
def test_nan_and_infinity_are_refused(data: bytes) -> None:
    """The spec has no NaN in a message, and Python's json module would read these constants as
    binary floats."""
    with pytest.raises(InvalidRecord):
        parse(data)


def test_numbers_are_read_as_the_published_decimals() -> None:
    parsed = parse(b'{"x":0.1,"y":1e-05,"z":3,"w":-40.0}')
    assert parsed == {"x": Decimal("0.1"), "y": Decimal("1e-05"), "z": 3, "w": Decimal("-40.0")}
    assert [type(parsed[key]) for key in "xyzw"] == [Decimal, Decimal, int, Decimal]


def test_a_number_is_sent_as_the_published_decimal_value() -> None:
    """boto3 sends a number to DynamoDB as a string; for the parsed Decimal that string has the
    published decimal value, which a binary float's (0.1 is 0.1000000000000000055...) would not.
    DynamoDB then keeps the value, not the text: leading and trailing zeroes are trimmed (DynamoDB
    developer guide, data types)."""
    parsed = parse(b'{"x":0.1,"y":19.9}')
    serializer = TypeSerializer()
    assert serializer.serialize(parsed["x"]) == {"N": "0.1"}
    assert serializer.serialize(parsed["y"]) == {"N": "19.9"}
