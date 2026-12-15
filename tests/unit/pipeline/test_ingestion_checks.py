"""Ingestion checks, number parsing, and the records that can never be stored.

The function checks only the fields it needs to build the key and the item; each check refuses a
bad value with InvalidRecord naming the field. Numbers are read as their published decimal values,
never as binary floats. Full schema validation stays in the simulator tests.

A record that cannot be read as JSON, holds a string that is not valid UTF-8, is nested more than
32 levels deep or holds a number that does not convert raises InvalidRecord too (issue #22, D3).
Levels are counted from the message's attributes: a list or a map that is the value of a top-level
field is level 1. Item size, key length and the range of numbers that convert are left to DynamoDB.
"""

import copy
from decimal import Decimal
from typing import Any

import pytest
from boto3.dynamodb.types import TypeSerializer

from pipeline.handler import attribute_values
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
    with pytest.raises(InvalidRecord, match="not a JSON number"):
        parse(data)


@pytest.mark.parametrize(
    "data",
    [
        b'{"x":1e99999999999999999999}',
        b'{"x":' + b"1" * 4301 + b"}",
        b'{"x":' + b"[" * 100_000 + b"]" * 100_000 + b"}",
    ],
    ids=["exponent-python-cannot-read", "4301-digit-integer", "nested-100000-deep"],
)
def test_json_that_python_cannot_read_is_refused(data: bytes) -> None:
    """decimal.InvalidOperation, ValueError and RecursionError, all raised inside json.loads."""
    with pytest.raises(InvalidRecord, match="not readable JSON"):
        parse(data)


def nested(kind: str, levels: int) -> bytes:
    """A message whose field x holds `levels` containers, one inside the other."""
    pairs = {"list": [(b"[", b"]")], "map": [(b'{"a":', b"}")]}
    pairs["mixed"] = pairs["list"] + pairs["map"]
    chosen = [pairs[kind][i % len(pairs[kind])] for i in range(levels)]
    opening = b"".join(start for start, _ in chosen)
    closing = b"".join(end for _, end in reversed(chosen))
    return b'{"x":' + opening + b"1" + closing + b"}"


@pytest.mark.parametrize("kind", ["list", "map", "mixed"])
def test_values_nested_32_levels_deep_are_accepted(kind: str) -> None:
    assert "x" in parse(nested(kind, 32))


@pytest.mark.parametrize("levels", [33, 2000])
@pytest.mark.parametrize("kind", ["list", "map", "mixed"])
def test_values_nested_deeper_than_32_levels_are_refused(kind: str, levels: int) -> None:
    """2000 levels are beyond Python's default recursion limit: the check itself uses none."""
    with pytest.raises(InvalidRecord, match="more than 32 levels"):
        parse(nested(kind, levels))


@pytest.mark.parametrize(
    "data",
    [
        b'{"x":"\\ud800"}',
        b'{"x":[{"a":"\\udfff"}]}',
        b'{"x":"\xed\xa0\x80"}',
        b'{"\\ud800":1}',
        b'{"x":[{"\\udfff":1}]}',
    ],
    ids=["value", "nested-value", "raw-bytes", "key", "nested-key"],
)
def test_a_string_that_is_not_valid_utf8_is_refused(data: bytes) -> None:
    """A lone surrogate, which json.loads accepts, escaped or as raw bytes."""
    with pytest.raises(InvalidRecord, match="not valid UTF-8"):
        parse(data)


def test_text_beyond_ascii_is_accepted() -> None:
    """A surrogate pair is one character, and has a UTF-8 form."""
    assert parse(b'{"x":"\\ud83d\\ude00 \xc3\xa9"}') == {"x": "\U0001f600 \u00e9"}


def test_the_error_never_quotes_the_record() -> None:
    with pytest.raises(InvalidRecord) as caught:
        parse(b'{"SECRET\\ud800":1}')
    assert "SECRET" not in str(caught.value)


@pytest.mark.parametrize(
    "number",
    [b"1" * 39, b"1" + b"0" * 39, b"1e999", b"1e-999", b"0e999"],
    ids=["39-digits", "40-digits-ending-in-zeros", "1e999", "1e-999", "0e999"],
)
def test_a_number_that_does_not_convert_is_refused(number: bytes) -> None:
    """Too many digits, too large, too small, and a zero with an out-of-range exponent: boto3's
    decimal context raises a different exception for each."""
    received = parse(b'{"x":' + number + b"}")
    with pytest.raises(InvalidRecord, match="does not convert"):
        attribute_values(received, TypeSerializer())


@pytest.mark.parametrize(
    ("number", "sent"), [(b"1" * 38, "1" * 38), (b"1e126", "1E+126")], ids=["38-digits", "1e126"]
)
def test_a_number_that_converts_is_left_to_dynamodb(number: bytes, sent: str) -> None:
    """1e126 is above DynamoDB's documented range: the service refuses it, not this function."""
    received = parse(b'{"x":' + number + b"}")
    assert attribute_values(received, TypeSerializer()) == {"x": {"N": sent}}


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
