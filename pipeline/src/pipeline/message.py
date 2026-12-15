"""Messages to items: parsing, ingestion checks and keys. Pure, standard library only.

- parse: a record's bytes to a dict, numbers with a fraction or exponent read as Decimal, so a
  stored number has the published decimal value, never a binary float's. DynamoDB keeps a number's
  value, up to 38 digits of precision, not its text: "Leading and trailing zeroes are trimmed"
  (DynamoDB developer guide, data types), so 10.0 may come back as 10. Bytes that are not readable
  JSON, a string that is not valid UTF-8 and values nested more than MAX_NESTING levels deep raise
  InvalidRecord: such a record can never be stored. Item size, key length and the range of numbers
  are left to DynamoDB;
- check: only the fields the key and the item need (message_type, schema_version, vehicle_id, seq,
  window_start, and an event's trigger); full schema validation stays in the simulator tests. A
  failed check raises InvalidRecord naming the field, never the payload;
- sort_key: the message identity of the simulator spec (section 5) as the table's sort key:
  M#<window_start> for a periodic message, E#<window_start>#<trigger.signal> for an event,
  E#<window_start>#dtcs#<code> for a DTC event. window_start has one fixed-width form (ISO 8601
  UTC, whole milliseconds), so within one prefix (M# or E#) the lexical order of a vehicle's keys
  is their time order; every E# key sorts before every M# key, so a time-ordered read stays
  inside one prefix (begins_with);
- item: the message's own fields, plus sk, payload_sha256 (hex SHA-256 of the record's bytes as
  received) and ingested_at (UTC, milliseconds).
"""

import datetime
import hashlib
import json
import re
from decimal import Decimal, DecimalException
from typing import Any

MESSAGE_TYPES = ("periodic", "event")
SCHEMA_VERSION = 1
# The time stamp form of the spec (section 5): ISO 8601 UTC in whole milliseconds.
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z")
DTC_SIGNAL = "dtcs"
# "DynamoDB supports nested attributes up to 32 levels deep" (developer guide, constraints). The
# message is the item, level 0; a list or a map that is the value of one of its fields is level 1.
MAX_NESTING = 32


class InvalidRecord(ValueError):
    """A record the function cannot key or store: not a JSON object, a field the key needs is wrong,
    or a value that has no DynamoDB form."""


def _refuse_constant(name: str) -> None:
    """json.loads reads NaN, Infinity and -Infinity as floats, which parse_float never sees; the
    spec has no NaN in a message."""
    raise InvalidRecord(f"the record holds {name}, which is not a JSON number")


def _refuse_unstorable(message: dict[str, Any]) -> None:
    """InvalidRecord if a string or an object key has no UTF-8 form (a lone surrogate, which
    json.loads accepts) or if values are nested more than MAX_NESTING levels deep. One walk over
    the whole message, without recursion, so the result does not depend on the Python stack."""
    pending: list[tuple[Any, int]] = [(message, 0)]  # a value, and its level if it is a container
    while pending:
        value, level = pending.pop()
        if isinstance(value, str):
            try:
                value.encode()
            except UnicodeEncodeError:
                raise InvalidRecord("a string of the record is not valid UTF-8") from None
        elif isinstance(value, dict | list):
            if level > MAX_NESTING:
                raise InvalidRecord(f"values are nested more than {MAX_NESTING} levels deep")
            if isinstance(value, dict):
                pending.extend((key, level) for key in value)
                value = value.values()
            pending.extend((child, level + 1) for child in value)


def parse(data: bytes) -> dict[str, Any]:
    """The record's JSON object, numbers with a fraction or exponent as Decimal."""
    try:
        message = json.loads(data, parse_float=Decimal, parse_constant=_refuse_constant)
    except InvalidRecord:  # from _refuse_constant; a ValueError too, so it must come first
        raise
    except (ValueError, DecimalException, RecursionError) as error:
        # ValueError: malformed JSON or UTF-8, or an integer over Python's conversion limit.
        raise InvalidRecord(
            f"the record is not readable JSON: {error.__class__.__name__}"
        ) from None
    if not isinstance(message, dict):
        raise InvalidRecord("the record is not a JSON object")
    _refuse_unstorable(message)
    return message


def _is_int(value: object) -> bool:
    return type(value) is int  # bool is a subclass of int, and is refused


def _non_empty_str(value: object) -> bool:
    return isinstance(value, str) and value != ""


def check(message: dict[str, Any]) -> None:
    """InvalidRecord, naming the field, if a field the key or the item needs is wrong."""
    if message.get("message_type") not in MESSAGE_TYPES:
        raise InvalidRecord(f"message_type must be one of {', '.join(MESSAGE_TYPES)}")
    version = message.get("schema_version")
    if not (_is_int(version) and version == SCHEMA_VERSION):
        raise InvalidRecord(f"schema_version must be the integer {SCHEMA_VERSION}")
    if not _non_empty_str(message.get("vehicle_id")):
        raise InvalidRecord("vehicle_id must be a non-empty string")
    seq = message.get("seq")
    if not (_is_int(seq) and seq >= 0):
        raise InvalidRecord("seq must be a non-negative integer")
    start = message.get("window_start")
    if not (isinstance(start, str) and TIMESTAMP.fullmatch(start)):
        raise InvalidRecord("window_start must be a UTC time stamp in milliseconds")
    if message["message_type"] == "event":
        trigger = message.get("trigger")
        if not isinstance(trigger, dict):
            raise InvalidRecord("trigger must be an object in an event")
        if not _non_empty_str(trigger.get("signal")):
            raise InvalidRecord("trigger.signal must be a non-empty string")
        if trigger["signal"] == DTC_SIGNAL:
            dtc = trigger.get("dtc")
            if not isinstance(dtc, dict):
                raise InvalidRecord("trigger.dtc must be an object in a DTC event")
            if not _non_empty_str(dtc.get("code")):
                raise InvalidRecord("trigger.dtc.code must be a non-empty string")


def sort_key(message: dict[str, Any]) -> str:
    """The sort key of a checked message."""
    start = message["window_start"]
    if message["message_type"] == "periodic":
        return f"M#{start}"
    trigger = message["trigger"]
    if trigger["signal"] == DTC_SIGNAL:
        return f"E#{start}#{DTC_SIGNAL}#{trigger['dtc']['code']}"
    return f"E#{start}#{trigger['signal']}"


def item(message: dict[str, Any], data: bytes, ingested_at: str) -> dict[str, Any]:
    """The item stored for a checked message received as `data`."""
    return {
        **message,
        "sk": sort_key(message),
        "payload_sha256": hashlib.sha256(data).hexdigest(),
        "ingested_at": ingested_at,
    }


def ingested_at_now(now: datetime.datetime | None = None) -> str:
    """`now` (default: the current time) in UTC, whole milliseconds, with a Z suffix."""
    moment = (now or datetime.datetime.now(datetime.UTC)).astimezone(datetime.UTC)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"
