"""FR-16: the telemetry schema is generated from the catalogue; the committed copy has no drift.
Periodic and event messages (spec section 5)."""

import copy
import dataclasses
import json
from functools import cache
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from simulator.catalogue import Dtc, catalogue
from simulator.paths import schema_path
from simulator.schema import build_schema, main, render


@cache
def schema() -> dict[str, Any]:
    return build_schema(catalogue())


@cache
def validator() -> Draft202012Validator:
    return Draft202012Validator(schema())


def periodic_message() -> dict[str, Any]:
    """A valid periodic message: every numeric statistic at its range minimum."""
    signals: dict[str, Any] = {}
    for signal in catalogue().signals:
        if signal.is_number:
            assert signal.range is not None
            low = signal.range[0]
            signals[signal.name] = {"mean": low, "min": low, "max": low, "last": low}
        else:
            signals[signal.name] = {"last": False, "count": 0}
    return {
        "message_type": "periodic",
        "schema_version": catalogue().schema_version,
        "vehicle_id": "VAN-042",
        "seq": 0,
        "window_start": "2026-01-05T07:30:00.000Z",
        "window_s": 10,
        "signals": signals,
        "dtcs": [],
    }


def test_schema_is_valid_draft_2020_12() -> None:
    Draft202012Validator.check_schema(schema())


def test_committed_schema_is_valid_draft_2020_12() -> None:
    """The file consumers load is itself a valid schema, independently of the drift check."""
    Draft202012Validator.check_schema(json.loads(schema_path().read_text()))


def test_committed_schema_matches_the_catalogue() -> None:
    """Drift check: regenerate with `make schema` after changing catalogue.yaml."""
    assert schema_path().read_text() == render(schema())


def test_check_mode_reports_drift(tmp_path) -> None:
    stale = tmp_path / "telemetry.schema.json"
    stale.write_text("{}\n")
    assert main(["--check", "--out", str(stale)]) == 1
    assert main(["--out", str(stale)]) == 0
    assert main(["--check", "--out", str(stale)]) == 0


def test_valid_message_passes() -> None:
    validator().validate(periodic_message())


def test_invalid_value_passes_after_a_json_round_trip() -> None:
    """Every numeric signal may carry its catalogue invalid value, exactly, through JSON."""
    message = periodic_message()
    for signal in catalogue().signals:
        if signal.is_number:
            message["signals"][signal.name]["last"] = signal.invalid
    validator().validate(json.loads(json.dumps(message)))


@pytest.mark.parametrize("name", ["wheel_speed_fl", "accel_long", "coolant_temp"])
def test_out_of_range_value_fails(name: str) -> None:
    signal = catalogue().signal(name)
    assert signal.range is not None and signal.resolution is not None
    message = periodic_message()
    message["signals"][name]["max"] = signal.range[1] + signal.resolution
    assert not validator().is_valid(message)


def test_missing_signal_fails() -> None:
    message = periodic_message()
    del message["signals"]["yaw_rate"]
    assert not validator().is_valid(message)


def test_unknown_signal_fails() -> None:
    message = periodic_message()
    message["signals"]["gearbox_temp"] = {"mean": 1, "min": 1, "max": 1, "last": 1}
    assert not validator().is_valid(message)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("window_s", 0),
        ("window_s", 10.5),
        ("seq", -1),
        ("vehicle_id", "van-042"),
        ("window_start", "2026-01-05 07:30:00"),
        ("schema_version", 2),
    ],
)
def test_envelope_violations_fail(field: str, value: Any) -> None:
    message = copy.deepcopy(periodic_message())
    message[field] = value
    assert not validator().is_valid(message)


def test_boolean_count_must_be_a_non_negative_integer() -> None:
    message = periodic_message()
    message["signals"]["abs_active"]["count"] = -1
    assert not validator().is_valid(message)


def event_message() -> dict[str, Any]:
    """A valid event message: abs_active rising at 07:30:12.3."""
    return {
        "message_type": "event",
        "schema_version": catalogue().schema_version,
        "vehicle_id": "VAN-042",
        "seq": 17,
        "window_start": "2026-01-05T07:30:12.300Z",
        "window_s": 0.1,
        "trigger": {"signal": "abs_active", "value": True},
    }


@pytest.mark.parametrize("name", ["abs_active", "esc_active", "tcs_active"])
def test_valid_event_message_passes(name: str) -> None:
    message = event_message()
    message["trigger"]["signal"] = name
    validator().validate(json.loads(json.dumps(message)))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("trigger", "signal"), "brake_pedal_pressed"),  # a boolean without `event`
        (("trigger", "signal"), "coolant_temp"),
        (("trigger", "value"), False),
        (("window_s",), 10),
        (("window_s",), 0.2),
        (("message_type",), "periodic"),
        (("seq",), -1),
    ],
)
def test_event_message_violations_fail(path: tuple[str, ...], value: Any) -> None:
    message = event_message()
    target = message
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert not validator().is_valid(message)


def test_an_event_message_carries_a_trigger_and_no_signals() -> None:
    without = event_message()
    del without["trigger"]
    assert not validator().is_valid(without)
    with_signals = event_message()
    with_signals["signals"] = periodic_message()["signals"]
    assert not validator().is_valid(with_signals)


def test_event_signals_come_from_the_catalogue() -> None:
    """The trigger's signal enum is the catalogue's event signals, and an event describes one
    physics step."""
    edge, _ = schema()["$defs"]["event_message"]["properties"]["trigger"]["oneOf"]
    assert edge["properties"]["signal"]["enum"] == ["abs_active", "esc_active", "tcs_active"]
    assert schema()["$defs"]["event_message"]["properties"]["window_s"]["const"] == 0.1


# Fault codes (spec sections 5 and 6): dtcs in periodic messages and DTC event messages.


def p0117_entry() -> dict[str, Any]:
    return {
        "code": "P0117",
        "ecu": "ecm",
        "test_failed": True,
        "pending": True,
        "confirmed": False,
        "warning_indicator": False,
        "failed_cycles": 1,
        "first_failed": "2026-01-05T07:29:00.000Z",
    }


def dtc_event_message() -> dict[str, Any]:
    message = event_message()
    message["trigger"] = {"signal": "dtcs", "dtc": p0117_entry()}
    return message


def test_a_periodic_message_with_a_code_passes() -> None:
    message = periodic_message()
    message["dtcs"] = [p0117_entry()]
    validator().validate(json.loads(json.dumps(message)))


def test_a_dtc_event_message_passes() -> None:
    validator().validate(json.loads(json.dumps(dtc_event_message())))


def test_a_periodic_message_needs_dtcs() -> None:
    message = periodic_message()
    del message["dtcs"]
    assert not validator().is_valid(message)


def test_dtcs_holds_at_most_as_many_entries_as_codes() -> None:
    """With one code, two entries fail; uniqueness itself is checked in code (aggregator)."""
    message = periodic_message()
    message["dtcs"] = [p0117_entry(), p0117_entry()]
    assert not validator().is_valid(message)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("code", "P0118"),  # not in the catalogue
        ("ecu", "bcm"),  # not the code's ECU
        ("failed_cycles", 0),
        ("failed_cycles", 1.5),
        ("test_failed", 1),
        ("first_failed", "2026-01-05T07:29:00Z"),  # no milliseconds
        ("first_failed", None),
        ("freeze_frame", {}),  # unknown key
    ],
)
def test_a_bad_entry_fails_in_a_periodic_message_and_in_an_event(key: str, value: Any) -> None:
    entry = p0117_entry()
    entry[key] = value
    periodic = periodic_message()
    periodic["dtcs"] = [entry]
    event = dtc_event_message()
    event["trigger"]["dtc"] = entry
    assert not validator().is_valid(periodic)
    assert not validator().is_valid(event)


@pytest.mark.parametrize("key", list(p0117_entry()))
def test_an_entry_missing_a_key_fails(key: str) -> None:
    entry = p0117_entry()
    del entry[key]
    periodic = periodic_message()
    periodic["dtcs"] = [entry]
    assert not validator().is_valid(periodic)


@pytest.mark.parametrize(
    "trigger",
    [
        {"signal": "dtcs", "value": True},
        {"signal": "abs_active", "dtc": p0117_entry()},
        {"signal": "dtcs", "dtc": p0117_entry(), "value": True},
        {"signal": "dtcs"},
    ],
)
def test_a_mixed_trigger_fails(trigger: dict[str, Any]) -> None:
    message = event_message()
    message["trigger"] = trigger
    assert not validator().is_valid(message)


def test_the_code_definitions_come_from_the_catalogue() -> None:
    """One definition per code with its ECU; dtcs holds at most the number of codes; without
    codes, dtcs must be empty and no trigger names it."""
    two = dataclasses.replace(
        catalogue(),
        diagnostics=(
            *catalogue().diagnostics,
            Dtc("P0118", "ecm", "Engine coolant temperature sensor circuit high", False),
        ),
    )
    defs = build_schema(two)["$defs"]
    assert sorted(k for k in defs if k.startswith("dtc.")) == ["dtc.P0117", "dtc.P0118"]
    assert defs["dtc.P0118"]["properties"]["code"] == {"const": "P0118"}
    assert defs["dtc.P0118"]["properties"]["ecu"] == {"const": "ecm"}
    assert defs["periodic_message"]["properties"]["dtcs"]["maxItems"] == 2

    none = build_schema(dataclasses.replace(catalogue(), diagnostics=()))
    Draft202012Validator.check_schema(none)
    without = Draft202012Validator(none)
    assert not any(k.startswith("dtc.") for k in none["$defs"])
    assert without.is_valid(periodic_message())
    with_code = periodic_message()
    with_code["dtcs"] = [p0117_entry()]
    assert not without.is_valid(with_code)
    assert not without.is_valid(dtc_event_message())
    assert without.is_valid(event_message())


def test_resolution_is_annotated_not_validated() -> None:
    """The encoding grid is carried as annotations; no float multipleOf in the schema."""
    value = schema()["$defs"]["value.wheel_speed_fl"]
    assert (value["x-unit"], value["x-resolution"], value["x-offset"]) == ("km/h", 0.01, 0)
    assert "multipleOf" not in json.dumps(schema())
