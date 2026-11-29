"""FR-16: the signal catalogue is complete, consistent and encodes every value it declares."""

import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from simulator.catalogue import (
    ENCODING_FIELDS,
    REQUIRED_FIELDS,
    CatalogueError,
    Signal,
    catalogue,
    load_catalogue,
    on_grid,
    quantise,
)
from simulator.diagnostics import STATUS_BITS

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "docs" / "simulator-spec.md"

# The spec section 3 row of the diagnostic trouble codes: `dtcs[]` and the status bits it lists
# are not signals; the codes are the catalogue's `diagnostics` section, the bits their status.
DIAGNOSTICS_ROW = "dtcs[]"


def _signals(numeric: bool) -> list[Signal]:
    """Signals for per-signal parametrisation, read at collection time.

    A catalogue that fails to load yields no cases here instead of breaking collection;
    test_repository_catalogue_loads then fails with the loader's message.
    """
    try:
        signals = catalogue().signals
    except (CatalogueError, OSError, KeyError, TypeError, ValueError):
        return []
    return [signal for signal in signals if signal.is_number == numeric]


NUMERIC = _signals(numeric=True)
BOOLEAN = _signals(numeric=False)


def test_repository_catalogue_loads() -> None:
    load_catalogue()


def spec_section_3_rows() -> list[list[str]]:
    """Names listed per row of the signal-catalogue table of docs/simulator-spec.md, expanded."""
    section = SPEC.read_text().split("## 3.", 1)[1].split("\n## ", 1)[0]
    rows: list[list[str]] = []
    for line in section.splitlines():
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) < 3 or not cells[2].startswith("`"):
            continue
        rows.append(
            [name for token in re.findall(r"`([^`]+)`", cells[2]) for name in _expand(token)]
        )
    return rows


def _expand(token: str) -> list[str]:
    match = re.fullmatch(r"(.*)\{([^}]+)\}(.*)", token)
    if not match:
        return [token]
    prefix, options, suffix = match.groups()
    return [f"{prefix}{option}{suffix}" for option in options.split(",")]


def test_every_spec_signal_is_in_the_catalogue() -> None:
    """Spec section 3 and the catalogue list the same signals, apart from the diagnostics row."""
    rows = spec_section_3_rows()
    assert [row[0] for row in rows].count(DIAGNOSTICS_ROW) == 1
    expected = {name for row in rows if row[0] != DIAGNOSTICS_ROW for name in row}
    assert set(catalogue().names) == expected


def test_the_spec_diagnostics_row_lists_the_status_bits_of_the_fault_manager() -> None:
    """The spec's `dtcs[]` row names the four status bits the fault manager keeps and the
    messages carry (FR-18), and the catalogue has a diagnostics section."""
    row = next(row for row in spec_section_3_rows() if row[0] == DIAGNOSTICS_ROW)
    assert tuple(row[1:]) == STATUS_BITS
    assert catalogue().codes == ("P0117",)
    assert catalogue().diagnostics[0].ecu == "ecm"
    assert catalogue().diagnostics[0].warning_indicator is True


def _number_entry(**overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "name": "x",
        "group": "g",
        "ecu": "ecm",
        "type": "number",
        "unit": "rpm",
        "range": [0, 100],
        "resolution": 1,
        "raw_bits": 8,
        "offset": 0,
        "invalid": 255,
        "dynamic": True,
    }
    entry.update(overrides)
    return entry


def _boolean_entry(**overrides: object) -> dict[str, object]:
    entry = _number_entry(type="boolean", unit="-")
    entry.update({field: None for field in ENCODING_FIELDS})
    entry.update(overrides)
    return entry


def _without(entry: dict[str, object], field: str) -> dict[str, object]:
    return {key: value for key, value in entry.items() if key != field}


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        *[([_without(_number_entry(), field)], "missing fields") for field in REQUIRED_FIELDS],
        ([_number_entry(colour="red")], "unknown fields"),
        ([_number_entry(description=5)], "description must be text"),
        ([_number_entry(event=True)], "only booleans send event messages"),
        ([_boolean_entry(event="yes")], "event must be true or false"),
        ([_boolean_entry(event=1)], "event must be true or false"),
        ([_number_entry(ecu="gearbox")], "unknown ECU"),
        ([_number_entry(), _number_entry()], "duplicate signal names"),
        ([_number_entry(type="string")], "unknown type"),
        ([_number_entry(resolution=None)], "numbers need"),
        ([_number_entry(range=[100, 0])], "range minimum must be below maximum"),
        ([_number_entry(resolution=0)], "resolution must be positive"),
        *[
            ([_boolean_entry(**{field: 1})], "booleans have no encoding")
            for field in ENCODING_FIELDS
        ],
    ],
)
def test_loader_rejects_malformed_entries(
    tmp_path: Path, entries: list[dict[str, object]], message: str
) -> None:
    """Structural rules: every field explicit, known ECU, unique names, consistent nulls."""
    path = tmp_path / "catalogue.yaml"
    document = {
        "schema_version": 1,
        "ecus": [{"id": "ecm", "description": "e"}],
        "signals": entries,
        "diagnostics": [],
    }
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(CatalogueError, match=message):
        load_catalogue(path)


def test_loader_accepts_the_minimal_entries(tmp_path: Path) -> None:
    path = tmp_path / "catalogue.yaml"
    document = {
        "schema_version": 1,
        "ecus": [{"id": "ecm", "description": "e"}],
        "signals": [_number_entry(), _boolean_entry(name="y")],
        "diagnostics": [],
    }
    path.write_text(yaml.safe_dump(document))
    loaded = load_catalogue(path)
    assert loaded.names == ("x", "y")
    assert loaded.event_names == ()
    assert loaded.codes == ()


def _dtc_entry(**overrides: object) -> dict[str, object]:
    entry: dict[str, object] = {
        "code": "P0117",
        "ecu": "ecm",
        "description": "d",
        "warning_indicator": True,
    }
    entry.update(overrides)
    return entry


@pytest.mark.parametrize(
    ("diagnostics", "message"),
    [
        (None, "needs a diagnostics list"),
        ({"code": "P0117"}, "needs a diagnostics list"),
        (["P0117"], "must be a mapping"),
        ([_without(_dtc_entry(), "ecu")], "missing fields"),
        ([_dtc_entry(colour="red")], "unknown"),
        ([_dtc_entry(code="")], "code must be non-empty text"),
        ([_dtc_entry(description=7)], "description must be non-empty text"),
        ([_dtc_entry(ecu="gearbox")], "unknown ECU"),
        ([_dtc_entry(warning_indicator="yes")], "warning_indicator must be true or false"),
        ([_dtc_entry(), _dtc_entry()], "duplicate diagnostic codes"),
    ],
)
def test_loader_rejects_malformed_diagnostics(
    tmp_path: Path, diagnostics: object, message: str
) -> None:
    path = tmp_path / "catalogue.yaml"
    document: dict[str, object] = {
        "schema_version": 1,
        "ecus": [{"id": "ecm", "description": "e"}],
        "signals": [_number_entry()],
    }
    if diagnostics is not None:
        document["diagnostics"] = diagnostics
    path.write_text(yaml.safe_dump(document))
    with pytest.raises(CatalogueError, match=message):
        load_catalogue(path)


def test_loader_reads_the_codes_in_order(tmp_path: Path) -> None:
    path = tmp_path / "catalogue.yaml"
    document = {
        "schema_version": 1,
        "ecus": [{"id": "ecm", "description": "e"}],
        "signals": [_number_entry()],
        "diagnostics": [_dtc_entry(code="P0118", warning_indicator=False), _dtc_entry()],
    }
    path.write_text(yaml.safe_dump(document))
    loaded = load_catalogue(path)
    assert loaded.codes == ("P0118", "P0117")
    assert [d.warning_indicator for d in loaded.diagnostics] == [False, True]


def test_event_is_read_on_booleans(tmp_path: Path) -> None:
    path = tmp_path / "catalogue.yaml"
    document = {
        "schema_version": 1,
        "ecus": [{"id": "ecm", "description": "e"}],
        "signals": [
            _boolean_entry(name="a", event=True),
            _boolean_entry(name="b", event=False),
            _boolean_entry(name="c"),
            _boolean_entry(name="d", event=True),
        ],
        "diagnostics": [],
    }
    path.write_text(yaml.safe_dump(document))
    assert load_catalogue(path).event_names == ("a", "d")


def test_signal_names_are_unique() -> None:
    assert len(set(catalogue().names)) == len(catalogue().names)


@pytest.mark.parametrize("signal", BOOLEAN, ids=lambda s: s.name)
def test_booleans_have_no_encoding(signal: Signal) -> None:
    """Booleans have no invalid value in v1.0 (decision), nor range or resolution."""
    assert signal.unit == "-"
    assert (signal.range, signal.resolution, signal.raw_bits, signal.offset, signal.invalid) == (
        None,
        None,
        None,
        None,
        None,
    )


@pytest.mark.parametrize("signal", NUMERIC, ids=lambda s: s.name)
def test_offset_is_on_the_resolution_grid(signal: Signal) -> None:
    """The offset is an integer number of resolution steps, so raw 0 is a grid point."""
    assert signal.resolution is not None and signal.offset is not None
    assert on_grid(signal.offset, signal.resolution), f"{signal.name}: offset off the grid"


@pytest.mark.parametrize("signal", NUMERIC, ids=lambda s: s.name)
def test_invalid_is_the_maximum_raw_value(signal: Signal) -> None:
    """invalid = offset + (2**raw_bits - 1) * resolution (catalogue header rule)."""
    assert signal.resolution is not None and signal.offset is not None
    assert signal.raw_bits is not None and signal.invalid is not None
    expected = signal.offset + (2**signal.raw_bits - 1) * signal.resolution
    assert signal.invalid == pytest.approx(expected, abs=signal.resolution * 1e-6), (
        f"{signal.name}: invalid {signal.invalid}, rule gives {expected}"
    )


@pytest.mark.parametrize("signal", NUMERIC, ids=lambda s: s.name)
def test_range_is_encodable_and_below_invalid(signal: Signal) -> None:
    """The measurement range lies on the encodable grid and strictly below the invalid value."""
    assert signal.range is not None and signal.resolution is not None
    assert signal.offset is not None and signal.invalid is not None
    low, high = signal.range
    assert low >= signal.offset, f"{signal.name}: range minimum below the offset"
    assert high < signal.invalid, f"{signal.name}: range maximum not below the invalid value"
    assert on_grid(low, signal.resolution, signal.offset), f"{signal.name}: minimum off the grid"
    assert on_grid(high, signal.resolution, signal.offset), f"{signal.name}: maximum off the grid"


@pytest.mark.parametrize("signal", NUMERIC, ids=lambda s: s.name)
def test_invalid_value_round_trips_through_quantisation(signal: Signal) -> None:
    """Quantising the invalid value returns the catalogue float itself, bit for bit."""
    assert signal.invalid is not None
    assert quantise(np.array([signal.invalid]), signal)[0] == signal.invalid


def test_quantise_rounds_to_the_decimal_literal() -> None:
    """offset + raw * resolution can miss the decimal literal; quantise returns the literal."""
    signal = catalogue().signal("accel_pedal_position")
    assert 1023 * 0.1 == 102.30000000000001  # the float hazard this guards against
    assert quantise(np.array([102.3, 0.07, 12.34]), signal).tolist() == [102.3, 0.1, 12.3]


@pytest.mark.parametrize(
    ("name", "expected"),
    [("wheel_speed_fl", 2), ("master_cyl_pressure", 1), ("ambient_temp", 1), ("engine_speed", 0)],
)
def test_decimals_are_computed_once_and_kept(name: str, expected: int) -> None:
    """Resolutions 0.01, 0.1, 0.5 and 1. The value is kept on the signal after first use, and a
    kept value changes neither equality nor hash (they compare the catalogue fields only)."""
    signal = load_catalogue().signal(name)
    assert "decimals" not in signal.__dict__
    assert signal.decimals == expected
    assert signal.__dict__["decimals"] == expected
    fresh = dataclasses.replace(signal)
    assert "decimals" not in fresh.__dict__
    assert fresh == signal and hash(fresh) == hash(signal)


def test_quantise_applies_a_negative_offset() -> None:
    signal = catalogue().signal("accel_long")
    assert quantise(np.array([-1.234, 0.0, 2.005]), signal).tolist() == [-1.23, 0.0, 2.0]


@pytest.mark.parametrize(
    ("value", "resolution", "offset", "expected"),
    [
        (0.07, 0.01, 0.0, True),  # 0.07 / 0.01 = 7.000000000000001
        (0.075, 0.01, 0.0, False),
        (-327.68, 0.01, -327.68, True),
        (983.0, 1, -40, True),
        (87.5, 0.5, -40, True),
        (87.25, 0.5, -40, False),
    ],
)
def test_on_grid_tolerates_float_error_only(
    value: float, resolution: float, offset: float, expected: bool
) -> None:
    assert on_grid(value, resolution, offset) is expected
