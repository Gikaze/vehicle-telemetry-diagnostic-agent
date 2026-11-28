"""Fault scenario files and their targets (spec section 6): loading, refusals, activation window and
the batch draws (D4), whose expected values are rebuilt here from the documented entropy."""

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from simulator.fleet import load_fleet
from simulator.params import ConfigError
from simulator.paths import scenarios_dir
from simulator.scenarios import (
    SCENARIO_NAMES,
    BatchTargets,
    CaliperDrag,
    CoolantShort,
    VehicleTargets,
    affected,
    batch_draw,
    load_scenario,
    load_scenarios,
    resolve,
)

SEED = 42
FLEET = load_fleet(size=100)
STEPS_PER_HOUR = 36_000  # 0.1 s steps


def committed(name: str) -> dict[str, Any]:
    return yaml.safe_load((scenarios_dir() / f"{name}.yaml").read_text())


def write(directory: Path, name: str, document: dict[str, Any]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.yaml").write_text(yaml.safe_dump(document))
    return directory


def edited(tmp_path: Path, name: str, change) -> Path:
    """A directory holding the committed file `name`, changed in place by `change(document)`."""
    document = committed(name)
    change(document)
    return write(tmp_path / "scenarios", name, document)


def expected_draw(seed: int, vehicle_id: str, scenario: str) -> float:
    """The documented D4 entropy: indexed vehicle namespace 2, BLAKE2b of the ID, stream 6, one
    index (BLAKE2b of the scenario name), root seed last."""

    def key(text: str) -> int:
        return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")

    entropy = [2, key(vehicle_id), 6, 1, key(scenario), seed]
    return float(np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy))).random())


# Loading


def test_the_committed_files_load() -> None:
    caliper = load_scenario("caliper_drag")
    assert caliper.level == "physical"
    assert caliper.targets == VehicleTargets(("VAN-042",))
    assert caliper.effect == CaliperDrag(wheel="fl", drag_torque=40.0)
    assert caliper.start_step == 8 * STEPS_PER_HOUR and caliper.end_step is None
    batch = load_scenario("batch_defect")
    assert batch.targets == BatchTargets("2025-T3", 0.6, 0.04)
    assert batch.effect == CaliperDrag(wheel="fl", drag_torque=40.0)
    short = load_scenario("coolant_sensor_short")
    assert short.level == "sensor" and short.effect == CoolantShort(stuck_value=140.0)
    assert short.start_step == round(9.5 * STEPS_PER_HOUR)


def test_the_committed_files_resolve_together_over_the_fleet_with_seed_42() -> None:
    """Every committed target lies in the 100-van fleet, and the three scenarios, selected together
    with the default seed, act on disjoint vehicles."""
    scenarios = load_scenarios(SCENARIO_NAMES)
    assignment = resolve(scenarios, FLEET, SEED)
    assert assignment["VAN-042"].name == "caliper_drag"
    assert assignment["VAN-017"].name == "coolant_sensor_short"
    assert {s.name for s in assignment.values()} == set(SCENARIO_NAMES)


def test_the_spec_example_is_the_committed_caliper_drag_file() -> None:
    spec = (Path(__file__).resolve().parents[3] / "docs" / "simulator-spec.md").read_text()
    example = spec.split("The committed `caliper_drag.yaml`:\n\n```yaml\n", 1)[1].split("```", 1)[0]
    assert example == (scenarios_dir() / "caliper_drag.yaml").read_text()


def test_an_end_bounds_the_window(tmp_path: Path) -> None:
    directory = edited(
        tmp_path, "caliper_drag", lambda d: d.update(end={"day": 1, "time": "07:30"})
    )
    scenario = load_scenario("caliper_drag", directory)
    assert scenario.end_step == 24 * STEPS_PER_HOUR + round(7.5 * STEPS_PER_HOUR)


def test_the_fault_window_is_start_inclusive_end_exclusive(tmp_path: Path) -> None:
    """D3: active from the first step at or after start up to the step before end."""
    directory = edited(
        tmp_path, "caliper_drag", lambda d: d.update(end={"day": 0, "time": "08:01"})
    )
    scenario = load_scenario("caliper_drag", directory)
    start, end = 8 * STEPS_PER_HOUR, 8 * STEPS_PER_HOUR + 600
    assert [scenario.active(k) for k in (start - 1, start, end - 1, end)] == [
        False,
        True,
        True,
        False,
    ]
    assert load_scenario("caliper_drag").active(10**9)  # no end: until the end of the run


def _set(path: tuple[str, ...], value: Any):
    def change(document: dict[str, Any]) -> None:
        node = document
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value

    return change


def _delete(path: tuple[str, ...]):
    def change(document: dict[str, Any]) -> None:
        node = document
        for key in path[:-1]:
            node = node[key]
        del node[path[-1]]

    return change


@pytest.mark.parametrize(
    ("name", "change", "message"),
    [
        ("caliper_drag", _set(("name",), "brake_drag"), "is not the file stem"),
        ("caliper_drag", _set(("level",), "sensor"), "level must be 'physical'"),
        ("coolant_sensor_short", _set(("level",), "physical"), "level must be 'sensor'"),
        ("caliper_drag", _set(("colour",), "red"), "expected a parameter"),
        ("caliper_drag", _set(("params", "speed"), 3), "expected a parameter"),
        ("caliper_drag", _delete(("params", "drag_torque", "rationale")), "needs exactly value"),
        ("caliper_drag", _delete(("expected_signature",)), "missing structural fields"),
        ("caliper_drag", _set(("expected_signature",), " "), "expected_signature must be"),
        ("caliper_drag", _set(("start", "time"), "8:00"), "HH:MM"),
        ("caliper_drag", _set(("start", "time"), "24:00"), "HH:MM"),
        ("caliper_drag", _set(("start", "time"), "07:60"), "HH:MM"),
        ("caliper_drag", _set(("start", "day"), -1), "must not be negative"),
        ("caliper_drag", _set(("end",), {"day": 0, "time": "08:00"}), "end must be after start"),
        ("caliper_drag", _set(("end",), {"day": 0, "time": "07:59"}), "end must be after start"),
        ("caliper_drag", _set(("end",), {"day": 1}), "end needs both day and time"),
        ("caliper_drag", _set(("params", "wheel"), "front"), "wheel must be one of"),
        ("caliper_drag", _set(("params", "drag_torque", "value"), 0), "must be positive"),
        ("caliper_drag", _set(("params", "drag_torque", "unit"), "N"), "unknown unit"),
        ("caliper_drag", _set(("params", "drag_torque", "unit"), "m"), "given in Nm"),
        ("caliper_drag", _set(("targets", "vehicles"), []), "must list vehicle IDs"),
        ("caliper_drag", _set(("targets", "vehicles"), [42]), "must list vehicle IDs"),
        ("caliper_drag", _set(("targets", "vehicles"), ["VAN-001"] * 2), "listed twice"),
        ("caliper_drag", _set(("targets",), {"batch": "2025-T3"}), "expected a parameter"),
        ("batch_defect", _set(("targets", "probability", "value"), 1.5), "between 0 and 1"),
        (
            "batch_defect",
            _set(("targets", "other_batches_probability", "value"), -0.1),
            "between 0 and 1",
        ),
        ("batch_defect", _set(("targets", "probability", "unit"), "%"), "given in -"),
        ("coolant_sensor_short", _set(("params", "stuck_value", "value"), 216), "range"),
        ("coolant_sensor_short", _set(("params", "stuck_value", "value"), -41), "range"),
        ("coolant_sensor_short", _set(("params", "stuck_value", "value"), 140.5), "grid"),
        ("coolant_sensor_short", _set(("params", "stuck_value", "unit"), "K"), "given in degC"),
    ],
)
def test_a_malformed_scenario_is_refused(tmp_path: Path, name: str, change, message: str) -> None:
    directory = edited(tmp_path, name, change)
    with pytest.raises(ConfigError, match=message):
        load_scenario(name, directory)


def test_an_unknown_scenario_is_refused(tmp_path: Path) -> None:
    directory = write(tmp_path, "tyre_leak", {"name": "tyre_leak"})
    with pytest.raises(ConfigError, match="unknown scenario 'tyre_leak'"):
        load_scenario("tyre_leak", directory)


def test_a_known_scenario_without_its_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="no file"):
        load_scenario("caliper_drag", tmp_path)


# Targets


def caliper_on(vehicle_ids: list[str], tmp_path: Path):
    directory = edited(tmp_path, "caliper_drag", _set(("targets", "vehicles"), vehicle_ids))
    return load_scenario("caliper_drag", directory)


def test_a_target_vehicle_outside_the_fleet_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not in the fleet: VAN-042"):
        resolve([caliper_on(["VAN-001", "VAN-042"], tmp_path)], FLEET[:30], SEED)


def test_a_target_batch_outside_the_fleet_is_refused() -> None:
    with pytest.raises(ConfigError, match="batch 2025-T3 has no vehicle in the fleet"):
        resolve([load_scenario("batch_defect")], FLEET[:50], SEED)


def test_a_scenario_selected_twice_is_refused() -> None:
    caliper = load_scenario("caliper_drag")
    with pytest.raises(ConfigError, match="selected more than once: caliper_drag"):
        resolve([caliper, caliper], FLEET, SEED)


def test_two_scenarios_on_one_listed_vehicle_are_refused_by_name(tmp_path: Path) -> None:
    short = edited(
        tmp_path / "a", "coolant_sensor_short", _set(("targets", "vehicles"), ["VAN-042"])
    )
    scenarios = [load_scenario("caliper_drag"), load_scenario("coolant_sensor_short", short)]
    with pytest.raises(
        ConfigError, match="VAN-042 is targeted by both caliper_drag and coolant_sensor_short"
    ):
        resolve(scenarios, FLEET, SEED)


def test_an_overlap_through_a_batch_draw_is_refused(tmp_path: Path) -> None:
    """VAN-012 (batch 2025-T1) is drawn by batch_defect with seed 42 (rebuilt draw below 0.04):
    caliper_drag on VAN-012 overlaps it only after the draws."""
    assert expected_draw(SEED, "VAN-012", "batch_defect") < 0.04
    scenarios = [caliper_on(["VAN-012"], tmp_path), load_scenario("batch_defect")]
    with pytest.raises(ConfigError, match="VAN-012 is targeted by both caliper_drag and batch"):
        resolve(scenarios, FLEET, SEED)


# Batch draws (D4)


@pytest.mark.parametrize("vehicle_id", ["VAN-001", "VAN-042", "VAN-051", "VAN-100"])
@pytest.mark.parametrize("seed", [0, 42])
def test_the_batch_draw_follows_the_documented_entropy(seed: int, vehicle_id: str) -> None:
    assert batch_draw(seed, vehicle_id, "batch_defect") == expected_draw(
        seed, vehicle_id, "batch_defect"
    )


def test_the_affected_vehicles_follow_the_rebuilt_draws_and_are_printed() -> None:
    """Expected set from the rebuilt draws and the rule of D6 (below the batch's probability)."""
    batch = load_scenario("batch_defect")
    expected = [
        v.id
        for v in FLEET
        if expected_draw(SEED, v.id, "batch_defect") < (0.6 if v.batch == "2025-T3" else 0.04)
    ]
    found = affected(batch, FLEET, SEED)
    print(f"\nbatch_defect, seed {SEED}, 100 vans: {len(found)} affected: {', '.join(found)}")
    assert list(found) == expected
    inside = [v for v in found if FLEET[int(v[4:]) - 1].batch == "2025-T3"]
    assert inside and len(inside) < len(found)  # both kinds present: the rule was live


def test_a_draw_equal_to_the_probability_is_not_affected(tmp_path: Path) -> None:
    """Strictly below (D6): a probability set to VAN-051's own draw leaves VAN-051 out."""
    draw = expected_draw(SEED, "VAN-051", "batch_defect")
    directory = edited(tmp_path, "batch_defect", _set(("targets", "probability", "value"), draw))
    batch = load_scenario("batch_defect", directory)
    assert "VAN-051" not in affected(batch, FLEET, SEED)
    higher = edited(
        tmp_path / "b",
        "batch_defect",
        _set(("targets", "probability", "value"), float(np.nextafter(draw, 1.0))),
    )
    assert "VAN-051" in affected(load_scenario("batch_defect", higher), FLEET, SEED)


def test_the_affected_vehicles_do_not_depend_on_the_fleet_or_the_other_scenarios(
    tmp_path: Path,
) -> None:
    batch = load_scenario("batch_defect")
    alone = resolve([batch], FLEET, SEED)
    reversed_fleet = resolve([batch], tuple(reversed(FLEET)), SEED)
    subset = FLEET[45:60]
    in_subset = resolve([batch], subset, SEED)
    caliper = caliper_on(["VAN-099"], tmp_path)
    with_other = resolve([caliper, batch], FLEET, SEED)
    assert set(alone) == set(reversed_fleet)
    assert set(in_subset) == set(alone) & {v.id for v in subset}
    assert set(with_other) - {"VAN-099"} == set(alone)
    assert set(in_subset)  # the subset holds affected vans


def test_the_draw_depends_on_the_seed_and_the_scenario_name() -> None:
    reference = batch_draw(SEED, "VAN-051", "batch_defect")
    assert batch_draw(SEED + 1, "VAN-051", "batch_defect") != reference
    assert batch_draw(SEED, "VAN-051", "caliper_drag") != reference
    assert batch_draw(SEED, "VAN-052", "batch_defect") != reference
