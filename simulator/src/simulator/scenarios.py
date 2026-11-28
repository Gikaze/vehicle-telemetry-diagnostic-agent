"""Fault scenario files and their targets (FR-02, spec section 6).

A scenario lives in `scenarios/<name>.yaml` under SIM_HOME (paths.scenarios_dir) and is loaded
like the configuration files (params.load_config): a declared structure per scenario, unknown keys
refused, and every parameter as {value, unit, rationale}. Fields:

    name                the file stem
    level               physical (a model parameter changes) or sensor (a reading is replaced)
    targets             {vehicles: [VAN-042, ...]}, or for batch_defect {batch, probability,
                        other_batches_probability}
    start               {day, time: "HH:MM"}: simulated UTC, day 0 = the start date
    end                 optional, same form, after start; absent: until the end of the run
    params              the scenario's own parameters
    expected_signature  text, documentation only (the scenario tests hold the rules they check)

The scenarios are the three of spec section 6; their names select their effect:

    caliper_drag          physical  extra drag torque on one wheel (params: wheel, drag_torque)
    batch_defect          physical  caliper_drag on vehicles drawn per production batch
    coolant_sensor_short  sensor    coolant_temp reads stuck_value (params: stuck_value)

A fault is active on the fleet steps [start, end) (D3: from the first step at or after start, up to
the step before end); a vehicle parked at start gets it from its next trip.

Batch draws (D4): for batch_defect, each vehicle takes one uniform draw in [0, 1) from its SCENARIO
stream indexed by the BLAKE2b key of the scenario name (rng.name_key), so the draw depends only on
the root seed, the vehicle ID and the scenario name: adding or removing another scenario, or another
vehicle, never changes it. A vehicle of the target batch is affected when its draw is below
`probability`, any other vehicle when it is below `other_batches_probability`.

resolve() assigns at most one scenario per vehicle, after the batch draws: a vehicle targeted by
two selected scenarios is refused, and so is a target vehicle or batch outside the fleet. A
combination of scenarios accepted with one seed may therefore be refused with another.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from simulator.catalogue import Catalogue, catalogue, on_grid
from simulator.clock import step_of
from simulator.fleet import WHEELS, Vehicle
from simulator.params import Config, ConfigError, Layout, load_config
from simulator.paths import scenarios_dir
from simulator.rng import Stream, name_key, vehicle_generator

LEVELS = ("physical", "sensor")
COOLANT = "coolant_temp"


@dataclass(frozen=True)
class CaliperDrag:
    """Extra drag torque on one wheel's brake (physical level)."""

    wheel: str  # fl, fr, rl or rr
    drag_torque: float  # N m


@dataclass(frozen=True)
class CoolantShort:
    """Coolant temperature sensor circuit shorted to ground (sensor level): the reading sticks."""

    stuck_value: float  # degC, on the catalogue grid of coolant_temp


Effect = CaliperDrag | CoolantShort


@dataclass(frozen=True)
class VehicleTargets:
    vehicles: tuple[str, ...]


@dataclass(frozen=True)
class BatchTargets:
    batch: str
    probability: float
    other_batches_probability: float


Targets = VehicleTargets | BatchTargets


@dataclass(frozen=True)
class Scenario:
    name: str
    level: str
    targets: Targets
    start_step: int  # first fleet step of the fault window
    end_step: int | None  # first fleet step after it; None: until the end of the run
    effect: Effect
    expected_signature: str

    def active(self, step: int) -> bool:
        """The fault acts at fleet step `step` (D3)."""
        return step >= self.start_step and (self.end_step is None or step < self.end_step)


# Structure shared by every scenario file.
_COMMON = {
    ("name",): str,
    ("level",): str,
    ("start", "day"): int,
    ("start", "time"): str,
    ("end", "day"): int,
    ("end", "time"): str,
    ("expected_signature",): str,
}
_OPTIONAL = frozenset({("end", "day"), ("end", "time")})
_VEHICLE_TARGETS = {("targets", "vehicles"): list}
_BATCH_TARGETS = {("targets", "batch"): str}
_BATCH_PARAMETERS = frozenset({"probability", "other_batches_probability"})
_CALIPER = {("params", "wheel"): str}

# Per scenario: its level, the layout of its file, and the unit each parameter must state.
_SCENARIOS: dict[str, tuple[str, Layout, dict[str, str]]] = {
    "caliper_drag": (
        "physical",
        Layout({**_COMMON, **_VEHICLE_TARGETS, **_CALIPER}, frozenset({"drag_torque"}), _OPTIONAL),
        {"drag_torque": "Nm"},
    ),
    "batch_defect": (
        "physical",
        Layout(
            {**_COMMON, **_BATCH_TARGETS, **_CALIPER},
            frozenset({"drag_torque"}) | _BATCH_PARAMETERS,
            _OPTIONAL,
        ),
        {"drag_torque": "Nm", "probability": "-", "other_batches_probability": "-"},
    ),
    "coolant_sensor_short": (
        "sensor",
        Layout({**_COMMON, **_VEHICLE_TARGETS}, frozenset({"stuck_value"}), _OPTIONAL),
        {"stuck_value": "degC"},
    ),
}
SCENARIO_NAMES = tuple(_SCENARIOS)


def load_scenario(
    name: str, directory: Path | None = None, catalogue_: Catalogue | None = None
) -> Scenario:
    """The scenario `name` from `directory` (default: paths.scenarios_dir()), checked against the
    catalogue `catalogue_` (default: the repository's)."""
    if name not in _SCENARIOS:
        raise ConfigError(f"unknown scenario {name!r} (known: {', '.join(SCENARIO_NAMES)})")
    path = (directory or scenarios_dir()) / f"{name}.yaml"
    if not path.is_file():
        raise ConfigError(f"scenario {name!r}: no file {path}")
    level, layout, units = _SCENARIOS[name]
    config = load_config(path, layout)
    where = path.name
    s = config.structure
    if s[("name",)] != name:
        raise ConfigError(f"{where}: name {s[('name',)]!r} is not the file stem {name!r}")
    if s[("level",)] != level:
        raise ConfigError(f"{where}: level must be {level!r} for {name}, got {s[('level',)]!r}")
    for parameter, unit in units.items():
        if config.parameters[parameter].unit != unit:
            raise ConfigError(f"{where}: {parameter} must be given in {unit}")
    if not s[("expected_signature",)].strip():
        raise ConfigError(f"{where}: expected_signature must be non-empty text")
    start = _step(config, "start", where)
    end = _step(config, "end", where) if ("end", "day") in s or ("end", "time") in s else None
    if end is not None and end <= start:
        raise ConfigError(f"{where}: end must be after start")
    return Scenario(
        name=name,
        level=level,
        targets=_targets(config, where),
        start_step=start,
        end_step=end,
        effect=_effect(name, config, where, catalogue_ or catalogue()),
        expected_signature=s[("expected_signature",)],
    )


def load_scenarios(
    names: Sequence[str], directory: Path | None = None, catalogue_: Catalogue | None = None
) -> tuple[Scenario, ...]:
    """The scenarios `names`, in that order (a name selected twice is refused by resolve)."""
    return tuple(load_scenario(name, directory, catalogue_) for name in names)


def _step(config: Config, key: str, where: str) -> int:
    s = config.structure
    if (key, "day") not in s or (key, "time") not in s:
        raise ConfigError(f"{where}: {key} needs both day and time")
    try:
        return step_of(s[(key, "day")], s[(key, "time")])
    except ValueError as error:
        raise ConfigError(f"{where}: {key}: {error}") from error


def _targets(config: Config, where: str) -> Targets:
    s = config.structure
    if ("targets", "batch") in s:
        probabilities = {}
        for name in sorted(_BATCH_PARAMETERS):
            value = config.value(name)
            if isinstance(value, list) or not 0 <= value <= 1:
                raise ConfigError(f"{where}: {name} must be a probability between 0 and 1")
            probabilities[name] = float(value)
        return BatchTargets(batch=s[("targets", "batch")], **probabilities)
    vehicles = s[("targets", "vehicles")]
    if not vehicles or not all(isinstance(v, str) and v for v in vehicles):
        raise ConfigError(f"{where}: targets.vehicles must list vehicle IDs")
    if len(set(vehicles)) != len(vehicles):
        raise ConfigError(f"{where}: a vehicle is listed twice in targets.vehicles")
    return VehicleTargets(vehicles=tuple(vehicles))


def _effect(name: str, config: Config, where: str, catalogue_: Catalogue) -> Effect:
    if name == "coolant_sensor_short":
        value = config.value("stuck_value")
        signal = catalogue_.signal(COOLANT)
        assert signal.range is not None and signal.resolution is not None
        low, high = signal.range
        if isinstance(value, list) or not low <= value <= high:
            raise ConfigError(
                f"{where}: stuck_value must lie in the {COOLANT} range [{low}, {high}]"
            )
        if not on_grid(value, signal.resolution, signal.offset or 0.0):
            raise ConfigError(f"{where}: stuck_value must lie on the {COOLANT} grid")
        # Never the invalid value: every catalogue range lies below it (test_catalogue.py).
        return CoolantShort(stuck_value=float(value))
    wheel = config.structure[("params", "wheel")]
    if wheel not in WHEELS:
        raise ConfigError(f"{where}: wheel must be one of {', '.join(WHEELS)}, got {wheel!r}")
    torque = config.value("drag_torque")
    if isinstance(torque, list) or not torque > 0:
        raise ConfigError(f"{where}: drag_torque must be positive")
    return CaliperDrag(wheel=wheel, drag_torque=float(config.si("drag_torque")))


def batch_draw(root_seed: int, vehicle_id: str, scenario: str) -> float:
    """The vehicle's uniform draw in [0, 1) for `scenario` (D4): a function of the root seed, the
    vehicle ID and the scenario name only."""
    generator = vehicle_generator(root_seed, vehicle_id, Stream.SCENARIO, name_key(scenario))
    return float(generator.random())


def affected(scenario: Scenario, vehicles: Iterable[Vehicle], root_seed: int) -> tuple[str, ...]:
    """IDs of the vehicles of `vehicles` that `scenario` acts on, in fleet order."""
    targets = scenario.targets
    if isinstance(targets, VehicleTargets):
        chosen = set(targets.vehicles)
        return tuple(v.id for v in vehicles if v.id in chosen)
    return tuple(
        v.id
        for v in vehicles
        if batch_draw(root_seed, v.id, scenario.name)
        < (targets.probability if v.batch == targets.batch else targets.other_batches_probability)
    )


def resolve(
    scenarios: Sequence[Scenario], vehicles: Sequence[Vehicle], root_seed: int
) -> dict[str, Scenario]:
    """The scenario acting on each affected vehicle, by vehicle ID. Refuses a target vehicle or a
    batch outside `vehicles`, and a vehicle that two scenarios act on (after the batch draws)."""
    ids = {v.id for v in vehicles}
    batches = {v.batch for v in vehicles}
    names = [s.name for s in scenarios]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ConfigError(f"scenario selected more than once: {', '.join(repeated)}")
    for scenario in scenarios:
        targets = scenario.targets
        if isinstance(targets, VehicleTargets):
            outside = [v for v in targets.vehicles if v not in ids]
            if outside:
                raise ConfigError(
                    f"scenario {scenario.name}: target vehicles not in the fleet: "
                    + ", ".join(outside)
                )
        elif targets.batch not in batches:
            raise ConfigError(
                f"scenario {scenario.name}: target batch {targets.batch} has no vehicle in "
                "the fleet"
            )
    assignment: dict[str, Scenario] = {}
    for scenario in scenarios:
        for vehicle_id in affected(scenario, vehicles, root_seed):
            if vehicle_id in assignment:
                raise ConfigError(
                    f"{vehicle_id} is targeted by both {assignment[vehicle_id].name} and "
                    f"{scenario.name} with seed {root_seed}: select one of them"
                )
            assignment[vehicle_id] = scenario
    return assignment
