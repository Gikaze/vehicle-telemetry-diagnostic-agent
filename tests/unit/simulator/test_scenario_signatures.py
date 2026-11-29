"""Each fault scenario's signature in the emitted stream, and only that one (spec section 7, item 4;
D11), plus the identity of the vehicles without a fault (D4) and reproducibility (FR-02).

The committed scenario files keep their parameters; their targets and start are moved to a short
four-van fleet (short day plans, VAN-n starting n * 37 s after 06:00), so every run stays well
under a minute. Every message of every run is validated against the committed schema, and the
stream check reads them in collect mode (StreamChecker.anomalies), never stopping at the first.

Expected values come from the configuration, the scenario files and the spec, never from the
stream check: the drag detection bound is a lower bound on the drag's disc temperature difference
stepped from van_model.yaml, and the DTC events are written out from D9.
"""

import dataclasses
import datetime
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import pytest
import yaml
from driven import short_plans
from jsonschema import Draft202012Validator

from simulator import stream
from simulator.catalogue import catalogue
from simulator.clock import StepClock
from simulator.config_files import plausibility, sensors, van_model
from simulator.fleet import Vehicle, load_fleet
from simulator.fleet_state import FleetSimulation, PlanDay
from simulator.paths import scenarios_dir, schema_path
from simulator.plausibility import Anomaly, StreamChecker
from simulator.scenarios import BatchTargets, Scenario, VehicleTargets, load_scenario, resolve
from simulator.sensors import SensorParameters, error_bound
from simulator.serialise import Payload, Serialiser
from simulator.transport import TransportRates

SEED = 42
START_DATE = datetime.date(2026, 1, 5)
MIDNIGHT = datetime.datetime(2026, 1, 5, tzinfo=datetime.UTC)
STEP = datetime.timedelta(milliseconds=100)
STEPS_PER_SECOND = 10
# Two trips of 400 s with a 60 s break.
PLANS = short_plans([400.0, 400.0], [60.0])
# VAN-003's first trip starts at its shift start, 06:00 + 3 * 37 s; the short begins 200.5 s
# later, mid trip and mid window.
SHORT_START = (6 * 3600 + 3 * 37) * STEPS_PER_SECOND + 2005

FL, FR = "brake_disc_temp_est_fl", "brake_disc_temp_est_fr"
AMBIENT, COOLANT, SPEED = "ambient_temp", "coolant_temp", "vehicle_ref_speed"
SPREAD = {"disc_lr_spread_last", "disc_lr_spread_mean"}
RATIO = "disc_front_rear_ratio"

VALIDATOR = Draft202012Validator(json.loads(schema_path().read_text()))


@dataclass(frozen=True)
class Run:
    payloads: list[Payload]
    docs: list[dict[str, Any]]
    anomalies: dict[str, list[Anomaly]]  # by vehicle ID, in delivery order

    def of(self, vehicle_id: str) -> list[dict[str, Any]]:
        return [d for d in self.docs if d["vehicle_id"] == vehicle_id]

    def bytes_of(self, vehicle_id: str) -> list[bytes]:
        return [p.data for p in self.payloads if p.partition_key == vehicle_id]

    def __repr__(self) -> str:
        return f"Run({len(self.docs)} messages)"


def run(vehicles: tuple[Vehicle, ...], plans: PlanDay, scenarios: tuple[Scenario, ...] = ()) -> Run:
    """Day 0 of the fleet through the stream, no delivery defects; every message validated
    against the committed schema, then read by the stream check in delivery order."""
    sim = FleetSimulation(SEED, vehicles, plans, scenarios)
    serialiser = Serialiser(catalogue(), StepClock(START_DATE))
    payloads = list(stream.payloads(sim, 1, TransportRates(), serialiser))
    docs = [json.loads(p.data) for p in payloads]
    for doc in docs:
        VALIDATOR.validate(doc)
    checker = StreamChecker.from_repository()
    found: dict[str, list[Anomaly]] = defaultdict(list)
    for doc in docs:
        for anomaly in checker.anomalies(doc):
            found[anomaly.vehicle_id].append(anomaly)
    return Run(payloads, docs, dict(found))


def on(name: str, vehicles: list[str], start: int) -> Scenario:
    """The committed scenario `name`, its params kept, acting on `vehicles` from step `start`."""
    return dataclasses.replace(
        load_scenario(name),
        targets=VehicleTargets(tuple(vehicles)),
        start_step=start,
        end_step=None,
    )


def stamp(step: int) -> str:
    return (MIDNIGHT + step * STEP).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def step_at(text: str) -> int:
    return (datetime.datetime.fromisoformat(text) - MIDNIGHT) // STEP


def stuck_value() -> float:
    document = yaml.safe_load((scenarios_dir() / "coolant_sensor_short.yaml").read_text())
    return float(document["params"]["stuck_value"]["value"])


FOUR = load_fleet(size=4)
# Correction 3: VAN-046 and VAN-047 (2025-T2), VAN-051 and VAN-054 (2025-T3).
BATCH_VANS = tuple(v for v in load_fleet(size=54) if v.number in (46, 47, 51, 54))


@pytest.fixture(scope="module")
def baseline() -> Run:
    return run(FOUR, PLANS)


@pytest.fixture(scope="module")
def faulted() -> Run:
    """caliper_drag on VAN-002 from midnight (so from its first trip step), coolant_sensor_short on
    VAN-003 from SHORT_START."""
    scenarios = (
        on("caliper_drag", ["VAN-002"], 0),
        on("coolant_sensor_short", ["VAN-003"], SHORT_START),
    )
    return run(FOUR, PLANS, scenarios)


@pytest.fixture(scope="module")
def batch() -> Run:
    return run(BATCH_VANS, PLANS, (load_scenario("batch_defect"),))


# The schema


def test_every_message_of_a_scenario_run_follows_the_committed_schema(faulted: Run) -> None:
    """run() validates every message; preconditions: the run holds a DTC event and a periodic
    message with a code."""
    assert any(
        d["message_type"] == "event" and d["trigger"]["signal"] == "dtcs" for d in faulted.docs
    )
    assert any(d["message_type"] == "periodic" and d["dtcs"] for d in faulted.docs)


# caliper_drag: the detection bound


@dataclass(frozen=True)
class DragBound:
    """A lower bound on the drag's part of T_fl - T_fr, from van_model.yaml.

    The drag adds eta * F_d * v / C_fl to the fl disc, and the disc law is linear, so the drag's
    part D of the fl temperature obeys dD/dt = eta F_d v / C_fl - D / tau(v), with
    1 / tau(v) = (1 + v / v_c) / tau_0. At v_min, with the smallest F_d (largest drawn radius) and
    the largest C_fl (both heat capacity spreads at their top), D tends to
    S = eta F_d,min v_min tau(v_min) / C_max."""

    steady: float  # K, S
    tau: float  # s, tau(v_min)
    fast_reading: float  # km/h, a window min of vehicle_ref_speed at or above it is at v >= v_min

    @classmethod
    def from_config(cls, drag_torque: float) -> "DragBound":
        m = van_model()
        radius = m.si("tyre_rolling_radius") * (1 + m.si("tyre_radius_spread"))
        capacity = (
            m.si("disc_heat_capacity_front")
            * (1 + m.si("disc_heat_capacity_vehicle_spread"))
            * (1 + m.si("disc_heat_capacity_wheel_spread"))
        )
        tau_0 = m.si("disc_cooling_tau_standstill")
        v_c = m.si("disc_cooling_reference_speed") / (
            tau_0 / m.si("disc_cooling_tau_reference") - 1
        )
        tau = tau_0 / (1 + V_MIN / v_c)
        steady = m.si("brake_energy_to_disc") * drag_torque / radius * V_MIN * tau / capacity
        return cls(steady, tau, V_MIN * 3.6 * (1 + READING_MARGIN))


V_MIN = 30 / 3.6  # m/s
# A reference speed reading may lie above the true speed: tyre radius bias (1 %), the inner front
# wheel's geometry while braking (about 1 %, spec section 8) and the wheel speed noise. 5 % covers
# them, so a window whose min reading is at least v_min * 1.05 drives at v >= v_min throughout.
READING_MARGIN = 0.05


def drag_detection_bound(docs: list[dict[str, Any]], bound: DragBound) -> int | None:
    """The seq of the first periodic message at whose last sample the lower bound on the drag's
    difference surely exceeds the disc_lr_spread_last bound of the spec (plausibility.yaml), or
    None. The drag acts from the vehicle's first sample (D = 0 there).

    The bound is stepped over the real elapsed time between the last samples of consecutive
    messages: a window lasts its window_s, and the parked gap between trips the window_start
    difference. Over a window whose min reading is fast, D rises by the v_min law over
    window_s - 0.2 s (one step of slack at each end for the sample convention); the rest of the
    elapsed time, any other window and the parked gap, D decays with tau(v_min). Rising first,
    then decaying, gives the smaller value, so the order is conservative too.

    Why tau(v_min) is a safe decay: while D <= S, driving at v >= v_min only raises D at least as
    fast as the v_min law, and slower driving or rest decays it more slowly (tau(v) >= tau(v_min)
    for v <= v_min; parked cooling is tau_0 = 600 s). Stretches faster than v_min inside a window
    that is not counted as fast still heat at least as much as their faster cooling takes away,
    as long as D <= eta F_d,min tau_0 v_c / C_max, the limit of S(v) at high speed, which is
    above S; the bound D never exceeds S."""
    p = plausibility()
    cat = catalogue()
    sensor = SensorParameters.from_configs(sensors(), cat)
    disc_error = max(error_bound(FL, sensor), error_bound(FR, sensor))
    ambient_error = error_bound(AMBIENT, sensor)
    rel, absolute = p.si("disc_lr_spread_rel_max"), p.si("disc_lr_spread_abs_max")
    spread = van_model().si("disc_heat_capacity_wheel_spread")
    base = 2 * spread / (1 - spread)  # base left/right rise spread from the wheel heat capacities
    drag = 0.0
    previous_last: int | None = None  # ms of the previous message's last sample
    for doc in docs:
        if doc["message_type"] != "periodic":
            continue
        start = step_at(doc["window_start"]) * 100
        length = round(doc["window_s"] * 1000)
        last = start + length - 100
        elapsed = (last - (previous_last if previous_last is not None else start)) / 1000
        previous_last = last
        s = doc["signals"]
        rising = max(length - 200, 0) / 1000 if s[SPEED]["min"] >= bound.fast_reading else 0.0
        drag = bound.steady + (drag - bound.steady) * math.exp(-rising / bound.tau)
        drag *= math.exp(-(elapsed - rising) / bound.tau)
        fl, fr, ambient = s[FL]["last"], s[FR]["last"], s[AMBIENT]["last"]
        # The bound of the last rule, from the spec: rel * (rise + rise error) + abs + 2 * error.
        required = rel * (max(fl, fr) - ambient + disc_error + ambient_error) + absolute
        required += 2 * disc_error
        # The measured fl - fr is at least D, less the base spread of the true fr rise, less the
        # error of the two readings.
        true_fr_rise = fr - ambient + disc_error + ambient_error
        if drag - base * true_fr_rise - 2 * disc_error > required + 1e-6:
            return doc["seq"]
    return None


def check_drag_signature(result: Run, vehicle_id: str, drag_torque: float) -> None:
    """D11 for a front-left caliper drag: disc_lr_spread required, on the front axle with fl above
    fr; disc_front_rear_ratio allowed; nothing else; no event message; the first spread anomaly
    at the latest at the detection bound."""
    docs = result.of(vehicle_id)
    assert docs and all(d["message_type"] == "periodic" for d in docs)
    found = result.anomalies.get(vehicle_id, [])
    rules = {a.rule for a in found}
    assert rules & SPREAD, vehicle_id
    assert rules <= SPREAD | {RATIO}, rules
    by_seq = {d["seq"]: d for d in docs}
    for anomaly in found:
        if anomaly.rule in SPREAD:
            assert anomaly.detail.startswith(f"{FL}/{FR} "), anomaly
            stat = "last" if anomaly.rule == "disc_lr_spread_last" else "mean"
            signals = by_seq[anomaly.seq]["signals"]
            assert signals[FL][stat] > signals[FR][stat], anomaly
    detected = drag_detection_bound(docs, DragBound.from_config(drag_torque))
    assert detected is not None  # precondition: the run is long enough for the bound
    assert min(a.seq for a in found if a.rule in SPREAD) <= detected


def test_caliper_drag_gives_the_front_left_spread_and_nothing_else(faulted: Run) -> None:
    check_drag_signature(faulted, "VAN-002", load_scenario("caliper_drag").effect.drag_torque)


# coolant_sensor_short


def test_coolant_short_gives_the_band_and_the_rate_then_p0117(faulted: Run) -> None:
    """coolant_band in every window from the one holding the activation step, coolant_rate there
    or in the next window, nothing else; coolant_temp exactly the stuck value from activation;
    exactly two P0117 events (D9): failed and pending at activation, confirmed with the warning
    at the first step of trip 2."""
    docs = faulted.of("VAN-003")
    periodic = [d for d in docs if d["message_type"] == "periodic"]
    windows = [
        (step_at(d["window_start"]), round(d["window_s"] * STEPS_PER_SECOND)) for d in periodic
    ]
    index = {d["seq"]: i for i, d in enumerate(periodic)}
    act = next(i for i, (s, n) in enumerate(windows) if s < SHORT_START < s + n)

    def full_after(i: int) -> bool:
        return (
            windows[i][1] == 100
            and windows[i - 1][1] == 100
            and windows[i - 1][0] + 100 == windows[i][0]
        )

    # Preconditions: the activation step lies inside a full window that follows a full window,
    # and the next window is full and consecutive too.
    assert full_after(act) and full_after(act + 1)

    found = faulted.anomalies["VAN-003"]
    assert {a.rule for a in found} <= {"coolant_band", "coolant_rate"}
    band = {index[a.seq] for a in found if a.rule == "coolant_band"}
    rate = {index[a.seq] for a in found if a.rule == "coolant_rate"}
    assert band == set(range(act, len(periodic)))
    assert rate and rate <= {act, act + 1}

    stuck = stuck_value()
    assert periodic[act]["signals"][COOLANT]["max"] == stuck
    assert periodic[act]["signals"][COOLANT]["last"] == stuck
    for doc in periodic[act + 1 :]:
        assert set(doc["signals"][COOLANT].values()) == {stuck}, doc["window_start"]

    # Trip 2 starts at the only window that does not follow its predecessor directly.
    breaks = [
        i for i in range(1, len(windows)) if windows[i][0] > windows[i - 1][0] + windows[i - 1][1]
    ]
    assert len(breaks) == 1
    second = windows[breaks[0]][0]
    assert second > SHORT_START

    def entry(pending_cycles: int, confirmed: bool) -> dict[str, Any]:
        return {
            "code": "P0117",
            "ecu": "ecm",
            "test_failed": True,
            "pending": True,
            "confirmed": confirmed,
            "warning_indicator": confirmed,
            "failed_cycles": pending_cycles,
            "first_failed": stamp(SHORT_START),
        }

    events = [(d["window_start"], d["trigger"]) for d in docs if d["message_type"] == "event"]
    assert events == [
        (stamp(SHORT_START), {"signal": "dtcs", "dtc": entry(1, False)}),
        (stamp(second), {"signal": "dtcs", "dtc": entry(2, True)}),
    ]


# batch_defect


def test_batch_defect_gives_the_drag_signature_on_the_affected_vans_only(batch: Run) -> None:
    """Preconditions counted from the resolution (whose draws test_scenarios.py checks against
    the documented entropy): in 2025-T3 at least one affected and one unaffected van, and at least
    one affected van outside it."""
    scenario = load_scenario("batch_defect")
    assert isinstance(scenario.targets, BatchTargets)
    affected = set(resolve((scenario,), BATCH_VANS, SEED))
    in_batch = {v.id for v in BATCH_VANS if v.batch == scenario.targets.batch}
    assert len(affected & in_batch) >= 1
    assert len(in_batch - affected) >= 1
    assert len(affected - in_batch) >= 1
    for vehicle in BATCH_VANS:
        if vehicle.id in affected:
            check_drag_signature(batch, vehicle.id, scenario.effect.drag_torque)
        else:
            docs = batch.of(vehicle.id)
            assert docs and all(d["message_type"] == "periodic" for d in docs)
            assert vehicle.id not in batch.anomalies, batch.anomalies[vehicle.id][:3]


# D4 and FR-02


def test_vans_without_a_fault_send_the_bytes_of_the_run_without_scenarios(
    baseline: Run, faulted: Run
) -> None:
    assert not baseline.anomalies
    for vehicle_id in ("VAN-001", "VAN-004"):
        assert faulted.bytes_of(vehicle_id)
        assert faulted.bytes_of(vehicle_id) == baseline.bytes_of(vehicle_id)
        assert vehicle_id not in faulted.anomalies
    for vehicle_id in ("VAN-002", "VAN-003"):
        assert faulted.bytes_of(vehicle_id) != baseline.bytes_of(vehicle_id)


def test_the_same_seed_gives_the_same_bytes_with_a_scenario() -> None:
    fleet, plans = load_fleet(size=2), short_plans([120.0], [])
    scenarios = (on("coolant_sensor_short", ["VAN-002"], 0),)
    first, second = run(fleet, plans, scenarios), run(fleet, plans, scenarios)
    assert any(d["message_type"] == "event" for d in first.of("VAN-002"))
    assert first.payloads == second.payloads
