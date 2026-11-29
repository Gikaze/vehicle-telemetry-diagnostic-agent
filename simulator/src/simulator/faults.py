"""Fault overlay: the scenarios resolved for a fleet (scenarios.py) as per-slot arrays the fleet
loop reads at each step (spec sections 2 and 6).

Physical faults change a model input and their symptoms emerge through the vehicle model:

- caliper drag (caliper_drag, batch_defect): a drag torque on one wheel's brake gives a resisting
  force F_d = drag_torque / r, with r the vehicle's drawn tyre rolling radius. drag(k) gives F_d
  per slot at fleet step k (0 where no drag is active); the drive model applies it while the wheel
  turns (model/drive.py, Step.drag_force), on the longitudinal force balance of its axle
  (axle_drag) and on the heating power of its disc (wheel_drag).

Sensor faults replace a measured value after the sensor layer, while the true state and its laws
continue unchanged:

- coolant sensor short (coolant_sensor_short): while active, the emitted coolant_temp is exactly
  the scenario's stuck_value (no noise); the noise draws are still consumed, so no other reading
  moves. coolant_short(k) gives the slots whose short is active at fleet step k, which the P0117
  monitor reads (diagnostics.py).

A fault is active on the steps [start_step, end_step) of its scenario (D3).
"""

from collections.abc import Mapping

import numpy as np

from simulator.fleet import WHEELS
from simulator.scenarios import CaliperDrag, CoolantShort, Scenario

NEVER = np.iinfo(np.int64).max
FRONT = (WHEELS.index("fl"), WHEELS.index("fr"))


class FaultOverlay:
    """The faults of the slots of `vehicle_ids`, from `assignment` (vehicle ID to scenario,
    scenarios.resolve); `radius` is each slot's drawn tyre rolling radius, m."""

    def __init__(
        self, vehicle_ids: tuple[str, ...], assignment: Mapping[str, Scenario], radius: np.ndarray
    ):
        n = len(vehicle_ids)
        self.drag_force = np.zeros(n)  # N, F_d of a slot with a caliper drag, else 0
        self.drag_wheel = np.full(n, -1)  # index in WHEELS, -1 for none
        self.shorted = np.zeros(n, dtype=bool)  # a coolant sensor short
        self.stuck_coolant = np.zeros(n)  # degC, the shorted reading
        self.start = np.full(n, NEVER, dtype=np.int64)
        self.end = np.full(n, NEVER, dtype=np.int64)
        for i, vehicle_id in enumerate(vehicle_ids):
            scenario = assignment.get(vehicle_id)
            if scenario is None:
                continue
            self.start[i] = scenario.start_step
            self.end[i] = NEVER if scenario.end_step is None else scenario.end_step
            if isinstance(scenario.effect, CaliperDrag):
                self.drag_wheel[i] = WHEELS.index(scenario.effect.wheel)
                self.drag_force[i] = scenario.effect.drag_torque / radius[i]
            elif isinstance(scenario.effect, CoolantShort):
                self.shorted[i] = True
                self.stuck_coolant[i] = scenario.effect.stuck_value
        self.has_drag = bool(np.any(self.drag_wheel >= 0))
        self.has_short = bool(self.shorted.any())

    def active(self, step: int) -> np.ndarray:
        """Slots whose fault is active at fleet step `step`."""
        return (self.start <= step) & (step < self.end)

    def drag(self, step: int) -> np.ndarray | None:
        """F_d per slot at fleet step `step`, N (0 where no drag is active); None when no slot
        has a caliper drag, so the fault-free model runs unchanged."""
        if not self.has_drag:
            return None
        return np.where(self.active(step) & (self.drag_wheel >= 0), self.drag_force, 0.0)

    def coolant_short(self, step: int) -> np.ndarray:
        """Slots whose coolant sensor short is active at fleet step `step`."""
        return self.shorted & self.active(step)

    def measured_coolant(self, measured: np.ndarray, step: int) -> np.ndarray:
        """The emitted coolant_temp, degC: the stuck value where the short is active, the
        sensor layer's reading elsewhere (the same array when no slot has a short)."""
        if not self.has_short:
            return measured
        return np.where(self.coolant_short(step), self.stuck_coolant, measured)

    def axle_drag(self, acted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(front, rear) resisting force per slot, N, of the drag that acted over the step."""
        front = np.isin(self.drag_wheel, FRONT)
        return np.where(front, acted, 0.0), np.where(front, 0.0, acted)

    def wheel_drag(self, acted: np.ndarray) -> np.ndarray:
        """The drag that acted, (n, 4) N in WHEELS order: on each slot's dragging wheel only."""
        wheels = np.arange(len(WHEELS))[None, :] == self.drag_wheel[:, None]
        return np.where(wheels, acted[:, None], 0.0)
