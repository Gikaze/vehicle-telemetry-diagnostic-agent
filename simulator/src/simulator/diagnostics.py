"""Monitors and the fault manager: DTC status bits with a cycle-based debounce (FR-18, spec section
6).

Each code of the catalogue's `diagnostics` section has a monitor (MONITORS). At every step of a
trip, the monitor of each code reports failed or passed for every vehicle with a trip in progress.
The fault manager keeps, per vehicle and code, a subset of the UDS DTC status byte and two
counters. Its state is carried across trips and days (it is never reset), and an operation cycle is
one trip:

- test_failed: the last report (kept between trips, not reset at ignition);
- at the first failed report of a cycle: failed_cycles += 1 (cumulative, never decreases), pending
  is set, first_failed is set to the step of that report if it was unset (never changed after);
- confirmed: set at the report that brings failed_cycles to confirmation_cycles
  (diagnostics.yaml); never cleared in v1.0 (no ageing, no clearing);
- warning_indicator: confirmed and the code's warning_indicator flag (catalogue);
- pending: cleared at the last step of a cycle with no failed report;
- present: from the first failed report on, for the rest of the run (the code is reported).

Per step the fleet loop calls start_cycle for the trips starting at that step, then report, then
end_cycle for the trips ending at that step. changed() tells which codes had one of the four bits
change in that step, which sends a DTC event message.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from simulator.catalogue import Dtc
from simulator.faults import FaultOverlay
from simulator.params import Config

STATUS_BITS = ("test_failed", "pending", "confirmed", "warning_indicator")
NOT_FAILED = -1  # first_failed of a code that never failed

# A monitor: the faults of the fleet and a fleet step -> failed, per slot.
Monitor = Callable[[FaultOverlay, int], np.ndarray]


def coolant_circuit_low(faults: FaultOverlay, step: int) -> np.ndarray:
    """P0117: failed while the coolant sensor circuit is shorted to ground."""
    return faults.coolant_short(step)


MONITORS: dict[str, Monitor] = {"P0117": coolant_circuit_low}


def monitors_for(codes: tuple[Dtc, ...]) -> tuple[Monitor, ...]:
    """The monitor of each code, in the same order; every code needs one and every monitor a
    code."""
    names = {dtc.code for dtc in codes}
    missing = sorted(names - set(MONITORS))
    unused = sorted(set(MONITORS) - names)
    if missing or unused:
        raise ValueError(f"codes without a monitor {missing}, monitors without a code {unused}")
    return tuple(MONITORS[dtc.code] for dtc in codes)


def confirmation_cycles(config: Config) -> int:
    return int(config.value("confirmation_cycles"))


@dataclass(frozen=True)
class DtcStatus:
    """The status of every code of every slot after a step, arrays (n, codes); copies."""

    test_failed: np.ndarray
    pending: np.ndarray
    confirmed: np.ndarray
    warning_indicator: np.ndarray
    failed_cycles: np.ndarray  # int64
    first_failed: np.ndarray  # int64 fleet step, NOT_FAILED if never failed
    present: np.ndarray  # reported in dtcs: failed at least once


class FaultManager:
    """Status bits of `codes` (catalogue order) for `n` slots."""

    def __init__(self, n: int, codes: tuple[Dtc, ...], confirmation: int):
        if confirmation < 1:
            raise ValueError("confirmation_cycles must be at least 1")
        shape = (n, len(codes))
        self.confirmation = confirmation
        self.flag = np.array([dtc.warning_indicator for dtc in codes], dtype=bool)
        self.test_failed = np.zeros(shape, dtype=bool)
        self.pending = np.zeros(shape, dtype=bool)
        self.confirmed = np.zeros(shape, dtype=bool)
        self.failed_cycles = np.zeros(shape, dtype=np.int64)
        self.first_failed = np.full(shape, NOT_FAILED, dtype=np.int64)
        self.failed_this_cycle = np.zeros(shape, dtype=bool)

    @property
    def warning_indicator(self) -> np.ndarray:
        return self.confirmed & self.flag[None, :]

    def bits(self) -> np.ndarray:
        """The four status bits, (n, codes, 4) in STATUS_BITS order."""
        return np.stack(
            [self.test_failed, self.pending, self.confirmed, self.warning_indicator], axis=-1
        )

    def start_cycle(self, slots: np.ndarray) -> None:
        """A trip (operation cycle) starts for `slots` (indices or a bool mask)."""
        self.failed_this_cycle[slots] = False

    def report(self, active: np.ndarray, failed: np.ndarray, step: int) -> None:
        """The monitors' reports of fleet step `step`: `failed` (n, codes), read on the slots
        with a trip in progress (`active`, (n,))."""
        reported = active[:, None]
        failed = failed & reported
        new_cycle = failed & ~self.failed_this_cycle
        self.test_failed = np.where(reported, failed, self.test_failed)
        self.failed_cycles = self.failed_cycles + new_cycle
        self.pending = self.pending | new_cycle
        self.first_failed = np.where(
            new_cycle & (self.first_failed == NOT_FAILED), step, self.first_failed
        )
        self.confirmed = self.confirmed | (new_cycle & (self.failed_cycles >= self.confirmation))
        self.failed_this_cycle = self.failed_this_cycle | failed

    def end_cycle(self, ended: np.ndarray) -> None:
        """The trips of `ended` ((n,) bool) end at this step: a cycle without a failed report
        clears pending."""
        clean = ended[:, None] & ~self.failed_this_cycle
        self.pending = np.where(clean, False, self.pending)

    def status(self) -> DtcStatus:
        return DtcStatus(
            test_failed=self.test_failed.copy(),
            pending=self.pending.copy(),
            confirmed=self.confirmed.copy(),
            warning_indicator=self.warning_indicator,
            failed_cycles=self.failed_cycles.copy(),
            first_failed=self.first_failed.copy(),
            present=self.first_failed != NOT_FAILED,
        )
