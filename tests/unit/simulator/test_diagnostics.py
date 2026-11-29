"""FR-18: the fault manager's DTC status bits and cycle-based debounce (spec section 6), on
synthetic monitor reports. Expected bits are written out by hand from the rules of D9."""

import numpy as np
import pytest

from simulator.catalogue import Dtc, catalogue
from simulator.config_files import diagnostics
from simulator.diagnostics import (
    MONITORS,
    NOT_FAILED,
    STATUS_BITS,
    FaultManager,
    confirmation_cycles,
    monitors_for,
)

LAMP = Dtc("P0117", "ecm", "coolant sensor circuit low", warning_indicator=True)
QUIET = Dtc("P9999", "ecm", "a code that requests no lamp", warning_indicator=False)


class Driven:
    """One slot, one or more codes, driven trip by trip from lists of failed reports."""

    def __init__(self, codes: tuple[Dtc, ...] = (LAMP,), confirmation: int = 2):
        self.manager = FaultManager(1, codes, confirmation)
        self.codes = len(codes)
        self.step = 0
        self.changes: list[int] = []  # steps where one of the four bits changed

    def trip(self, reports: list) -> None:
        """A trip of len(reports) steps; each report is a bool (every code) or a tuple."""
        self.manager.start_cycle(np.array([True]))
        for i, report in enumerate(reports):
            failed = np.array([report if isinstance(report, tuple) else (report,) * self.codes])
            before = self.manager.bits()
            self.manager.report(np.array([True]), failed, self.step)
            if i == len(reports) - 1:
                self.manager.end_cycle(np.array([True]))
            if np.any(self.manager.bits() != before):
                self.changes.append(self.step)
            self.step += 1

    def bits(self, code: int = 0) -> dict[str, bool]:
        status = self.manager.status()
        return {name: bool(getattr(status, name)[0, code]) for name in STATUS_BITS}

    def counters(self, code: int = 0) -> tuple[int, int, bool]:
        status = self.manager.status()
        return (
            int(status.failed_cycles[0, code]),
            int(status.first_failed[0, code]),
            bool(status.present[0, code]),
        )


def bits(test_failed: bool, pending: bool, confirmed: bool, warning: bool) -> dict[str, bool]:
    return dict(zip(STATUS_BITS, (test_failed, pending, confirmed, warning), strict=True))


def test_a_fault_in_one_cycle_is_pending_not_confirmed() -> None:
    d = Driven()
    d.trip([False, False, True, True, False])
    assert d.bits() == bits(False, True, False, False)
    assert d.counters() == (1, 2, True)


def test_a_fault_in_two_cycles_is_confirmed_with_the_warning() -> None:
    """Confirmed at the report that brings failed_cycles to 2, not at the end of the trip."""
    d = Driven()
    d.trip([True, False])
    d.trip([False, True, False])
    assert d.bits() == bits(False, True, True, True)
    assert d.counters() == (2, 0, True)
    assert d.changes == [0, 1, 3, 4]  # failed; passed; confirmed (with failed); passed


def test_failed_cycles_need_not_be_consecutive() -> None:
    d = Driven()
    d.trip([True])
    d.trip([False, False])  # clean: pending cleared, failed_cycles kept
    assert d.bits() == bits(False, False, False, False)
    assert d.counters() == (1, 0, True)
    d.trip([False, True])
    assert d.bits() == bits(True, True, True, True)
    assert d.counters() == (2, 0, True)


def test_a_clean_cycle_clears_pending_only_at_its_last_step() -> None:
    d = Driven()
    d.trip([True, True])
    d.trip([False, False, False])
    # Pending held through the clean trip, cleared at its last step.
    assert d.changes == [0, 2, 4]  # failed + pending; test_failed cleared; pending cleared
    assert d.bits() == bits(False, False, False, False)
    d.trip([True])
    d.trip([False])
    assert d.bits() == bits(False, False, True, True)  # confirmed stays, pending cleared again


def test_a_cycle_still_failing_keeps_pending() -> None:
    d = Driven()
    d.trip([True])
    d.trip([True, False])
    assert d.bits()["pending"] and d.bits()["confirmed"]


def test_confirmed_is_never_cleared() -> None:
    d = Driven()
    d.trip([True])
    d.trip([True])
    for _ in range(5):
        d.trip([False, False])
    assert d.bits() == bits(False, False, True, True)


def test_test_failed_is_kept_across_ignition() -> None:
    """test_failed is the last report: a trip ending on a failed report keeps it set until the next
    trip's first report, so that first report changes nothing if it fails again."""
    d = Driven()
    d.trip([False, True])
    assert d.bits()["test_failed"]
    d.manager.start_cycle(np.array([True]))
    assert d.bits()["test_failed"]  # not reset at ignition
    before = d.manager.bits()
    d.manager.report(np.array([True]), np.array([[True]]), 10)
    assert d.manager.bits()[0, 0, 0] == before[0, 0, 0]


def test_failed_cycles_count_once_per_cycle_and_first_failed_never_changes() -> None:
    d = Driven(confirmation=3)
    d.trip([False, True, True, True])
    assert d.counters() == (1, 1, True)
    d.trip([True, False, True])
    assert d.counters() == (2, 1, True)
    assert not d.bits()["confirmed"]
    d.trip([True])
    assert d.counters() == (3, 1, True)
    assert d.bits()["confirmed"]


def test_the_warning_is_requested_only_for_a_flagged_code() -> None:
    d = Driven(codes=(LAMP, QUIET))
    d.trip([True])
    d.trip([True])
    assert d.bits(0) == bits(True, True, True, True)
    assert d.bits(1) == bits(True, True, True, False)


def test_codes_are_independent() -> None:
    d = Driven(codes=(LAMP, QUIET))
    d.trip([(True, False)])
    d.trip([(False, False)])
    assert d.bits(0) == bits(False, False, False, False) and d.counters(0) == (1, 0, True)
    assert d.bits(1) == bits(False, False, False, False)
    assert d.counters(1) == (0, NOT_FAILED, False)


def test_a_code_that_never_failed_is_not_present_and_changes_nothing() -> None:
    d = Driven()
    d.trip([False] * 5)
    d.trip([False] * 3)
    assert d.changes == []
    assert d.counters() == (0, NOT_FAILED, False)
    assert d.bits() == bits(False, False, False, False)


def test_only_slots_with_a_trip_in_progress_report() -> None:
    """A parked slot's report is ignored: its status does not move."""
    manager = FaultManager(2, (LAMP,), 2)
    manager.start_cycle(np.array([True, False]))
    manager.report(np.array([True, False]), np.array([[True], [True]]), 7)
    status = manager.status()
    assert status.test_failed[:, 0].tolist() == [True, False]
    assert status.failed_cycles[:, 0].tolist() == [1, 0]
    assert status.first_failed[:, 0].tolist() == [7, NOT_FAILED]


def test_confirmation_after_one_cycle_when_configured() -> None:
    d = Driven(confirmation=1)
    d.trip([False, True])
    assert d.bits() == bits(True, True, True, True)


def test_a_confirmation_threshold_below_one_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        FaultManager(1, (LAMP,), 0)


def test_the_repository_threshold_is_two_trips() -> None:
    assert confirmation_cycles(diagnostics()) == 2
    assert diagnostics().parameters["confirmation_cycles"].unit == "trips"


def test_every_catalogue_code_has_a_monitor_and_every_monitor_a_code() -> None:
    assert len(monitors_for(catalogue().diagnostics)) == len(catalogue().diagnostics)
    assert set(MONITORS) == set(catalogue().codes)
    with pytest.raises(ValueError, match=r"codes without a monitor \['P9999'\]"):
        monitors_for((*catalogue().diagnostics, QUIET))
    with pytest.raises(ValueError, match=r"monitors without a code \['P0117'\]"):
        monitors_for(())
