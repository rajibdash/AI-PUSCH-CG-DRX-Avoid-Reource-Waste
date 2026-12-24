#!/usr/bin/env python3

"""
Unit tests for UE C-DRX and Rel-18 Cell-DTX/DRX timer state transitions.

Author: Rajib Dash
"""

from __future__ import annotations

from src.env.drx_controller import (
    ACTIVE,
    DEEP_SLEEP,
    LIGHT_SLEEP,
    CellPatternConfig,
    CellPatternController,
    DRXConfig,
    UeDrxController,
)


def _controller(**overrides) -> UeDrxController:
    """Create a DRX controller with short timers."""
    # Short timers, so that every state shows up within one 16-slot cycle.
    params = dict(
        drx_cycle_slots=16,
        on_duration_slots=4,
        inactivity_timer_max=6,
        rtt_timer_ul_max=3,
        retx_timer_ul_max=2,
        light_sleep_guard_slots=4,
    )
    params.update(overrides)
    return UeDrxController(DRXConfig(**params))


def test_cycle_goes_on_duration_deep_sleep_light_sleep() -> None:
    """One DRX cycle passes through all three states."""
    # Two full cycles; the last 4 slots before each on-duration are light sleep.
    ctrl = _controller()
    states = [ctrl.step(slot) for slot in range(32)]
    one_cycle = [ACTIVE] * 4 + [DEEP_SLEEP] * 8 + [LIGHT_SLEEP] * 4
    assert states == one_cycle * 2


def test_start_offset_shifts_on_duration() -> None:
    """The start offset moves the on-duration."""
    # The 4-slot on-duration must start at the offset instead of slot 0.
    ctrl = _controller(drx_start_offset=5)
    states = [ctrl.step(slot) for slot in range(16)]
    assert [s for s, state in enumerate(states) if state == ACTIVE] == [5, 6, 7, 8]


def test_disabled_drx_is_always_active() -> None:
    """Without DRX the UE never sleeps."""
    # A cycle of 0 means no DRX.
    ctrl = _controller(drx_cycle_slots=0)
    assert {ctrl.step(slot) for slot in range(50)} == {ACTIVE}


def test_new_grant_extends_active_time_by_inactivity_timer() -> None:
    """A new grant keeps the UE awake for the inactivity timer."""
    # A grant in the last on-duration slot must restart the inactivity timer.
    ctrl = _controller()
    states = []
    for slot in range(16):
        states.append(ctrl.step(slot))
        if slot == 3:  # Last on-duration slot
            ctrl.on_new_grant()
    assert states[:10] == [ACTIVE] * 10  # 4 on-duration + 6 inactivity slots
    assert states[10] == DEEP_SLEEP


def test_harq_rtt_timer_opens_retransmission_window() -> None:
    """The UE wakes up for a possible retransmission."""
    # After a transmission the UE sleeps for the RTT, then listens for a retransmission.
    ctrl = _controller()
    states = []
    for slot in range(12):
        states.append(ctrl.step(slot))
        if slot == 3:
            ctrl.on_ul_transmission()
    assert states[4:7] == [LIGHT_SLEEP] * 3  # drx-HARQ-RTT-TimerUL
    assert states[7:9] == [ACTIVE] * 2  # drx-RetransmissionTimerUL
    assert states[9] == DEEP_SLEEP


def test_pending_sr_keeps_ue_awake() -> None:
    """The UE stays awake while it waits for a grant."""
    # The SR is raised in slot 6, in the middle of deep sleep.
    ctrl = _controller()
    states = [ctrl.step(slot, sr_pending=slot >= 6) for slot in range(12)]
    assert states[5] == DEEP_SLEEP
    assert states[6:] == [ACTIVE] * 6


def test_reconfigure_caps_running_timers() -> None:
    """Running timers never exceed the new configuration."""
    # The timer runs at 6 slots when the new maximum of 2 is applied.
    ctrl = _controller()
    ctrl.on_new_grant()
    ctrl.reconfigure(DRXConfig(drx_cycle_slots=16, on_duration_slots=1, inactivity_timer_max=2))
    assert ctrl.inactivity_timer == 2


def test_cell_pattern_and_next_active_slot() -> None:
    """The cell pattern repeats and reports the next active slot."""
    # Active in 2 of 8 slots, shifted by 1
    cell = CellPatternController(
        CellPatternConfig(enabled=True, cycle_slots=8, on_slots=2, offset_slots=1)
    )
    assert [slot for slot in range(16) if cell.is_active(slot)] == [1, 2, 9, 10]
    assert cell.slots_until_active(1) == 0
    assert cell.slots_until_active(3) == 6
    assert CellPatternController().is_active(123)  # Disabled pattern: always on
