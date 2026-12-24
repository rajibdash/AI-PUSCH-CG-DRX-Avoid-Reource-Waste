#!/usr/bin/env python3

"""
UE Connected-mode DRX (C-DRX) and Rel-18 Cell-DTX/DRX timer logic (3GPP TS 38.321).

`UeDrxController` tracks drx-onDurationTimer, drx-InactivityTimer,
drx-HARQ-RTT-TimerUL and drx-RetransmissionTimerUL for one UE and classifies
each slot as ACTIVE, LIGHT_SLEEP or DEEP_SLEEP. `CellPatternController` models one
periodic gNB active / non-active pattern. The MAC uses two of them: Cell DTX for the
downlink transmitter and Cell DRX for the uplink receiver.

Author: Rajib Dash
"""

from __future__ import annotations

from dataclasses import dataclass, replace

ACTIVE = "ACTIVE"
LIGHT_SLEEP = "LIGHT_SLEEP"
DEEP_SLEEP = "DEEP_SLEEP"


@dataclass
class DRXConfig:
    """C-DRX parameters for one UE. A cycle of 0 slots disables DRX (always active)."""

    drx_cycle_slots: int = 40         # Long DRX cycle in slots (20 ms at 30 kHz SCS)
    drx_start_offset: int = 0         # drx-StartOffset in slots
    on_duration_slots: int = 4        # drx-onDurationTimer in slots
    inactivity_timer_max: int = 10    # drx-InactivityTimer in slots
    rtt_timer_ul_max: int = 8         # drx-HARQ-RTT-TimerUL in slots
    retx_timer_ul_max: int = 4        # drx-RetransmissionTimerUL in slots
    light_sleep_guard_slots: int = 4  # Sleep this close to the next on-duration is light

    @property
    def enabled(self) -> bool:
        """True if the UE follows a DRX cycle."""
        return self.drx_cycle_slots > 0


@dataclass
class CellPatternConfig:
    """One Rel-18 Cell DTX or Cell DRX periodic active pattern at the gNB."""

    enabled: bool = False
    cycle_slots: int = 40
    offset_slots: int = 0
    on_slots: int = 8
    # Cell DRX only: also receive CG occasions outside the periodic window.
    align_to_cg: bool = True


class UeDrxController:
    """Slot-level C-DRX state machine for a single UE."""

    def __init__(self, config: DRXConfig | None = None) -> None:
        """Start awake with all timers stopped."""
        self.config = config or DRXConfig()
        self.on_duration_timer = 0
        self.inactivity_timer = 0
        self.rtt_timer_ul = 0
        self.retx_timer_ul = 0
        self.is_awake = True
        self.sleep_state = ACTIVE

    def reset(self) -> None:
        """Stop all timers and return to the ACTIVE state."""
        self.on_duration_timer = 0
        self.inactivity_timer = 0
        self.rtt_timer_ul = 0
        self.retx_timer_ul = 0
        self.is_awake = True
        self.sleep_state = ACTIVE

    def reconfigure(self, config: DRXConfig) -> None:
        """Apply a new DRX configuration; running timers are capped to the new limits."""
        self.config = replace(config)
        self.on_duration_timer = min(self.on_duration_timer, config.on_duration_slots)
        self.inactivity_timer = min(self.inactivity_timer, config.inactivity_timer_max)

    def step(self, slot: int, sr_pending: bool = False) -> str:
        """
        Evaluate the DRX state for `slot`, then advance the timers by one slot.

        The UE is in Active Time while the on-duration, inactivity or UL
        retransmission timer runs, or while a Scheduling Request is pending.
        """
        cfg = self.config
        if not cfg.enabled:
            self.is_awake = True
            self.sleep_state = ACTIVE
            self._advance_timers()
            return self.sleep_state

        phase = (slot - cfg.drx_start_offset) % cfg.drx_cycle_slots
        if phase == 0:
            self.on_duration_timer = min(cfg.on_duration_slots, cfg.drx_cycle_slots)

        self.is_awake = (
            self.on_duration_timer > 0
            or self.inactivity_timer > 0
            or self.retx_timer_ul > 0
            or sr_pending
        )
        if self.is_awake:
            self.sleep_state = ACTIVE
        elif (
            self.rtt_timer_ul > 0
            or (cfg.drx_cycle_slots - phase) <= cfg.light_sleep_guard_slots
        ):
            self.sleep_state = LIGHT_SLEEP
        else:
            self.sleep_state = DEEP_SLEEP

        self._advance_timers()
        return self.sleep_state

    def _advance_timers(self) -> None:
        """Count every running timer down by one slot."""
        if self.on_duration_timer > 0:
            self.on_duration_timer -= 1
        if self.inactivity_timer > 0:
            self.inactivity_timer -= 1
        if self.retx_timer_ul > 0:
            self.retx_timer_ul -= 1
        elif self.rtt_timer_ul > 0:
            self.rtt_timer_ul -= 1
            if self.rtt_timer_ul == 0:
                # RTT expiry opens the UL retransmission monitoring window.
                self.retx_timer_ul = self.config.retx_timer_ul_max

    def on_new_grant(self) -> None:
        """PDCCH indicating a new UL transmission (re)starts drx-InactivityTimer."""
        self.inactivity_timer = self.config.inactivity_timer_max

    def on_ul_transmission(self) -> None:
        """A PUSCH transmission starts drx-HARQ-RTT-TimerUL and stops the retx timer."""
        if self.config.enabled and self.config.rtt_timer_ul_max > 0:
            self.rtt_timer_ul = self.config.rtt_timer_ul_max
            self.retx_timer_ul = 0


class CellPatternController:
    """Periodic active-window pattern of the gNB transmitter or receiver."""

    def __init__(self, config: CellPatternConfig | None = None) -> None:
        """Default to a disabled pattern (cell always on)."""
        self.config = config or CellPatternConfig()

    def reconfigure(self, config: CellPatternConfig) -> None:
        """Replace the pattern with a copy of `config`."""
        self.config = replace(config)

    def is_active(self, slot: int) -> bool:
        """True if the periodic pattern has the cell active in `slot`."""
        cfg = self.config
        if not cfg.enabled or cfg.cycle_slots <= 0:
            return True
        phase = (slot - cfg.offset_slots) % cfg.cycle_slots
        return phase < max(1, min(cfg.on_slots, cfg.cycle_slots))

    def slots_until_active(self, slot: int) -> int:
        """Number of slots from `slot` until the next active slot (0 if active now)."""
        cfg = self.config
        if self.is_active(slot):
            return 0
        phase = (slot - cfg.offset_slots) % cfg.cycle_slots
        return cfg.cycle_slots - phase
