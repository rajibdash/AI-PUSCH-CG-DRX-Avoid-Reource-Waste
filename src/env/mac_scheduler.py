#!/usr/bin/env python3

"""
3GPP NR MAC Scheduler & Configured Grant (CG) / DRX State Machine.

Slot-level model of Type 1 / Type 2 Configured Grants with PUSCH repetition,
unused CG occasion skipping (autonomousTx), Padding BSR overhead, Scheduling
Request + Dynamic Grant (DG) fallback, HARQ with Chase combining, UE C-DRX
timers and separate Rel-18 Cell DTX and Cell DRX patterns, including CG resource-waste and energy
accounting for every slot.

Author: Rajib Dash
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.env.drx_controller import (
    DEEP_SLEEP,
    CellPatternConfig,
    CellPatternController,
    DRXConfig,
    UeDrxController,
)
from src.env.phy_channel import (
    MAX_MCS_INDEX,
    MCS_SE_TABLE,
    PowerModelConfig,
    UplinkChannel,
    compute_bler,
    compute_tbs_bytes,
    prbs_for_bytes,
    select_mcs,
    usable_re_per_prb,
)
from src.env.traffic_models import Packet

__all__ = [
    "COUNTER_KEYS",
    "CGConfig",
    "CellPatternConfig",
    "DRXConfig",
    "NRMacScheduler",
    "PowerModelConfig",
    "SchedulerConfig",
    "UEState",
]


@dataclass
class SchedulerConfig:
    """Carrier, MAC timer and action-codebook configuration."""

    slot_duration_ms: float = 0.5          # 30 kHz SCS
    total_prbs: int = 106                  # 40 MHz carrier at 30 kHz SCS
    dmrs_overhead_ratio: float = 0.107     # Fraction of REs carrying DMRS
    autonomous_tx: bool = True             # Skip PUSCH on empty CG occasions

    # Single-UE action codebooks (index 0 of the period / DRX tables disables them)
    cg_period_choices: Tuple[int, ...] = (0, 2, 4, 8, 16, 32)
    cg_prb_choices: Tuple[int, ...] = (4, 8, 16, 32, 64)  # PRBs per occasion
    cg_mcs_choices: Tuple[int, ...] = (4, 10, 16, 22, 27)  # MCS from robust to fast
    cg_rep_choices: Tuple[int, ...] = (1, 2, 4)  # PUSCH repetitions per occasion
    drx_cycle_choices: Tuple[int, ...] = (0, 8, 16, 32, 64)  # UE DRX cycle in slots

    # Multi-UE action codebooks
    mcs_offset_choices: Tuple[int, ...] = (-4, -2, 0, 2, 4)
    # UE DRX as (on-duration, cycle) in slots; (0, 0) = always awake
    drx_profile_choices: Tuple[Tuple[int, int], ...] = ((0, 0), (4, 8), (8, 16), (16, 32))
    cell_dtx_period_choices: Tuple[int, ...] = (0, 8, 16, 32)  # Cell DTX cycle in slots
    cell_dtx_on_ratio: float = 0.25        # Active share of the Cell DTX cycle
    cell_drx_period_choices: Tuple[int, ...] = (0, 8, 16, 32)  # Cell DRX cycle in slots
    cell_drx_on_ratio: float = 0.25        # Active share of the Cell DRX cycle
    # True: the gNB also receives CG occasions outside the Cell DRX window.
    # False: UEs do not transmit on them, as in plain Rel-18 Cell DRX.
    cell_drx_align_to_cg: bool = True

    # DRX timers derived from the selected cycle
    drx_on_duration_ratio: float = 0.25    # On-duration as a share of the cycle
    drx_on_duration_max_slots: int = 8     # Upper limit of the on-duration
    drx_inactivity_slots: int = 4          # drx-InactivityTimer
    harq_rtt_slots: int = 8                # drx-HARQ-RTT-TimerUL
    harq_retx_timer_slots: int = 4         # drx-RetransmissionTimerUL

    # HARQ and Dynamic Grant procedure
    max_harq_retx: int = 3                 # Retransmissions before HARQ gives up
    combining_gain_db: float = 3.0         # Chase-combining gain per doubling
    sr_period_slots: int = 4               # PUCCH SR opportunity periodicity
    dg_grant_delay_slots: int = 4          # gNB processing from SR/BSR to PUSCH
    dg_max_prbs: int = 48                  # Largest Dynamic Grant
    dg_target_bler: float = 0.1            # BLER target of link adaptation
    dg_default_mcs: int = 14               # MCS without a channel model
    pdb_discard_factor: float = 1.0        # Drop packets older than factor x PDB

    # Optional procedures, off by default and enabled for the multi-UE cell
    cg_retx_by_dg: bool = False            # Resend a failed CG block with a Dynamic Grant
    cg_sr_delay_slots: int = 0             # Longest wait for CG before an SR; 0 = one period
    cg_align_to_arrivals: bool = False     # Start CG when announced packets arrive (TSC info)
    cell_dtx_backlog_hold: bool = False    # Keep serving a UE outside Cell DTX until it is empty

    @property
    def re_per_prb(self) -> int:
        """Data resource elements per PRB and slot after DMRS overhead."""
        return usable_re_per_prb(self.dmrs_overhead_ratio)

    def drx_config_for_cycle(self, cycle_slots: int, on_slots: Optional[int] = None) -> DRXConfig:
        """
        Build a DRXConfig for a cycle length; a cycle of 0 disables DRX.

        Args:
            cycle_slots: DRX cycle in slots; 0 disables DRX
            on_slots: on-duration in slots; None derives it from the cycle
        """
        # DRX disabled: only the HARQ timers keep their values.
        if cycle_slots <= 0:
            return DRXConfig(
                drx_cycle_slots=0,
                on_duration_slots=0,
                inactivity_timer_max=0,
                rtt_timer_ul_max=self.harq_rtt_slots,
                retx_timer_ul_max=self.harq_retx_timer_slots,
            )
        # Default on-duration: a share of the cycle, capped so that long cycles still save
        # power.
        if on_slots is None:
            on_slots = int(round(cycle_slots * self.drx_on_duration_ratio))
            on_slots = min(on_slots, self.drx_on_duration_max_slots)
        return DRXConfig(
            drx_cycle_slots=int(cycle_slots),
            on_duration_slots=int(np.clip(on_slots, 1, cycle_slots)),
            inactivity_timer_max=self.drx_inactivity_slots,
            rtt_timer_ul_max=self.harq_rtt_slots,
            retx_timer_ul_max=self.harq_retx_timer_slots,
        )

    def cell_pattern(self, cycle_slots: int, on_slots: int) -> CellPatternConfig:
        """
        Build a Cell DTX or Cell DRX pattern; a cycle of 0 keeps that direction on.

        Args:
            cycle_slots: cycle length in slots; 0 disables the pattern
            on_slots: active slots at the start of each cycle
        """
        if cycle_slots <= 0:
            return CellPatternConfig(enabled=False)
        return CellPatternConfig(
            # At least one active slot, otherwise the cell could never be reached.
            enabled=True,
            cycle_slots=int(cycle_slots),
            on_slots=max(1, int(on_slots)),
            align_to_cg=self.cell_drx_align_to_cg,
        )


@dataclass
class CGConfig:
    """RRC / DCI Configured Grant parameters for a single UE."""

    cg_type: int = 2                  # 1 = Type 1 (RRC), 2 = Type 2 (DCI activated)
    active: bool = True               # Activation state (Type 2 toggled via CS-RNTI DCI)
    periodicity_slots: int = 10       # P_CG in slots (10 slots = 5 ms at 30 kHz SCS)
    slot_offset: int = 0              # Offset relative to SFN 0
    num_prbs: int = 24                # Allocated frequency-domain PRBs per CG occasion
    mcs_index: int = 14               # 3GPP TS 38.214 Table 5.1.3.1-1 MCS index (0..28)
    repetitions: int = 1              # K repetitions in consecutive slots (1, 2, 4, 8)
    skip_tx_enabled: bool = True      # Rel-16+ skipping of empty CG occasions


@dataclass
class _Bundle:
    """An in-flight CG occasion spanning `total_slots` PUSCH repetitions."""

    slots_left: int                        # Repetitions still to be sent
    total_slots: int                       # Repetitions of the whole bundle
    prbs: int                              # PRBs reserved in every slot
    mcs: int                               # MCS index of the block
    tbs_bytes: int                         # Transport block size
    transmit: bool                    # UE transmits PUSCH (False when the occasion is skipped)
    payload_bytes: int = 0            # Higher-layer bytes in the transport block


@dataclass
class UEState:
    """Per-UE MAC buffer, C-DRX state machine and grant configuration."""

    ue_id: int                             # Index of the UE
    priority_weight: float = 1.0           # Higher values are scheduled first
    buffer_bytes: int = 0                  # Bytes waiting in the queue
    head_of_line_delay_slots: int = 0      # Age of the oldest packet
    packet_queue: Deque[Packet] = field(default_factory=deque)  # Waiting packets, oldest first

    cg: CGConfig = field(default_factory=CGConfig)  # Current Configured Grant
    drx_ctrl: UeDrxController = field(default_factory=UeDrxController)  # C-DRX timers

    # Dynamic Grant (DG) state
    # sr_pending: the UE wants a grant. dg_grant_slot: first slot in which it may be sent.
    sr_pending: bool = False
    dg_grant_slot: Optional[int] = None    # None = no grant is planned
    dg_mcs: int = 14                       # MCS used without a channel model
    dtx_hold: bool = False  # Cell DTX is suspended for this UE until its queue is empty

    # Failed attempts of the current payload, and the CG bundle on air (if any)
    harq_retx_count: int = 0
    bundle: Optional[_Bundle] = None       # CG occasion in progress
    power_state: str = "ACTIVE"            # State in the last slot, to detect wake-ups

    # Arrivals and signaling accumulated between slots
    arrived_bytes: int = 0
    arrived_packets: int = 0               # Number of new packets
    pending_dci: int = 0                   # DCIs caused by reconfigurations

    @property
    def drx(self) -> DRXConfig:
        """Active C-DRX configuration."""
        return self.drx_ctrl.config

    @property
    def is_awake(self) -> bool:
        """True while the UE is in DRX Active Time."""
        return self.drx_ctrl.is_awake

    @property
    def sleep_state(self) -> str:
        """Current DRX state: ACTIVE, LIGHT_SLEEP or DEEP_SLEEP."""
        return self.drx_ctrl.sleep_state


# Additive statistics of one slot. All are kept per UE and summed for the cell.
COUNTER_KEYS = (
    "arrived_bytes",                    # New data
    "arrived_packets",                  # New packets
    "cg_occasions_total",               # CG occasions that reserved PRBs
    "cg_occasions_idle",                # ... of these without payload
    "cg_occasions_skipped",             # ... idle and not transmitted
    "cg_occasions_padding_bsr",         # ... idle, sent as padding
    "cg_occasions_used",                # ... with payload
    "cg_occasions_suppressed",          # Lost because the gNB receiver slept
    "cg_occasions_underprovisioned",    # Too small for the waiting data
    "cg_collisions",                    # Occasions that got fewer PRBs than configured
    "cg_prbs_requested",                # PRBs configured for the occasions
    "cg_prbs_collided",                 # PRBs missing on a full carrier
    "cg_prbs_allocated",                # PRBs reserved, all repetitions included
    "cg_prbs_utilized",                 # ... carrying payload
    "cg_prbs_wasted_idle",              # ... lost in idle occasions
    "cg_prbs_wasted_partial",           # ... lost to padding
    "cg_prbs_wasted_rep",               # ... used by repetitions
    "cg_tbs_bytes_reserved",            # Capacity of the reserved PRBs
    "cg_payload_bytes",                 # Payload sent on CG
    "dg_prbs_allocated",                # PRBs of Dynamic Grants
    "dg_grants",                        # Dynamic Grants
    "dg_payload_bytes",                 # Payload sent on Dynamic Grants
    "sr_count",                         # Scheduling Requests
    "pdcch_dci_count",                  # DCIs for grants and reconfigurations
    "payload_bytes_transmitted",        # Payload sent, with retransmissions
    "delivered_bytes",                  # Payload decoded by the gNB
    "padding_bytes_transmitted",        # Padding sent
    "header_bytes_transmitted",         # MAC headers sent
    "tb_transmissions",                 # Transport blocks sent
    "harq_nacks",                       # ... not decoded
    "harq_failures",                    # Blocks given up by HARQ
    "completed_packets",                # Packets fully delivered
    "late_packets",                     # ... after their delay budget
    "dropped_packets",                  # Packets discarded as expired
    "dropped_bytes",                    # Bytes of these packets
    "ue_tx_slots",                      # Slots in which the UE transmits
    "ue_awake_slots",                   # Slots in which the UE is awake
    "ue_deep_wakeups",                  # Wake-ups from deep sleep
    "ue_energy_mj",                     # UE energy
)


def _new_counters() -> Dict[str, Any]:
    """Return zeroed per-slot counters for one UE."""
    counters: Dict[str, Any] = {key: 0 for key in COUNTER_KEYS}
    counters["completed_packet_delays_slots"] = []
    return counters


class NRMacScheduler:
    """
    Slot-level 3GPP MAC layer engine handling:
      1. UE C-DRX & Rel-18 gNB Cell-DTX/DRX state transitions
      2. Configured Grant (CG) occasion evaluation & waste accounting
      3. Dynamic Grant (DG) fallback via Scheduling Request (SR) + BSR
      4. Transport Block Size (TBS) calculation per 3GPP TS 38.214
      5. UE and gNB energy consumption per slot
    """

    # Spectral efficiency (bits/RE) for MCS 0..28, 3GPP TS 38.214 Table 5.1.3.1-1
    MCS_SE_TABLE = MCS_SE_TABLE

    MAC_SUBHEADER_BYTES = 3
    PADDING_BSR_BYTES = 2

    def __init__(
        self,
        num_ues: int = 1,
        config: Optional[SchedulerConfig] = None,
        power: Optional[PowerModelConfig] = None,
        priority_weights: Optional[Sequence[float]] = None,
    ) -> None:
        """
        Create the MAC entity.

        Higher `priority_weights` are served first when PRBs run short; the default
        gives every UE equal priority with a rotating tie-break.

        Args:
            num_ues: number of UEs in the cell
            config: carrier, timers and codebooks; None = the defaults
            power: power model; None = the defaults
            priority_weights: one weight per UE
        """
        self.num_ues = num_ues
        self.cfg = config or SchedulerConfig()
        self.power = power or PowerModelConfig()
        self.total_prbs = self.cfg.total_prbs
        self.slot_duration_ms = self.cfg.slot_duration_ms
        self.usable_re_per_prb = self.cfg.re_per_prb
        self._priority_weights = (
            [float(w) for w in priority_weights] if priority_weights is not None else [1.0] * num_ues
        )
        if len(self._priority_weights) != num_ues:
            raise ValueError("priority_weights must have one entry per UE")
        # Only used if step_slot() is called without a generator.
        self._rng = np.random.default_rng()

        self.cell_dtx = CellPatternController()  # Downlink: PDCCH grants
        self.cell_drx = CellPatternController()  # Uplink: SR and CG PUSCH
        self.cell_tx_active: bool = True
        self.cell_rx_active: bool = True
        self.next_slot: int = 0
        self.ues: List[UEState] = []
        self.reset()

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear all buffers, timers and grants; CG starts deactivated."""
        self.next_slot = 0
        self.cell_tx_active = True
        self.cell_rx_active = True
        # Both cell patterns start disabled, i.e. the gNB is always on.
        self.configure_cell(dtx=CellPatternConfig(), drx=CellPatternConfig())
        self.ues = []
        for i in range(self.num_ues):
            # New state objects guarantee that nothing leaks from the previous episode.
            ue = UEState(ue_id=i, priority_weight=self._priority_weights[i])
            ue.cg = CGConfig(active=False, skip_tx_enabled=self.cfg.autonomous_tx)
            ue.drx_ctrl = UeDrxController(self.cfg.drx_config_for_cycle(0))
            ue.dg_mcs = self.cfg.dg_default_mcs
            self.ues.append(ue)

    def compute_tbs_bytes(self, num_prbs: int, mcs_index: int) -> int:
        """
        Compute Transport Block Size (bytes) per simplified 3GPP TS 38.214.

        Args:
            num_prbs: number of allocated PRBs
            mcs_index: MCS index, 0 to 28
        """
        return compute_tbs_bytes(num_prbs, mcs_index, self.usable_re_per_prb)

    def enqueue_packets(self, ue_id: int, packets: Sequence[Packet]) -> None:
        """
        Insert newly arrived uplink packets into the UE RLC/MAC buffer.

        Args:
            ue_id: index of the UE
            packets: new packets in order of arrival
        """
        ue = self.ues[ue_id]
        for pkt in packets:
            if pkt.remaining_bytes > 0:
                ue.packet_queue.append(pkt)
                ue.buffer_bytes += int(pkt.remaining_bytes)
                # Counted now, reported with the statistics of the next simulated slot.
                ue.arrived_bytes += int(pkt.remaining_bytes)
                ue.arrived_packets += 1

    def apply_ai_action(self, ue_id: int, action: Dict[str, Any]) -> bool:
        """
        Apply scheduler configuration updates for a UE.

        CG keys: cg_active, periodicity_slots, num_prbs, mcs_index, repetitions,
        skip_tx_enabled, slot_offset. DRX keys: drx_cycle_slots, on_duration_slots,
        inactivity_timer_slots. Returns True if the CG configuration changed,
        which costs one CS-RNTI DCI (reported in the next slot's statistics).

        Args:
            ue_id: index of the UE
            action: new values for any of the keys above; missing keys keep their value
        """
        ue = self.ues[ue_id]
        cg = ue.cg
        # Remember the old configuration to detect whether a DCI is needed.
        before = (cg.active, cg.periodicity_slots, cg.num_prbs, cg.mcs_index, cg.repetitions)

        # Only Type 2 grants can be switched by DCI; Type 1 is configured by RRC.
        if "cg_active" in action and cg.cg_type == 2:
            cg.active = bool(action["cg_active"])
        # Update only the given parameters, limited to their valid range.
        if "periodicity_slots" in action:
            cg.periodicity_slots = max(1, int(action["periodicity_slots"]))
        if "num_prbs" in action:
            cg.num_prbs = int(np.clip(action["num_prbs"], 0, self.total_prbs))
        if "mcs_index" in action:
            cg.mcs_index = int(np.clip(action["mcs_index"], 0, MAX_MCS_INDEX))
        if "repetitions" in action:
            cg.repetitions = max(1, int(action["repetitions"]))
        if "skip_tx_enabled" in action:
            cg.skip_tx_enabled = bool(action["skip_tx_enabled"])

        # Remember the new values to compare them with the old ones.
        after = (cg.active, cg.periodicity_slots, cg.num_prbs, cg.mcs_index, cg.repetitions)
        changed = after != before
        if changed:
            ue.pending_dci += 1
            if cg.active and (not before[0] or before[1] != cg.periodicity_slots):
                # (Re)activation anchors the first occasion at the next slot.
                cg.slot_offset = self.next_slot % cg.periodicity_slots
        if "slot_offset" in action and cg.active:
            offset = int(action["slot_offset"]) % cg.periodicity_slots
            if offset != cg.slot_offset and not changed:
                # Moving the occasions of a running CG needs a reactivation DCI.
                changed = True
                ue.pending_dci += 1
            cg.slot_offset = offset

        # DRX is reconfigured only on a real change, so running timers are not disturbed.
        if "drx_cycle_slots" in action:
            new_drx = self.cfg.drx_config_for_cycle(
                int(action["drx_cycle_slots"]), action.get("on_duration_slots")
            )
            if "inactivity_timer_slots" in action:
                new_drx.inactivity_timer_max = int(action["inactivity_timer_slots"])
            if new_drx != ue.drx_ctrl.config:
                ue.drx_ctrl.reconfigure(new_drx)
        return changed

    def configure_cell(self, dtx: CellPatternConfig, drx: CellPatternConfig) -> None:
        """
        Set the independent Rel-18 Cell DTX (downlink) and Cell DRX (uplink) patterns.

        Args:
            dtx: pattern of the gNB transmitter
            drx: pattern of the gNB receiver
        """
        self.cell_dtx.reconfigure(dtx)
        self.cell_drx.reconfigure(drx)

    # ------------------------------------------------------------------
    # Slot processing
    # ------------------------------------------------------------------

    def _is_cg_start(self, ue: UEState, slot: int) -> bool:
        """True if an active CG has an occasion starting in `slot`."""
        cg = ue.cg
        return (
            cg.active
            and cg.num_prbs > 0
            and (slot - cg.slot_offset) % cg.periodicity_slots == 0
        )

    def _cg_repetitions(self, cg: CGConfig) -> int:
        """
        Repetitions per occasion, capped so bundles never overlap the next occasion.

        Args:
            cg: CG configuration of the UE
        """
        return max(1, min(cg.repetitions, cg.periodicity_slots))

    def update_drx_states(self, current_slot: int) -> None:
        """
        Advance UE C-DRX timers and evaluate the gNB Cell DTX and Cell DRX windows.

        Args:
            current_slot: slot index since the start of the episode
        """
        rx_active = self.cell_drx.is_active(current_slot)
        if not rx_active:
            # Outside its window the gNB still receives ongoing CG bundles and, if
            # configured, CG occasions.
            align = self.cell_drx.config.align_to_cg
            rx_active = any(
                ue.bundle is not None or (align and self._is_cg_start(ue, current_slot))
                for ue in self.ues
            )
        self.cell_rx_active = rx_active
        self.cell_tx_active = self.cell_dtx.is_active(current_slot)
        for ue in self.ues:
            ue.drx_ctrl.step(current_slot, sr_pending=ue.sr_pending)

    def _cell_usable_for_cg(self, slot: int, repetitions: int) -> bool:
        """
        True if the cell receives during all slots of a CG bundle starting at `slot`.

        Args:
            slot: slot index since the start of the episode
            repetitions: slots that the bundle occupies
        """
        cfg = self.cell_drx.config
        if not cfg.enabled or cfg.align_to_cg:
            return True
        return all(self.cell_drx.is_active(slot + k) for k in range(repetitions))

    def _monitors_grant(self, ue: UEState, slot: int) -> bool:
        """
        True if a Dynamic Grant can reach the UE in `slot`.

        Cell DTX blocks grants for new transmissions outside its active window, but
        the UE keeps monitoring PDCCH while an SR or a HARQ retransmission is pending,
        or while Cell DTX is suspended for its backlog (`cell_dtx_backlog_hold`).
        """
        # A UE that sleeps in its own C-DRX cycle cannot be reached in any case.
        if not (ue.is_awake or ue.sr_pending):
            return False
        if self.cell_dtx.is_active(slot) or ue.dtx_hold:
            return True
        return ue.sr_pending or ue.harq_retx_count > 0

    def _is_sr_occasion(self, ue: UEState, slot: int) -> bool:
        """True if the UE has a PUCCH SR opportunity in `slot` (staggered by UE id)."""
        period = max(1, self.cfg.sr_period_slots)
        return (slot - ue.ue_id) % period == 0

    def _bler(
        self,
        ue: UEState,
        num_prbs: int,
        mcs: int,
        num_combined: int,
        bler_per_ue: Optional[np.ndarray],
        channels: Optional[Sequence[UplinkChannel]],
    ) -> float:
        """
        Block error rate from the fixed override, the channel model, or 0 without either.

        Args:
            ue: state of the UE; updated in place
            num_prbs: number of allocated PRBs
            mcs: MCS index of the block
            num_combined: received copies of the block that are combined
            bler_per_ue: fixed block error rate per UE, mainly for tests; None = use `channels`
            channels: fading channel of each UE; None = no channel model
        """
        if bler_per_ue is not None:
            return float(bler_per_ue[ue.ue_id])
        if channels is not None:
            return compute_bler(
                channels[ue.ue_id].sinr_db(num_prbs), mcs, num_combined, self.cfg.combining_gain_db
            )
        return 0.0

    def _on_nack(self, ue: UEState, stats: Dict[str, Any]) -> None:
        """
        Count a failed transmission.

        The payload stays queued either way; after `max_harq_retx` retransmissions the
        combining gain is lost and the next attempt starts a new HARQ process.

        Args:
            ue: state of the UE; updated in place
            stats: counters of this slot; updated in place
        """
        stats["harq_nacks"] += 1
        ue.harq_retx_count += 1
        # HARQ gives up; the queued bytes are sent again as a new transmission.
        if ue.harq_retx_count > self.cfg.max_harq_retx:
            ue.harq_retx_count = 0
            stats["harq_failures"] += 1

    def _purge_expired(self, ue: UEState, current_slot: int, stats: Dict[str, Any]) -> None:
        """
        Drop packets that exceeded their Packet Delay Budget.

        Args:
            ue: state of the UE; updated in place
            current_slot: slot index since the start of the episode
            stats: counters of this slot; updated in place
        """
        if not ue.packet_queue:
            return
        if ue.bundle is not None and ue.bundle.payload_bytes > 0:
            # The queued bytes are on air in a repetition bundle. Dropping them now
            # would credit the transport block to packets that arrived after it.
            return
        factor = self.cfg.pdb_discard_factor
        # Usual case: nothing expired, so avoid rebuilding the queue.
        if all(p.age_slots(current_slot) <= p.pdb_slots * factor for p in ue.packet_queue):
            return
        kept: Deque[Packet] = deque()
        for pkt in ue.packet_queue:
            if pkt.age_slots(current_slot) > pkt.pdb_slots * factor:
                stats["dropped_packets"] += 1
                stats["dropped_bytes"] += pkt.remaining_bytes
                ue.buffer_bytes -= pkt.remaining_bytes
            else:
                kept.append(pkt)
        ue.packet_queue = kept
        ue.buffer_bytes = max(0, ue.buffer_bytes)

    def _start_cg_bundle(
        self, ue: UEState, stats: Dict[str, Any], slot: int, available_prbs: int
    ) -> int:
        """
        Open a CG occasion for the UE and return the PRBs it reserves.

        Args:
            ue: state of the UE; updated in place
            stats: counters of this slot; updated in place
            slot: slot index since the start of the episode
            available_prbs: PRBs of the carrier that are still free
        """
        cg = ue.cg
        reps = self._cg_repetitions(cg)
        # The gNB would not receive this occasion, so the UE does not use it.
        if not self._cell_usable_for_cg(slot, reps):
            stats["cg_occasions_suppressed"] += 1
            return 0

        stats["cg_prbs_requested"] += cg.num_prbs
        # Earlier (higher-priority) grants may leave fewer PRBs than configured.
        alloc = min(cg.num_prbs, max(0, available_prbs))
        if alloc < cg.num_prbs:
            stats["cg_collisions"] += 1
            stats["cg_prbs_collided"] += cg.num_prbs - alloc
        if alloc <= 0:
            return 0

        stats["cg_occasions_total"] += 1
        tbs_bytes = self.compute_tbs_bytes(alloc, cg.mcs_index)
        stats["cg_tbs_bytes_reserved"] += tbs_bytes * reps
        # The MAC subheader takes part of the transport block.
        payload_cap = max(0, tbs_bytes - self.MAC_SUBHEADER_BYTES)

        if ue.buffer_bytes <= 0:
            # Idle / empty CG occasion
            stats["cg_occasions_idle"] += 1
            if cg.skip_tx_enabled:
                stats["cg_occasions_skipped"] += 1
                transmit = False
            else:
                # UE transmits a Padding BSR plus padding at full power.
                stats["cg_occasions_padding_bsr"] += 1
                stats["header_bytes_transmitted"] += self.PADDING_BSR_BYTES
                stats["padding_bytes_transmitted"] += max(0, tbs_bytes - self.PADDING_BSR_BYTES)
                transmit = True
            ue.bundle = _Bundle(reps, reps, alloc, cg.mcs_index, tbs_bytes, transmit, 0)
            return alloc

        # Occasion with data: fill the transport block and pad the rest.
        stats["cg_occasions_used"] += 1
        payload = min(ue.buffer_bytes, payload_cap)
        stats["cg_payload_bytes"] += payload
        stats["payload_bytes_transmitted"] += payload
        stats["header_bytes_transmitted"] += self.MAC_SUBHEADER_BYTES
        stats["padding_bytes_transmitted"] += payload_cap - payload
        if ue.buffer_bytes > payload_cap:
            # Under-provisioning: the BSR in this TB requests a Dynamic Grant.
            stats["cg_occasions_underprovisioned"] += 1
            if ue.dg_grant_slot is None:
                ue.dg_grant_slot = slot + reps - 1 + self.cfg.dg_grant_delay_slots
        ue.bundle = _Bundle(reps, reps, alloc, cg.mcs_index, tbs_bytes, True, payload)
        return alloc

    def _finish_cg_bundle(
        self,
        ue: UEState,
        stats: Dict[str, Any],
        slot: int,
        rng: np.random.Generator,
        bler_per_ue: Optional[np.ndarray],
        channels: Optional[Sequence[UplinkChannel]],
    ) -> None:
        """
        Decode a completed CG bundle and drain the buffer on success.

        Args:
            ue: state of the UE; updated in place
            stats: counters of this slot; updated in place
            slot: slot index since the start of the episode
            rng: random generator; None keeps or creates a private one
            bler_per_ue: fixed block error rate per UE, mainly for tests; None = use `channels`
            channels: fading channel of each UE; None = no channel model
        """
        bundle = ue.bundle
        # A skipped occasion sends nothing: no HARQ process and no DRX timers.
        if bundle is None or not bundle.transmit:
            return
        ue.drx_ctrl.on_ul_transmission()
        stats["tb_transmissions"] += 1
        # Pure padding: nothing to deliver, so decoding does not matter.
        if bundle.payload_bytes <= 0:
            return
        # Chase combining over the repetitions of this and all failed attempts.
        combined = bundle.total_slots * (1 + ue.harq_retx_count)
        bler = self._bler(ue, bundle.prbs, bundle.mcs, combined, bler_per_ue, channels)
        # The block is decoded with probability 1 - BLER.
        if rng.random() >= bler:
            stats["delivered_bytes"] += self._drain_buffer(ue, bundle.payload_bytes, slot, stats)
            ue.harq_retx_count = 0
        else:
            self._on_nack(ue, stats)
            if self.cfg.cg_retx_by_dg and ue.dg_grant_slot is None:
                # Do not wait for the next occasion: grant the retransmission after one RTT.
                ue.dg_grant_slot = slot + max(1, self.cfg.harq_rtt_slots)

    def _select_dg_allocation(
        self, ue: UEState, available_prbs: int, channels: Optional[Sequence[UplinkChannel]]
    ) -> Tuple[int, int]:
        """
        Size a Dynamic Grant from the reported buffer; returns (prbs, mcs).

        Args:
            ue: state of the UE; updated in place
            available_prbs: PRBs of the carrier that are still free
            channels: fading channel of each UE; None = no channel model
        """
        need_bytes = ue.buffer_bytes + self.MAC_SUBHEADER_BYTES
        limit = min(self.cfg.dg_max_prbs, available_prbs)
        # Without a channel model there is no SINR, so use the default MCS.
        if channels is None:
            mcs = ue.dg_mcs
            return min(prbs_for_bytes(need_bytes, mcs, self.usable_re_per_prb), limit), mcs
        channel = channels[ue.ue_id]
        prbs = limit
        mcs = ue.dg_mcs
        # SINR depends on the width and the width on the MCS: iterate twice to settle.
        for _ in range(2):
            mcs = select_mcs(channel.sinr_db(prbs), self.cfg.dg_target_bler)
            prbs = min(prbs_for_bytes(need_bytes, mcs, self.usable_re_per_prb), limit)
        return prbs, select_mcs(channel.sinr_db(prbs), self.cfg.dg_target_bler)

    def step_slot(
        self,
        current_slot: int,
        bler_per_ue: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
        channels: Optional[Sequence[UplinkChannel]] = None,
    ) -> Dict[str, Any]:
        """
        Execute one slot of MAC scheduling: CG occasions, DG fallback, HARQ,
        buffer drainage and energy accounting.

        Block errors use `bler_per_ue` if given, otherwise the per-UE `channels`
        with link-level BLER curves; with neither, transmissions always succeed.

        Args:
            current_slot: slot index since the start of the episode
            bler_per_ue: fixed block error rate per UE, mainly for tests; None = use `channels`
            rng: random generator; None keeps or creates a private one
            channels: fading channel of each UE; None = no channel model
        """
        if rng is None:
            rng = self._rng
        cfg = self.cfg
        per_ue = [_new_counters() for _ in self.ues]

        # Report what accumulated since the last slot and discard expired packets.
        for ue, stats in zip(self.ues, per_ue):
            stats["arrived_bytes"] = ue.arrived_bytes
            stats["arrived_packets"] = ue.arrived_packets
            stats["pdcch_dci_count"] = ue.pending_dci
            ue.arrived_bytes = ue.arrived_packets = ue.pending_dci = 0
            self._purge_expired(ue, current_slot, stats)
            ue.dtx_hold = ue.dtx_hold and ue.buffer_bytes > 0

        self.update_drx_states(current_slot)
        if any(stats["pdcch_dci_count"] for stats in per_ue):
            self.cell_tx_active = True  # The gNB transmits a CG (de)activation DCI

        n = self.num_ues
        # Highest priority first; ties rotate with the slot number to be fair.
        order = sorted(
            range(n), key=lambda i: (-self.ues[i].priority_weight, (i - current_slot) % n)
        )
        tx_prbs = [0] * n
        # PRBs held by repetition bundles that started in earlier slots stay reserved.
        prbs_used = sum(ue.bundle.prbs for ue in self.ues if ue.bundle is not None)

        # 1. Open Configured Grant occasions that start in this slot
        for i in order:
            ue = self.ues[i]
            if ue.bundle is None and self._is_cg_start(ue, current_slot):
                prbs_used += self._start_cg_bundle(
                    ue, per_ue[i], current_slot, self.total_prbs - prbs_used
                )

        # 2. Account for every in-flight CG repetition and close finished bundles
        for i in order:
            ue = self.ues[i]
            bundle = ue.bundle
            if bundle is None:
                continue
            stats = per_ue[i]
            # PRBs stay reserved whether or not the UE transmits. Classify each as useful or as
            # idle, partial (padding) or repetition waste.
            stats["cg_prbs_allocated"] += bundle.prbs
            if bundle.payload_bytes <= 0:
                stats["cg_prbs_wasted_idle"] += bundle.prbs
            elif bundle.slots_left == bundle.total_slots:
                utilized = bundle.prbs * bundle.payload_bytes / max(1, bundle.tbs_bytes)
                stats["cg_prbs_utilized"] += utilized
                stats["cg_prbs_wasted_partial"] += bundle.prbs - utilized
            else:
                stats["cg_prbs_wasted_rep"] += bundle.prbs
            if bundle.transmit:
                tx_prbs[i] = bundle.prbs
            bundle.slots_left -= 1
            if bundle.slots_left <= 0:
                self._finish_cg_bundle(ue, stats, current_slot, rng, bler_per_ue, channels)
                ue.bundle = None

        # 3. Dynamic Grant procedure: SR -> grant delay -> PDCCH DCI -> PUSCH
        for i in order:
            ue = self.ues[i]
            stats = per_ue[i]
            if ue.packet_queue:
                ue.head_of_line_delay_slots = ue.packet_queue[0].age_slots(current_slot)
            else:
                ue.head_of_line_delay_slots = 0

            cg_serving = ue.cg.active and ue.cg.num_prbs > 0
            if ue.buffer_bytes > 0 and ue.dg_grant_slot is None and not ue.sr_pending:
                # With CG configured, an SR is only raised once CG failed to serve
                # the head-of-line packet in time (SR delay timer).
                sr_delay = ue.cg.periodicity_slots
                if cfg.cg_sr_delay_slots > 0:
                    sr_delay = min(sr_delay, cfg.cg_sr_delay_slots)
                if not cg_serving or ue.head_of_line_delay_slots > sr_delay:
                    ue.sr_pending = True
            if ue.sr_pending and ue.dg_grant_slot is None:
                if self.cell_rx_active and self._is_sr_occasion(ue, current_slot):
                    ue.dg_grant_slot = current_slot + cfg.dg_grant_delay_slots
                    stats["sr_count"] += 1

            if ue.dg_grant_slot is None or current_slot < ue.dg_grant_slot:
                continue
            # A due grant waits while the UE is busy with a CG transmission.
            if tx_prbs[i] > 0 or ue.bundle is not None:
                continue
            if ue.buffer_bytes <= 0:
                ue.dg_grant_slot = None
                ue.sr_pending = False
                continue
            if not self._monitors_grant(ue, current_slot):
                continue
            available = self.total_prbs - prbs_used
            if available <= 0:
                continue

            alloc, mcs = self._select_dg_allocation(ue, available, channels)
            prbs_used += alloc
            tx_prbs[i] = alloc
            # The gNB wakes to send the DCI and to receive the scheduled PUSCH, which
            # Cell DRX does not restrict.
            self.cell_tx_active = self.cell_rx_active = True
            # Count the grant: one DCI and one transport block.
            stats["dg_prbs_allocated"] += alloc
            stats["dg_grants"] += 1
            stats["pdcch_dci_count"] += 1
            stats["tb_transmissions"] += 1
            ue.drx_ctrl.on_new_grant()
            ue.drx_ctrl.on_ul_transmission()
            ue.sr_pending = False

            # Fill the transport block from the queue and pad the rest.
            tbs_bytes = self.compute_tbs_bytes(alloc, mcs)
            payload_cap = max(0, tbs_bytes - self.MAC_SUBHEADER_BYTES)
            payload = min(ue.buffer_bytes, payload_cap)
            stats["dg_payload_bytes"] += payload
            stats["payload_bytes_transmitted"] += payload
            stats["header_bytes_transmitted"] += self.MAC_SUBHEADER_BYTES
            stats["padding_bytes_transmitted"] += payload_cap - payload

            # Decode: deliver on success, otherwise schedule a retransmission.
            bler = self._bler(ue, alloc, mcs, 1 + ue.harq_retx_count, bler_per_ue, channels)
            if rng.random() >= bler:
                stats["delivered_bytes"] += self._drain_buffer(ue, payload, current_slot, stats)
                ue.harq_retx_count = 0
                next_grant = current_slot + 1
            else:
                self._on_nack(ue, stats)
                # The retransmission is scheduled one HARQ round trip later.
                next_grant = current_slot + max(1, cfg.harq_rtt_slots)
            # Data left in the queue keeps the grant chain going without a new SR.
            ue.dg_grant_slot = next_grant if ue.buffer_bytes > 0 else None
            if cfg.cell_dtx_backlog_hold and ue.buffer_bytes > 0 and not ue.dtx_hold:
                if self.cell_dtx.config.enabled:
                    # One more DCI suspends Cell DTX for this UE, which is listening now.
                    ue.dtx_hold = True
                    stats["pdcch_dci_count"] += 1

        # 4. Energy accounting
        ue_power_states: List[str] = []
        for i, ue in enumerate(self.ues):
            stats = per_ue[i]
            # A transmission overrides the DRX state of the UE.
            state = "TX" if tx_prbs[i] > 0 else ue.sleep_state
            tx_dbm = None
            if state == "TX" and channels is not None:
                tx_dbm = channels[i].tx_power_dbm(tx_prbs[i], self.power.ue_tx_power_dbm)
            energy = self.power.ue_slot_energy_mj(state, self.slot_duration_ms, tx_dbm)
            # Leaving deep sleep costs extra energy, which makes very short sleeps unattractive.
            if ue.power_state == DEEP_SLEEP and state != DEEP_SLEEP:
                stats["ue_deep_wakeups"] += 1
                energy += self.power.ue_wake_transition_mj
            ue.power_state = state
            ue_power_states.append(state)
            stats["ue_energy_mj"] = energy
            stats["ue_tx_slots"] = int(state == "TX")
            stats["ue_awake_slots"] = int(state in ("TX", "ACTIVE"))
            if ue.packet_queue:
                ue.head_of_line_delay_slots = ue.packet_queue[0].age_slots(current_slot)
            else:
                ue.head_of_line_delay_slots = 0

        # 5. Cell totals: the sum of all UEs plus the gNB state and energy
        slot_stats: Dict[str, Any] = {key: sum(s[key] for s in per_ue) for key in COUNTER_KEYS}
        slot_stats["completed_packet_delays_slots"] = [
            d for s in per_ue for d in s["completed_packet_delays_slots"]
        ]
        processed_prbs = slot_stats["cg_prbs_allocated"] + slot_stats["dg_prbs_allocated"]
        slot_stats.update(
            {
                "slot": current_slot,
                "num_ues": n,
                "ue_sleep_states": [ue.sleep_state for ue in self.ues],
                "ue_power_states": ue_power_states,
                "ue_tx_prbs": tx_prbs,
                "cell_tx_active": self.cell_tx_active,
                "cell_rx_active": self.cell_rx_active,
                "prbs_used": processed_prbs,
                "gnb_energy_mj": self.power.gnb_slot_energy_mj(
                    self.cell_tx_active,
                    self.cell_rx_active,
                    processed_prbs,
                    self.slot_duration_ms,
                ),
                "per_ue": per_ue,
            }
        )
        self.next_slot = current_slot + 1
        return slot_stats

    def _drain_buffer(
        self, ue: UEState, capacity_bytes: int, current_slot: int, stats: Dict[str, Any]
    ) -> int:
        """
        FIFO packet transmission from the UE buffer up to capacity_bytes.

        Args:
            ue: state of the UE; updated in place
            capacity_bytes: payload bytes that were decoded
            current_slot: slot index since the start of the episode
            stats: counters of this slot; updated in place
        """
        remaining_cap = capacity_bytes
        transmitted = 0

        while ue.packet_queue and remaining_cap > 0:
            pkt = ue.packet_queue[0]
            # The whole packet fits: it is complete and leaves the queue.
            if pkt.remaining_bytes <= remaining_cap:
                remaining_cap -= pkt.remaining_bytes
                transmitted += pkt.remaining_bytes
                ue.buffer_bytes -= pkt.remaining_bytes
                pkt.remaining_bytes = 0
                ue.packet_queue.popleft()
                # The packet completes at the end of the slot carrying its last byte.
                delay_slots = pkt.age_slots(current_slot) + 1
                stats["completed_packets"] += 1
                stats["completed_packet_delays_slots"].append(delay_slots)
                if delay_slots > pkt.pdb_slots:
                    stats["late_packets"] += 1
            else:
                # Segmentation: send a part, the rest stays at the head of the queue.
                pkt.remaining_bytes -= remaining_cap
                ue.buffer_bytes -= remaining_cap
                transmitted += remaining_cap
                remaining_cap = 0

        ue.buffer_bytes = max(0, ue.buffer_bytes)
        return transmitted

    def get_state_summary(self, current_slot: int, ue_id: int = 0) -> Dict[str, float]:
        """
        Snapshot of one UE's MAC state for building observations.

        Args:
            current_slot: slot index since the start of the episode
            ue_id: index of the UE
        """
        ue = self.ues[ue_id]
        cg = ue.cg
        if cg.active and cg.num_prbs > 0:
            slots_to_next_cg = (cg.slot_offset - current_slot) % cg.periodicity_slots
        else:
            # -1 marks "no CG configured".
            slots_to_next_cg = -1
        return {
            "ue_awake": float(ue.is_awake),
            "cell_tx_active": float(self.cell_tx_active),
            "cell_rx_active": float(self.cell_rx_active),
            "cg_active": float(cg.active and cg.num_prbs > 0),
            "slots_to_next_cg": float(slots_to_next_cg),
            "harq_retx_pending": float(ue.harq_retx_count),
            "sr_pending": float(ue.sr_pending),
            "buffer_bytes": float(ue.buffer_bytes),
            "hol_delay_slots": float(ue.head_of_line_delay_slots),
        }
