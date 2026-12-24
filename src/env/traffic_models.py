#!/usr/bin/env python3

"""
5G NR Uplink Traffic Models for Configured Grant & DTX/DRX Simulation.

Implements realistic 3GPP TR 38.838 (XR), 3GPP TS 22.104 (IIoT), and Bursty
Markov-Modulated Poisson Process (MMPP) traffic generators with per-packet
delay budgets and jitter modeling.

Author: Rajib Dash
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Packet:
    """Represents a single uplink SDAP/PDCP SDU waiting in the UE RLC buffer."""
    packet_id: int                         # Running number within the episode
    arrival_slot: int                      # Slot in which the packet arrived
    size_bytes: int                        # Original size
    remaining_bytes: int                   # Bytes not yet delivered
    pdb_slots: int  # Packet Delay Budget in slots
    traffic_class: str = "generic"         # Label such as "iiot_alarm"

    @property
    def is_delivered(self) -> bool:
        """True once every byte has been acknowledged."""
        return self.remaining_bytes <= 0

    def age_slots(self, current_slot: int) -> int:
        """
        Slots elapsed since arrival.

        Args:
            current_slot: slot index since the start of the episode
        """
        return current_slot - self.arrival_slot

    def is_expired(self, current_slot: int) -> bool:
        """
        True once the packet is older than its delay budget.

        Args:
            current_slot: slot index since the start of the episode
        """
        return self.age_slots(current_slot) > self.pdb_slots


class BaseTrafficGenerator:
    """Abstract base class for slot-level uplink packet arrival models."""

    # Class defaults; every traffic model replaces them.
    profile: str = "generic"               # Name of the traffic model
    pdb_ms: float = 10.0                   # Packet delay budget

    def __init__(self, slot_duration_ms: float = 0.5, seed: Optional[int] = None) -> None:
        """
        Seed the generator and start packet numbering at 0.

        Args:
            slot_duration_ms: slot length in ms
            seed: random seed; None = not reproducible
        """
        self.slot_duration_ms = slot_duration_ms
        self.rng = np.random.default_rng(seed)
        self._next_packet_id = 0

    def reset(self, seed: Optional[int] = None) -> None:
        """Restart the arrival process, reseeding only if `seed` is given."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._next_packet_id = 0

    def _create_packet(
        self,
        slot: int,
        size_bytes: int,
        pdb_ms: float,
        traffic_class: str,
    ) -> Packet:
        """
        Create a packet, converting its delay budget to slots (rounded up).

        Args:
            slot: slot index since the start of the episode
            size_bytes: packet size in bytes
            pdb_ms: packet delay budget in ms
            traffic_class: label of the packet type
        """
        # A budget shorter than one slot still allows delivery in the arrival slot.
        pdb_slots = max(1, int(np.ceil(pdb_ms / self.slot_duration_ms)))
        # Sizes are at least 1 byte: an empty packet could never be delivered.
        pkt = Packet(
            packet_id=self._next_packet_id,
            arrival_slot=slot,
            size_bytes=int(max(1, size_bytes)),
            remaining_bytes=int(max(1, size_bytes)),
            pdb_slots=pdb_slots,
            traffic_class=traffic_class,
        )
        self._next_packet_id += 1
        return pkt

    def assistance_info(self) -> Optional[Tuple[int, int]]:
        """
        TSC assistance information (TS 23.501) that the core network gives to the gNB.

        Returns (period, first arrival) in slots, or None if the traffic is not periodic.
        """
        return None

    def step(self, slot: int) -> List[Packet]:
        """Generate packets arriving during the given slot."""
        raise NotImplementedError


class XRTrafficGenerator(BaseTrafficGenerator):
    """
    3GPP TR 38.838 Extended Reality (XR) / Cloud Gaming Uplink Model.

    Models quasi-periodic pose/control/video-feedback frames with truncated
    Gaussian network/encoder jitter and log-normal/truncated-normal frame sizes.
    """

    profile = "xr"

    def __init__(
        self,
        fps: float = 60.0,
        mean_frame_bytes: int = 1200,
        std_frame_bytes: int = 350,
        min_frame_bytes: int = 200,
        max_frame_bytes: int = 4000,
        jitter_std_ms: float = 2.0,
        jitter_clip_ms: float = 4.0,
        pdb_ms: float = 10.0,
        slot_duration_ms: float = 0.5,
        seed: Optional[int] = None,
    ) -> None:
        """
        Configure frame rate, frame size distribution, jitter and delay budget.

        Args:
            fps: frames per second
            mean_frame_bytes: average frame size
            std_frame_bytes: standard deviation of the frame size
            min_frame_bytes: smallest frame
            max_frame_bytes: largest frame
            jitter_std_ms: standard deviation of the arrival jitter
            jitter_clip_ms: largest jitter in either direction
            pdb_ms: packet delay budget in ms
            slot_duration_ms: slot length in ms
            seed: random seed; None = not reproducible
        """
        super().__init__(slot_duration_ms=slot_duration_ms, seed=seed)
        # Nominal frame timing
        self.fps = fps
        self.frame_period_ms = 1000.0 / fps
        # Frame size distribution (Gaussian, clipped to the minimum and maximum)
        self.mean_frame_bytes = mean_frame_bytes
        self.std_frame_bytes = std_frame_bytes
        self.min_frame_bytes = min_frame_bytes
        self.max_frame_bytes = max_frame_bytes
        # Jitter of the arrival time and the delay budget
        self.jitter_std_ms = jitter_std_ms
        self.jitter_clip_ms = jitter_clip_ms
        self.pdb_ms = pdb_ms

        # Arrival state, initialized by reset()
        self._next_frame_idx = 0
        self._scheduled_arrival_slot = 0
        self._phase_offset_ms = 0.0
        self.reset(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        """
        Restart with a random frame phase so episodes are not aligned to slot 0.

        Args:
            seed: random seed; None = not reproducible
        """
        super().reset(seed)
        self._next_frame_idx = 0
        self._phase_offset_ms = float(self.rng.uniform(0.0, self.frame_period_ms))
        self._schedule_next_frame()

    def _schedule_next_frame(self) -> None:
        """Compute the arrival slot of the next frame from its nominal time plus jitter."""
        # Jitter is added to the nominal time, not to the last arrival, so it never accumulates.
        nominal_ms = self._phase_offset_ms + self._next_frame_idx * self.frame_period_ms
        # Clipping bounds how early or late a frame can be.
        jitter_ms = float(
            np.clip(
                self.rng.normal(0.0, self.jitter_std_ms),
                -self.jitter_clip_ms,
                self.jitter_clip_ms,
            )
        )
        arrival_ms = max(0.0, nominal_ms + jitter_ms)
        self._scheduled_arrival_slot = int(np.floor(arrival_ms / self.slot_duration_ms))

    def step(self, slot: int) -> List[Packet]:
        """
        Emit every frame whose jittered arrival time has been reached.

        Args:
            slot: slot index since the start of the episode
        """
        arrivals: List[Packet] = []
        # A loop, because at high frame rates several frames can fall into one slot.
        while slot >= self._scheduled_arrival_slot:
            size = int(
                np.clip(
                    self.rng.normal(self.mean_frame_bytes, self.std_frame_bytes),
                    self.min_frame_bytes,
                    self.max_frame_bytes,
                )
            )
            arrivals.append(
                self._create_packet(
                    slot=slot,
                    size_bytes=size,
                    pdb_ms=self.pdb_ms,
                    traffic_class="xr_uplink",
                )
            )
            # Prepare the next frame; it may already be due in this slot.
            self._next_frame_idx += 1
            self._schedule_next_frame()
        return arrivals


class IIoTTrafficGenerator(BaseTrafficGenerator):
    """
    3GPP TS 22.104 Industrial IoT (IIoT) Deterministic Control Traffic Model.

    Models periodic sensor/actuator telemetry with fixed payload sizes, tight
    packet delay budgets, and optional sporadic alarm bursts.
    """

    profile = "iiot"

    def __init__(
        self,
        period_ms: float = 5.0,
        payload_bytes: int = 128,
        pdb_ms: float = 5.0,
        alarm_prob_per_slot: float = 0.002,
        alarm_payload_bytes: int = 640,
        alarm_pdb_ms: float = 3.0,
        slot_duration_ms: float = 0.5,
        seed: Optional[int] = None,
    ) -> None:
        """
        Configure the periodic telemetry and the sporadic alarms.

        Args:
            period_ms: cycle of the periodic packets
            payload_bytes: size of a periodic packet
            pdb_ms: delay budget of periodic packets
            alarm_prob_per_slot: probability of an alarm in a slot
            alarm_payload_bytes: size of an alarm packet
            alarm_pdb_ms: delay budget of alarms
            slot_duration_ms: slot length in ms
            seed: random seed; None = not reproducible
        """
        super().__init__(slot_duration_ms=slot_duration_ms, seed=seed)
        # Periodic telemetry
        self.period_slots = max(1, int(round(period_ms / slot_duration_ms)))
        self.payload_bytes = payload_bytes
        self.pdb_ms = pdb_ms
        # Sporadic alarms: larger packets with a tighter delay budget
        self.alarm_prob_per_slot = alarm_prob_per_slot
        self.alarm_payload_bytes = alarm_payload_bytes
        self.alarm_pdb_ms = alarm_pdb_ms
        self._offset_slot = 0
        self.reset(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        """
        Restart with a random offset within the period.

        Args:
            seed: random seed; None = not reproducible
        """
        super().reset(seed)
        self._offset_slot = int(self.rng.integers(0, self.period_slots))

    def assistance_info(self) -> Optional[Tuple[int, int]]:
        """Return the cycle and the first arrival; random alarms are not announced."""
        return self.period_slots, self._offset_slot

    def step(self, slot: int) -> List[Packet]:
        """
        Emit the periodic packet when due, plus a random alarm.

        Args:
            slot: slot index since the start of the episode
        """
        arrivals: List[Packet] = []
        # Deterministic part: one packet per period.
        if (slot - self._offset_slot) % self.period_slots == 0:
            arrivals.append(
                self._create_packet(
                    slot=slot,
                    size_bytes=self.payload_bytes,
                    pdb_ms=self.pdb_ms,
                    traffic_class="iiot_periodic",
                )
            )
        # Random part: an alarm can occur in any slot, independent of the period.
        if self.alarm_prob_per_slot > 0.0 and self.rng.random() < self.alarm_prob_per_slot:
            arrivals.append(
                self._create_packet(
                    slot=slot,
                    size_bytes=self.alarm_payload_bytes,
                    pdb_ms=self.alarm_pdb_ms,
                    traffic_class="iiot_alarm",
                )
            )
        return arrivals


class MMPPBurstyTrafficGenerator(BaseTrafficGenerator):
    """
    2-State Markov-Modulated Poisson Process (MMPP) for Bursty Mobile/AI Traffic.

    Alternates between a low-activity IDLE/BACKGROUND state (0) and a high-activity
    BURST state (1), directly stressing Configured Grant resource waste when bursts
    subside unexpectedly.
    """

    profile = "mmpp"

    def __init__(
        self,
        lambda_low_per_slot: float = 0.02,
        lambda_high_per_slot: float = 0.65,
        p_low_to_high: float = 0.015,
        p_high_to_low: float = 0.08,
        mean_packet_bytes: int = 512,
        pdb_ms: float = 20.0,
        slot_duration_ms: float = 0.5,
        seed: Optional[int] = None,
    ) -> None:
        """
        Configure arrival rates and transition probabilities, both per slot.

        Args:
            lambda_low_per_slot: mean packets per slot between bursts
            lambda_high_per_slot: mean packets per slot in a burst
            p_low_to_high: probability per slot that a burst starts
            p_high_to_low: probability per slot that a burst ends
            mean_packet_bytes: average packet size
            pdb_ms: packet delay budget in ms
            slot_duration_ms: slot length in ms
            seed: random seed; None = not reproducible
        """
        super().__init__(slot_duration_ms=slot_duration_ms, seed=seed)
        # Mean packets per slot in the low and the burst state
        self.lambda_low = lambda_low_per_slot
        self.lambda_high = lambda_high_per_slot
        # Transition probabilities per slot; a burst lasts 1 / p_10 slots on average.
        self.p_01 = p_low_to_high
        self.p_10 = p_high_to_low
        self.mean_packet_bytes = mean_packet_bytes
        self.pdb_ms = pdb_ms
        self.state = 0  # 0 = Low, 1 = Burst

    def reset(self, seed: Optional[int] = None) -> None:
        """
        Restart in the low-activity state.

        Args:
            seed: random seed; None = not reproducible
        """
        super().reset(seed)
        self.state = 0

    def step(self, slot: int) -> List[Packet]:
        """
        Advance the Markov state, then draw Poisson arrivals at its rate.

        Args:
            slot: slot index since the start of the episode
        """
        # 1. Possibly switch between the low (0) and burst (1) state.
        if self.state == 0:
            if self.rng.random() < self.p_01:
                self.state = 1
        else:
            if self.rng.random() < self.p_10:
                self.state = 0

        # 2. The number of packets in this slot follows the rate of the current state.
        lam = self.lambda_high if self.state == 1 else self.lambda_low
        num_packets = int(self.rng.poisson(lam))
        arrivals: List[Packet] = []
        for _ in range(num_packets):
            # Exponential sizes, limited to a realistic packet range in bytes.
            size = int(np.clip(self.rng.exponential(self.mean_packet_bytes), 64, 3000))
            arrivals.append(
                self._create_packet(
                    slot=slot,
                    size_bytes=size,
                    pdb_ms=self.pdb_ms,
                    traffic_class="mmpp_burst",
                )
            )
        return arrivals


def build_traffic_generator(
    profile: str = "xr",
    slot_duration_ms: float = 0.5,
    seed: Optional[int] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> BaseTrafficGenerator:
    """
    Factory helper to instantiate a traffic generator by profile name.

    Args:
        profile: traffic model: "xr", "iiot" or "mmpp"
        slot_duration_ms: slot length in ms
        seed: random seed; None = not reproducible
        overrides: parameters that differ from the defaults of the model
    """
    # The caller sets the slot length and seed; the other parameters come from the YAML.
    params = dict(overrides or {})
    params["slot_duration_ms"] = slot_duration_ms
    params["seed"] = seed

    # Accept any capitalization of the profile name.
    profile_key = profile.lower().strip()
    if profile_key == "xr":
        return XRTrafficGenerator(**params)
    if profile_key == "iiot":
        return IIoTTrafficGenerator(**params)
    if profile_key in ("mmpp", "bursty"):
        return MMPPBurstyTrafficGenerator(**params)
    raise ValueError(f"Unknown traffic profile '{profile}'. Expected 'xr', 'iiot', or 'mmpp'.")


def generate_arrival_trace(generator: BaseTrafficGenerator, num_slots: int) -> np.ndarray:
    """Run a generator for `num_slots` slots and return the arrived bytes per slot."""
    trace = np.zeros(num_slots, dtype=np.float32)
    # Packets that arrive in the same slot are added up.
    for slot in range(num_slots):
        trace[slot] = sum(p.size_bytes for p in generator.step(slot))
    return trace
