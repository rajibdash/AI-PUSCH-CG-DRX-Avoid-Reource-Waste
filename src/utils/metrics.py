#!/usr/bin/env python3

"""
KPI & Configured Grant (CG) Resource Waste Tracking Utilities.
Implements exact simulation metrics for:
  - CG Occasion Idle Ratio (eta_idle)
  - PRB Utilization Efficiency (eta_PRB)
  - PRB Waste Ratio (W_PRB) decomposed into Idle, Partial-Padding, and Repetition waste
  - Effective Spectral Efficiency / Goodput per Allocated PRB (SE_eff)
  - MAC control & padding overhead ratio (O_MAC)
  - Latency percentiles (P50, P95, P99, P99.9) & 3GPP energy consumption (UE + gNB)

Author: Rajib Dash
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

# Additive counters copied from NRMacScheduler.step_slot() statistics.
_SUM_KEYS = (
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
    "completed_packets",                # Packets fully delivered
    "late_packets",                     # ... after their delay budget
    "dropped_packets",                  # Packets discarded as expired
    "ue_tx_slots",                      # Slots in which the UE transmits
    "ue_awake_slots",                   # Slots in which the UE is awake
    "ue_deep_wakeups",                  # Wake-ups from deep sleep
    "ue_energy_mj",                     # UE energy
    "gnb_energy_mj",                    # gNB energy
)


def cg_idle_ratio(idle_occasions: float, total_occasions: float) -> float:
    """
    eta_idle: fraction of CG occasions that carried no user payload.

    Args:
        idle_occasions: occasions without payload
        total_occasions: all occasions
    """
    return float(idle_occasions / total_occasions) if total_occasions > 0 else 0.0


def prb_utilization_efficiency(payload_bytes: float, reserved_tbs_bytes: float) -> float:
    """
    eta_PRB: payload bytes sent on CG over the transport-block capacity reserved.

    Args:
        payload_bytes: payload sent on CG
        reserved_tbs_bytes: capacity reserved for CG
    """
    return float(payload_bytes / reserved_tbs_bytes) if reserved_tbs_bytes > 0 else 0.0


def cg_prb_shares(summary: Dict[str, float]) -> Dict[str, float]:
    """
    Split the allocated CG PRBs of a KPI summary into fractions that sum to 1.

    Unlike the ``waste_share_*`` KPIs, which are fractions of the *wasted* PRBs,
    these can be stacked on top of the useful share. All zero without CG PRBs.
    """
    allocated = summary.get("total_cg_prbs_allocated", 0.0)
    # Share name -> KPI that holds its absolute number of PRBs
    keys = {
        "useful": "cg_prbs_utilized",
        "idle": "cg_prbs_wasted_idle",
        "partial": "cg_prbs_wasted_partial",
        "repetition": "cg_prbs_wasted_rep",
    }
    return {
        name: float(summary.get(key, 0.0) / allocated) if allocated > 0 else 0.0
        for name, key in keys.items()
    }


@dataclass
class EpisodeMetricsTracker:
    """Accumulates slot-level MAC/PHY/Energy telemetry over an episode or evaluation run."""

    slot_duration_ms: float = 0.5       # Default 30 kHz SCS -> 0.5 ms per slot

    total_slots: int = 0                   # Slots seen so far
    ue_slots: int = 0                   # Sum over slots of the number of UEs tracked
    cell_tx_active_slots: int = 0          # Slots with the gNB transmitter awake
    cell_rx_active_slots: int = 0          # Slots with the gNB receiver awake
    totals: Dict[str, float] = field(default_factory=dict)  # Sum of every counter in _SUM_KEYS
    packet_delays_ms: List[float] = field(default_factory=list)  # Delay of every delivered packet

    def __post_init__(self) -> None:
        """Start all counters at zero unless totals were passed in."""
        if not self.totals:
            self.totals = {key: 0.0 for key in _SUM_KEYS}

    def reset(self) -> None:
        """Clear all counters at the start of an episode."""
        self.total_slots = 0
        self.ue_slots = 0
        self.cell_tx_active_slots = 0
        self.cell_rx_active_slots = 0
        self.totals = {key: 0.0 for key in _SUM_KEYS}
        self.packet_delays_ms = []

    def update(self, slot_stats: Dict[str, Any]) -> None:
        """
        Ingest one slot dictionary (cell-level or per-UE) from NRMacScheduler.step_slot().

        Args:
            slot_stats: statistics of one slot
        """
        self.total_slots += 1
        # Per-UE statistics have no cell entries: count one UE and an active cell.
        self.ue_slots += int(slot_stats.get("num_ues", 1))
        self.cell_tx_active_slots += int(slot_stats.get("cell_tx_active", True))
        self.cell_rx_active_slots += int(slot_stats.get("cell_rx_active", True))
        totals = self.totals
        for key in _SUM_KEYS:
            totals[key] += slot_stats.get(key, 0)
        # Keep every delay, because percentiles cannot be computed from sums.
        for d_slots in slot_stats["completed_packet_delays_slots"]:
            self.packet_delays_ms.append(d_slots * self.slot_duration_ms)

    # Alias with a more descriptive name
    record_slot = update

    def compute_summary(self) -> Dict[str, float]:
        """Return all CG waste, latency, signaling, and energy KPIs."""
        t = self.totals
        # Avoids divisions by zero, e.g. if nothing was delivered.
        eps = 1e-9

        # 1. CG occasion idle ratio and PRB utilization / waste
        eta_idle = cg_idle_ratio(t["cg_occasions_idle"], t["cg_occasions_total"])
        eta_prb = prb_utilization_efficiency(t["cg_payload_bytes"], t["cg_tbs_bytes_reserved"])
        w_prb = 1.0 - eta_prb if t["cg_tbs_bytes_reserved"] > 0 else 0.0
        total_wasted_prbs = (
            t["cg_prbs_wasted_idle"] + t["cg_prbs_wasted_partial"] + t["cg_prbs_wasted_rep"]
        )

        # 2. Goodput per allocated PRB and MAC overhead
        total_alloc_prbs = t["cg_prbs_allocated"] + t["dg_prbs_allocated"]
        se_eff = t["delivered_bytes"] * 8.0 / max(eps, total_alloc_prbs)
        overhead_bytes = t["header_bytes_transmitted"] + t["padding_bytes_transmitted"]
        tx_bytes = t["payload_bytes_transmitted"] + overhead_bytes

        # 3. Latency & reliability
        if self.packet_delays_ms:
            delays = np.asarray(self.packet_delays_ms, dtype=np.float64)
            mean_ms = float(np.mean(delays))
            p50, p95, p99, p999 = (float(np.percentile(delays, q)) for q in (50, 95, 99, 99.9))
        else:
            mean_ms = p50 = p95 = p99 = p999 = 0.0
        finished = t["completed_packets"] + t["dropped_packets"]

        # 4. Signaling and energy
        sim_time_sec = max(eps, self.total_slots * self.slot_duration_ms / 1000.0)
        delivered_mb = t["delivered_bytes"] / 1e6
        ue_slots = max(1, self.ue_slots)

        # max(1, ...) denominators return 0 instead of failing in empty episodes.
        return {
            "slots": float(self.total_slots),
            "cg_occasions_total": float(t["cg_occasions_total"]),
            "cg_occasions_idle": float(t["cg_occasions_idle"]),
            "cg_occasions_skipped": float(t["cg_occasions_skipped"]),
            "cg_occasions_padding_bsr": float(t["cg_occasions_padding_bsr"]),
            "cg_occasions_used": float(t["cg_occasions_used"]),
            "cg_occasions_suppressed": float(t["cg_occasions_suppressed"]),
            "cg_idle_ratio": eta_idle,
            "prb_utilization_efficiency": eta_prb,
            "prb_waste_ratio": w_prb,
            "total_cg_prbs_allocated": float(t["cg_prbs_allocated"]),
            "cg_prbs_utilized": float(t["cg_prbs_utilized"]),
            "cg_prbs_wasted_idle": float(t["cg_prbs_wasted_idle"]),
            "cg_prbs_wasted_partial": float(t["cg_prbs_wasted_partial"]),
            "cg_prbs_wasted_rep": float(t["cg_prbs_wasted_rep"]),
            # Composition of the wasted PRBs (cg_prb_shares() relates to all CG PRBs)
            "waste_share_idle": float(t["cg_prbs_wasted_idle"] / max(eps, total_wasted_prbs)),
            "waste_share_partial": float(t["cg_prbs_wasted_partial"] / max(eps, total_wasted_prbs)),
            "waste_share_repetition": float(t["cg_prbs_wasted_rep"] / max(eps, total_wasted_prbs)),
            "dg_prbs_allocated": float(t["dg_prbs_allocated"]),
            "prb_collision_ratio": float(t["cg_prbs_collided"] / max(eps, t["cg_prbs_requested"])),
            "effective_bits_per_prb": float(se_eff),
            "mac_overhead_ratio": float(overhead_bytes / max(eps, tx_bytes)),
            "goodput_mbps": float(t["delivered_bytes"] * 8.0 / 1e6 / sim_time_sec),
            "delivered_bytes": float(t["delivered_bytes"]),
            "packets_delivered": float(t["completed_packets"]),
            "packets_dropped": float(t["dropped_packets"]),
            "packet_drop_rate": float(t["dropped_packets"] / max(1.0, finished)),
            "deadline_violation_rate": float(
                (t["dropped_packets"] + t["late_packets"]) / max(1.0, finished)
            ),
            "latency_mean_ms": mean_ms,
            "latency_p50_ms": p50,
            "latency_p95_ms": p95,
            "latency_p99_ms": p99,
            "latency_p999_ms": p999,
            "harq_nack_rate": float(t["harq_nacks"] / max(1.0, t["tb_transmissions"])),
            "dg_fallback_ratio": float(
                t["dg_payload_bytes"] / max(eps, t["payload_bytes_transmitted"])
            ),
            "pdcch_dci_count": float(t["pdcch_dci_count"]),
            "pdcch_dci_per_sec": float(t["pdcch_dci_count"] / sim_time_sec),
            "ue_energy_mj": float(t["ue_energy_mj"]),
            "gnb_energy_mj": float(t["gnb_energy_mj"]),
            "ue_energy_mj_per_mb": float(t["ue_energy_mj"] / max(eps, delivered_mb)),
            "gnb_energy_mj_per_mb": float(t["gnb_energy_mj"] / max(eps, delivered_mb)),
            "total_energy_mj_per_packet": float(
                (t["ue_energy_mj"] + t["gnb_energy_mj"]) / max(1.0, t["completed_packets"])
            ),
            # Sleep ratios: 1 - share of awake slots, per UE and per gNB direction
            "ue_sleep_ratio": float(1.0 - t["ue_awake_slots"] / ue_slots),
            "ue_tx_ratio": float(t["ue_tx_slots"] / ue_slots),
            "gnb_cell_dtx_sleep_ratio": float(
                1.0 - self.cell_tx_active_slots / max(1, self.total_slots)
            ),
            "gnb_cell_drx_sleep_ratio": float(
                1.0 - self.cell_rx_active_slots / max(1, self.total_slots)
            ),
        }

    # Short alias used throughout the environments
    summary = compute_summary
