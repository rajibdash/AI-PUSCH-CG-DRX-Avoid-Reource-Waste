#!/usr/bin/env python3

"""
Latency CDF and slot-level Gantt trace figures (README section 7, plots 1 and 5).

Author: Rajib Dash
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib.pyplot as plt
import numpy as np

# Warm colors for high power, blue shades for sleep
_POWER_COLORS = {
    "TX": "#d62728",
    "ACTIVE": "#ff7f0e",
    "LIGHT_SLEEP": "#aec7e8",
    "DEEP_SLEEP": "#1f77b4",
}


def plot_latency_cdf(
    delays_ms: Dict[str, Sequence[float]], pdb_ms: float, output_path: str | Path
) -> Path:
    """
    Plot the CDF of delivered-packet latency per policy.

    Packets dropped at their delay budget never complete and are not part of the
    CDF, so read it together with the packet drop rate.

    Args:
        delays_ms: packet delays per policy
        pdb_ms: delay budget, drawn as a vertical line
        output_path: path of the PNG file to write
    """
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for name, values in delays_ms.items():
        # A policy that delivered nothing has no curve.
        if len(values) == 0:
            continue
        # Empirical CDF: the i-th smallest delay has probability i / n.
        x = np.sort(np.asarray(values, dtype=np.float64))
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=name)
    # Packets to the right of this line missed their delay budget.
    ax.axvline(pdb_ms, color="black", linestyle="--", linewidth=1.0, label=f"PDB ({pdb_ms:g} ms)")
    ax.set_xlabel("Uplink packet latency (ms)")
    ax.set_ylabel("CDF of delivered packets")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Uplink Latency CDF")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return Path(output_path)


def record_trace(env: Any, policy: Any, num_slots: int = 200, seed: int = 0) -> List[Dict[str, Any]]:
    """
    Roll out `policy` on `env` and return the last `num_slots` slot records (100 ms).

    Args:
        env: single-UE or multi-UE environment
        policy: object with a predict() method
        num_slots: slots to return
        seed: seed of the episode
    """
    sim = env.unwrapped.sim
    obs, _ = env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset()
    # Tracing is switched off again even if the policy raises an error.
    sim.record_trace = True
    try:
        done = False
        # One extra window lets the first action settle before the plotted range.
        while not done and len(sim.trace) < num_slots + env.unwrapped.cfg.decision_interval_slots:
            action, _ = policy.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
    finally:
        sim.record_trace = False
    return sim.trace[-num_slots:]


def plot_slot_trace(
    trace: Sequence[Dict[str, Any]],
    output_path: str | Path,
    slot_duration_ms: float = 0.5,
    ue_id: int = 0,
    title: str = "",
) -> Path:
    """
    Gantt chart of arrivals, CG occasions, PUSCH, UE power state and the cell state.

    Args:
        trace: output of record_trace()
        output_path: path of the PNG file to write
        slot_duration_ms: slot length in ms
        ue_id: UE to draw
        title: figure title; empty = a default title
    """
    # Time axis in ms, starting at 0
    t0 = trace[0]["slot"] * slot_duration_ms
    times = [row["slot"] * slot_duration_ms - t0 for row in trace]
    rows = ["Cell DRX (RX)", "Cell DTX (TX)", "UE power state", "PUSCH TX", "CG occasion", "Packet arrival"]
    fig, ax = plt.subplots(figsize=(12.0, 4.2))

    def draw(row: int, selected: Sequence[bool], color: str, label: str) -> None:
        """
        Draw one bar per selected slot in the given row.

        Args:
            row: vertical position
            selected: True for every slot to draw
            color: bar color
            label: legend entry; a leading underscore hides it
        """
        spans = [(t, slot_duration_ms) for t, on in zip(times, selected) if on]
        if spans:
            ax.broken_barh(spans, (row - 0.35, 0.7), facecolors=color, label=label)

    # Rows 0-1: gNB receiver and transmitter; row 2: UE power state
    for row, key in enumerate(("cell_rx_active", "cell_tx_active")):
        # An underscore keeps the second row out of the legend.
        prefix = "_" if row else ""
        draw(row, [r[key] for r in trace], "#2ca02c", f"{prefix}Cell active")
        draw(row, [not r[key] for r in trace], "#c7c7c7", f"{prefix}Cell sleep")
    for state, color in _POWER_COLORS.items():
        draw(2, [r["ue_power_states"][ue_id] == state for r in trace], color, f"UE {state}")
    # Rows 3-5: transmissions, CG occasions and arrivals. A leading underscore hides the label
    # from the legend.
    draw(3, [r["ue_tx_prbs"][ue_id] > 0 for r in trace], "#d62728", "_pusch")
    draw(4, [r["cg_occasion"][ue_id] for r in trace], "#9467bd", "_cg")
    draw(5, [r["arrived_bytes"][ue_id] > 0 for r in trace], "#222222", "_arrival")

    # Axes, row names and a legend below the chart
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_xlim(0.0, times[-1] + slot_duration_ms)
    ax.set_xlabel("Time (ms)")
    ax.set_title(title or "Slot-Level Scheduling Trace")
    ax.grid(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=6, frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return Path(output_path)
