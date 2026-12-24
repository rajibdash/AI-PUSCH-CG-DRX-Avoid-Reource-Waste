#!/usr/bin/env python3

"""
README baselines 2 and 3: static Configured Grants with short or long DRX.

Author: Rajib Dash
"""

from __future__ import annotations

from typing import Optional

from src.agents.baseline import StaticCGWithDRXPolicy
from src.env.mac_scheduler import SchedulerConfig


def make_static_aggressive_cg(
    scheduler: Optional[SchedulerConfig] = None,
) -> StaticCGWithDRXPolicy:
    """
    Static aggressive CG + short DRX: 1 ms period with peak PRB sizing.

    Minimizes latency at the cost of the worst CG waste and energy. A robust
    MCS is used because the wide allocation is power limited.
    """
    policy = StaticCGWithDRXPolicy(
        cg_period_slots=2,
        cg_prbs=64,
        cg_mcs=10,
        cg_reps=1,
        drx_cycle_slots=8,
        cell_dtx_enabled=False,
        cell_drx_enabled=False,
        scheduler=scheduler,
    )
    policy.name = "Static-Aggressive-CG"
    return policy


def make_static_conservative_cg(
    scheduler: Optional[SchedulerConfig] = None,
) -> StaticCGWithDRXPolicy:
    """
    Static conservative CG + long DRX: long period with average PRB sizing.

    Saves energy and spectrum but violates latency under jitter and bursts.
    The README's 10 ms period maps to the nearest codebook entry (16 slots).
    """
    policy = StaticCGWithDRXPolicy(
        cg_period_slots=20,
        cg_prbs=16,
        cg_mcs=16,
        cg_reps=1,
        drx_cycle_slots=64,
        cell_dtx_enabled=True,
        cell_drx_enabled=True,
        scheduler=scheduler,
    )
    policy.name = "Static-Conservative-CG"
    return policy
