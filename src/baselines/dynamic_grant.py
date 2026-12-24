#!/usr/bin/env python3

"""
README baseline 1: pure Dynamic Grant scheduling with standard C-DRX.

Author: Rajib Dash
"""

from __future__ import annotations

from typing import Optional

from src.agents.baseline import DynamicGrantOnlyPolicy
from src.env.mac_scheduler import SchedulerConfig


def make_dg_only_baseline(scheduler: Optional[SchedulerConfig] = None) -> DynamicGrantOnlyPolicy:
    """
    DG-only (SR + BSR + DCI) with a fixed C-DRX cycle and no Cell DTX or DRX.

    A 32-slot cycle gives the 4 ms (8-slot) on-duration of the README baseline.
    """
    policy = DynamicGrantOnlyPolicy(
        drx_cycle_slots=32, cell_dtx_enabled=False, cell_drx_enabled=False, scheduler=scheduler
    )
    policy.name = "DG-Only+C-DRX"
    return policy
