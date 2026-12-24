#!/usr/bin/env python3

"""
README baseline 1: pure Dynamic Grant scheduling with standard C-DRX.

Author: Rajib Dash
"""

from __future__ import annotations

from typing import Optional

from src.baselines.policies import DynamicGrantOnlyPolicy
from src.env.mac_scheduler import SchedulerConfig


def make_dg_only_baseline(scheduler: Optional[SchedulerConfig] = None) -> DynamicGrantOnlyPolicy:
    """
    DG-only (SR + BSR + DCI) with a fixed C-DRX cycle and no Cell DTX or DRX.

    A 32-slot cycle gives the 4 ms (8-slot) on-duration of the README baseline.

    Args:
        scheduler: codebooks used to encode the actions; None = the defaults
    """
    policy = DynamicGrantOnlyPolicy(
        drx_cycle_slots=32, cell_dtx_enabled=False, cell_drx_enabled=False, scheduler=scheduler
    )
    # Distinguishes it from the "DG-Only" reference policy, which uses Cell DTX/DRX.
    policy.name = "DG-Only+C-DRX"
    return policy
