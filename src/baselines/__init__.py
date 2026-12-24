"""
Benchmark baselines for the single-UE CG + DTX/DRX scheduling environment.

Author: Rajib Dash
"""

from __future__ import annotations

from typing import List, Optional

from src.baselines.policies import BaseSchedulerPolicy, get_all_baselines
from src.baselines.dynamic_grant import make_dg_only_baseline
from src.baselines.heuristic_sched import QueueThresholdHeuristicPolicy
from src.baselines.static_cg import make_static_aggressive_cg, make_static_conservative_cg
from src.env.mac_scheduler import SchedulerConfig

__all__ = [
    "QueueThresholdHeuristicPolicy",
    "get_benchmark_baselines",
    "get_readme_baselines",
    "make_dg_only_baseline",
    "make_static_aggressive_cg",
    "make_static_conservative_cg",
]


def get_readme_baselines(scheduler: Optional[SchedulerConfig] = None) -> List[BaseSchedulerPolicy]:
    """
    The four standard baselines of README section 6.2.

    Args:
        scheduler: codebooks used to encode the actions; None = the defaults
    """
    # Same order as in README section 6.2
    return [
        make_dg_only_baseline(scheduler),
        make_static_aggressive_cg(scheduler),
        make_static_conservative_cg(scheduler),
        QueueThresholdHeuristicPolicy(scheduler=scheduler),
    ]


def get_benchmark_baselines(
    scheduler: Optional[SchedulerConfig] = None,
) -> List[BaseSchedulerPolicy]:
    """
    README baselines plus the reference policies of `src.baselines.policies`.

    Args:
        scheduler: codebooks used to encode the actions; None = the defaults
    """
    return get_readme_baselines(scheduler) + get_all_baselines(scheduler)
