#!/usr/bin/env python3

"""
README baseline 4: queue-threshold rule-based scheduler.

Author: Rajib Dash
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.baselines.policies import BaseSchedulerPolicy
from src.env.mac_scheduler import SchedulerConfig


class QueueThresholdHeuristicPolicy(BaseSchedulerPolicy):
    """
    Activates CG Type 2 while the queue depth exceeds a threshold and shortens
    the DRX cycle as an exponential moving average (EMA) of arrivals grows.

    CG stays active for `hold_steps` decisions after the queue last exceeded
    the threshold so a burst is not cut off between packets.
    """

    def __init__(
        self,
        queue_threshold: float = 0.02,
        ema_alpha: float = 0.3,
        hold_steps: int = 3,
        cg_period_slots: int = 4,
        cg_prbs: int = 16,
        cg_mcs: int = 10,
        scheduler: Optional[SchedulerConfig] = None,
    ) -> None:
        """
        Set the rule thresholds and the CG configuration used while active.

        `queue_threshold` is in normalized buffer units: 0.02 x 16000 bytes = 320 bytes,
        so single 128-byte IIoT packets never activate CG.

        Args:
            queue_threshold: normalized queue level that activates CG
            ema_alpha: weight of the newest arrival rate in the average
            hold_steps: decisions for which CG stays on after the queue drained
            cg_period_slots: CG period in slots while CG is active
            cg_prbs: PRBs per CG occasion
            cg_mcs: MCS index of the CG
            scheduler: codebooks used to encode the actions; None = the defaults
        """
        super().__init__(name="Queue-Threshold", scheduler=scheduler)
        # Rule parameters
        self.queue_threshold = queue_threshold
        self.ema_alpha = ema_alpha
        self.hold_steps = hold_steps
        # CG configuration while active
        self.cg_period_slots = cg_period_slots
        self.cg_prbs = cg_prbs
        self.cg_mcs = cg_mcs
        # State carried from one decision to the next
        self._arrival_ema = 0.0
        self._hold = 0

    def reset(self) -> None:
        """Forget the arrival average and the CG hold counter."""
        self._arrival_ema = 0.0
        self._hold = 0

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
        """
        Update the arrival EMA, then choose the CG activation and DRX cycle.

        Args:
            observation: raw observation of NRPuschCgDrxEnv
            deterministic: part of the Stable-Baselines3 interface; rule-based policies ignore
                it
        """
        obs = np.asarray(observation, dtype=np.float32)
        # Features 0 and 2 of NRPuschCgDrxEnv: buffer occupancy and recent arrival rate
        queue = float(obs[0])
        arrival = float(obs[2])
        self._arrival_ema += self.ema_alpha * (arrival - self._arrival_ema)

        # Keep CG active for a few decisions after the queue drains.
        if queue > self.queue_threshold:
            self._hold = self.hold_steps
        elif self._hold > 0:
            self._hold -= 1
        cg_period = self.cg_period_slots if self._hold > 0 else 0

        # More arrivals -> shorter DRX cycle (the UE stays reachable for grants)
        if self._arrival_ema > 0.4:
            drx_cycle = 8
        elif self._arrival_ema > 0.15:
            drx_cycle = 16
        elif self._arrival_ema > 0.05:
            drx_cycle = 32
        else:
            drx_cycle = 64
        # One repetition; Cell DTX and Cell DRX always follow the UE DRX cycle.
        action = self._action(
            cg_period, self.cg_prbs, self.cg_mcs, 1, drx_cycle, True, True
        )
        return action, None
