#!/usr/bin/env python3

"""Baseline Schedulers for 5G NR PUSCH Configured Grant & DTX/DRX Optimization.

Provides non-AI benchmark policies matching the action interface of NRPuschCgDrxEnv:
  - DynamicGrantOnlyPolicy: Disables CG (period=inf), relies on SR/BSR + Dynamic Grants.
  - StaticCGPolicy: Fixed CG periodicity, PRB allocation, and conservative MCS without DRX.
  - StaticCGWithDRXPolicy: Fixed CG aligned with UE C-DRX and Rel-18 gNB Cell-DTX/DRX.
  - HeuristicTrafficAwarePolicy: Rule-based adaptive policy using queue & arrival history.

Author: Rajib Dash
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.env.mac_scheduler import SchedulerConfig

# Default action lookup tables of NRPuschCgDrxEnv (see SchedulerConfig)
_DEFAULT_SCHEDULER = SchedulerConfig()
CG_PERIODS_SLOTS = list(_DEFAULT_SCHEDULER.cg_period_choices)    # 0 -> disabled (DG-only)
CG_PRB_OPTIONS = list(_DEFAULT_SCHEDULER.cg_prb_choices)
# MCS indices, from robust to fast
CG_MCS_OPTIONS = list(_DEFAULT_SCHEDULER.cg_mcs_choices)
# Repetitions per CG occasion
CG_REP_OPTIONS = list(_DEFAULT_SCHEDULER.cg_rep_choices)
DRX_CYCLE_OPTIONS = list(_DEFAULT_SCHEDULER.drx_cycle_choices)   # 0 -> always active
CELL_DTX_OPTIONS = [0, 1]


def _nearest_idx(options: Sequence[int], target: float) -> int:
    """Return index in `options` closest to `target`."""
    arr = np.asarray(options, dtype=np.float64)
    return int(np.argmin(np.abs(arr - target)))


def _nearest_active_idx(options: Sequence[int], target: float) -> int:
    """Return index of the non-zero entry in `options` closest to `target`."""
    arr = np.asarray(options, dtype=np.float64)
    # An infinite distance excludes 0, which would disable the function.
    dist = np.where(arr > 0, np.abs(arr - target), np.inf)
    return int(np.argmin(dist))


class BaseSchedulerPolicy(ABC):
    """Abstract base policy compatible with NRPuschCgDrxEnv."""

    def __init__(self, name: str, scheduler: Optional[SchedulerConfig] = None) -> None:
        """
        Store the display name and the codebooks used to encode actions.

        Args:
            name: name in result tables and figures
            scheduler: codebooks used to encode the actions; None = the defaults
        """
        self.name = name
        self.sched = scheduler or SchedulerConfig()

    def reset(self) -> None:
        """Reset any internal policy state at episode start."""
        pass

    def _action(
        self,
        cg_period_slots: int,
        cg_prbs: int,
        cg_mcs: int,
        cg_reps: int,
        drx_cycle_slots: int,
        cell_dtx: bool,
        cell_drx: bool,
    ) -> np.ndarray:
        """
        Encode physical parameters as the nearest MultiDiscrete action indices.

        Args:
            cg_period_slots: CG period in slots; 0 disables CG
            cg_prbs: PRBs per CG occasion
            cg_mcs: MCS index of the CG
            cg_reps: PUSCH repetitions per CG occasion
            drx_cycle_slots: UE DRX cycle in slots; 0 = always awake
            cell_dtx: True lets the gNB transmitter sleep in the UE DRX pattern
            cell_drx: True lets the gNB receiver sleep in the UE DRX pattern
        """
        sched = self.sched
        # A requested CG period or DRX cycle must never round to "disabled", hence the separate
        # lookup for active values.
        if cg_period_slots > 0:
            period_idx = _nearest_active_idx(sched.cg_period_choices, cg_period_slots)
        else:
            period_idx = _nearest_idx(sched.cg_period_choices, 0)
        if drx_cycle_slots > 0:
            drx_idx = _nearest_active_idx(sched.drx_cycle_choices, drx_cycle_slots)
        else:
            drx_idx = _nearest_idx(sched.drx_cycle_choices, 0)
        # Same order as the action space of NRPuschCgDrxEnv
        return np.array(
            [
                period_idx,
                _nearest_idx(sched.cg_prb_choices, cg_prbs),
                _nearest_idx(sched.cg_mcs_choices, cg_mcs),
                _nearest_idx(sched.cg_rep_choices, cg_reps),
                drx_idx,
                1 if cell_dtx else 0,
                1 if cell_drx else 0,
            ],
            dtype=np.int64,
        )

    @abstractmethod
    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
        """
        Return (action, state) tuple compatible with Stable-Baselines3 interface.

        Args:
            observation: raw observation of NRPuschCgDrxEnv
            deterministic: part of the Stable-Baselines3 interface; rule-based policies ignore
                it
        """
        raise NotImplementedError


class DynamicGrantOnlyPolicy(BaseSchedulerPolicy):
    """Baseline 1: Pure Dynamic Grant (SR -> BSR -> UL Grant) with optional DRX.

    Eliminates CG idle waste completely (eta_idle = 0), at the cost of higher
    scheduling latency and PDCCH control overhead.
    """

    def __init__(
        self,
        drx_cycle_slots: int = 16,
        cell_dtx_enabled: bool = True,
        cell_drx_enabled: bool = True,
        scheduler: Optional[SchedulerConfig] = None,
    ) -> None:
        """
        Build the fixed CG-disabled action.

        Args:
            drx_cycle_slots: UE DRX cycle in slots; 0 = always awake
            cell_dtx_enabled: use Cell DTX (gNB transmitter sleep)
            cell_drx_enabled: use Cell DRX (gNB receiver sleep)
            scheduler: codebooks used to encode the actions; None = the defaults
        """
        super().__init__(name="DG-Only", scheduler=scheduler)
        # CG disabled; PRB / MCS / repetition entries are unused placeholders.
        self._fixed_action = self._action(
            0, 0, 16, 1, drx_cycle_slots, cell_dtx_enabled, cell_drx_enabled
        )

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
        """
        Return the fixed action regardless of the observation.

        Args:
            observation: raw observation of NRPuschCgDrxEnv
            deterministic: part of the Stable-Baselines3 interface; rule-based policies ignore
                it
        """
        # A copy, so that callers cannot modify the stored action.
        return self._fixed_action.copy(), None


class StaticCGPolicy(BaseSchedulerPolicy):
    """Baseline 2: Static Configured Grant without DRX (Always-On).

    Allocates fixed periodic UL grants regardless of traffic fluctuations.
    Achieves ultra-low latency when periodicity is short, but suffers severe
    CG idle resource waste and high UE/gNB energy consumption.
    """

    def __init__(
        self,
        cg_period_slots: int = 4,
        cg_prbs: int = 32,
        cg_mcs: int = 16,
        cg_reps: int = 1,
        scheduler: Optional[SchedulerConfig] = None,
    ) -> None:
        """
        Build the fixed always-on CG action.

        Args:
            cg_period_slots: CG period in slots; 0 disables CG
            cg_prbs: PRBs per CG occasion
            cg_mcs: MCS index of the CG
            cg_reps: PUSCH repetitions per CG occasion
            scheduler: codebooks used to encode the actions; None = the defaults
        """
        super().__init__(name="Static-CG-NoDRX", scheduler=scheduler)
        # UE DRX, Cell DTX and Cell DRX disabled
        self._fixed_action = self._action(
            cg_period_slots, cg_prbs, cg_mcs, cg_reps, 0, False, False
        )

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
        """
        Return the fixed action regardless of the observation.

        Args:
            observation: raw observation of NRPuschCgDrxEnv
            deterministic: part of the Stable-Baselines3 interface; rule-based policies ignore
                it
        """
        return self._fixed_action.copy(), None


class StaticCGWithDRXPolicy(BaseSchedulerPolicy):
    """Baseline 3: Static Configured Grant + Aligned C-DRX & Rel-18 Cell-DTX/DRX.

    Locks DRX cycle to a multiple of the CG period so the UE and gNB sleep
    between periodic bursts while still wasting unused CG occasions during lulls.
    """

    def __init__(
        self,
        cg_period_slots: int = 8,
        cg_prbs: int = 32,
        cg_mcs: int = 16,
        cg_reps: int = 1,
        drx_cycle_slots: int = 16,
        cell_dtx_enabled: bool = True,
        cell_drx_enabled: bool = True,
        scheduler: Optional[SchedulerConfig] = None,
    ) -> None:
        """
        Build the fixed CG + DRX action.

        Args:
            cg_period_slots: CG period in slots; 0 disables CG
            cg_prbs: PRBs per CG occasion
            cg_mcs: MCS index of the CG
            cg_reps: PUSCH repetitions per CG occasion
            drx_cycle_slots: UE DRX cycle in slots; 0 = always awake
            cell_dtx_enabled: use Cell DTX (gNB transmitter sleep)
            cell_drx_enabled: use Cell DRX (gNB receiver sleep)
            scheduler: codebooks used to encode the actions; None = the defaults
        """
        super().__init__(name="Static-CG+DRX", scheduler=scheduler)
        # The action never changes, so encode it only once.
        self._fixed_action = self._action(
            cg_period_slots,
            cg_prbs,
            cg_mcs,
            cg_reps,
            drx_cycle_slots,
            cell_dtx_enabled,
            cell_drx_enabled,
        )

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
        """
        Return the fixed action regardless of the observation.

        Args:
            observation: raw observation of NRPuschCgDrxEnv
            deterministic: part of the Stable-Baselines3 interface; rule-based policies ignore
                it
        """
        return self._fixed_action.copy(), None


class HeuristicTrafficAwarePolicy(BaseSchedulerPolicy):
    """Baseline 4: Rule-Based Traffic- & Channel-Aware Adaptive Scheduler.

    Inspects normalized observation features (buffer occupancy, arrival rate,
    SINR, HOL delay, and recent CG idle ratio) to dynamically scale CG period,
    PRB allocation, link-adapted MCS, and DRX sleep cycles.

    Expected observation vector layout (from NRPuschCgDrxEnv):
      obs[0]: normalized buffer bytes (0..1)
      obs[1]: normalized head-of-line packet delay (0..1)
      obs[2]: normalized recent arrival rate (0..1)
      obs[3]: normalized inter-arrival variance / burstiness (0..1)
      obs[4]: normalized instantaneous SINR (0..1, mapped from [-5, 30] dB)
      obs[5]: normalized SINR moving average (0..1)
      obs[6]: recent CG idle ratio eta_idle (0..1)
      obs[7]: recent PRB waste ratio W_PRB (0..1)
      obs[8]: UE active ratio (0..1)
      obs[9]: gNB transmitter active ratio (0..1)
    """

    def __init__(
        self,
        idle_suspend_thresh: float = 0.65,
        high_load_thresh: float = 0.35,
        scheduler: Optional[SchedulerConfig] = None,
    ) -> None:
        """
        Set the CG idle ratio that suspends CG and the load that shortens its period.

        Args:
            idle_suspend_thresh: CG idle ratio above which CG is suspended
            high_load_thresh: load above which the CG period is shortened
            scheduler: codebooks used to encode the actions; None = the defaults
        """
        super().__init__(name="Heuristic-Adaptive", scheduler=scheduler)
        self.idle_suspend_thresh = idle_suspend_thresh
        self.high_load_thresh = high_load_thresh

    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
        """
        Pick MCS and repetitions from SINR, then CG period, PRBs and DRX cycle from load.

        Args:
            observation: raw observation of NRPuschCgDrxEnv
            deterministic: part of the Stable-Baselines3 interface; rule-based policies ignore
                it
        """
        obs = np.asarray(observation, dtype=np.float32)
        # Read the needed features; defaults cover shorter observation vectors.
        buf_norm = float(obs[0]) if obs.size > 0 else 0.0
        hol_norm = float(obs[1]) if obs.size > 1 else 0.0
        arr_norm = float(obs[2]) if obs.size > 2 else 0.0
        sinr_norm = float(obs[4]) if obs.size > 4 else 0.5
        cg_idle_ratio = float(obs[6]) if obs.size > 6 else 0.0

        # 1. Link Adaptation: map normalized SINR [-5, 30] dB to safe MCS & repetitions
        sinr_db = -5.0 + sinr_norm * 35.0
        # Poor links: low MCS and repetitions. Good links: high MCS, sent once.
        if sinr_db < 2.0:
            mcs, reps = 4, 4
        elif sinr_db < 8.0:
            mcs, reps = 10, 2
        elif sinr_db < 15.0:
            mcs, reps = 16, 1
        elif sinr_db < 22.0:
            mcs, reps = 22, 1
        else:
            mcs, reps = 27, 1

        # 2. CG Periodicity & DRX Cycle Selection
        # Either a filled queue or many recent arrivals counts as load.
        load_score = max(buf_norm, arr_norm)
        if load_score < 0.03 and cg_idle_ratio > self.idle_suspend_thresh and hol_norm < 0.2:
            # Deep lull: suspend CG (fall back to DG) and maximize sleep
            period, prbs, drx_cycle = 0, 0, 64
        elif load_score >= self.high_load_thresh or hol_norm > 0.5:
            # Heavy burst or urgent latency: short CG period, wide PRBs, short DRX
            period = 2 if hol_norm > 0.6 else 4
            prbs = 64 if buf_norm > 0.6 else 32
            drx_cycle = 8
        else:
            # Moderate periodic traffic: balanced CG + aligned DRX
            period = 8
            prbs = 16 if buf_norm > 0.15 else 8
            drx_cycle = 16

        return self._action(period, prbs, mcs, reps, drx_cycle, True, True), None


def get_all_baselines(scheduler: Optional[SchedulerConfig] = None) -> List[BaseSchedulerPolicy]:
    """
    Instantiate the standard suite of non-AI benchmark policies.

    Args:
        scheduler: codebooks used to encode the actions; None = the defaults
    """
    # From no CG to static CG, CG with sleep, and adaptive control
    return [
        DynamicGrantOnlyPolicy(drx_cycle_slots=16, scheduler=scheduler),
        StaticCGPolicy(cg_period_slots=4, cg_prbs=32, cg_mcs=16, cg_reps=1, scheduler=scheduler),
        StaticCGWithDRXPolicy(
            cg_period_slots=8,
            cg_prbs=32,
            cg_mcs=16,
            cg_reps=1,
            drx_cycle_slots=16,
            scheduler=scheduler,
        ),
        HeuristicTrafficAwarePolicy(scheduler=scheduler),
    ]
