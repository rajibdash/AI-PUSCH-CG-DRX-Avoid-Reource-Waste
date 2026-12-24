#!/usr/bin/env python3

"""
Rule-based reference policies for the shared-carrier multi-UE environment.

Author: Rajib Dash
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np

from src.env.multi_ue_env import MultiUENRPuschEnv


class BaseMultiUEPolicy:
    """Base interface compatible with Stable-Baselines3 .predict()."""

    name: str = "BaseMultiUE"              # Name in result tables and figures

    def __init__(self, env: MultiUENRPuschEnv):
        """Read the fleet size and codebooks from `env`."""
        self.env = env
        self.cfg = env.cfg
        self.num_ues = env.num_ues
        self.per_ue_dim = env.per_ue_obs_dim

    def reset(self) -> None:
        """Clear per-episode state; the reference policies have none."""
        pass

    def _split_obs(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Split flat observation into (per_ue_matrix [K, 14], cell_vec [7])."""
        k = self.num_ues
        d = self.per_ue_dim
        # The per-UE features come first, UE by UE, followed by the cell features.
        ue_obs = obs[: k * d].reshape(k, d)
        cell_obs = obs[k * d :]
        return ue_obs, cell_obs

    def _encode_actions(
        self,
        per_ue_tuples: List[Tuple[int, int, int, int, int]],
        cell_dtx_idx: int,
        cell_drx_idx: int,
    ) -> np.ndarray:
        """
        Flatten K per-UE 5-tuples plus both cell indices into a MultiDiscrete array.

        Args:
            per_ue_tuples: (period, PRB, repetition, MCS offset, DRX) indices of each UE
            cell_dtx_idx: index of the Cell DTX period
            cell_drx_idx: index of the Cell DRX period
        """
        flat: List[int] = []
        for tup in per_ue_tuples:
            flat.extend(tup)
        flat.extend((int(cell_dtx_idx), int(cell_drx_idx)))
        return np.asarray(flat, dtype=np.int64)

    def predict(
        self,
        obs: np.ndarray,
        state: Optional[Any] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = True,
    ) -> Tuple[np.ndarray, None]:
        """
        Return (action, state) like a Stable-Baselines3 model.

        Args:
            obs: raw observation of the environment
            state: unused; part of the Stable-Baselines3 interface
            episode_start: unused; part of the Stable-Baselines3 interface
            deterministic: part of the Stable-Baselines3 interface; rule-based policies ignore
                it
        """
        raise NotImplementedError


class PriorityDGOnlyMultiUEPolicy(BaseMultiUEPolicy):
    """
    Baseline 1: Pure Dynamic Grant (CG disabled for all UEs) + always-on cell.
    Relies exclusively on SR -> DG scheduling resolved by QoS priority.
    """

    name = "PriorityDGOnly"

    def predict(
        self,
        obs: np.ndarray,
        state: Optional[Any] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = True,
    ) -> Tuple[np.ndarray, None]:
        """
        Return the fixed CG-disabled action.

        Args:
            obs: raw observation of the environment
            state: unused; part of the Stable-Baselines3 interface
            episode_start: unused; part of the Stable-Baselines3 interface
            deterministic: part of the Stable-Baselines3 interface; rule-based policies ignore
                it
        """
        # Period 0 and PRB 0 disable CG; index 2 is an MCS offset of 0; DRX profile 0 is always
        # on.
        actions = [(0, 0, 0, 2, 0) for _ in range(self.num_ues)]
        return self._encode_actions(actions, cell_dtx_idx=0, cell_drx_idx=0), None


class StaticMultiUECGPolicy(BaseMultiUEPolicy):
    """
    Baseline 2: Fixed semi-persistent Configured Grant per UE without C-DRX
    or Cell-DTX sleep. PRB slices are partitioned statically across UEs to
    avoid overlap on the 106-PRB carrier.
    """

    name = "StaticMultiUECG"

    def __init__(self, env: MultiUENRPuschEnv):
        """
        Give every UE the largest PRB choice within an equal share of the carrier.

        Args:
            env: environment that the policy will control
        """
        super().__init__(env)
        # Choose a non-colliding PRB bin per UE from cg_prb_choices
        prb_choices = self.cfg.scheduler.cg_prb_choices
        fair_share = max(4, self.cfg.total_carrier_prbs // max(1, self.num_ues))
        # Pick largest choice <= fair_share (excluding 0)
        valid = [i for i, p in enumerate(prb_choices) if 0 < p <= fair_share]
        self.prb_idx = valid[-1] if valid else 1
        # Index 2 is a 4-slot (2 ms) period in the default codebook.
        self.period_idx = min(2, len(self.cfg.scheduler.cg_period_choices) - 1)

    def predict(
        self,
        obs: np.ndarray,
        state: Optional[Any] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = True,
    ) -> Tuple[np.ndarray, None]:
        """
        Return the fixed always-on CG action.

        Args:
            obs: raw observation of the environment
            state: unused; part of the Stable-Baselines3 interface
            episode_start: unused; part of the Stable-Baselines3 interface
            deterministic: part of the Stable-Baselines3 interface; rule-based policies ignore
                it
        """
        # (period_idx, prb_idx, rep=1 [idx 0], mcs_offset=0 [idx 2], drx=0 [always-on])
        actions = [
            (self.period_idx, self.prb_idx, 0, 2, 0) for _ in range(self.num_ues)
        ]
        return self._encode_actions(actions, cell_dtx_idx=0, cell_drx_idx=0), None


class StaticMultiUECGWithDRXPolicy(StaticMultiUECGPolicy):
    """
    Baseline 3: Static partitioned CG paired with moderate UE C-DRX and
    periodic Cell DTX and Cell DRX cycles.
    """

    name = "StaticMultiUECG+DRX"

    def __init__(self, env: MultiUENRPuschEnv):
        """
        Select the moderate DRX profile and the shortest cell periods.

        Args:
            env: environment that the policy will control
        """
        super().__init__(env)
        # min() keeps the indices valid if a codebook was configured shorter.
        self.drx_idx = min(2, len(self.cfg.scheduler.drx_profile_choices) - 1)
        self.cell_dtx_idx = min(1, len(self.cfg.cell_dtx_period_choices) - 1)
        self.cell_drx_idx = min(1, len(self.cfg.cell_drx_period_choices) - 1)

    def predict(
        self,
        obs: np.ndarray,
        state: Optional[Any] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = True,
    ) -> Tuple[np.ndarray, None]:
        """
        Return the fixed CG + DRX action.

        Args:
            obs: raw observation of the environment
            state: unused; part of the Stable-Baselines3 interface
            episode_start: unused; part of the Stable-Baselines3 interface
            deterministic: part of the Stable-Baselines3 interface; rule-based policies ignore
                it
        """
        # Same grant for every UE as in the parent class, plus the DRX profile
        actions = [
            (self.period_idx, self.prb_idx, 0, 2, self.drx_idx)
            for _ in range(self.num_ues)
        ]
        return self._encode_actions(actions, self.cell_dtx_idx, self.cell_drx_idx), None


class TrafficAwareMultiUEPolicy(BaseMultiUEPolicy):
    """
    Baseline 4: Queue- and channel-aware multi-UE heuristic.
    Dynamically sizes CG PRB allocations proportional to UE buffer demand and
    QoS weight within the 106-PRB carrier budget, enables deep C-DRX when
    queues are empty, and gates Cell DTX and Cell DRX when all UEs are idle.
    """

    name = "TrafficAwareMultiUE"

    def predict(
        self,
        obs: np.ndarray,
        state: Optional[Any] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = True,
    ) -> Tuple[np.ndarray, None]:
        """
        Allocate CG PRBs in order of urgency until the carrier budget is used up.

        Args:
            obs: raw observation of the environment
            state: unused; part of the Stable-Baselines3 interface
            episode_start: unused; part of the Stable-Baselines3 interface
            deterministic: part of the Stable-Baselines3 interface; rule-based policies ignore
                it
        """
        ue_obs, _ = self._split_obs(obs)
        prb_choices = self.cfg.scheduler.cg_prb_choices
        period_choices = self.cfg.scheduler.cg_period_choices

        # Per-UE observation layout (from MultiUENRPuschEnv._get_obs):
        # 0: norm_buffer, 1: norm_hol_delay, 2: arr_rate_ema, 3: norm_sinr,
        # 4: bler_ema, 5: active_harq, 6: drx_active, 7: cg_idle_ratio,
        # 8: prb_waste_ratio, 9: dg_fallback_ratio, 10: priority_weight
        remaining_prb_budget = self.cfg.total_carrier_prbs

        # Sort UEs by urgency = priority * (buffer + arrival_ema)
        urgencies = []
        for k in range(self.num_ues):
            buf = float(ue_obs[k, 0])
            arr = float(ue_obs[k, 2])
            prio = float(ue_obs[k, 10])
            # The small constant orders idle UEs by priority.
            urgencies.append((prio * (buf + 0.5 * arr + 1e-4), k))
        urgencies.sort(reverse=True)

        chosen_actions: List[Optional[Tuple[int, int, int, int, int]]] = [
            None
        ] * self.num_ues
        any_backlog = False

        # Serve the most urgent UE first, while the PRB budget lasts.
        for _, k in urgencies:
            buf = float(ue_obs[k, 0])
            hol = float(ue_obs[k, 1])
            arr = float(ue_obs[k, 2])
            sinr_norm = float(ue_obs[k, 3])
            bler = float(ue_obs[k, 4])

            has_demand = (buf > 0.01) or (arr > 0.02)
            if has_demand:
                any_backlog = True

            # 1. Periodicity & PRB allocation within remaining carrier budget
            if not has_demand or remaining_prb_budget < prb_choices[1]:
                period_idx = 0  # Disable CG to prevent idle occasion waste
                prb_idx = 0
                drx_idx = len(self.cfg.scheduler.drx_profile_choices) - 1
            else:
                # Short period if the delay or the queue is critical, otherwise the next longer
                # one
                period_idx = 1 if (hol > 0.5 or buf > 0.25) else min(2, len(period_choices) - 1)
                desired_prbs = int(np.clip(np.ceil((buf + arr) * 48.0), 4, 48))
                capped_prbs = min(desired_prbs, remaining_prb_budget)
                # Map to largest valid discrete PRB index <= capped_prbs
                valid_indices = [
                    i for i, p in enumerate(prb_choices) if 0 < p <= capped_prbs
                ]
                prb_idx = valid_indices[-1] if valid_indices else 0
                if prb_idx > 0:
                    remaining_prb_budget -= prb_choices[prb_idx]
                else:
                    period_idx = 0
                # Keep the UE awake when its delay budget is nearly used up.
                drx_idx = 0 if hol > 0.6 else 1

            # 2. Repetitions & MCS offset based on channel quality
            rep_idx = 1 if (sinr_norm < 0.35 and has_demand) else 0
            # Correct the link adaptation if too many or hardly any blocks fail.
            if bler > 0.12:
                mcs_idx = 1  # -2 MCS step
            elif sinr_norm > 0.75 and bler < 0.03:
                mcs_idx = 3  # +2 MCS step
            else:
                mcs_idx = 2  # 0 offset

            chosen_actions[k] = (period_idx, prb_idx, rep_idx, mcs_idx, drx_idx)

        # Let the cell sleep in both directions when no UE has active backlog
        cell_dtx_idx = cell_drx_idx = 0
        if not any_backlog:
            cell_dtx_idx = min(2, len(self.cfg.cell_dtx_period_choices) - 1)
            cell_drx_idx = min(2, len(self.cfg.cell_drx_period_choices) - 1)
        final_actions = [a for a in chosen_actions if a is not None]
        return self._encode_actions(final_actions, cell_dtx_idx, cell_drx_idx), None


def get_multi_ue_baselines(env: MultiUENRPuschEnv) -> List[BaseMultiUEPolicy]:
    """The four multi-UE reference policies, sized for `env`."""
    return [
        PriorityDGOnlyMultiUEPolicy(env),
        StaticMultiUECGPolicy(env),
        StaticMultiUECGWithDRXPolicy(env),
        TrafficAwareMultiUEPolicy(env),
    ]
