#!/usr/bin/env python3

"""
Shared-Carrier Multi-UE Gymnasium Environment for Joint CG & DTX/DRX Scheduling.

Several UEs with heterogeneous traffic (XR, IIoT, bursty MMPP) and channel
quality share one carrier. The agent configures a Configured Grant and C-DRX
profile per UE plus separate cell-level Cell DTX and Cell DRX periods. Overlapping CG
reservations beyond the carrier bandwidth are resolved by QoS priority and
counted as PRB collisions.

Author: Rajib Dash
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.env.mac_scheduler import SchedulerConfig
from src.env.nr_pusch_env import CellSimulator, WindowResult, sinr_to_obs
from src.env.phy_channel import MAX_MCS_INDEX, ChannelConfig, PowerModelConfig, select_mcs

# Sizes of the two observation blocks; the class docstring lists every feature.
PER_UE_OBS_DIM = 14
# Features that describe the whole cell
CELL_OBS_DIM = 7
# Smaller steps than the single-UE codebook, because six UEs share the carrier.
MULTI_UE_CG_PRB_CHOICES = (0, 4, 8, 16, 24, 36, 48)
# Adds 10 slots (5 ms), the cycle of the IIoT traffic, to the single-UE periods.
MULTI_UE_CG_PERIOD_CHOICES = (0, 2, 4, 8, 10, 16, 32)

# Moving a running CG costs a DCI, so the average wait must shrink by at least this much.
CG_REALIGN_MIN_GAIN_SLOTS = 1.5


def default_multi_ue_scheduler() -> SchedulerConfig:
    """Codebooks (PRB index 0 allocates nothing) and procedures of the multi-UE cell."""
    return SchedulerConfig(
        cg_period_choices=MULTI_UE_CG_PERIOD_CHOICES,
        cg_prb_choices=MULTI_UE_CG_PRB_CHOICES,
        cg_retx_by_dg=True,
        cg_sr_delay_slots=4,
        cg_align_to_arrivals=True,
        cell_dtx_backlog_hold=True,
    )


@dataclass
class UEProfileConfig:
    """Traffic, QoS priority and channel quality of one UE."""

    ue_id: int = 0                         # Index of the UE, used as a label
    traffic_type: str = "xr"               # "xr", "iiot" or "mmpp"
    priority_weight: float = 1.0           # Weight in the reward and in scheduling
    mean_sinr_db: float = 14.0             # Average link quality
    # Changes to the defaults of the traffic model
    traffic_params: Dict[str, Any] = field(default_factory=dict)


def default_ue_fleet() -> List[UEProfileConfig]:
    """Heterogeneous default fleet: 2 XR, 2 IIoT and 2 bursty MMPP UEs."""
    # (traffic type, priority weight, mean SINR in dB): each pair has a good and a poor link.
    specs = [
        ("xr", 1.5, 16.0),
        ("xr", 1.5, 12.0),
        ("iiot", 2.0, 14.0),
        ("iiot", 2.0, 10.0),
        ("mmpp", 0.8, 15.0),
        ("mmpp", 0.8, 9.0),
    ]
    return [
        UEProfileConfig(ue_id=i, traffic_type=t, priority_weight=w, mean_sinr_db=s)
        for i, (t, w, s) in enumerate(specs)
    ]


@dataclass
class MultiUERewardWeights:
    """Cell-level multi-objective reward weights."""

    w_throughput: float = 1.0              # Benefit: delivered bytes
    w_delay: float = 0.8                   # Packet delay relative to the delay budget
    w_violation: float = 3.0               # Share of late or dropped packets
    w_ue_energy: float = 0.35              # Energy of the UEs
    w_gnb_energy: float = 0.25             # Energy of the gNB
    # CG waste is charged mainly per PRB: a high cost per idle occasion makes PPO give up
    # CG before it finds good settings, a low cost per PRB leads to oversized grants.
    w_cg_idle: float = 0.3                 # Empty CG occasions
    w_prb_waste: float = 1.5               # Reserved CG PRBs without payload
    w_prb_collision: float = 1.5           # CG PRBs that did not fit on the carrier
    w_signaling: float = 0.1               # DCIs on the PDCCH


@dataclass
class MultiUEEnvConfig:
    """Configuration of the shared-carrier multi-UE environment."""

    episode_slots: int = 2000              # 1 s at 0.5 ms per slot
    decision_interval_slots: int = 20      # One decision every 10 ms
    total_carrier_prbs: int = 106          # 40 MHz carrier
    # Cell sleep patterns in slots: period 0 = always on, otherwise awake for on_ratio of it.
    cell_dtx_period_choices: Tuple[int, ...] = (0, 8, 16, 32)
    cell_dtx_on_ratio: float = 0.25        # Active share of the Cell DTX cycle
    cell_drx_period_choices: Tuple[int, ...] = (0, 8, 16, 32)  # Same for the gNB receiver
    cell_drx_on_ratio: float = 0.25        # Active share of the Cell DRX cycle
    ue_profiles: List[UEProfileConfig] = field(default_factory=default_ue_fleet)  # One entry per UE
    # Codebooks, timers and procedures
    scheduler: SchedulerConfig = field(default_factory=default_multi_ue_scheduler)
    power: PowerModelConfig = field(default_factory=PowerModelConfig)  # Power model of UE and gNB
    # Objective of the agent
    reward_weights: MultiUERewardWeights = field(default_factory=MultiUERewardWeights)
    channel: ChannelConfig = field(default_factory=ChannelConfig)  # mean SINR set per UE
    seed: Optional[int] = None             # Seed of the first episode; None = random

    # Scales that map raw byte counts to about [0, 1] in observations and rewards.
    buffer_norm_bytes: float = 16000.0
    arrival_window_slots: int = 100        # Arrival history: 50 ms
    throughput_norm_bytes: float = 4000.0  # Bytes per window mapped to 1.0
    forecast_bytes_norm: float = 8000.0    # Forecast bytes mapped to 1.0


class MultiUENRPuschEnv(gym.Env):
    """
    Multi-UE environment on a shared carrier.

    Action Space (MultiDiscrete): for each of the K UEs, five indices into the
    `SchedulerConfig` codebooks, followed by two cell-level indices:
      per UE: [cg_period_idx, cg_prb_idx, cg_rep_idx, mcs_offset_idx, drx_profile_idx]
      cell  : [cell_dtx_period_idx, cell_drx_period_idx] into `cell_dtx_period_choices`
              and `cell_drx_period_choices` (0 = always on)
    A CG period or PRB choice of 0 deactivates CG for that UE. The MCS is the
    link-adapted MCS for the UE's average SINR plus the selected offset.

    Observation: K x 14 per-UE features followed by 7 cell features, all in [0, 1].
      per UE: 0 buffer, 1 head-of-line delay / PDB, 2 arrival-rate EMA, 3 SINR,
              4 HARQ NACK-rate EMA, 5 pending HARQ retransmissions, 6 DRX active
              ratio, 7 CG idle ratio, 8 PRB waste ratio, 9 DG fallback ratio,
              10 priority weight, 11-13 arrival forecast (next slot probability,
              next-window probability, expected next-window bytes)
      cell  : PRB load, PRB collision ratio, gNB transmitter active ratio,
              mean buffer, max head-of-line delay, CG-reserved PRB fraction, gNB
              receiver active ratio
    """

    metadata = {"render_modes": []}

    def __init__(self, config: Optional[MultiUEEnvConfig] = None) -> None:
        """
        Build the cell simulator, one traffic source and channel per UE, and the spaces.

        Args:
            config: environment settings; None = the defaults
        """
        super().__init__()
        self.cfg = config or MultiUEEnvConfig()
        if not self.cfg.ue_profiles:
            raise ValueError("MultiUEEnvConfig.ue_profiles must contain at least one UE")
        self.num_ues = len(self.cfg.ue_profiles)
        self.per_ue_obs_dim = PER_UE_OBS_DIM
        self.cell_obs_dim = CELL_OBS_DIM
        self._initial_seed = self.cfg.seed

        # The carrier size and cell patterns are set at environment level; copy them into the
        # scheduler configuration so that the MAC and the action decoder agree.
        self.sched = replace(
            self.cfg.scheduler,
            total_prbs=self.cfg.total_carrier_prbs,
            cell_dtx_period_choices=tuple(self.cfg.cell_dtx_period_choices),
            cell_dtx_on_ratio=self.cfg.cell_dtx_on_ratio,
            cell_drx_period_choices=tuple(self.cfg.cell_drx_period_choices),
            cell_drx_on_ratio=self.cfg.cell_drx_on_ratio,
        )
        weights = [p.priority_weight for p in self.cfg.ue_profiles]
        self._max_priority = max(weights)
        # Shares sum to 1, so the QoS reward terms do not grow with the number of UEs.
        self._weight_share = np.asarray(weights, dtype=np.float64) / float(np.sum(weights))

        # All UEs run in one simulator and compete for the same PRBs.
        self.sim = CellSimulator(
            scheduler=self.sched,
            power=self.cfg.power,
            traffic_specs=[(p.traffic_type, dict(p.traffic_params)) for p in self.cfg.ue_profiles],
            channel_configs=[
                # Same fading model for every UE, but an individual link quality.
                replace(self.cfg.channel, mean_sinr_db=p.mean_sinr_db)
                for p in self.cfg.ue_profiles
            ],
            priority_weights=weights,
            arrival_window_slots=self.cfg.arrival_window_slots,
        )
        # Shortcuts to objects that observations and KPIs read often.
        self.mac = self.sim.mac
        self.tracker = self.sim.tracker

        # Number of options of each per-UE action, in the order decode_action() expects.
        per_ue_nvec = [
            len(self.sched.cg_period_choices),
            len(self.sched.cg_prb_choices),
            len(self.sched.cg_rep_choices),
            len(self.sched.mcs_offset_choices),
            len(self.sched.drx_profile_choices),
        ]
        self.action_space = spaces.MultiDiscrete(
            per_ue_nvec * self.num_ues
            + [len(self.sched.cell_dtx_period_choices), len(self.sched.cell_drx_period_choices)]
        )
        obs_dim = self.num_ues * PER_UE_OBS_DIM + CELL_OBS_DIM
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        # Statistics of the previous decision window; None until the first step.
        self._last_window: Optional[WindowResult] = None

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Start a new episode; the configured seed applies to the first reset only.

        Args:
            seed: random seed; None = not reproducible
            options: unused; part of the Gymnasium interface
        """
        # Use the configured seed once. Later resets continue the random stream, so training
        # episodes differ from each other.
        if seed is None and self._initial_seed is not None:
            seed = self._initial_seed
        self._initial_seed = None
        super().reset(seed=seed)
        # Derive the simulator seed from the environment generator for full reproducibility.
        self.sim.reset(seed=int(self.np_random.integers(0, 2**31 - 1)))
        self._last_window = None
        return self._get_obs(), {}

    def decode_action(self, action: np.ndarray) -> Dict[str, Any]:
        """Map a flat MultiDiscrete action to per-UE and cell-level parameters."""
        act = np.asarray(action, dtype=np.int64).reshape(-1)
        sched = self.sched
        per_ue = []
        for k in range(self.num_ues):
            # Five consecutive indices per UE: period, PRBs, repetitions, MCS offset, DRX
            # profile.
            p, b, r, m, d = act[5 * k : 5 * k + 5]
            on_slots, cycle_slots = sched.drx_profile_choices[d]
            per_ue.append(
                {
                    "cg_period_slots": int(sched.cg_period_choices[p]),
                    "cg_prbs": int(sched.cg_prb_choices[b]),
                    "cg_repetitions": int(sched.cg_rep_choices[r]),
                    "mcs_offset": int(sched.mcs_offset_choices[m]),
                    "drx_on_slots": int(on_slots),
                    "drx_cycle_slots": int(cycle_slots),
                }
            )
        return {
            "per_ue": per_ue,
            # The last two entries of the action belong to the cell, not to a UE.
            "cell_dtx_period_slots": int(sched.cell_dtx_period_choices[act[-2]]),
            "cell_drx_period_slots": int(sched.cell_drx_period_choices[act[-1]]),
        }

    def _link_adapted_mcs(self, ue_id: int, num_prbs: int, repetitions: int, offset: int) -> int:
        """
        MCS for the average SINR at this allocation width, shifted by the chosen offset.

        Args:
            ue_id: index of the UE
            num_prbs: number of allocated PRBs
            repetitions: PUSCH repetitions per occasion
            offset: MCS steps added to the link-adapted value
        """
        channel_cfg = self.sim.channels[ue_id].cfg
        sinr = self.sim.telemetry[ue_id].sinr_avg_db
        # A wide allocation spreads the limited UE power over more PRBs, lowering the SINR.
        if num_prbs > channel_cfg.power_limited_prbs:
            sinr -= 10.0 * np.log10(num_prbs / channel_cfg.power_limited_prbs)
        mcs = select_mcs(sinr, self.sched.dg_target_bler, repetitions) + offset
        return int(np.clip(mcs, 0, MAX_MCS_INDEX))

    def _aligned_offset(self, ue_id: int, period: int) -> Optional[int]:
        """
        CG offset with the shortest average wait for the recent arrivals of a UE.

        Returns None if the current offset is good enough or too little is known.

        Args:
            ue_id: index of the UE
            period: CG period in slots
        """
        arrivals = self.sim.telemetry[ue_id].arrival_slots(self.sim.slot)
        if len(arrivals) < 2:
            return None
        # waits[o]: mean number of slots from an arrival to the next occasion at offset o
        waits = ((np.arange(period)[:, None] - arrivals[None, :]) % period).mean(axis=1)
        best = int(np.argmin(waits))
        cg = self.mac.ues[ue_id].cg
        running = cg.active and cg.periodicity_slots == period
        if running and waits[cg.slot_offset] - waits[best] < CG_REALIGN_MIN_GAIN_SLOTS:
            return None
        return best

    def _apply_action(self, action: np.ndarray) -> None:
        """
        Configure CG and C-DRX of every UE and the Cell DTX and Cell DRX patterns.

        Args:
            action: one index per action dimension
        """
        params = self.decode_action(action)
        for k, ue_params in enumerate(params["per_ue"]):
            # CG needs both a period and PRBs; index 0 of either codebook switches it off.
            if ue_params["cg_period_slots"] > 0 and ue_params["cg_prbs"] > 0:
                mac_action: Dict[str, Any] = {
                    "cg_active": True,
                    "periodicity_slots": ue_params["cg_period_slots"],
                    "num_prbs": ue_params["cg_prbs"],
                    "repetitions": ue_params["cg_repetitions"],
                    "mcs_index": self._link_adapted_mcs(
                        k, ue_params["cg_prbs"], ue_params["cg_repetitions"], ue_params["mcs_offset"]
                    ),
                }
                if self.sched.cg_align_to_arrivals:
                    offset = self._aligned_offset(k, ue_params["cg_period_slots"])
                    if offset is not None:
                        mac_action["slot_offset"] = offset
            else:
                mac_action = {"cg_active": False}
            # DRX is configured with or without CG; a cycle of 0 keeps the UE awake.
            mac_action["drx_cycle_slots"] = ue_params["drx_cycle_slots"]
            if ue_params["drx_cycle_slots"] > 0:
                mac_action["on_duration_slots"] = ue_params["drx_on_slots"]
            self.mac.apply_ai_action(k, mac_action)
        # Cell-wide patterns: the awake part of a period is period x on_ratio.
        dtx_period = params["cell_dtx_period_slots"]
        drx_period = params["cell_drx_period_slots"]
        self.mac.configure_cell(
            dtx=self.sched.cell_pattern(
                dtx_period, round(dtx_period * self.sched.cell_dtx_on_ratio)
            ),
            drx=self.sched.cell_pattern(
                drx_period, round(drx_period * self.sched.cell_drx_on_ratio)
            ),
        )

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Apply one action and simulate one decision window."""
        self._apply_action(np.asarray(action, dtype=np.int64).reshape(-1))
        window = self.sim.run_window(self.cfg.decision_interval_slots)
        self._last_window = window
        ue_rewards, terms = self._compute_reward(window)
        reward = float(ue_rewards.sum())

        # Scheduling has no natural end, so an episode is truncated, never terminated.
        terminated = False
        truncated = self.sim.slot >= self.cfg.episode_slots
        info: Dict[str, Any] = {"reward_terms": terms, "ue_rewards": ue_rewards}
        if truncated:
            info["episode_summary"] = self.episode_summary()
        return self._get_obs(), reward, terminated, truncated, info

    def episode_summary(self) -> Dict[str, Any]:
        """Cell-level KPIs plus a per-UE breakdown."""
        summary: Dict[str, Any] = dict(self.tracker.summary())
        per_ue = []
        # Label the KPIs of each UE with its traffic class and priority.
        for profile, tracker in zip(self.cfg.ue_profiles, self.sim.ue_trackers):
            entry: Dict[str, Any] = {
                "ue_id": profile.ue_id,
                "traffic_type": profile.traffic_type,
                "priority_weight": profile.priority_weight,
            }
            entry.update(tracker.summary())
            per_ue.append(entry)
        summary["per_ue"] = per_ue
        return summary

    def _compute_reward(self, window: WindowResult) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Return the reward share of every UE and the cell-wide reward terms.

        The shares add up to the reward of the cell. QoS terms are weighted by UE
        priority; energy, waste and signaling count for the UE that caused them.

        Args:
            window: aggregated results of the simulated decision window
        """
        cfg = self.cfg
        w = cfg.reward_weights
        slots = float(window.slots)
        slot_ms = self.sched.slot_duration_ms
        cell = window.cell
        # Largest possible values per window: they scale the costs to 0..1 per cell.
        ue_slots = slots * self.num_ues
        max_ue_energy = ue_slots * cfg.power.ue_max_slot_energy_mj(slot_ms)
        max_gnb_energy = slots * cfg.power.gnb_max_slot_energy_mj(self.sched.total_prbs, slot_ms)
        prb_slots = slots * self.sched.total_prbs

        shares = []
        for k, rec in enumerate(window.per_ue):
            weight = self._weight_share[k]
            delays = rec["completed_packet_delays_slots"]
            mean_delay = float(np.mean(delays)) if delays else 0.0
            # The head-of-line delay exposes a stalled queue even if nothing was delivered.
            hol = float(self.mac.ues[k].head_of_line_delay_slots)
            finished = rec["completed_packets"] + rec["dropped_packets"]
            missed = rec["dropped_packets"] + rec["late_packets"]
            wasted_prbs = (
                rec["cg_prbs_wasted_idle"]
                + rec["cg_prbs_wasted_partial"]
                + rec["cg_prbs_wasted_rep"]
            )
            requested = cell["cg_prbs_requested"]
            shares.append(
                {
                    "throughput": weight * rec["delivered_bytes"] / cfg.throughput_norm_bytes,
                    # Capped at 2 delay budgets so that one stuck UE cannot dominate.
                    "delay": weight * min(2.0, max(mean_delay, hol) / self.sim.pdb_slots(k)),
                    "violation": weight * missed / finished if finished > 0 else 0.0,
                    "ue_energy": rec["ue_energy_mj"] / max_ue_energy,
                    # The gNB serves all UEs, so its energy is divided equally.
                    "gnb_energy": cell["gnb_energy_mj"] / max_gnb_energy / self.num_ues,
                    "cg_idle": rec["cg_occasions_idle"] / ue_slots,
                    "prb_waste": wasted_prbs / prb_slots,
                    "prb_collision": rec["cg_prbs_collided"] / requested if requested > 0 else 0.0,
                    "signaling": rec["pdcch_dci_count"] / ue_slots,
                }
            )

        # Throughput is rewarded; every other term is a cost.
        ue_rewards = [
            w.w_throughput * s["throughput"]
            - w.w_delay * s["delay"]
            - w.w_violation * s["violation"]
            - w.w_ue_energy * s["ue_energy"]
            - w.w_gnb_energy * s["gnb_energy"]
            - w.w_cg_idle * s["cg_idle"]
            - w.w_prb_waste * s["prb_waste"]
            - w.w_prb_collision * s["prb_collision"]
            - w.w_signaling * s["signaling"]
            for s in shares
        ]
        terms = {key: float(sum(s[key] for s in shares)) for key in shares[0]}
        return np.asarray(ue_rewards, dtype=np.float64), terms

    def _get_obs(self) -> np.ndarray:
        """Assemble the per-UE features followed by the cell features."""
        cfg = self.cfg
        window = self._last_window
        horizon = cfg.decision_interval_slots
        features: List[float] = []
        buffers: List[float] = []
        hols: List[float] = []

        # 1. Per-UE features
        for k in range(self.num_ues):
            ue = self.mac.ues[k]
            tel = self.sim.telemetry[k]
            drx_active = cg_idle = prb_waste = dg_fallback = 0.0
            # Ratios of the last window stay 0 when their denominator is 0 or no window exists
            # yet.
            if window is not None:
                rec = window.per_ue[k]
                drx_active = rec["ue_awake_slots"] / window.slots
                if rec["cg_occasions_total"] > 0:
                    cg_idle = rec["cg_occasions_idle"] / rec["cg_occasions_total"]
                if rec["cg_prbs_allocated"] > 0:
                    prb_waste = 1.0 - rec["cg_prbs_utilized"] / rec["cg_prbs_allocated"]
                if rec["payload_bytes_transmitted"] > 0:
                    dg_fallback = rec["dg_payload_bytes"] / rec["payload_bytes_transmitted"]
            # Arrival forecast estimated from the recent arrival history.
            p_next, p_horizon, exp_bytes = tel.heuristic_forecast(horizon)
            buffer_norm = ue.buffer_bytes / cfg.buffer_norm_bytes
            hol_norm = ue.head_of_line_delay_slots / self.sim.pdb_slots(k)
            buffers.append(buffer_norm)
            hols.append(hol_norm)
            features.extend(
                [
                    buffer_norm,
                    hol_norm,
                    tel.arrival_ema / cfg.throughput_norm_bytes,
                    sinr_to_obs(tel.sinr_avg_db),
                    tel.nack_rate,
                    ue.harq_retx_count / max(1, self.sched.max_harq_retx),
                    drx_active,
                    cg_idle,
                    prb_waste,
                    dg_fallback,
                    ue.priority_weight / self._max_priority,
                    p_next,
                    p_horizon,
                    exp_bytes / cfg.forecast_bytes_norm,
                ]
            )

        # 2. Cell features
        prb_load = collision = tx_active = rx_active = cg_reserved = 0.0
        if window is not None:
            cell = window.cell
            # PRB-slots the carrier offered during the window.
            capacity = window.slots * self.sched.total_prbs
            prb_load = (cell["cg_prbs_allocated"] + cell["dg_prbs_allocated"]) / capacity
            cg_reserved = cell["cg_prbs_allocated"] / capacity
            if cell["cg_prbs_requested"] > 0:
                collision = cell["cg_prbs_collided"] / cell["cg_prbs_requested"]
            tx_active = window.cell_tx_active_slots / window.slots
            rx_active = window.cell_rx_active_slots / window.slots
        features.extend(
            [
                prb_load,
                collision,
                tx_active,
                float(np.mean(buffers)),
                max(hols),
                cg_reserved,
                rx_active,
            ]
        )
        # Overloaded queues can exceed their scale; clip to the declared observation space.
        return np.clip(np.asarray(features, dtype=np.float32), 0.0, 1.0)
