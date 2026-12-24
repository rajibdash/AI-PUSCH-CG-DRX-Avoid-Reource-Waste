#!/usr/bin/env python3

"""
Gymnasium Environment for 5G-Advanced / 6G AI-Assisted PUSCH Optimization
via Joint Configured Grant (CG) & DTX/DRX Scheduling.

Integrates:
  1. Realistic Uplink Traffic Models (XR, IIoT, Bursty MMPP)
  2. Time-Correlated Rayleigh/Rician Fading + 3GPP BLER Link Adaptation
  3. 3GPP NR MAC State Machine (`NRMacScheduler`) with CG Type 1/2, UE C-DRX,
     and Rel-18 gNB Cell-DTX/DRX
  4. Episode Telemetry & Configured Grant Waste Metrics (`EpisodeMetricsTracker`)

The agent acts on the slow control loop: one environment step applies a CG/DRX
configuration and simulates `decision_interval_slots` slots (10 ms by default).

Author: Rajib Dash
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:
    raise ImportError(
        "gymnasium is required for nr_pusch_env.py. Install via `pip install gymnasium`."
    ) from exc

from src.env.mac_scheduler import COUNTER_KEYS, NRMacScheduler, SchedulerConfig
from src.env.phy_channel import ChannelConfig, PowerModelConfig, UplinkChannel
from src.env.traffic_models import BaseTrafficGenerator, build_traffic_generator
from src.utils.metrics import EpisodeMetricsTracker

# SINR range mapped to [0, 1] in observations: -5 dB to -5 + 35 = 30 dB.
SINR_OBS_MIN_DB = -5.0
# Width of that range in dB
SINR_OBS_RANGE_DB = 35.0
# Number of observation features; the class docstring lists them
OBS_DIM = 15


@dataclass
class RewardWeights:
    """Multi-objective reward weights."""

    # Benefit
    w_throughput: float = 1.0              # Delivered bytes
    # Costs: QoS, energy, CG waste and signaling
    w_latency: float = 1.5                 # Packet delay relative to the delay budget
    w_drop: float = 5.0                    # Share of dropped packets
    w_ue_energy: float = 0.8               # Energy of the UE
    w_gnb_energy: float = 0.4              # Energy of the gNB
    w_cg_idle: float = 0.6                 # Empty CG occasions
    w_prb_waste: float = 0.7               # Reserved CG PRBs without payload
    w_signaling: float = 0.15              # DCIs on the PDCCH


@dataclass
class EnvConfig:
    """Top-level configuration for the 5G NR PUSCH CG + DTX/DRX environment."""

    episode_slots: int = 2000              # 2000 slots * 0.5 ms = 1.0 second per episode
    decision_interval_slots: int = 20      # Slow-loop decision period W (10 ms)
    traffic_profile: str = "xr"            # "xr", "iiot", or "mmpp"
    # Changes to the defaults of the traffic model
    traffic_params: Dict[str, Any] = field(default_factory=dict)

    channel: ChannelConfig = field(default_factory=ChannelConfig)  # Uplink fading channel
    # Codebooks, timers and procedures
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    power: PowerModelConfig = field(default_factory=PowerModelConfig)  # Power model of UE and gNB
    reward_weights: RewardWeights = field(default_factory=RewardWeights)  # Objective of the agent

    cell_dtx_control: bool = True          # False keeps the gNB transmitter on (ablation)
    cell_drx_control: bool = True          # False keeps the gNB receiver on (ablation)
    default_cell_cycle_slots: int = 16     # Cell DTX/DRX cycle used when UE DRX is disabled

    # Observation / reward normalization
    buffer_norm_bytes: float = 16000.0     # Queued bytes mapped to 1.0
    arrival_window_slots: int = 100        # 50 ms of arrival history
    arrival_norm_bytes: float = 8000.0     # Bytes per arrival window mapped to 1.0
    throughput_norm_bytes: float = 4000.0  # Delivered bytes per window mapped to 1.0
    forecast_bytes_norm: float = 8000.0    # Forecast bytes mapped to 1.0


class UeTelemetry:
    """Rolling per-UE arrival and channel statistics used to build observations."""

    def __init__(self, arrival_window_slots: int = 100, sinr_ema_alpha: float = 0.1) -> None:
        """Keep `arrival_window_slots` slots of arrivals and smooth SINR with `sinr_ema_alpha`."""
        self.window = max(2, arrival_window_slots)
        self.alpha = sinr_ema_alpha
        # A bounded deque drops the oldest slot automatically.
        self._bytes: Deque[float] = deque(maxlen=self.window)
        self.sinr_db = 0.0
        self.sinr_avg_db = 0.0
        self.nack_rate = 0.0
        self.arrival_ema = 0.0
        self._sinr_initialized = False

    def reset(self) -> None:
        """Clear all statistics at the start of an episode."""
        self._bytes.clear()
        self.sinr_db = 0.0
        self.sinr_avg_db = 0.0
        self.nack_rate = 0.0
        self.arrival_ema = 0.0
        self._sinr_initialized = False

    def record_slot(self, arrived_bytes: float, sinr_db: float) -> None:
        """
        Update the arrival history and SINR average with one slot.

        Args:
            arrived_bytes: bytes that arrived in the slot
            sinr_db: SINR in dB
        """
        self._bytes.append(float(arrived_bytes))
        self.sinr_db = float(sinr_db)
        # Start the average at the first sample instead of ramping up from 0 dB.
        if self._sinr_initialized:
            self.sinr_avg_db += self.alpha * (self.sinr_db - self.sinr_avg_db)
        else:
            self.sinr_avg_db = self.sinr_db
            self._sinr_initialized = True

    def record_window(self, tb_transmissions: float, harq_nacks: float, arrived_bytes: float) -> None:
        """
        Update the NACK-rate and arrival-volume averages with one decision window.

        Args:
            tb_transmissions: transport blocks sent in the window
            harq_nacks: blocks that were not decoded
            arrived_bytes: bytes that arrived in the window
        """
        # Without transmissions there is no new HARQ feedback, so keep the old rate.
        if tb_transmissions > 0:
            self.nack_rate += 0.3 * (harq_nacks / tb_transmissions - self.nack_rate)
        self.arrival_ema += 0.3 * (arrived_bytes - self.arrival_ema)

    @property
    def window_bytes(self) -> float:
        """Bytes that arrived within the history window."""
        return float(sum(self._bytes))

    @property
    def arrival_prob_per_slot(self) -> float:
        """Fraction of recent slots with at least one arrival."""
        if not self._bytes:
            return 0.0
        return float(sum(1 for b in self._bytes if b > 0) / len(self._bytes))

    def arrival_slots(self, next_slot: int) -> np.ndarray:
        """Slots of the recent arrivals; `next_slot` is the slot after the last record."""
        first = next_slot - len(self._bytes)
        return np.array([first + i for i, b in enumerate(self._bytes) if b > 0], dtype=np.int64)

    @property
    def burstiness(self) -> float:
        """Squared coefficient of variation of inter-arrival times, mapped to [0, 1)."""
        idx = [i for i, b in enumerate(self._bytes) if b > 0]
        # A variance needs at least two gaps, i.e. three arrivals.
        if len(idx) < 3:
            return 0.0
        gaps = np.diff(idx).astype(np.float64)
        cv2 = float(np.var(gaps) / max(1e-9, np.mean(gaps) ** 2))
        # Periodic traffic gives 0, a Poisson process about 0.5, bursty traffic approaches 1.
        return cv2 / (1.0 + cv2)

    def heuristic_forecast(self, horizon_slots: int) -> Tuple[float, float, float]:
        """
        History-based stand-in for the neural forecaster: (p_next, p_horizon, bytes).

        Args:
            horizon_slots: length of the forecast in slots
        """
        p_slot = self.arrival_prob_per_slot
        # Probability of at least one arrival, assuming independent slots.
        p_horizon = 1.0 - (1.0 - p_slot) ** horizon_slots
        mean_bytes = self.window_bytes / max(1, len(self._bytes))
        return p_slot, p_horizon, mean_bytes * horizon_slots


def sinr_to_obs(sinr_db: float) -> float:
    """
    Map SINR from [-5, 30] dB to [0, 1].

    Args:
        sinr_db: SINR in dB
    """
    return float(np.clip((sinr_db - SINR_OBS_MIN_DB) / SINR_OBS_RANGE_DB, 0.0, 1.0))


# The gNB energy exists only per cell, the other counters also per UE.
_CELL_KEYS = COUNTER_KEYS + ("gnb_energy_mj",)


def _new_window_totals(keys: Tuple[str, ...]) -> Dict[str, Any]:
    """
    Return zeroed totals for one decision window.

    Args:
        keys: counters to create
    """
    totals: Dict[str, Any] = dict.fromkeys(keys, 0.0)
    totals["completed_packet_delays_slots"] = []
    return totals


def _accumulate(total: Dict[str, Any], stats: Dict[str, Any], keys: Tuple[str, ...]) -> None:
    """
    Add one slot of statistics to the window totals.

    Args:
        total: window totals; updated in place
        stats: statistics of one slot
        keys: counters to add
    """
    for key in keys:
        total[key] += stats[key]
    total["completed_packet_delays_slots"].extend(stats["completed_packet_delays_slots"])


@dataclass
class WindowResult:
    """Aggregated outcome of one decision window."""

    slots: int                             # Number of simulated slots
    cell: Dict[str, Any]                   # Totals of the cell
    per_ue: List[Dict[str, Any]]           # Totals of each UE
    slot_arrived_bytes: List[List[float]]  # [ue][slot]
    slot_buffer_bytes: List[List[float]]   # [ue][slot]
    cell_tx_active_slots: int              # Slots with the gNB transmitter awake
    cell_rx_active_slots: int              # Slots with the gNB receiver awake


class CellSimulator:
    """
    Slot-level cell simulation shared by the single-UE and multi-UE environments:
    traffic generators, fading channels, the MAC scheduler and KPI trackers.
    """

    def __init__(
        self,
        scheduler: SchedulerConfig,
        power: PowerModelConfig,
        traffic_specs: Sequence[Tuple[str, Dict[str, Any]]],
        channel_configs: Sequence[ChannelConfig],
        priority_weights: Optional[Sequence[float]] = None,
        arrival_window_slots: int = 100,
    ) -> None:
        """
        Create the MAC entity, traffic sources, channels and KPI trackers.

        Args:
            scheduler: carrier, timers and codebooks
            power: power model of UE and gNB
            traffic_specs: (profile, parameters) of each UE
            channel_configs: channel parameters of each UE
            priority_weights: one weight per UE; None = equal priority
            arrival_window_slots: length of the arrival history
        """
        if len(traffic_specs) != len(channel_configs):
            raise ValueError("traffic_specs and channel_configs must have one entry per UE")
        self.scheduler = scheduler
        self.power = power
        self.num_ues = len(traffic_specs)
        self.rng = np.random.default_rng()
        # One MAC entity schedules all UEs on the shared carrier.
        self.mac = NRMacScheduler(
            num_ues=self.num_ues,
            config=scheduler,
            power=power,
            priority_weights=priority_weights,
        )
        # Every UE has its own traffic source and fading channel.
        self.traffic: List[BaseTrafficGenerator] = [
            build_traffic_generator(
                profile=profile,
                slot_duration_ms=scheduler.slot_duration_ms,
                overrides=params,
            )
            for profile, params in traffic_specs
        ]
        self.channels = [UplinkChannel(cfg, self.rng) for cfg in channel_configs]
        # KPIs for the whole cell and separately for each UE.
        self.tracker = EpisodeMetricsTracker(slot_duration_ms=scheduler.slot_duration_ms)
        self.ue_trackers = [
            EpisodeMetricsTracker(slot_duration_ms=scheduler.slot_duration_ms)
            for _ in range(self.num_ues)
        ]
        self.telemetry = [UeTelemetry(arrival_window_slots) for _ in range(self.num_ues)]
        self.slot = 0
        # Per-slot trace for the Gantt figure; off by default to save time and memory.
        self.record_trace = False
        self.trace: List[Dict[str, Any]] = []

    def reset(self, seed: Optional[int] = None) -> None:
        """Restart the simulation; all randomness derives from `seed`."""
        self.rng = np.random.default_rng(seed)
        self.slot = 0
        self.trace = []
        self.mac.reset()
        self.tracker.reset()
        for i in range(self.num_ues):
            # Draw one seed per source so that UEs of the same type are not synchronized.
            self.traffic[i].reset(seed=int(self.rng.integers(0, 2**31 - 1)))
            self.channels[i].reset(self.rng)
            self.ue_trackers[i].reset()
            self.telemetry[i].reset()
            # Gives the first observation a valid SINR before any slot is simulated.
            self.telemetry[i].record_slot(0.0, self.channels[i].sinr_db())

    def pdb_slots(self, ue_id: int) -> float:
        """
        Packet Delay Budget of the traffic of a UE, in slots.

        Args:
            ue_id: index of the UE
        """
        return max(1.0, self.traffic[ue_id].pdb_ms / self.scheduler.slot_duration_ms)

    def run_window(self, num_slots: int) -> WindowResult:
        """Simulate `num_slots` slots under the current MAC configuration."""
        # Totals of this window, for the cell and for each UE.
        cell = _new_window_totals(_CELL_KEYS)
        per_ue = [_new_window_totals(COUNTER_KEYS) for _ in range(self.num_ues)]
        arrived = [[0.0] * num_slots for _ in range(self.num_ues)]
        buffered = [[0.0] * num_slots for _ in range(self.num_ues)]
        tx_active_slots = rx_active_slots = 0

        for k in range(num_slots):
            slot = self.slot
            # 1. New packets arrive and the channels fade.
            for i in range(self.num_ues):
                packets = self.traffic[i].step(slot)
                arrived[i][k] = float(sum(p.size_bytes for p in packets))
                if packets:
                    self.mac.enqueue_packets(i, packets)
                self.channels[i].step()

            # 2. The MAC schedules one slot for all UEs.
            stats = self.mac.step_slot(slot, rng=self.rng, channels=self.channels)
            self.tracker.update(stats)
            _accumulate(cell, stats, _CELL_KEYS)
            tx_active_slots += int(stats["cell_tx_active"])
            rx_active_slots += int(stats["cell_rx_active"])
            for i in range(self.num_ues):
                # 3. Update the KPIs, window totals and telemetry of each UE.
                ue_stats = stats["per_ue"][i]
                self.ue_trackers[i].update(ue_stats)
                _accumulate(per_ue[i], ue_stats, COUNTER_KEYS)
                buffered[i][k] = float(self.mac.ues[i].buffer_bytes)
                self.telemetry[i].record_slot(arrived[i][k], self.channels[i].sinr_db())

            # 4. Keep the slot for the Gantt figure if requested.
            if self.record_trace:
                self.trace.append(
                    {
                        "slot": slot,
                        "arrived_bytes": [arrived[i][k] for i in range(self.num_ues)],
                        "ue_power_states": list(stats["ue_power_states"]),
                        "ue_tx_prbs": list(stats["ue_tx_prbs"]),
                        "cg_occasion": [s["cg_occasions_total"] > 0 for s in stats["per_ue"]],
                        "cell_tx_active": bool(stats["cell_tx_active"]),
                        "cell_rx_active": bool(stats["cell_rx_active"]),
                    }
                )
            self.slot += 1

        for i in range(self.num_ues):
            self.telemetry[i].record_window(
                per_ue[i]["tb_transmissions"],
                per_ue[i]["harq_nacks"],
                per_ue[i]["arrived_bytes"],
            )
        # The slot index keeps running, so the next window continues where this one ended.
        return WindowResult(
            num_slots, cell, per_ue, arrived, buffered, tx_active_slots, rx_active_slots
        )


class NRPuschCgDrxEnv(gym.Env):
    """
    Gymnasium environment for joint Configured Grant (CG) & DTX/DRX control of one UE.

    Action Space (MultiDiscrete), indices into the `SchedulerConfig` codebooks:
      [0] cg_period_idx  : `cg_period_choices` (0 slots = CG deactivated, DG only)
      [1] cg_prb_idx     : `cg_prb_choices`
      [2] cg_mcs_idx     : `cg_mcs_choices`
      [3] cg_rep_idx     : `cg_rep_choices`
      [4] drx_cycle_idx  : `drx_cycle_choices` (0 slots = always active)
      [5] cell_dtx       : {0 = gNB transmitter always on, 1 = Cell DTX aligned with UE DRX}
      [6] cell_drx       : {0 = gNB receiver always on, 1 = Cell DRX aligned with UE DRX}

    Observation (15 features in [0, 1]):
      [0] buffer occupancy          [1] head-of-line delay / PDB
      [2] recent arrival rate       [3] inter-arrival burstiness
      [4] instantaneous SINR        [5] SINR moving average
      [6] CG idle ratio (last window)   [7] PRB waste ratio (last window)
      [8] UE active ratio (last window) [9] gNB transmitter active ratio (last window)
      [10] recent HARQ NACK rate
      [11] arrival probability next slot  [12] arrival probability over the next window
      [13] expected arrival bytes over the next window
      [14] gNB receiver active ratio (last window)
    Features 11-13 are history-based estimates unless `ForecasterAugmentedEnv`
    replaces them with neural forecasts.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        config: Optional[EnvConfig] = None,
        traffic_overrides: Optional[Dict[str, Any]] = None,
        seed: Optional[int] = None,
        render_mode: Optional[str] = None,
    ) -> None:
        """
        Create the environment.

        `traffic_overrides` take precedence over `config.traffic_params`, and `seed`
        applies to the first `reset()` that does not pass its own.

        Args:
            config: environment settings; None = the defaults
            traffic_overrides: traffic parameters that replace the configured ones
            seed: random seed; None = not reproducible
            render_mode: "ansi" enables render(); None disables it
        """
        super().__init__()
        self.cfg = config or EnvConfig()
        self.render_mode = render_mode
        self._initial_seed = seed
        # Copy first, so that overrides never change the shared configuration object.
        traffic_params = dict(self.cfg.traffic_params)
        traffic_params.update(traffic_overrides or {})

        # The single-UE environment is a cell simulator with exactly one UE.
        self.sim = CellSimulator(
            scheduler=self.cfg.scheduler,
            power=self.cfg.power,
            traffic_specs=[(self.cfg.traffic_profile, traffic_params)],
            channel_configs=[self.cfg.channel],
            arrival_window_slots=self.cfg.arrival_window_slots,
        )
        self.mac = self.sim.mac
        self.tracker = self.sim.tracker

        # One categorical choice per codebook; the last two switch Cell DTX and Cell DRX.
        sched = self.cfg.scheduler
        self.action_space = spaces.MultiDiscrete(
            [
                len(sched.cg_period_choices),
                len(sched.cg_prb_choices),
                len(sched.cg_mcs_choices),
                len(sched.cg_rep_choices),
                len(sched.drx_cycle_choices),
                2,
                2,
            ]
        )
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32)
        # Statistics of the previous decision window; None until the first step.
        self._last_window: Optional[WindowResult] = None
        self._last_action: Optional[np.ndarray] = None

    @property
    def current_slot(self) -> int:
        """Index of the next slot to simulate."""
        return self.sim.slot

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Start a new episode and return the initial observation.

        Args:
            seed: random seed; None = not reproducible
            options: unused; part of the Gymnasium interface
        """
        # Use the constructor seed once. Later resets continue the random stream, so training
        # episodes differ from each other.
        if seed is None and self._initial_seed is not None:
            seed = self._initial_seed
        self._initial_seed = None
        super().reset(seed=seed)
        # Derive the simulator seed from the environment generator for full reproducibility.
        self.sim.reset(seed=int(self.np_random.integers(0, 2**31 - 1)))
        self._last_window = None
        self._last_action = None
        return self._get_obs(), {}

    def decode_action(self, action: np.ndarray) -> Dict[str, Any]:
        """Map a MultiDiscrete action to physical CG / DRX / Cell-DTX parameters."""
        act = np.asarray(action, dtype=np.int64).reshape(-1)
        sched = self.cfg.scheduler
        return {
            "cg_period_slots": int(sched.cg_period_choices[act[0]]),
            "cg_prbs": int(sched.cg_prb_choices[act[1]]),
            "cg_mcs": int(sched.cg_mcs_choices[act[2]]),
            "cg_repetitions": int(sched.cg_rep_choices[act[3]]),
            "drx_cycle_slots": int(sched.drx_cycle_choices[act[4]]),
            # The ablation switches override the choice of the agent.
            "cell_dtx": bool(act[5]) and self.cfg.cell_dtx_control,
            "cell_drx": bool(act[6]) and self.cfg.cell_drx_control,
        }

    def _apply_action(self, action: np.ndarray) -> None:
        """
        Configure CG, UE C-DRX, Cell DTX and Cell DRX for the next decision window.

        Args:
            action: one index per action dimension
        """
        params = self.decode_action(action)
        # A period of 0 deactivates CG; the UE then relies on Dynamic Grants.
        if params["cg_period_slots"] > 0:
            mac_action: Dict[str, Any] = {
                "cg_active": True,
                "periodicity_slots": params["cg_period_slots"],
                "num_prbs": params["cg_prbs"],
                "mcs_index": params["cg_mcs"],
                "repetitions": params["cg_repetitions"],
            }
        else:
            mac_action = {"cg_active": False}
        mac_action["drx_cycle_slots"] = params["drx_cycle_slots"]
        self.mac.apply_ai_action(0, mac_action)

        # Both cell patterns reuse the UE DRX timing so that UE and gNB wake up together.
        sched = self.cfg.scheduler
        cycle = params["drx_cycle_slots"] or self.cfg.default_cell_cycle_slots
        on_slots = sched.drx_config_for_cycle(cycle).on_duration_slots
        self.mac.configure_cell(
            dtx=sched.cell_pattern(cycle if params["cell_dtx"] else 0, on_slots),
            drx=sched.cell_pattern(cycle if params["cell_drx"] else 0, on_slots),
        )

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Apply one action and simulate one decision window.

        The final step of an episode adds the KPIs as ``info["episode_summary"]``.
        """
        act = np.asarray(action, dtype=np.int64).reshape(-1)
        self._apply_action(act)
        self._last_action = act.copy()

        # The configuration stays fixed while the MAC simulates all slots of the window.
        window = self.sim.run_window(self.cfg.decision_interval_slots)
        self._last_window = window
        reward, terms = self._compute_reward(window)

        # Scheduling has no natural end, so an episode is truncated, never terminated.
        terminated = False
        truncated = self.sim.slot >= self.cfg.episode_slots
        info: Dict[str, Any] = {
            "arrived_bytes": float(window.cell["arrived_bytes"]),
            "buffer_bytes": float(self.mac.ues[0].buffer_bytes),
            # Per-slot values feed the neural forecaster in ForecasterAugmentedEnv.
            "slot_arrived_bytes": window.slot_arrived_bytes[0],
            "slot_buffer_bytes": window.slot_buffer_bytes[0],
            "reward_terms": terms,
        }
        if truncated:
            info["episode_summary"] = self.tracker.summary()
        return self._get_obs(), reward, terminated, truncated, info

    def _compute_reward(self, window: WindowResult) -> Tuple[float, Dict[str, float]]:
        """
        Multi-objective reward balancing throughput, QoS latency, energy, and CG waste.

        Args:
            window: aggregated results of the simulated decision window
        """
        cfg = self.cfg
        w = cfg.reward_weights
        rec = window.cell
        slots = float(window.slots)
        slot_ms = cfg.scheduler.slot_duration_ms

        delays = rec["completed_packet_delays_slots"]
        mean_delay = float(np.mean(delays)) if delays else 0.0
        hol_delay = float(self.mac.ues[0].head_of_line_delay_slots)
        # Packets that left the queue in this window, delivered or dropped.
        finished = rec["completed_packets"] + rec["dropped_packets"]
        wasted_prbs = (
            rec["cg_prbs_wasted_idle"]
            + rec["cg_prbs_wasted_partial"]
            + rec["cg_prbs_wasted_rep"]
        )
        # Each cost is scaled to about [0, 1] so that the weights are comparable.
        terms = {
            "throughput": rec["delivered_bytes"] / cfg.throughput_norm_bytes,
            # Head-of-line delay exposes a stalled queue even if nothing was delivered.
            "latency": min(2.0, max(mean_delay, hol_delay) / self.sim.pdb_slots(0)),
            "drop": rec["dropped_packets"] / finished if finished > 0 else 0.0,
            "ue_energy": rec["ue_energy_mj"]
            / (slots * cfg.power.ue_max_slot_energy_mj(slot_ms)),
            "gnb_energy": rec["gnb_energy_mj"]
            / (slots * cfg.power.gnb_max_slot_energy_mj(cfg.scheduler.total_prbs, slot_ms)),
            "cg_idle": rec["cg_occasions_idle"] / slots,
            "prb_waste": wasted_prbs / (slots * cfg.scheduler.total_prbs),
            "signaling": rec["pdcch_dci_count"] / slots,
        }
        # Throughput is rewarded; every other term is a cost.
        reward = (
            w.w_throughput * terms["throughput"]
            - w.w_latency * terms["latency"]
            - w.w_drop * terms["drop"]
            - w.w_ue_energy * terms["ue_energy"]
            - w.w_gnb_energy * terms["gnb_energy"]
            - w.w_cg_idle * terms["cg_idle"]
            - w.w_prb_waste * terms["prb_waste"]
            - w.w_signaling * terms["signaling"]
        )
        return float(reward), {k: float(v) for k, v in terms.items()}

    def _get_obs(self) -> np.ndarray:
        """Assemble the 15 features documented in the class docstring."""
        cfg = self.cfg
        ue = self.mac.ues[0]
        tel = self.sim.telemetry[0]
        window = self._last_window

        # Ratios of the last window stay 0 when their denominator is 0 or no window exists yet.
        cg_idle = prb_waste = ue_active = gnb_tx_active = gnb_rx_active = 0.0
        if window is not None:
            rec = window.cell
            occasions = rec["cg_occasions_total"]
            allocated = rec["cg_prbs_allocated"]
            if occasions > 0:
                cg_idle = rec["cg_occasions_idle"] / occasions
            if allocated > 0:
                prb_waste = 1.0 - rec["cg_prbs_utilized"] / allocated
            ue_active = rec["ue_awake_slots"] / window.slots
            gnb_tx_active = window.cell_tx_active_slots / window.slots
            gnb_rx_active = window.cell_rx_active_slots / window.slots

        # History-based forecast; ForecasterAugmentedEnv replaces it with the neural one.
        p_next, p_horizon, exp_bytes = tel.heuristic_forecast(cfg.decision_interval_slots)
        obs = np.array(
            [
                ue.buffer_bytes / cfg.buffer_norm_bytes,
                ue.head_of_line_delay_slots / self.sim.pdb_slots(0),
                tel.window_bytes / cfg.arrival_norm_bytes,
                tel.burstiness,
                sinr_to_obs(tel.sinr_db),
                sinr_to_obs(tel.sinr_avg_db),
                cg_idle,
                prb_waste,
                ue_active,
                gnb_tx_active,
                tel.nack_rate,
                p_next,
                p_horizon,
                exp_bytes / cfg.forecast_bytes_norm,
                gnb_rx_active,
            ],
            dtype=np.float32,
        )
        # Overloaded queues can exceed their scale; clip to the declared observation space.
        return np.clip(obs, 0.0, 1.0)

    def render(self) -> Optional[str]:
        """Return a one-line text summary of the MAC state in "ansi" mode."""
        if self.render_mode != "ansi":
            return None
        # Read-only snapshot: rendering does not change the simulation.
        state = self.mac.get_state_summary(self.sim.slot)
        return (
            f"slot={self.sim.slot} buffer={state['buffer_bytes']:.0f}B "
            f"hol={state['hol_delay_slots']:.0f} cg_active={bool(state['cg_active'])} "
            f"ue_awake={bool(state['ue_awake'])} cell_tx_active={bool(state['cell_tx_active'])} "
            f"cell_rx_active={bool(state['cell_rx_active'])}"
        )


class ForecasterAugmentedEnv(gym.Wrapper):
    """
    Wraps ``NRPuschCgDrxEnv`` to replace the history-based arrival estimates in
    features 11..13 of the observation with neural forecasts.

    `forecaster` must provide ``reset_buffer()``, ``observe_slot(arrived_bytes,
    buffer_bytes)`` and ``predict_next()`` returning ``next_slot_prob``,
    ``horizon_peak_prob`` and ``expected_horizon_bytes`` (see
    ``TrafficForecasterService``).
    """

    def __init__(self, env: NRPuschCgDrxEnv, forecaster: Any) -> None:
        """Wrap `env`; `forecaster` must not be shared with another environment."""
        super().__init__(env)
        self.forecaster = forecaster
        self._bytes_norm = float(env.cfg.forecast_bytes_norm)

    def reset(self, **kwargs: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment and the forecaster history."""
        obs, info = self.env.reset(**kwargs)
        self.forecaster.reset_buffer()
        return self._augment_obs(obs), info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Step the environment and feed every simulated slot to the forecaster.

        Args:
            action: one index per action dimension
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        # One step covers many slots, but the forecaster was trained on single slots.
        for arrived, buffered in zip(info["slot_arrived_bytes"], info["slot_buffer_bytes"]):
            self.forecaster.observe_slot(arrived_bytes=arrived, buffer_bytes=buffered)
        return self._augment_obs(obs), reward, terminated, truncated, info

    def _augment_obs(self, obs: np.ndarray) -> np.ndarray:
        """Return a copy of `obs` with features 11..13 replaced by forecasts."""
        pred = self.forecaster.predict_next()
        # Copy, so that the wrapped environment keeps its original observation.
        out = obs.copy()
        out[11] = float(np.clip(pred["next_slot_prob"], 0.0, 1.0))
        out[12] = float(np.clip(pred["horizon_peak_prob"], 0.0, 1.0))
        out[13] = float(np.clip(pred["expected_horizon_bytes"] / self._bytes_norm, 0.0, 1.0))
        return out


def make_env(
    env_cfg: EnvConfig,
    forecaster: Optional[Any] = None,
    seed: Optional[int] = None,
) -> gym.Env:
    """
    Create the environment; each one gets its own forecaster history.

    Args:
        env_cfg: configuration of the single-UE environment
        forecaster: trained traffic predictor; None = history-based forecast features
        seed: random seed; None = not reproducible
    """
    # spawn() shares the trained weights but not the arrival history.
    env = NRPuschCgDrxEnv(env_cfg, seed=seed)
    return env if forecaster is None else ForecasterAugmentedEnv(env, forecaster.spawn())
