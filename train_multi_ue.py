#!/usr/bin/env python3

"""
Multi-UE Benchmark & PPO Training Runner for Joint CG & DTX/DRX Scheduling.

Evaluates multi-UE reference policies (Priority DG-Only, Static Multi-UE CG,
Static Multi-UE CG + C-DRX, and Traffic-Aware Multi-UE Heuristic) against a
trained Stable-Baselines3 PPO agent on the shared-carrier MultiUENRPuschEnv.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# Allow running directly from repository root
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.env.mac_scheduler import PowerModelConfig, SchedulerConfig  # noqa: E402
from src.env.multi_ue_env import (  # noqa: E402
    MultiUEEnvConfig,
    MultiUENRPuschEnv,
    MultiUERewardWeights,
    UEProfileConfig,
)


# =====================================================================
# 1. Multi-UE Baseline Policies
# =====================================================================


class BaseMultiUEPolicy:
    """Base interface compatible with Stable-Baselines3 .predict()."""

    name: str = "BaseMultiUE"

    def __init__(self, env: MultiUENRPuschEnv):
        self.env = env
        self.cfg = env.cfg
        self.num_ues = env.num_ues
        self.per_ue_dim = env.per_ue_obs_dim

    def reset(self) -> None:
        pass

    def _split_obs(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Split flat observation into (per_ue_matrix [K, 14], cell_vec [6])."""
        k = self.num_ues
        d = self.per_ue_dim
        ue_obs = obs[: k * d].reshape(k, d)
        cell_obs = obs[k * d :]
        return ue_obs, cell_obs

    def _encode_actions(
        self,
        per_ue_tuples: List[Tuple[int, int, int, int, int]],
        cell_dtx_idx: int,
    ) -> np.ndarray:
        """Flatten K per-UE 5-tuples plus cell_dtx_idx into MultiDiscrete array."""
        flat: List[int] = []
        for tup in per_ue_tuples:
            flat.extend(tup)
        flat.append(int(cell_dtx_idx))
        return np.asarray(flat, dtype=np.int64)

    def predict(
        self,
        obs: np.ndarray,
        state: Optional[Any] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = True,
    ) -> Tuple[np.ndarray, None]:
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
        actions = [(0, 0, 0, 2, 0) for _ in range(self.num_ues)]
        return self._encode_actions(actions, cell_dtx_idx=0), None


class StaticMultiUECGPolicy(BaseMultiUEPolicy):
    """
    Baseline 2: Fixed semi-persistent Configured Grant per UE without C-DRX
    or Cell-DTX sleep. PRB slices are partitioned statically across UEs to
    avoid overlap on the 106-PRB carrier.
    """

    name = "StaticMultiUECG"

    def __init__(self, env: MultiUENRPuschEnv):
        super().__init__(env)
        # Choose a non-colliding PRB bin per UE from cg_prb_choices
        prb_choices = self.cfg.scheduler.cg_prb_choices
        fair_share = max(4, self.cfg.total_carrier_prbs // max(1, self.num_ues))
        # Pick largest choice <= fair_share (excluding 0)
        valid = [i for i, p in enumerate(prb_choices) if 0 < p <= fair_share]
        self.prb_idx = valid[-1] if valid else 1
        self.period_idx = min(2, len(self.cfg.scheduler.cg_period_choices) - 1)

    def predict(
        self,
        obs: np.ndarray,
        state: Optional[Any] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = True,
    ) -> Tuple[np.ndarray, None]:
        # (period_idx, prb_idx, rep=1 [idx 0], mcs_offset=0 [idx 2], drx=0 [always-on])
        actions = [
            (self.period_idx, self.prb_idx, 0, 2, 0) for _ in range(self.num_ues)
        ]
        return self._encode_actions(actions, cell_dtx_idx=0), None


class StaticMultiUECGWithDRXPolicy(StaticMultiUECGPolicy):
    """
    Baseline 3: Static partitioned CG paired with moderate UE C-DRX and
    periodic Cell-DTX cycle.
    """

    name = "StaticMultiUECG+DRX"

    def __init__(self, env: MultiUENRPuschEnv):
        super().__init__(env)
        self.drx_idx = min(2, len(self.cfg.scheduler.drx_profile_choices) - 1)
        self.cell_dtx_idx = min(1, len(self.cfg.cell_dtx_period_choices) - 1)

    def predict(
        self,
        obs: np.ndarray,
        state: Optional[Any] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = True,
    ) -> Tuple[np.ndarray, None]:
        actions = [
            (self.period_idx, self.prb_idx, 0, 2, self.drx_idx)
            for _ in range(self.num_ues)
        ]
        return self._encode_actions(actions, cell_dtx_idx=self.cell_dtx_idx), None


class TrafficAwareMultiUEPolicy(BaseMultiUEPolicy):
    """
    Baseline 4: Queue- and channel-aware multi-UE heuristic.
    Dynamically sizes CG PRB allocations proportional to UE buffer demand and
    QoS weight within the 106-PRB carrier budget, enables deep C-DRX when
    queues are empty, and gates Cell-DTX when all UEs are idle.
    """

    name = "TrafficAwareMultiUE"

    def predict(
        self,
        obs: np.ndarray,
        state: Optional[Any] = None,
        episode_start: Optional[np.ndarray] = None,
        deterministic: bool = True,
    ) -> Tuple[np.ndarray, None]:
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
            urgencies.append((prio * (buf + 0.5 * arr + 1e-4), k))
        urgencies.sort(reverse=True)

        chosen_actions: List[Optional[Tuple[int, int, int, int, int]]] = [
            None
        ] * self.num_ues
        any_backlog = False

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
                drx_idx = 0 if hol > 0.6 else 1

            # 2. Repetitions & MCS offset based on channel quality
            rep_idx = 1 if (sinr_norm < 0.35 and has_demand) else 0
            if bler > 0.12:
                mcs_idx = 1  # -2 MCS step
            elif sinr_norm > 0.75 and bler < 0.03:
                mcs_idx = 3  # +2 MCS step
            else:
                mcs_idx = 2  # 0 offset

            chosen_actions[k] = (period_idx, prb_idx, rep_idx, mcs_idx, drx_idx)

        # Enable Cell-DTX sleep when no UE has active backlog
        cell_dtx_idx = 0 if any_backlog else min(2, len(self.cfg.cell_dtx_period_choices) - 1)
        final_actions = [a for a in chosen_actions if a is not None]
        return self._encode_actions(final_actions, cell_dtx_idx=cell_dtx_idx), None


# =====================================================================
# 2. TensorBoard Telemetry Callback
# =====================================================================


class MultiUETelemetryCallback(BaseCallback):
    """Logs aggregate and per-UE CG waste, PRB collisions, latency, and energy."""

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self._ep_summaries: List[Dict[str, Any]] = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode_summary" in info:
                self._ep_summaries.append(info["episode_summary"])

        if len(self._ep_summaries) >= 5:
            keys = [
                "cg_idle_ratio",
                "prb_utilization_efficiency",
                "prb_waste_ratio",
                "prb_collision_ratio",
                "latency_p99_ms",
                "deadline_violation_rate",
                "ue_energy_mj_per_mb",
                "gnb_energy_mj_per_mb",
                "ue_drx_sleep_ratio",
                "gnb_cell_dtx_sleep_ratio",
            ]
            for key in keys:
                vals = [s[key] for s in self._ep_summaries if key in s]
                if vals:
                    self.logger.record(f"multi_ue/{key}", float(np.mean(vals)))
            self._ep_summaries.clear()
        return True


# =====================================================================
# 3. YAML Config Builder & Evaluation Harness
# =====================================================================


def load_yaml_config(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_multi_ue_config(
    raw_cfg: Dict[str, Any],
    episode_slots: Optional[int] = None,
    seed: int = 42,
) -> MultiUEEnvConfig:
    """Construct MultiUEEnvConfig from configs/default.yaml plus multi-UE defaults."""
    phy = raw_cfg.get("phy", {})
    mac = raw_cfg.get("mac", {})
    pwr = raw_cfg.get("power_model", {})
    rew = raw_cfg.get("reward_weights", {})
    trf = raw_cfg.get("traffic", {})
    multi_sec = raw_cfg.get("multi_ue", {})

    sched_cfg = SchedulerConfig(
        slot_duration_ms=float(phy.get("slot_duration_ms", 0.5)),
        total_prbs=int(phy.get("total_prbs", 106)),
        autonomous_tx=bool(mac.get("autonomous_tx", True)),
        cg_period_choices=tuple(mac.get("cg_period_choices", [0, 2, 4, 8, 16, 32])),
        cg_prb_choices=tuple(mac.get("cg_prb_choices", [0, 4, 8, 16, 24, 36, 48])),
        cg_rep_choices=tuple(mac.get("cg_rep_choices", [1, 2, 4])),
        mcs_offset_choices=tuple(mac.get("mcs_offset_choices", [-4, -2, 0, 2, 4])),
        drx_profile_choices=tuple(
            tuple(x)
            for x in mac.get(
                "drx_profile_choices",
                [[0, 0], [4, 8], [8, 16], [16, 32]],
            )
        ),
        cell_dtx_period_choices=tuple(mac.get("cell_dtx_period_choices", [0, 8, 16, 32])),
        cell_dtx_on_ratio=float(mac.get("cell_dtx_on_ratio", 0.25)),
        max_harq_retx=int(phy.get("max_harq_retx", 3)),
        harq_rtt_slots=int(phy.get("harq_rtt_slots", 8)),
        sr_period_slots=int(mac.get("sr_period_slots", 4)),
    )

    power_cfg = PowerModelConfig(
        ue_tx_mw=float(pwr.get("ue_tx_mw", 280.0)),
        ue_rx_pdcch_mw=float(pwr.get("ue_rx_pdcch_mw", 95.0)),
        ue_light_sleep_mw=float(pwr.get("ue_light_sleep_mw", 12.0)),
        ue_deep_sleep_mw=float(pwr.get("ue_deep_sleep_mw", 1.5)),
        gnb_active_w=float(pwr.get("gnb_active_w", 120.0)),
        gnb_micro_sleep_w=float(pwr.get("gnb_micro_sleep_w", 28.0)),
    )

    reward_cfg = MultiUERewardWeights(
        w_throughput=float(rew.get("w_throughput", 1.0)),
        w_delay=float(rew.get("w_delay", 0.8)),
        w_violation=float(rew.get("w_violation", 3.0)),
        w_ue_energy=float(rew.get("w_ue_energy", 0.35)),
        w_gnb_energy=float(rew.get("w_gnb_energy", 0.25)),
        w_cg_idle=float(rew.get("w_cg_idle", 1.2)),
        w_prb_waste=float(rew.get("w_prb_waste", 0.9)),
        w_prb_collision=float(multi_sec.get("w_prb_collision", 1.5)),
    )

    # Build heterogeneous UE fleet (default: 2 XR, 2 IIoT, 2 MMPP)
    default_fleet = [
        {"ue_id": 0, "traffic_type": "xr", "priority_weight": 1.5, "mean_sinr_db": 16.0},
        {"ue_id": 1, "traffic_type": "xr", "priority_weight": 1.5, "mean_sinr_db": 12.0},
        {"ue_id": 2, "traffic_type": "iiot", "priority_weight": 2.0, "mean_sinr_db": 14.0},
        {"ue_id": 3, "traffic_type": "iiot", "priority_weight": 2.0, "mean_sinr_db": 10.0},
        {"ue_id": 4, "traffic_type": "mmpp", "priority_weight": 0.8, "mean_sinr_db": 15.0},
        {"ue_id": 5, "traffic_type": "mmpp", "priority_weight": 0.8, "mean_sinr_db": 9.0},
    ]
    fleet_specs = multi_sec.get("ue_profiles", default_fleet)
    ue_profiles: List[UEProfileConfig] = []
    for idx, spec in enumerate(fleet_specs):
        t_type = str(spec.get("traffic_type", "xr")).lower()
        t_params = dict(trf.get(t_type, {}))
        t_params.update(spec.get("traffic_params", {}))
        ue_profiles.append(
            UEProfileConfig(
                ue_id=int(spec.get("ue_id", idx)),
                traffic_type=t_type,
                priority_weight=float(spec.get("priority_weight", 1.0)),
                mean_sinr_db=float(spec.get("mean_sinr_db", 14.0)),
                traffic_params=t_params,
            )
        )

    sim_cfg = raw_cfg.get("simulation", {})
    ep_len = int(episode_slots or multi_sec.get("episode_slots", sim_cfg.get("episode_slots", 2000)))

    return MultiUEEnvConfig(
        episode_slots=ep_len,
        total_carrier_prbs=int(phy.get("total_prbs", 106)),
        cell_dtx_period_choices=tuple(mac.get("cell_dtx_period_choices", [0, 8, 16, 32])),
        cell_dtx_on_ratio=float(mac.get("cell_dtx_on_ratio", 0.25)),
        ue_profiles=ue_profiles,
        scheduler=sched_cfg,
        power=power_cfg,
        reward_weights=reward_cfg,
        seed=seed,
    )


def evaluate_multi_ue_policy(
    policy: Any,
    env_fn: Callable[[], MultiUENRPuschEnv],
    num_episodes: int = 5,
    base_seed: int = 100,
    vec_normalize: Optional[VecNormalize] = None,
) -> Dict[str, Any]:
    """Run deterministic evaluation rollouts and aggregate cell + per-UE KPIs."""
    summaries: List[Dict[str, Any]] = []
    ep_rewards: List[float] = []

    for ep in range(num_episodes):
        env = env_fn()
        obs, _ = env.reset(seed=base_seed + ep)
        if hasattr(policy, "reset"):
            policy.reset()

        done = False
        total_reward = 0.0
        last_info: Dict[str, Any] = {}

        while not done:
            obs_input = obs
            if vec_normalize is not None:
                obs_input = vec_normalize.normalize_obs(obs[np.newaxis, :])[0]
            action, _ = policy.predict(obs_input, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            done = terminated or truncated
            last_info = info

        ep_rewards.append(total_reward)
        if "episode_summary" in last_info:
            summaries.append(last_info["episode_summary"])

    # Aggregate numeric cell-level metrics
    agg: Dict[str, Any] = {
        "mean_reward": float(np.mean(ep_rewards)),
        "std_reward": float(np.std(ep_rewards)),
    }
    if summaries:
        numeric_keys = [
            k for k, v in summaries[0].items() if isinstance(v, (int, float))
        ]
        for k in numeric_keys:
            vals = [float(s[k]) for s in summaries if k in s]
            agg[k] = float(np.mean(vals))

        # Aggregate per-UE breakdown across episodes
        if "per_ue" in summaries[0]:
            num_ues = len(summaries[0]["per_ue"])
            per_ue_agg: List[Dict[str, Any]] = []
            for u in range(num_ues):
                u_first = summaries[0]["per_ue"][u]
                u_entry: Dict[str, Any] = {
                    "ue_id": u_first["ue_id"],
                    "traffic_type": u_first["traffic_type"],
                    "priority_weight": u_first["priority_weight"],
                }
                for k, v in u_first.items():
                    if isinstance(v, (int, float)) and k not in u_entry:
                        u_entry[k] = float(
                            np.mean([s["per_ue"][u][k] for s in summaries])
                        )
                per_ue_agg.append(u_entry)
            agg["per_ue"] = per_ue_agg

    return agg


def print_multi_ue_comparison_table(results: Dict[str, Dict[str, Any]]) -> None:
    """Print a clean CLI benchmark table for multi-UE scheduling policies."""
    header = (
        f"{'Policy':<22} | {'Reward':>8} | {'CG Idle%':>8} | {'PRB Eff%':>8} | "
        f"{'Collis%':>7} | {'P99(ms)':>7} | {'Viol%':>6} | {'UE mJ/MB':>8} | {'gNB mJ/MB':>9}"
    )
    print("
" + "=" * len(header))
    print("MULTI-UE 5G NR PUSCH CG + DTX/DRX BENCHMARK SUMMARY")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for name, m in results.items():
        print(
            f"{name:<22} | "
            f"{m.get('mean_reward', 0.0):>8.2f} | "
            f"{100.0 * m.get('cg_idle_ratio', 0.0):>7.1f}% | "
            f"{100.0 * m.get('prb_utilization_efficiency', 0.0):>7.1f}% | "
            f"{100.0 * m.get('prb_collision_ratio', 0.0):>6.1f}% | "
            f"{m.get('latency_p99_ms', 0.0):>7.2f} | "
            f"{100.0 * m.get('deadline_violation_rate', 0.0):>5.1f}% | "
            f"{m.get('ue_energy_mj_per_mb', 0.0):>8.2f} | "
            f"{m.get('gnb_energy_mj_per_mb', 0.0):>9.2f}"
        )
    print("=" * len(header) + "
")


# =====================================================================
# 4. Main CLI Entry Point
# =====================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-UE Benchmark & PPO Trainer for 5G NR PUSCH CG + DTX/DRX"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Total PPO training timesteps (overrides YAML).",
    )
    parser.add_argument(
        "--episode-slots",
        type=int,
        default=None,
        help="Slots per simulation episode (overrides YAML).",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=5,
        help="Number of evaluation episodes per policy.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/multi_ue",
        help="Directory to save model checkpoints, logs, and benchmark JSON.",
    )
    parser.add_argument(
        "--skip-ppo",
        action="store_true",
        help="Only run baseline evaluations without PPO training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    raw_cfg = load_yaml_config(args.config) if os.path.exists(args.config) else {}
    ppo_yaml = raw_cfg.get("ppo", {})
    total_timesteps = int(args.timesteps or ppo_yaml.get("total_timesteps", 50_000))

    env_cfg = build_multi_ue_config(
        raw_cfg=raw_cfg,
        episode_slots=args.episode_slots,
        seed=args.seed,
    )

    def make_env(seed_offset: int = 0) -> Callable[[], gym.Env]:
        def _init() -> gym.Env:
            cfg_copy = build_multi_ue_config(
                raw_cfg=raw_cfg,
                episode_slots=args.episode_slots,
                seed=args.seed + seed_offset,
            )
            return Monitor(MultiUENRPuschEnv(cfg_copy))

        return _init

    def make_raw_env() -> MultiUENRPuschEnv:
        return MultiUENRPuschEnv(env_cfg)

    print(
        f"[Multi-UE Setup] UEs={len(env_cfg.ue_profiles)} "
        f"({[u.traffic_type for u in env_cfg.ue_profiles]}), "
        f"Carrier PRBs={env_cfg.total_carrier_prbs}, "
        f"Episode Slots={env_cfg.episode_slots}"
    )

    all_results: Dict[str, Dict[str, Any]] = {}

    # 1. Evaluate Multi-UE Reference Baselines
    sample_env = make_raw_env()
    baseline_policies: List[BaseMultiUEPolicy] = [
        PriorityDGOnlyMultiUEPolicy(sample_env),
        StaticMultiUECGPolicy(sample_env),
        StaticMultiUECGWithDRXPolicy(sample_env),
        TrafficAwareMultiUEPolicy(sample_env),
    ]

    for policy in baseline_policies:
        print(f"[Eval] Running baseline: {policy.name} ...")
        all_results[policy.name] = evaluate_multi_ue_policy(
            policy=policy,
            env_fn=make_raw_env,
            num_episodes=args.eval_episodes,
            base_seed=args.seed + 500,
        )

    # 2. Train & Evaluate Multi-UE PPO Agent
    if not args.skip_ppo:
        print(f"[Train] Training Multi-UE PPO for {total_timesteps:,} timesteps ...")
        vec_env = DummyVecEnv([make_env(seed_offset=i) for i in range(2)])
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

        model = PPO(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=float(ppo_yaml.get("learning_rate", 3e-4)),
            n_steps=int(ppo_yaml.get("n_steps", 1024)),
            batch_size=int(ppo_yaml.get("batch_size", 128)),
            n_epochs=int(ppo_yaml.get("n_epochs", 10)),
            gamma=float(ppo_yaml.get("gamma", 0.99)),
            gae_lambda=float(ppo_yaml.get("gae_lambda", 0.95)),
            clip_range=float(ppo_yaml.get("clip_range", 0.2)),
            ent_coef=float(ppo_yaml.get("ent_coef", 0.01)),
            policy_kwargs={"net_arch": [256, 256]},
            tensorboard_log=os.path.join(args.output_dir, "tb_logs"),
            seed=args.seed,
            verbose=1,
        )

        callback = MultiUETelemetryCallback()
        model.learn(total_timesteps=total_timesteps, callback=callback)

        model_path = os.path.join(args.output_dir, "ppo_multi_ue_scheduler")
        vec_path = os.path.join(args.output_dir, "vec_normalize.pkl")
        model.save(model_path)
        vec_env.save(vec_path)

        # Evaluate trained PPO deterministically
        vec_env.training = False
        vec_env.norm_reward = False
        print("[Eval] Evaluating trained PPO-MultiUE-CG-DRX ...")
        all_results["PPO-MultiUE-CG-DRX"] = evaluate_multi_ue_policy(
            policy=model,
            env_fn=make_raw_env,
            num_episodes=args.eval_episodes,
            base_seed=args.seed + 500,
            vec_normalize=vec_env,
        )

    # 3. Print Summary & Export JSON
    print_multi_ue_comparison_table(all_results)

    out_json = os.path.join(args.output_dir, "multi_ue_benchmark_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"[Saved] Multi-UE benchmark results written to {out_json}")


if __name__ == "__main__":
    main()
