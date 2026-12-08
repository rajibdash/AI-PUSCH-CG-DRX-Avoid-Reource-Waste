#!/usr/bin/env python3

"""
End-to-End Training & Benchmarking Pipeline for AI-Assisted 5G NR PUSCH
Configured Grant (CG) & DTX/DRX Joint Scheduling (Config-Driven).

Loads simulation, traffic, reward, predictor, and PPO hyperparameters directly
from ``configs/default.yaml`` (with CLI overrides), optionally pre-trains the
GRU/TCN traffic forecaster, evaluates non-AI baselines, trains a PPO agent via
Stable-Baselines3, and exports KPI tables and ``benchmark_results.json``.

Usage:
    python train_ppo.py --config configs/default.yaml --traffic xr --timesteps 150000
    python train_ppo.py --config configs/default.yaml --traffic iiot --train-predictor --timesteps 200000
"""

from __future__ import annotations

import argparse
import json
import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import yaml

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False

from src.agents.baselines import get_all_baselines
from src.env.mac_scheduler import PowerModelConfig, SchedulerConfig
from src.env.nr_pusch_env import EnvConfig, NRPuschCgDrxEnv, RewardWeights
from src.env.traffic_models import (
    IIoTConfig,
    MMPPConfig,
    XRConfig,
    build_traffic_generator,
)
from src.models.traffic_predictor import PredictorConfig, TrafficForecasterService


# =====================================================================
# Configuration Loader & Builders
# =====================================================================

def load_yaml_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration from disk."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    return cfg


def apply_cli_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Apply optional command-line overrides on top of loaded YAML settings."""
    merged = deepcopy(cfg)

    merged.setdefault("simulation", {})
    merged.setdefault("traffic", {})
    merged.setdefault("predictor", {})
    merged.setdefault("ppo", {})

    if args.traffic is not None:
        merged["traffic"]["profile"] = args.traffic
    if args.seed is not None:
        merged["simulation"]["seed"] = args.seed
    if args.episode_slots is not None:
        merged["simulation"]["episode_slots"] = args.episode_slots
    if args.eval_episodes is not None:
        merged["simulation"]["eval_episodes"] = args.eval_episodes
    if args.timesteps is not None:
        merged["ppo"]["total_timesteps"] = args.timesteps
    if args.lr is not None:
        merged["ppo"]["learning_rate"] = args.lr
    if args.predictor_arch is not None:
        merged["predictor"]["arch"] = args.predictor_arch
    if args.output_dir is not None:
        merged["simulation"]["output_dir"] = args.output_dir

    return merged


def build_env_config(cfg: Dict[str, Any]) -> EnvConfig:
    """Construct ``EnvConfig`` and nested sub-configs from parsed YAML dictionary."""
    sim_cfg = cfg.get("simulation", {})
    phy_cfg = cfg.get("phy", {})
    mac_cfg = cfg.get("mac", {})
    pwr_cfg = cfg.get("power_model", {})
    rew_cfg = cfg.get("reward_weights", {})
    trf_cfg = cfg.get("traffic", {})

    sched_config = SchedulerConfig(
        total_prbs=int(phy_cfg.get("total_prbs", 106)),
        slot_duration_ms=float(phy_cfg.get("slot_duration_ms", 0.5)),
        dmrs_overhead_ratio=float(phy_cfg.get("dmrs_overhead_ratio", 0.143)),
        max_harq_retx=int(phy_cfg.get("max_harq_retx", 3)),
        autonomous_tx=bool(mac_cfg.get("autonomous_tx", True)),
        cg_periodicities=tuple(mac_cfg.get("cg_periodicities", [1, 2, 4, 8, 16, 32])),
        cg_prb_options=tuple(mac_cfg.get("cg_prb_options", [0, 8, 16, 32, 64, 106])),
        cg_rep_options=tuple(mac_cfg.get("cg_rep_options", [1, 2, 4])),
        mcs_offset_options=tuple(mac_cfg.get("mcs_offset_options", [-4, -2, 0, 2])),
        drx_on_duration_options=tuple(mac_cfg.get("drx_on_duration_options", [1, 2, 4, 8])),
        drx_inactivity_options=tuple(mac_cfg.get("drx_inactivity_options", [0, 2, 4, 8, 16])),
        drx_long_cycle_options=tuple(mac_cfg.get("drx_long_cycle_options", [8, 16, 32, 64])),
        cell_dtx_cycle_options=tuple(mac_cfg.get("cell_dtx_cycle_options", [0, 8, 16, 32])),
        harq_rtt_timer_slots=int(mac_cfg.get("harq_rtt_timer_slots", 4)),
        harq_retx_timer_slots=int(mac_cfg.get("harq_retx_timer_slots", 4)),
        sr_periodicity_slots=int(mac_cfg.get("sr_periodicity_slots", 4)),
        dg_grant_delay_slots=int(mac_cfg.get("dg_grant_delay_slots", 4)),
    )

    power_config = PowerModelConfig(
        p_ue_tx_mw=float(pwr_cfg.get("p_ue_tx_mw", 280.0)),
        p_ue_rx_mw=float(pwr_cfg.get("p_ue_rx_mw", 110.0)),
        p_ue_light_sleep_mw=float(pwr_cfg.get("p_ue_light_sleep_mw", 18.0)),
        p_ue_deep_sleep_mw=float(pwr_cfg.get("p_ue_deep_sleep_mw", 2.5)),
        p_gnb_active_w=float(pwr_cfg.get("p_gnb_active_w", 120.0)),
        p_gnb_micro_sleep_w=float(pwr_cfg.get("p_gnb_micro_sleep_w", 38.0)),
        e_ue_wake_transition_mj=float(pwr_cfg.get("e_ue_wake_transition_mj", 0.35)),
    )

    reward_weights = RewardWeights(
        w_throughput=float(rew_cfg.get("w_throughput", 1.0)),
        w_latency=float(rew_cfg.get("w_latency", 1.5)),
        w_drop=float(rew_cfg.get("w_drop", 5.0)),
        w_ue_energy=float(rew_cfg.get("w_ue_energy", 0.8)),
        w_gnb_energy=float(rew_cfg.get("w_gnb_energy", 0.4)),
        w_cg_idle=float(rew_cfg.get("w_cg_idle", 0.6)),
        w_prb_waste=float(rew_cfg.get("w_prb_waste", 0.7)),
    )

    xr_raw = trf_cfg.get("xr", {})
    xr_config = XRConfig(
        fps=float(xr_raw.get("fps", 60.0)),
        mean_frame_bytes=float(xr_raw.get("mean_frame_bytes", 12500.0)),
        std_frame_bytes=float(xr_raw.get("std_frame_bytes", 2500.0)),
        min_frame_bytes=int(xr_raw.get("min_frame_bytes", 4000)),
        max_frame_bytes=int(xr_raw.get("max_frame_bytes", 25000)),
        jitter_std_ms=float(xr_raw.get("jitter_std_ms", 2.0)),
        jitter_max_ms=float(xr_raw.get("jitter_max_ms", 4.0)),
        pdb_ms=float(xr_raw.get("pdb_ms", 10.0)),
    )

    iiot_raw = trf_cfg.get("iiot", {})
    iiot_config = IIoTConfig(
        period_ms=float(iiot_raw.get("period_ms", 5.0)),
        deterministic_bytes=int(iiot_raw.get("deterministic_bytes", 256)),
        alarm_prob_per_slot=float(iiot_raw.get("alarm_prob_per_slot", 0.005)),
        alarm_bytes=int(iiot_raw.get("alarm_bytes", 1024)),
        pdb_ms=float(iiot_raw.get("pdb_ms", 2.0)),
    )

    mmpp_raw = trf_cfg.get("mmpp", {})
    mmpp_config = MMPPConfig(
        p_low_to_high=float(mmpp_raw.get("p_low_to_high", 0.01)),
        p_high_to_low=float(mmpp_raw.get("p_high_to_low", 0.08)),
        lambda_low_pkts_per_slot=float(mmpp_raw.get("lambda_low_pkts_per_slot", 0.02)),
        lambda_high_pkts_per_slot=float(mmpp_raw.get("lambda_high_pkts_per_slot", 0.45)),
        mean_pkt_bytes=float(mmpp_raw.get("mean_pkt_bytes", 1200.0)),
        pdb_ms=float(mmpp_raw.get("pdb_ms", 15.0)),
    )

    return EnvConfig(
        episode_slots=int(sim_cfg.get("episode_slots", 2000)),
        traffic_profile=str(trf_cfg.get("profile", "xr")),
        mean_sinr_db=float(phy_cfg.get("mean_sinr_db", 14.0)),
        sinr_std_db=float(phy_cfg.get("sinr_std_db", 3.5)),
        sinr_ar1_rho=float(phy_cfg.get("sinr_ar1_rho", 0.92)),
        scheduler=sched_config,
        power=power_config,
        reward_weights=reward_weights,
        xr_config=xr_config,
        iiot_config=iiot_config,
        mmpp_config=mmpp_config,
    )


def build_predictor_config(cfg: Dict[str, Any], env_cfg: EnvConfig) -> PredictorConfig:
    """Construct ``PredictorConfig`` from YAML dictionary."""
    pred_cfg = cfg.get("predictor", {})
    return PredictorConfig(
        arch=str(pred_cfg.get("arch", "gru")),
        window_size=int(pred_cfg.get("window_size", 32)),
        horizon=int(pred_cfg.get("horizon", 8)),
        hidden_dim=int(pred_cfg.get("hidden_dim", 64)),
        num_layers=int(pred_cfg.get("num_layers", 2)),
        dropout=float(pred_cfg.get("dropout", 0.1)),
        learning_rate=float(pred_cfg.get("learning_rate", 1e-3)),
        batch_size=int(pred_cfg.get("batch_size", 64)),
        epochs=int(pred_cfg.get("epochs", 15)),
        max_bytes_norm=float(pred_cfg.get("max_bytes_norm", 25000.0)),
        slot_duration_ms=env_cfg.scheduler.slot_duration_ms,
    )


# =====================================================================
# Optional Traffic Forecaster Wrapper & Pre-training
# =====================================================================

class ForecasterAugmentedEnv(gym.Wrapper):
    """
    Wraps ``NRPuschCgDrxEnv`` to replace heuristic arrival estimates in slots
    11..13 of the observation vector with real-time GRU/TCN burst probabilities
    and normalized predicted arrival volume.
    """

    def __init__(self, env: NRPuschCgDrxEnv, forecaster: TrafficForecasterService) -> None:
        super().__init__(env)
        self.forecaster = forecaster

    def reset(self, **kwargs: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self.forecaster.reset_buffer()
        return self._augment_obs(obs), info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        arrived_bytes = float(info.get("arrived_bytes", 0.0))
        buffer_bytes = float(info.get("buffer_bytes", 0.0))
        self.forecaster.observe_slot(arrived_bytes=arrived_bytes, buffer_bytes=buffer_bytes)
        return self._augment_obs(obs), reward, terminated, truncated, info

    def _augment_obs(self, obs: np.ndarray) -> np.ndarray:
        probs, pred_bytes = self.forecaster.predict_next()
        out = obs.copy()
        # Inject multi-horizon burst probabilities into slots [11, 12] and volume into [13]
        if len(probs) >= 1:
            out[11] = float(np.clip(probs[0], 0.0, 1.0))
        if len(probs) >= 4:
            out[12] = float(np.clip(np.max(probs[:4]), 0.0, 1.0))
        elif len(probs) >= 1:
            out[12] = float(np.clip(np.max(probs), 0.0, 1.0))
        out[13] = float(np.clip(pred_bytes / 25000.0, 0.0, 2.0))
        return out


def pretrain_traffic_forecaster(
    cfg: Dict[str, Any],
    env_cfg: EnvConfig,
    seed: int,
) -> TrafficForecasterService:
    """
    Generate synthetic slot arrival traces using the configured traffic generator
    and train the GRU or TCN multi-horizon forecaster.
    """
    pred_raw = cfg.get("predictor", {})
    pred_cfg = build_predictor_config(cfg, env_cfg)
    pretrain_slots = int(pred_raw.get("pretrain_slots", 40000))

    rng = np.random.default_rng(seed)
    gen = build_traffic_generator(
        profile=env_cfg.traffic_profile,
        rng=rng,
        slot_duration_ms=env_cfg.scheduler.slot_duration_ms,
        xr_cfg=env_cfg.xr_config,
        iiot_cfg=env_cfg.iiot_config,
        mmpp_cfg=env_cfg.mmpp_config,
    )

    arrivals = np.zeros(pretrain_slots, dtype=np.float32)
    buffers = np.zeros(pretrain_slots, dtype=np.float32)
    sim_buf = 0.0

    for t in range(pretrain_slots):
        pkts = gen.step(t)
        arr_b = float(sum(p.size_bytes for p in pkts))
        arrivals[t] = arr_b
        # Approximate queue drain for realistic buffer feature distribution
        sim_buf = max(0.0, sim_buf + arr_b - 1500.0)
        buffers[t] = sim_buf

    service = TrafficForecasterService(pred_cfg)
    print(
        f"[Forecaster] Pre-training {pred_cfg.arch.upper()} predictor on "
        f"{pretrain_slots} {env_cfg.traffic_profile.upper()} slots..."
    )
    history = service.fit_from_trace(arrivals, buffers, verbose=True)
    final_loss = history["val_loss"][-1] if history["val_loss"] else float("nan")
    print(f"[Forecaster] Pre-training complete | Final Val Loss: {final_loss:.4f}
")
    return service


# =====================================================================
# TensorBoard Telemetry Callback
# =====================================================================

if SB3_AVAILABLE:
    class PuschTelemetryCallback(BaseCallback):
        """Logs domain-specific 5G PUSCH, CG waste, latency, and energy KPIs to TensorBoard."""

        def __init__(self, verbose: int = 0) -> None:
            super().__init__(verbose)
            self._ep_summaries: List[Dict[str, float]] = []

        def _on_step(self) -> bool:
            infos = self.locals.get("infos", [])
            for info in infos:
                if "episode_summary" in info:
                    summary = info["episode_summary"]
                    self._ep_summaries.append(summary)
                    for key, val in summary.items():
                        if isinstance(val, (int, float)) and np.isfinite(val):
                            self.logger.record(f"pusch/{key}", float(val))
            return True


# =====================================================================
# Evaluation Helper
# =====================================================================

def evaluate_policy(
    policy: Any,
    env_cfg: EnvConfig,
    n_episodes: int = 5,
    base_seed: int = 1000,
    vec_normalize: Optional[Any] = None,
    forecaster: Optional[TrafficForecasterService] = None,
) -> Dict[str, float]:
    """
    Evaluate a policy (SB3 PPO model or baseline policy) across ``n_episodes``
    with deterministic seeds and return mean KPIs.
    """
    summaries: List[Dict[str, float]] = []
    ep_rewards: List[float] = []

    for ep in range(n_episodes):
        raw_env = NRPuschCgDrxEnv(env_cfg)
        env: gym.Env = ForecasterAugmentedEnv(raw_env, forecaster) if forecaster is not None else raw_env
        obs, _ = env.reset(seed=base_seed + ep)

        if hasattr(policy, "reset"):
            policy.reset()

        done = False
        total_reward = 0.0
        last_info: Dict[str, Any] = {}

        while not done:
            if vec_normalize is not None:
                obs_norm = vec_normalize.normalize_obs(obs[np.newaxis, :])[0]
                action, _ = policy.predict(obs_norm, deterministic=True)
            else:
                action, _ = policy.predict(obs, deterministic=True)

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            last_info = info
            done = terminated or truncated

        ep_rewards.append(total_reward)
        if "episode_summary" in last_info:
            summaries.append(last_info["episode_summary"])

    agg: Dict[str, float] = {
        "mean_episode_reward": float(np.mean(ep_rewards)),
        "std_episode_reward": float(np.std(ep_rewards)),
    }
    if summaries:
        keys = summaries[0].keys()
        for k in keys:
            vals = [s[k] for s in summaries if isinstance(s[k], (int, float)) and np.isfinite(s[k])]
            if vals:
                agg[k] = float(np.mean(vals))
    return agg


def print_benchmark_table(results: Dict[str, Dict[str, float]]) -> None:
    """Print a clean comparison table of key 5G PUSCH, CG waste, and energy KPIs."""
    header = (
        f"{'Policy':<24} | {'Reward':>8} | {'Goodput(Mbps)':>13} | "
        f"{'P99 Lat(ms)':>11} | {'Drop(%)':>7} | {'CG Idle(%)':>10} | "
        f"{'PRB Util(%)':>11} | {'PRB Waste(%)':>12} | {'UE Sleep(%)':>11} | {'UE mJ/MB':>9}"
    )
    print("
" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        print(
            f"{name:<24} | "
            f"{m.get('mean_episode_reward', 0.0):>8.1f} | "
            f"{m.get('goodput_mbps', 0.0):>13.3f} | "
            f"{m.get('latency_p99_ms', 0.0):>11.2f} | "
            f"{m.get('packet_drop_rate', 0.0) * 100.0:>7.2f} | "
            f"{m.get('cg_idle_ratio', 0.0) * 100.0:>10.2f} | "
            f"{m.get('prb_utilization_efficiency', 0.0) * 100.0:>11.2f} | "
            f"{m.get('prb_waste_ratio', 0.0) * 100.0:>12.2f} | "
            f"{m.get('ue_sleep_ratio', 0.0) * 100.0:>11.2f} | "
            f"{m.get('ue_energy_per_mb_mj', 0.0):>9.2f}"
        )
    print("=" * len(header) + "
")


# =====================================================================
# Main Pipeline
# =====================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and benchmark AI-Assisted 5G NR PUSCH CG + DTX/DRX Scheduler."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--traffic",
        type=str,
        default=None,
        choices=["xr", "iiot", "mmpp"],
        help="Override traffic profile from config.",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help="Override total PPO training timesteps from config.",
    )
    parser.add_argument(
        "--episode-slots",
        type=int,
        default=None,
        help="Override slots per simulation episode from config.",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=None,
        help="Override number of evaluation episodes per policy.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override PPO learning rate from config.",
    )
    parser.add_argument(
        "--train-predictor",
        action="store_true",
        help="Pre-train the GRU/TCN traffic predictor and feed forecasts into the RL observation space.",
    )
    parser.add_argument(
        "--predictor-arch",
        type=str,
        default=None,
        choices=["gru", "tcn"],
        help="Override traffic predictor neural architecture ('gru' or 'tcn').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed from config.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory for checkpoints, logs, and benchmark JSON.",
    )
    parser.add_argument(
        "--skip-ppo",
        action="store_true",
        help="Only run and compare baseline policies without training PPO.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_cfg = load_yaml_config(args.config)
    cfg = apply_cli_overrides(raw_cfg, args)

    sim_cfg = cfg.get("simulation", {})
    ppo_cfg = cfg.get("ppo", {})
    seed = int(sim_cfg.get("seed", 42))
    eval_episodes = int(sim_cfg.get("eval_episodes", 5))
    base_out_dir = str(sim_cfg.get("output_dir", "results"))

    env_cfg = build_env_config(cfg)
    out_dir = os.path.join(base_out_dir, env_cfg.traffic_profile)
    os.makedirs(out_dir, exist_ok=True)

    # Persist effective merged config for exact reproducibility
    with open(os.path.join(out_dir, "resolved_config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print(
        f"[Config] Loaded '{args.config}' | Profile: {env_cfg.traffic_profile.upper()} | "
        f"Slots/Ep: {env_cfg.episode_slots} | AutonomousTx: {env_cfg.scheduler.autonomous_tx}"
    )

    # 1. Optional GRU/TCN Traffic Predictor Pre-training
    forecaster: Optional[TrafficForecasterService] = None
    if args.train_predictor:
        forecaster = pretrain_traffic_forecaster(cfg, env_cfg, seed=seed)
        forecaster_path = os.path.join(
            out_dir, f"traffic_predictor_{cfg['predictor'].get('arch', 'gru')}.pt"
        )
        forecaster.save(forecaster_path)
        print(f"[Forecaster] Saved weights to {forecaster_path}")

    all_results: Dict[str, Dict[str, float]] = {}

    # 2. Evaluate Baseline Policies
    print(f"[Eval] Evaluating non-AI baselines ({eval_episodes} episodes each)...")
    baselines = get_all_baselines(env_cfg.scheduler)
    for b_name, b_policy in baselines.items():
        all_results[b_name] = evaluate_policy(
            b_policy,
            env_cfg,
            n_episodes=eval_episodes,
            base_seed=seed + 1000,
            forecaster=forecaster,
        )

    # 3. Train & Evaluate PPO Agent
    if not args.skip_ppo:
        if not SB3_AVAILABLE:
            raise ImportError(
                "stable-baselines3 is not installed. Install requirements.txt or pass --skip-ppo."
            )

        total_timesteps = int(ppo_cfg.get("total_timesteps", 150000))
        eval_freq = int(ppo_cfg.get("eval_freq", 10000))

        def make_env(rank: int) -> Any:
            def _init() -> gym.Env:
                base_env = NRPuschCgDrxEnv(env_cfg)
                wrapped: gym.Env = (
                    ForecasterAugmentedEnv(base_env, forecaster)
                    if forecaster is not None
                    else base_env
                )
                mon = Monitor(wrapped)
                mon.reset(seed=seed + rank)
                return mon
            return _init

        train_vec_env = DummyVecEnv([make_env(0)])
        train_vec_env = VecNormalize(
            train_vec_env,
            norm_obs=bool(ppo_cfg.get("norm_obs", True)),
            norm_reward=bool(ppo_cfg.get("norm_reward", True)),
            clip_obs=10.0,
        )

        eval_vec_env = DummyVecEnv([make_env(99)])
        eval_vec_env = VecNormalize(
            eval_vec_env,
            norm_obs=bool(ppo_cfg.get("norm_obs", True)),
            norm_reward=False,
            training=False,
        )

        net_arch = list(ppo_cfg.get("net_arch", [128, 128]))
        policy_kwargs = dict(net_arch=dict(pi=net_arch, vf=net_arch))

        model = PPO(
            policy="MlpPolicy",
            env=train_vec_env,
            learning_rate=float(ppo_cfg.get("learning_rate", 3e-4)),
            n_steps=int(ppo_cfg.get("n_steps", 2048)),
            batch_size=int(ppo_cfg.get("batch_size", 256)),
            n_epochs=int(ppo_cfg.get("n_epochs", 10)),
            gamma=float(ppo_cfg.get("gamma", 0.99)),
            gae_lambda=float(ppo_cfg.get("gae_lambda", 0.95)),
            clip_range=float(ppo_cfg.get("clip_range", 0.2)),
            ent_coef=float(ppo_cfg.get("ent_coef", 0.015)),
            vf_coef=float(ppo_cfg.get("vf_coef", 0.5)),
            max_grad_norm=float(ppo_cfg.get("max_grad_norm", 0.5)),
            policy_kwargs=policy_kwargs,
            tensorboard_log=os.path.join(out_dir, "tb_logs"),
            seed=seed,
            verbose=1,
        )

        telemetry_cb = PuschTelemetryCallback()
        eval_cb = EvalCallback(
            eval_vec_env,
            best_model_save_path=os.path.join(out_dir, "best_model"),
            log_path=os.path.join(out_dir, "eval_logs"),
            eval_freq=max(eval_freq, 1024),
            n_eval_episodes=3,
            deterministic=True,
            render=False,
        )

        t0 = time.time()
        print(
            f"[Train] Training PPO agent for {total_timesteps} timesteps "
            f"(lr={ppo_cfg.get('learning_rate', 3e-4)}, net_arch={net_arch})..."
        )
        model.learn(total_timesteps=total_timesteps, callback=[telemetry_cb, eval_cb])
        elapsed = time.time() - t0
        print(f"[Train] Completed in {elapsed:.1f}s.")

        model_path = os.path.join(out_dir, "ppo_pusch_cg_drx.zip")
        vecnorm_path = os.path.join(out_dir, "vec_normalize.pkl")
        model.save(model_path)
        train_vec_env.save(vecnorm_path)

        # Sync running obs normalization statistics for evaluation
        train_vec_env.training = False
        train_vec_env.norm_reward = False
        agent_label = (
            f"PPO + {cfg['predictor'].get('arch', 'gru').upper()}"
            if forecaster is not None
            else "PPO (AI-CG-DRX)"
        )
        all_results[agent_label] = evaluate_policy(
            model,
            env_cfg,
            n_episodes=eval_episodes,
            base_seed=seed + 1000,
            vec_normalize=train_vec_env,
            forecaster=forecaster,
        )

    # 4. Print Summary & Export JSON
    print_benchmark_table(all_results)

    results_json_path = os.path.join(out_dir, "benchmark_results.json")
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config_source": args.config,
                "traffic_profile": env_cfg.traffic_profile,
                "episode_slots": env_cfg.episode_slots,
                "autonomous_tx": env_cfg.scheduler.autonomous_tx,
                "predictor_enabled": forecaster is not None,
                "results": all_results,
            },
            f,
            indent=2,
        )
    print(f"[Output] Saved benchmark results to {results_json_path}")


if __name__ == "__main__":
    main()
