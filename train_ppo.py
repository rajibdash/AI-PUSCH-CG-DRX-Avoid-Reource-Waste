#!/usr/bin/env python3

"""
End-to-End Training & Benchmarking Pipeline for AI-Assisted 5G NR PUSCH
Configured Grant (CG) & DTX/DRX Joint Scheduling (Config-Driven).

Loads the simulation, traffic, reward, predictor and PPO settings from the YAML files
in ``configs/`` (with CLI overrides), optionally pre-trains the GRU/TCN traffic
forecaster, evaluates the non-AI baselines, trains a PPO agent via Stable-Baselines3,
and exports a KPI table and ``benchmark_results.json``.

Usage:
    python train_ppo.py --skip-ppo                         # baselines only
    python train_ppo.py --traffic xr --timesteps 150000
    python train_ppo.py --traffic iiot --train-predictor --timesteps 200000

Author: Rajib Dash
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import gymnasium as gym
import yaml

from src.baselines import get_benchmark_baselines
from src.env.nr_pusch_env import EnvConfig, ForecasterAugmentedEnv, NRPuschCgDrxEnv
from src.env.traffic_models import build_traffic_generator, generate_arrival_trace
from src.models.traffic_predictor import PredictorConfig, TrafficForecasterService
from src.utils.config import apply_overrides, build_env_config, load_config, section_to_dataclass
from src.utils.evaluation import SINGLE_UE_COLUMNS, evaluate_policy, format_table

_PREDICTOR_RUN_KEYS = ("pretrain_slots", "epochs", "batch_size", "pos_weight")


def pretrain_traffic_forecaster(
    cfg: Dict[str, Any], env_cfg: EnvConfig, seed: int
) -> TrafficForecasterService:
    """Train the GRU/TCN forecaster on a synthetic trace of the configured traffic."""
    import torch

    section = dict(cfg.get("predictor", {}))
    run = {key: section.pop(key) for key in _PREDICTOR_RUN_KEYS if key in section}
    torch.manual_seed(seed)
    service = TrafficForecasterService(section_to_dataclass(PredictorConfig, section, "predictor"))

    num_slots = int(run.pop("pretrain_slots", 40_000))
    generator = build_traffic_generator(
        env_cfg.traffic_profile,
        slot_duration_ms=env_cfg.scheduler.slot_duration_ms,
        seed=seed,
        overrides=env_cfg.traffic_params,
    )
    arrivals = generate_arrival_trace(generator, num_slots)
    # Approximate the queue with a constant drain for a realistic buffer feature.
    buffers = arrivals.copy()
    for t in range(1, num_slots):
        buffers[t] = max(0.0, buffers[t - 1] + arrivals[t] - 1500.0)

    print(
        f"[Forecaster] Pre-training {service.cfg.architecture.upper()} on "
        f"{num_slots} {env_cfg.traffic_profile.upper()} slots..."
    )
    history = service.train(service.build_dataset_from_trace(arrivals, buffers), **run)
    print(f"[Forecaster] Final training loss: {history['total_loss'][-1]:.4f}")
    return service


def make_env(
    env_cfg: EnvConfig,
    forecaster: Optional[TrafficForecasterService] = None,
    seed: Optional[int] = None,
) -> gym.Env:
    """Create the environment; each one gets its own forecaster history."""
    env = NRPuschCgDrxEnv(env_cfg, seed=seed)
    return env if forecaster is None else ForecasterAugmentedEnv(env, forecaster.spawn())


def parse_args() -> argparse.Namespace:
    """Define and parse the command line; unset options keep the YAML value."""
    parser = argparse.ArgumentParser(
        description="Train and benchmark AI-Assisted 5G NR PUSCH CG + DTX/DRX Scheduler."
    )
    parser.add_argument(
        "--config", nargs="+", default=[], metavar="YAML",
        help="Extra YAML files merged over the defaults in configs/.",
    )
    parser.add_argument("--traffic", choices=["xr", "iiot", "mmpp"], help="Traffic profile.")
    parser.add_argument("--timesteps", type=int, help="Total PPO training timesteps.")
    parser.add_argument("--episode-slots", type=int, help="Slots per simulation episode.")
    parser.add_argument("--eval-episodes", type=int, help="Evaluation episodes per policy.")
    parser.add_argument("--lr", type=float, help="PPO learning rate.")
    parser.add_argument(
        "--train-predictor", action="store_true",
        help="Pre-train the traffic predictor and feed its forecasts into the observations.",
    )
    parser.add_argument("--predictor-arch", choices=["gru", "tcn"], help="Predictor architecture.")
    parser.add_argument("--seed", type=int, help="Random seed.")
    parser.add_argument("--output-dir", help="Results root; files go to <output-dir>/<traffic>/.")
    parser.add_argument(
        "--skip-ppo", action="store_true", help="Only evaluate the baselines, without PPO."
    )
    return parser.parse_args()


def main() -> None:
    """Evaluate the baselines, train PPO and export the comparison."""
    args = parse_args()
    cfg = apply_overrides(
        load_config(args.config),
        {
            ("traffic", "profile"): args.traffic,
            ("simulation", "seed"): args.seed,
            ("simulation", "episode_slots"): args.episode_slots,
            ("simulation", "eval_episodes"): args.eval_episodes,
            ("simulation", "output_dir"): args.output_dir,
            ("ppo", "total_timesteps"): args.timesteps,
            ("ppo", "learning_rate"): args.lr,
            ("predictor", "architecture"): args.predictor_arch,
        },
    )
    sim = cfg["simulation"]
    seed, episodes = int(sim["seed"]), int(sim["eval_episodes"])
    env_cfg = build_env_config(cfg)
    out_dir = Path(sim["output_dir"]) / env_cfg.traffic_profile
    out_dir.mkdir(parents=True, exist_ok=True)
    # Persist the merged configuration for reproducibility
    (out_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8"
    )
    print(f"[Config] Traffic={env_cfg.traffic_profile} | Slots/episode={env_cfg.episode_slots}")

    # 1. Optional traffic predictor pre-training
    forecaster: Optional[TrafficForecasterService] = None
    if args.train_predictor:
        forecaster = pretrain_traffic_forecaster(cfg, env_cfg, seed)
        forecaster.save(str(out_dir / "traffic_predictor.pt"))

    # 2. Baselines (none of them reads the forecast features)
    print(f"[Eval] Evaluating non-AI baselines ({episodes} episodes each)...")
    results = {
        policy.name: evaluate_policy(policy, lambda: make_env(env_cfg), episodes, seed + 1000)
        for policy in get_benchmark_baselines(env_cfg.scheduler)
    }

    # 3. PPO agent
    if not args.skip_ppo:
        from src.models.ppo_agent import resolve_ppo_config, train_ppo_agent

        ppo_cfg = resolve_ppo_config(cfg.get("ppo"))
        print(f"[Train] Training PPO for {int(ppo_cfg['total_timesteps']):,} timesteps...")
        start = time.time()
        model, normalizer = train_ppo_agent(
            [
                lambda rank=rank: make_env(env_cfg, forecaster, seed + rank)
                for rank in range(int(ppo_cfg["n_envs"]))
            ],
            ppo_cfg,
            out_dir,
            seed=seed,
            eval_env_fn=lambda: make_env(env_cfg, forecaster),
        )
        print(f"[Train] Completed in {time.time() - start:.0f} s")
        label = "PPO" if forecaster is None else f"PPO+{forecaster.cfg.architecture.upper()}"
        results[label] = evaluate_policy(
            model, lambda: make_env(env_cfg, forecaster), episodes, seed + 1000, normalizer
        )

    # 4. Summary and JSON export
    print("\n" + format_table(results, SINGLE_UE_COLUMNS) + "\n")
    results_path = out_dir / "benchmark_results.json"
    results_path.write_text(
        json.dumps(
            {
                "traffic_profile": env_cfg.traffic_profile,
                "episode_slots": env_cfg.episode_slots,
                "eval_episodes": episodes,
                "seed": seed,
                "predictor_enabled": forecaster is not None,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Output] Saved benchmark results to {results_path}")


if __name__ == "__main__":
    main()
