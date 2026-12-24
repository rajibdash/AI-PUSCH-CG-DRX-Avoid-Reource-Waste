#!/usr/bin/env python3

"""
End-to-End Training & Benchmarking Pipeline for AI-Assisted 5G NR PUSCH
Configured Grant (CG) & DTX/DRX Joint Scheduling (Config-Driven).

Loads the simulation, traffic, reward, predictor and PPO settings from the YAML files
in ``configs/`` (with CLI overrides), optionally pre-trains the GRU/TCN traffic
forecaster, evaluates the non-AI baselines, trains a PPO agent via Stable-Baselines3,
and exports a KPI table and ``benchmark_results.json``.

Usage:
    python scripts/train_ppo.py --skip-ppo                         # baselines only
    python scripts/train_ppo.py --traffic xr --timesteps 150000
    python scripts/train_ppo.py --traffic iiot --train-predictor --timesteps 200000

Author: Rajib Dash
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import yaml

# Make the `src` package importable when the script is run from any directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines import get_benchmark_baselines  # noqa: E402
from src.env.nr_pusch_env import make_env  # noqa: E402
from src.models.pretraining import pretrain_traffic_forecaster  # noqa: E402
from src.models.traffic_predictor import TrafficForecasterService  # noqa: E402
from src.utils.config import apply_overrides, build_env_config, load_config  # noqa: E402
from src.utils.evaluation import SINGLE_UE_COLUMNS, evaluate_policy, format_table  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Define and parse the command line; unset options keep the YAML value."""
    parser = argparse.ArgumentParser(
        description="Train and benchmark AI-Assisted 5G NR PUSCH CG + DTX/DRX Scheduler."
    )
    # Configuration files
    parser.add_argument(
        "--config", nargs="+", default=[], metavar="YAML",
        help="Extra YAML files merged over the defaults in configs/.",
    )
    # Overrides of single YAML values
    parser.add_argument("--traffic", choices=["xr", "iiot", "mmpp"], help="Traffic profile.")
    parser.add_argument("--timesteps", type=int, help="Total PPO training timesteps.")
    parser.add_argument("--episode-slots", type=int, help="Slots per simulation episode.")
    parser.add_argument("--eval-episodes", type=int, help="Evaluation episodes per policy.")
    parser.add_argument("--lr", type=float, help="PPO learning rate.")
    parser.add_argument(
        # Optional traffic predictor
        "--train-predictor", action="store_true",
        help="Pre-train the traffic predictor and feed its forecasts into the observations.",
    )
    parser.add_argument("--predictor-arch", choices=["gru", "tcn"], help="Predictor architecture.")
    parser.add_argument("--seed", type=int, help="Random seed.")
    parser.add_argument("--output-dir", help="Results root; files go to <output-dir>/<traffic>/.")
    parser.add_argument(
        # Run mode
        "--skip-ppo", action="store_true", help="Only evaluate the baselines, without PPO."
    )
    return parser.parse_args()


def main() -> None:
    """Evaluate the baselines, train PPO and export the comparison."""
    args = parse_args()
    # Precedence from low to high: default YAML files, --config files, options.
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
        # Evaluation seeds start at seed + 1000 and are never used for training.
        policy.name: evaluate_policy(policy, lambda: make_env(env_cfg), episodes, seed + 1000)
        for policy in get_benchmark_baselines(env_cfg.scheduler)
    }

    # 3. PPO agent
    if not args.skip_ppo:
        # Imported here because Stable-Baselines3 is only needed for training.
        from src.models.ppo_agent import resolve_ppo_config, train_ppo_agent

        ppo_cfg = resolve_ppo_config(cfg.get("ppo"))
        print(f"[Train] Training PPO for {int(ppo_cfg['total_timesteps']):,} timesteps...")
        start = time.time()
        model, normalizer = train_ppo_agent(
            [
                # A different seed per environment makes their experience diverse.
                lambda rank=rank: make_env(env_cfg, forecaster, seed + rank)
                for rank in range(int(ppo_cfg["n_envs"]))
            ],
            ppo_cfg,
            out_dir,
            seed=seed,
            eval_env_fn=lambda: make_env(env_cfg, forecaster),
        )
        print(f"[Train] Completed in {time.time() - start:.0f} s")
        # Name the agent after its predictor, e.g. "PPO+GRU".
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
