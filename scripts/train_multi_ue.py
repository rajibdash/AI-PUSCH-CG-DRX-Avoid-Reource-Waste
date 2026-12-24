#!/usr/bin/env python3

"""
Multi-UE Benchmark & PPO Training Runner for Joint CG & DTX/DRX Scheduling.

Evaluates multi-UE reference policies (Priority DG-Only, Static Multi-UE CG,
Static Multi-UE CG + C-DRX, and Traffic-Aware Multi-UE Heuristic) against a
trained Stable-Baselines3 PPO agent on the shared-carrier MultiUENRPuschEnv.

Author: Rajib Dash
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

# Make the `src` package importable when the script is run from any directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines.multi_ue import get_multi_ue_baselines  # noqa: E402
from src.env.multi_ue_env import MultiUENRPuschEnv  # noqa: E402
from src.utils.config import apply_overrides, build_multi_ue_config, load_config  # noqa: E402
from src.utils.evaluation import MULTI_UE_COLUMNS, evaluate_policy, format_table  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Define and parse the command line; unset options keep the YAML value."""
    parser = argparse.ArgumentParser(
        description="Multi-UE Benchmark & PPO Trainer for 5G NR PUSCH CG + DTX/DRX"
    )
    # Configuration files
    parser.add_argument(
        "--config", nargs="+", default=[], metavar="YAML",
        help="Extra YAML files merged over the defaults in configs/.",
    )
    # Overrides of single YAML values
    parser.add_argument("--timesteps", type=int, help="Total PPO training timesteps.")
    parser.add_argument("--episode-slots", type=int, help="Slots per simulation episode.")
    parser.add_argument("--eval-episodes", type=int, help="Evaluation episodes per policy.")
    parser.add_argument("--seed", type=int, help="Random seed.")
    parser.add_argument(
        # Outputs and run mode
        "--output-dir", default="results/multi_ue",
        help="Directory for the model, logs and benchmark JSON.",
    )
    parser.add_argument(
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
            ("simulation", "seed"): args.seed,
            ("simulation", "episode_slots"): args.episode_slots,
            ("simulation", "eval_episodes"): args.eval_episodes,
            ("ppo_multi_ue", "total_timesteps"): args.timesteps,
        },
    )
    seed = int(cfg["simulation"]["seed"])
    episodes = int(cfg["simulation"]["eval_episodes"])
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def make_env(env_seed: Optional[int] = None) -> MultiUENRPuschEnv:
        """Create an environment with its own copy of the configuration."""
        return MultiUENRPuschEnv(build_multi_ue_config(cfg, seed=env_seed))

    # Only used to read the fleet size and the codebooks.
    sample_env = make_env()
    print(
        f"[Multi-UE Setup] UEs={[p.traffic_type for p in sample_env.cfg.ue_profiles]}, "
        f"Carrier PRBs={sample_env.cfg.total_carrier_prbs}, "
        f"Episode Slots={sample_env.cfg.episode_slots}"
    )

    # 1. Reference baselines
    results: Dict[str, Dict[str, Any]] = {}
    # All policies are evaluated on the same seeds, which training never uses.
    for policy in get_multi_ue_baselines(sample_env):
        print(f"[Eval] Running baseline: {policy.name} ...")
        results[policy.name] = evaluate_policy(policy, make_env, episodes, seed + 500)

    # 2. PPO agent
    if not args.skip_ppo:
        # Imported here so that --skip-ppo does not load PyTorch.
        from src.models.ppo_agent import resolve_ppo_config, train_ppo_agent
        from src.models.shared_ue_policy import SharedUEPolicy

        ppo_cfg = resolve_ppo_config(cfg.get("ppo"), cfg.get("ppo_multi_ue"))
        print(f"[Train] Training multi-UE PPO for {int(ppo_cfg['total_timesteps']):,} timesteps ...")
        model, normalizer = train_ppo_agent(
            # A different seed per environment makes their experience diverse.
            [lambda rank=rank: make_env(seed + rank) for rank in range(int(ppo_cfg["n_envs"]))],
            ppo_cfg,
            out_dir,
            seed=seed,
            # One network for all UEs learns faster than a flat MLP over 32 actions.
            policy=SharedUEPolicy,
            policy_kwargs={
                "num_ues": sample_env.num_ues,
                "per_ue_dim": sample_env.per_ue_obs_dim,
                "hidden": int(ppo_cfg["net_arch"][0]),
            },
        )
        results["PPO-MultiUE-CG-DRX"] = evaluate_policy(
            model, make_env, episodes, seed + 500, normalizer
        )

    # 3. Summary and JSON export
    print("\n" + format_table(results, MULTI_UE_COLUMNS) + "\n")
    out_json = out_dir / "multi_ue_benchmark_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Saved] Multi-UE benchmark results written to {out_json}")


if __name__ == "__main__":
    main()
