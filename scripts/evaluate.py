#!/usr/bin/env python3

"""
Benchmark the baselines, and optionally a trained PPO agent, and generate all figures.

Writes ``benchmark_results.json`` and the PNG figures (CG waste breakdown, latency /
energy trade-off, KPI dashboard, latency CDF and slot trace) to the output directory.

Author: Rajib Dash
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

# Make the `src` package importable when the script is run from any directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

# Render to files without a display; must be set before pyplot is imported.
matplotlib.use("Agg")

from src.baselines import get_benchmark_baselines, get_readme_baselines  # noqa: E402
from src.env.nr_pusch_env import make_env  # noqa: E402
from src.models.traffic_predictor import TrafficForecasterService  # noqa: E402
from src.utils.config import apply_overrides, build_env_config, load_config  # noqa: E402
from src.utils.evaluation import SINGLE_UE_COLUMNS, evaluate_policy, format_table  # noqa: E402
from src.visualization.plotting import generate_all_plots  # noqa: E402
from src.visualization.visualizer import plot_latency_cdf, plot_slot_trace, record_trace  # noqa: E402


class _NormalizedPolicy:
    """Apply the training-time observation normalization before the PPO policy."""

    def __init__(self, model: Any, normalizer: Any) -> None:
        """Store the PPO model and its frozen observation normalizer."""
        self.model, self.normalizer = model, normalizer

    def predict(self, obs: Any, deterministic: bool = True) -> Any:
        """
        Normalize the raw observation, then query the PPO model.

        Args:
            obs: raw observation
            deterministic: True selects the most likely action
        """
        return self.model.predict(self.normalizer.normalize_obs(obs), deterministic=deterministic)


def main() -> None:
    """Evaluate all policies, write the KPI JSON and render the figures."""
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--config", nargs="+", default=[], metavar="YAML")
    parser.add_argument("--traffic", choices=["xr", "iiot", "mmpp"])
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--model-dir", help="Directory written by train_ppo.py, e.g. results/xr, to include PPO."
    )
    parser.add_argument(
        "--predictor", help="Predictor checkpoint; required if PPO was trained with one."
    )
    parser.add_argument("--readme-baselines-only", action="store_true")
    parser.add_argument("--output-dir", help="Default: <output_dir>/<traffic>/evaluation")
    args = parser.parse_args()

    # Precedence from low to high: default YAML files, --config files, options.
    cfg = apply_overrides(
        load_config(args.config),
        {
            ("traffic", "profile"): args.traffic,
            ("simulation", "seed"): args.seed,
            ("simulation", "eval_episodes"): args.episodes,
        },
    )
    sim = cfg["simulation"]
    env_cfg = build_env_config(cfg)
    seed, episodes = int(sim["seed"]), int(sim["eval_episodes"])
    out = Path(args.output_dir or Path(sim["output_dir"]) / env_cfg.traffic_profile / "evaluation")
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    # 1. Collect the policies: baselines and, if given, the trained agent.
    get_baselines = get_readme_baselines if args.readme_baselines_only else get_benchmark_baselines
    policies: Dict[str, Any] = {p.name: p for p in get_baselines(env_cfg.scheduler)}
    forecaster = TrafficForecasterService.load(args.predictor) if args.predictor else None
    if args.model_dir:
        from src.models.ppo_agent import load_ppo_agent

        model, normalizer = load_ppo_agent(args.model_dir, lambda: make_env(env_cfg, forecaster))
        name = "PPO" if forecaster is None else f"PPO+{forecaster.cfg.architecture.upper()}"
        policies[name] = _NormalizedPolicy(model, normalizer)

    # 2. Evaluate all of them on the same seeds and collect every packet delay.
    results: Dict[str, Dict[str, Any]] = {}
    delays: Dict[str, List[float]] = {}
    for name, policy in policies.items():
        delays[name] = []
        results[name] = evaluate_policy(
            policy, lambda: make_env(env_cfg, forecaster), episodes, seed + 1000,
            delays_ms=delays[name],
        )
    print(format_table(results, SINGLE_UE_COLUMNS))

    # 3. Save the KPIs in the format that plotting.py reads.
    results_path = out / "benchmark_results.json"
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

    # 4. Draw the figures: KPI charts, latency CDF and one slot trace.
    files = generate_all_plots(results_path, figures)
    env = make_env(env_cfg, forecaster)
    pdb_ms = env.unwrapped.sim.traffic[0].pdb_ms
    files.append(plot_latency_cdf(delays, pdb_ms, figures / "fig4_latency_cdf.png"))
    traced = list(policies)[-1]  # The PPO agent if given, otherwise the adaptive heuristic
    files.append(
        plot_slot_trace(
            record_trace(env, policies[traced], seed=seed + 1000),
            figures / "fig5_slot_trace.png",
            env_cfg.scheduler.slot_duration_ms,
            title=f"Slot-Level Scheduling Trace: {traced} ({env_cfg.traffic_profile.upper()})",
        )
    )
    for path in [results_path, *files]:
        print(f"[Output] {path}")


if __name__ == "__main__":
    main()
