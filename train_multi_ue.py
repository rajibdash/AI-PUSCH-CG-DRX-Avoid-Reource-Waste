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
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.env.multi_ue_env import MultiUENRPuschEnv
from src.utils.config import apply_overrides, build_multi_ue_config, load_config
from src.utils.evaluation import MULTI_UE_COLUMNS, evaluate_policy, format_table


# =====================================================================
# 1. Multi-UE Baseline Policies
# =====================================================================


class BaseMultiUEPolicy:
    """Base interface compatible with Stable-Baselines3 .predict()."""

    name: str = "BaseMultiUE"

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
        ue_obs = obs[: k * d].reshape(k, d)
        cell_obs = obs[k * d :]
        return ue_obs, cell_obs

    def _encode_actions(
        self,
        per_ue_tuples: List[Tuple[int, int, int, int, int]],
        cell_dtx_idx: int,
        cell_drx_idx: int,
    ) -> np.ndarray:
        """Flatten K per-UE 5-tuples plus both cell indices into a MultiDiscrete array."""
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
        """Return (action, state) like a Stable-Baselines3 model."""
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
        """Return the fixed CG-disabled action."""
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
        """Give every UE the largest PRB choice within an equal share of the carrier."""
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
        """Return the fixed always-on CG action."""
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
        """Select the moderate DRX profile and the shortest cell periods."""
        super().__init__(env)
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
        """Return the fixed CG + DRX action."""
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
        """Allocate CG PRBs in order of urgency until the carrier budget is used up."""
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

        # Let the cell sleep in both directions when no UE has active backlog
        cell_dtx_idx = cell_drx_idx = 0
        if not any_backlog:
            cell_dtx_idx = min(2, len(self.cfg.cell_dtx_period_choices) - 1)
            cell_drx_idx = min(2, len(self.cfg.cell_drx_period_choices) - 1)
        final_actions = [a for a in chosen_actions if a is not None]
        return self._encode_actions(final_actions, cell_dtx_idx, cell_drx_idx), None


# =====================================================================
# 2. Main CLI Entry Point
# =====================================================================


def get_multi_ue_baselines(env: MultiUENRPuschEnv) -> List[BaseMultiUEPolicy]:
    """The four multi-UE reference policies, sized for `env`."""
    return [
        PriorityDGOnlyMultiUEPolicy(env),
        StaticMultiUECGPolicy(env),
        StaticMultiUECGWithDRXPolicy(env),
        TrafficAwareMultiUEPolicy(env),
    ]


def parse_args() -> argparse.Namespace:
    """Define and parse the command line; unset options keep the YAML value."""
    parser = argparse.ArgumentParser(
        description="Multi-UE Benchmark & PPO Trainer for 5G NR PUSCH CG + DTX/DRX"
    )
    parser.add_argument(
        "--config", nargs="+", default=[], metavar="YAML",
        help="Extra YAML files merged over the defaults in configs/.",
    )
    parser.add_argument("--timesteps", type=int, help="Total PPO training timesteps.")
    parser.add_argument("--episode-slots", type=int, help="Slots per simulation episode.")
    parser.add_argument("--eval-episodes", type=int, help="Evaluation episodes per policy.")
    parser.add_argument("--seed", type=int, help="Random seed.")
    parser.add_argument(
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

    sample_env = make_env()
    print(
        f"[Multi-UE Setup] UEs={[p.traffic_type for p in sample_env.cfg.ue_profiles]}, "
        f"Carrier PRBs={sample_env.cfg.total_carrier_prbs}, "
        f"Episode Slots={sample_env.cfg.episode_slots}"
    )

    # 1. Reference baselines
    results: Dict[str, Dict[str, Any]] = {}
    for policy in get_multi_ue_baselines(sample_env):
        print(f"[Eval] Running baseline: {policy.name} ...")
        results[policy.name] = evaluate_policy(policy, make_env, episodes, seed + 500)

    # 2. PPO agent
    if not args.skip_ppo:
        from src.models.ppo_agent import resolve_ppo_config, train_ppo_agent

        ppo_cfg = resolve_ppo_config(cfg.get("ppo"), cfg.get("ppo_multi_ue"))
        print(f"[Train] Training multi-UE PPO for {int(ppo_cfg['total_timesteps']):,} timesteps ...")
        model, normalizer = train_ppo_agent(
            [lambda rank=rank: make_env(seed + rank) for rank in range(int(ppo_cfg["n_envs"]))],
            ppo_cfg,
            out_dir,
            seed=seed,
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
