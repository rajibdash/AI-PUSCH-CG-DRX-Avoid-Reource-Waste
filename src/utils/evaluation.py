#!/usr/bin/env python3

"""
Policy evaluation rollouts and KPI tables shared by the single- and multi-UE runners.

Author: Rajib Dash
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np


def _mean_numeric(rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Average every numeric entry over `rows`; other entries are dropped."""
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key, value in rows[0].items()
        if isinstance(value, (int, float))
    }


def evaluate_policy(
    policy: Any,
    env_fn: Callable[[], gym.Env],
    n_episodes: int = 5,
    base_seed: int = 1000,
    vec_normalize: Optional[Any] = None,
    delays_ms: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Run deterministic rollouts and return the KPIs averaged over episodes.

    Episode `i` uses seed ``base_seed + i``, so every policy faces the same traffic
    and fading. Percentile KPIs are means of the per-episode percentiles; pass a
    list as `delays_ms` to also collect every packet delay (for latency CDFs).

    Args:
        policy: object with a predict() method
        env_fn: factory of the environment
        n_episodes: episodes to average over
        base_seed: seed of the first episode
        vec_normalize: normalizer saved with a PPO model; None = raw observations
        delays_ms: list that receives every packet delay
    """
    summaries: List[Dict[str, Any]] = []
    rewards: List[float] = []
    env = env_fn()

    for episode in range(n_episodes):
        # A fixed seed per episode gives all policies identical conditions.
        obs, _ = env.reset(seed=base_seed + episode)
        if hasattr(policy, "reset"):
            policy.reset()
        done = False
        total_reward = 0.0
        info: Dict[str, Any] = {}
        while not done:
            # PPO was trained on normalized observations; the baselines read raw ones.
            if vec_normalize is not None:
                obs = vec_normalize.normalize_obs(obs[np.newaxis, :])[0]
            action, _ = policy.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            done = terminated or truncated
        # The environment adds the KPI summary to the last step of the episode.
        rewards.append(total_reward)
        summaries.append(info["episode_summary"])
        # `unwrapped` reaches the tracker through any environment wrapper.
        if delays_ms is not None:
            delays_ms.extend(env.unwrapped.tracker.packet_delays_ms)

    # Average over episodes
    result: Dict[str, Any] = {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        **_mean_numeric(summaries),
    }
    # Multi-UE only: zip() regroups the rows from per episode to per UE.
    if "per_ue" in summaries[0]:
        result["per_ue"] = [
            {**ue_rows[0], **_mean_numeric(ue_rows), "ue_id": ue_rows[0]["ue_id"]}
            for ue_rows in zip(*(s["per_ue"] for s in summaries))
        ]
    return result


# (heading, KPI key, scale, format)
Column = Tuple[str, str, float, str]

# Table of the single-UE benchmark
SINGLE_UE_COLUMNS: Tuple[Column, ...] = (
    ("Reward", "mean_reward", 1.0, ".1f"),
    ("Mbps", "goodput_mbps", 1.0, ".3f"),
    ("P99 ms", "latency_p99_ms", 1.0, ".2f"),
    ("Drop %", "packet_drop_rate", 100.0, ".1f"),
    ("CG idle %", "cg_idle_ratio", 100.0, ".1f"),
    ("PRB util %", "prb_utilization_efficiency", 100.0, ".1f"),
    ("UE sleep %", "ue_sleep_ratio", 100.0, ".1f"),
    ("Cell DTX %", "gnb_cell_dtx_sleep_ratio", 100.0, ".1f"),
    ("Cell DRX %", "gnb_cell_drx_sleep_ratio", 100.0, ".1f"),
    ("UE mJ/MB", "ue_energy_mj_per_mb", 1.0, ".0f"),
    ("gNB J/MB", "gnb_energy_mj_per_mb", 1e-3, ".0f"),
)

# Table of the multi-UE benchmark
MULTI_UE_COLUMNS: Tuple[Column, ...] = (
    ("Reward", "mean_reward", 1.0, ".1f"),
    ("CG idle %", "cg_idle_ratio", 100.0, ".1f"),
    ("PRB util %", "prb_utilization_efficiency", 100.0, ".1f"),
    ("Collis. %", "prb_collision_ratio", 100.0, ".1f"),
    ("P99 ms", "latency_p99_ms", 1.0, ".2f"),
    ("Viol. %", "deadline_violation_rate", 100.0, ".1f"),
    ("UE sleep %", "ue_sleep_ratio", 100.0, ".1f"),
    ("Cell DTX %", "gnb_cell_dtx_sleep_ratio", 100.0, ".1f"),
    ("Cell DRX %", "gnb_cell_drx_sleep_ratio", 100.0, ".1f"),
    ("UE mJ/MB", "ue_energy_mj_per_mb", 1.0, ".0f"),
    ("gNB J/MB", "gnb_energy_mj_per_mb", 1e-3, ".0f"),
)


def format_table(results: Dict[str, Dict[str, Any]], columns: Sequence[Column]) -> str:
    """
    Render KPI results as a Markdown table.

    Args:
        results: KPIs per policy
        columns: columns to print
    """
    # Header and alignment row: policy names left, numbers right
    lines = [
        "| Policy | " + " | ".join(c[0] for c in columns) + " |",
        "| :--- |" + " ---: |" * len(columns),
    ]
    # One row per policy, e.g. ratios scaled by 100 for percent columns
    for name, kpis in results.items():
        cells = [format(kpis[key] * scale, fmt) for _, key, scale, fmt in columns]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
