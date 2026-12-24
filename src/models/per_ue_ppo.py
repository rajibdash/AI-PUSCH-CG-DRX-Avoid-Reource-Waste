#!/usr/bin/env python3

"""
Multi-agent view of the multi-UE environment for PPO with shared weights.

With one reward for the whole cell, PPO cannot tell which of the 32 actions helped:
it switches CG on or off for all UEs alike. Here every UE is an agent of its own that
receives its share of the reward (``info["ue_rewards"]``), and one more agent selects
the Cell DTX and Cell DRX periods. All agents use the same network.

Author: Rajib Dash
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper

from src.env.multi_ue_env import CELL_OBS_DIM, PER_UE_OBS_DIM

UE_HEADS = 5    # CG period, CG PRBs, repetitions, MCS offset, DRX profile
CELL_HEADS = 2  # Cell DTX period, Cell DRX period


def split_observation(obs: np.ndarray) -> np.ndarray:
    """
    Turn N cell observations into N * (K + 1) agent observations, the cell agent last.

    Each one holds the agent's own features (zeros for the cell agent), the cell
    features, the average over all UEs and a flag that marks the cell agent.
    """
    obs = np.atleast_2d(obs)
    n = len(obs)
    ues = obs[:, :-CELL_OBS_DIM].reshape(n, -1, PER_UE_OBS_DIM)
    agents = ues.shape[1] + 1
    own = np.concatenate([ues, np.zeros((n, 1, PER_UE_OBS_DIM))], axis=1)
    # Every agent of a cell sees the same context.
    context = np.concatenate([obs[:, -CELL_OBS_DIM:], ues.mean(axis=1)], axis=1)
    context = np.repeat(context[:, None], agents, axis=1)
    is_cell = np.zeros((n, agents, 1))
    is_cell[:, -1] = 1.0
    return np.concatenate([own, context, is_cell], axis=2).reshape(n * agents, -1).astype(np.float32)


def join_actions(actions: np.ndarray, num_ues: int) -> np.ndarray:
    """
    Combine the actions of K + 1 agents into the flat action of the environment.

    Args:
        actions: one row of action indices per agent
        num_ues: number of UEs in the cell
    """
    rows = np.asarray(actions).reshape(-1, num_ues + 1, UE_HEADS + CELL_HEADS)
    # All agents share one action space: UEs ignore the cell heads and vice versa.
    ue_part = rows[:, :num_ues, :UE_HEADS].reshape(len(rows), -1)
    return np.concatenate([ue_part, rows[:, num_ues, UE_HEADS:]], axis=1)


class PerUEVecEnv(VecEnvWrapper):
    """Present N multi-UE environments with K UEs as N * (K + 1) single-agent ones."""

    def __init__(self, venv: VecEnv) -> None:
        """
        Derive the agent spaces from those of the wrapped environments.

        Args:
            venv: vectorized multi-UE environments
        """
        super().__init__(venv)
        nvec = venv.action_space.nvec
        self.num_ues = (len(nvec) - CELL_HEADS) // UE_HEADS
        self.agents = self.num_ues + 1
        self.num_envs = venv.num_envs * self.agents
        self.action_space = spaces.MultiDiscrete([*nvec[:UE_HEADS], *nvec[-CELL_HEADS:]])
        obs_dim = 2 * PER_UE_OBS_DIM + CELL_OBS_DIM + 1
        self.observation_space = spaces.Box(0.0, 1.0, (obs_dim,), np.float32)

    def reset(self) -> np.ndarray:
        """Reset all environments and return one observation per agent."""
        return split_observation(self.venv.reset())

    def step_async(self, actions: np.ndarray) -> None:
        """Send the combined actions of all agents to the environments."""
        self.venv.step_async(join_actions(actions, self.num_ues))

    def step_wait(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        """Collect the results and hand every agent its own reward."""
        obs, rewards, dones, infos = self.venv.step_wait()
        agent_rewards: List[float] = []
        agent_infos: List[dict] = []
        for reward, info in zip(rewards, infos):
            # The cell agent gets the average share, on the same scale as the UEs.
            agent_rewards.extend([*info["ue_rewards"], reward / self.num_ues])
            rows: List[dict] = [{} for _ in range(self.agents)]
            rows[0].update(info)  # Episode statistics are logged once per environment
            if "terminal_observation" in info:
                # PPO bootstraps the value of truncated episodes from these entries.
                for row, last in zip(rows, split_observation(info["terminal_observation"])):
                    row["terminal_observation"] = last
                    row["TimeLimit.truncated"] = info.get("TimeLimit.truncated", False)
            agent_infos.extend(rows)
        return (
            split_observation(obs),
            np.asarray(agent_rewards, dtype=np.float32),
            np.repeat(dones, self.agents),
            agent_infos,
        )


class PerUEAgent:
    """Use a model trained on `PerUEVecEnv` as a policy for the original environment."""

    def __init__(self, model: Any, num_ues: int) -> None:
        """`model` is the trained PPO model, `num_ues` the fleet size to control."""
        self.model = model
        self.num_ues = num_ues

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> Tuple[np.ndarray, Optional[Any]]:
        """
        Query the shared network once per agent and combine the actions.

        Args:
            obs: raw observation of the environment
            deterministic: True selects the most likely actions
        """
        actions, _ = self.model.predict(split_observation(obs), deterministic=deterministic)
        return join_actions(actions, self.num_ues)[0], None
