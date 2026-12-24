#!/usr/bin/env python3

"""
Multi-discrete PPO agent built on Stable-Baselines3.

SB3's ``MlpPolicy`` provides the actor-critic network with one categorical head per
action dimension. This module adds the project defaults, observation / reward
normalization, KPI logging, and saving or loading an agent with its normalizer.

Author: Rajib Dash
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecNormalize

# Function without arguments that creates an environment
EnvFn = Callable[[], gym.Env]

# File names inside the output directory, shared by saving and loading.
MODEL_FILE = "ppo_agent.zip"
# Running statistics of VecNormalize
NORMALIZER_FILE = "vec_normalize.pkl"

# Used for every setting that configs/train_ppo.yaml does not define.
DEFAULTS: Dict[str, Any] = {
    "total_timesteps": 150_000,
    "n_envs": 1,
    "learning_rate": 3e-4,
    "n_steps": 2048,
    "batch_size": 256,
    "n_epochs": 10,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.015,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "target_kl": None,       # Stop an update early once the policy moved this far
    "subprocess": False,     # Run every training environment in its own process
    "net_arch": [128, 128],
    "norm_obs": True,
    "norm_reward": True,
    "eval_freq": 10_000,
}
# Settings passed on to the PPO constructor, by type: YAML may read 1e-4 as a string.
_PPO_FLOATS = (
    "learning_rate", "gamma", "gae_lambda", "clip_range", "ent_coef", "vf_coef", "max_grad_norm",
)
# Integer settings of the PPO constructor
_PPO_INTS = ("n_steps", "batch_size", "n_epochs")


def resolve_ppo_config(*sections: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge PPO config sections over the defaults, rejecting unknown keys."""
    merged = dict(DEFAULTS)
    # Later sections win, e.g. ppo_multi_ue over ppo.
    for section in sections:
        unknown = sorted(set(section or {}) - set(DEFAULTS))
        if unknown:
            raise ValueError(f"Unknown PPO setting(s) {unknown}; expected {sorted(DEFAULTS)}")
        merged.update(section or {})
    return merged


class TelemetryCallback(BaseCallback):
    """Log the KPIs of finished training episodes to TensorBoard under ``kpi/``."""

    def _on_step(self) -> bool:
        """Record KPI means; SB3 writes them at the next log dump."""
        # Only the last step of an episode carries an "episode_summary".
        for info in self.locals.get("infos", []):
            for key, value in info.get("episode_summary", {}).items():
                # Skip nested entries such as the per-UE breakdown.
                if isinstance(value, (int, float)):
                    self.logger.record_mean(f"kpi/{key}", float(value))
        return True


def train_ppo_agent(
    env_fns: Sequence[EnvFn],
    ppo_cfg: Dict[str, Any],
    output_dir: str | Path,
    seed: int = 42,
    eval_env_fn: Optional[EnvFn] = None,
    verbose: int = 1,
    vec_wrapper: Optional[Callable[[VecEnv], VecEnv]] = None,
) -> Tuple[PPO, VecNormalize]:
    """
    Train PPO on `env_fns` and save the agent, its normalizer and logs to `output_dir`.

    The returned normalizer is frozen, ready to normalize evaluation observations.
    With `eval_env_fn`, the best intermediate model is kept in ``best_model/``.
    `vec_wrapper` may change the vectorized environment, e.g. into one agent per UE;
    ``total_timesteps`` counts decisions of the original environments either way.

    Args:
        env_fns: one environment factory per parallel environment
        ppo_cfg: PPO settings; missing ones use DEFAULTS
        output_dir: directory for model, normalizer and logs
        seed: random seed of PPO and the environments
        eval_env_fn: factory of the evaluation environment; None = no evaluation
        verbose: 0 = silent, 1 = progress tables
        vec_wrapper: optional transformation of the vectorized environment
    """
    cfg = resolve_ppo_config(ppo_cfg)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Training environments. Separate processes pay off when one step is slow to simulate.
    vec_env_cls = SubprocVecEnv if cfg["subprocess"] else DummyVecEnv
    # fn=fn binds each function now; a plain closure would use the last one for all.
    base_env: VecEnv = vec_env_cls([lambda fn=fn: Monitor(fn()) for fn in env_fns])
    if vec_wrapper is not None:
        base_env = vec_wrapper(base_env)
    vec_env = VecNormalize(
        base_env,
        norm_obs=bool(cfg["norm_obs"]),
        norm_reward=bool(cfg["norm_reward"]),
        clip_obs=10.0,
        gamma=float(cfg["gamma"]),
    )
    # 2. The PPO model
    model = PPO(
        "MlpPolicy",
        vec_env,
        policy_kwargs={"net_arch": [int(n) for n in cfg["net_arch"]]},
        target_kl=None if cfg["target_kl"] is None else float(cfg["target_kl"]),
        tensorboard_log=str(out / "tb_logs"),
        seed=seed,
        verbose=verbose,
        **{key: float(cfg[key]) for key in _PPO_FLOATS},
        **{key: int(cfg[key]) for key in _PPO_INTS},
    )

    # 3. KPI logging and, if requested, periodic evaluation on separate seeds
    callbacks: List[BaseCallback] = [TelemetryCallback()]
    if eval_env_fn is not None:
        eval_env = VecNormalize(
            DummyVecEnv([lambda: Monitor(eval_env_fn())]),
            norm_obs=bool(cfg["norm_obs"]),
            # Report real rewards; SB3 copies the observation statistics from training.
            norm_reward=False,
            training=False,
        )
        eval_env.seed(seed + 10_000)
        callbacks.append(
            EvalCallback(
                eval_env,
                best_model_save_path=str(out / "best_model"),
                log_path=str(out / "eval_logs"),
                # SB3 counts vectorized steps, each of which advances every environment once.
                eval_freq=max(1, int(cfg["eval_freq"]) // len(env_fns)),
                n_eval_episodes=3,
                verbose=verbose,
            )
        )

    # 4. Train, then freeze the normalizer so that evaluation cannot change it.
    agents_per_env = vec_env.num_envs // len(env_fns)
    model.learn(int(cfg["total_timesteps"]) * agents_per_env, callback=callbacks)
    vec_env.training = False
    vec_env.norm_reward = False
    # The model is useless without its normalizer, so save both.
    model.save(out / MODEL_FILE)
    vec_env.save(str(out / NORMALIZER_FILE))
    return model, vec_env


def load_ppo_agent(model_dir: str | Path, env_fn: EnvFn) -> Tuple[PPO, VecNormalize]:
    """
    Load an agent and its frozen normalizer written by `train_ppo_agent`.

    Args:
        model_dir: directory written by train_ppo_agent()
        env_fn: factory of an environment with the same spaces
    """
    path = Path(model_dir)
    vec_env = VecNormalize.load(str(path / NORMALIZER_FILE), DummyVecEnv([env_fn]))
    # Keep the training statistics fixed and return unscaled rewards.
    vec_env.training = False
    vec_env.norm_reward = False
    return PPO.load(path / MODEL_FILE), vec_env
