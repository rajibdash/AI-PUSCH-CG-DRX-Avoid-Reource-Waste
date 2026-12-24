#!/usr/bin/env python3

"""
End-to-end tests: traffic predictor, PPO training, the CLI scripts and the figures.

Author: Rajib Dash
"""

from __future__ import annotations

import json
import sys

import matplotlib

# Render without a display; must be set before pyplot is imported.
matplotlib.use("Agg")

import numpy as np
import pytest

from scripts import train_multi_ue, train_ppo
from src.env.nr_pusch_env import EnvConfig, ForecasterAugmentedEnv, NRPuschCgDrxEnv
from src.models.ppo_agent import load_ppo_agent, resolve_ppo_config
from src.models.traffic_predictor import PredictorConfig, TrafficForecasterService
from src.visualization.plot_multi_ue import generate_all_multi_ue_figures
from src.visualization.plotting import generate_all_plots
from src.visualization.visualizer import plot_latency_cdf, plot_slot_trace, record_trace

# Tiny models and runs: these tests check the plumbing, not the learned quality.
SMALL = """
simulation: {episode_slots: 200, eval_episodes: 1}
predictor: {pretrain_slots: 600, epochs: 1, hidden_dim: 8}
ppo: {total_timesteps: 64, n_steps: 32, batch_size: 16, n_epochs: 1, net_arch: [8], eval_freq: 32}
ppo_multi_ue: {total_timesteps: 64, n_envs: 2, n_steps: 16, batch_size: 16, net_arch: [8]}
"""


def _run(monkeypatch, module, *argv) -> None:
    """Run the main() function of a script with the given arguments."""
    # Call main() as if the script was started from the command line.
    monkeypatch.setattr(sys, "argv", ["prog", *map(str, argv)])
    module.main()


@pytest.fixture
def small_config(tmp_path):
    """Write a YAML file with minimal training settings."""
    path = tmp_path / "small.yaml"
    path.write_text(SMALL)
    return path


@pytest.mark.parametrize("arch", ["gru", "tcn"])
def test_predictor_learns_periodic_arrivals(arch: str, tmp_path) -> None:
    """The predictor finds the next arrival of periodic traffic."""
    import torch

    torch.manual_seed(0)
    # One packet every 10 slots is easy to learn, so a failure points to a bug.
    trace = np.zeros(1500, dtype=np.float32)
    trace[::10] = 128.0
    service = TrafficForecasterService(PredictorConfig(architecture=arch, dropout=0.0, learning_rate=0.01))
    service.train(service.build_dataset_from_trace(trace), epochs=8, batch_size=64)
    # Predict with the reloaded model to cover save() and load() as well.
    path = str(tmp_path / "predictor.pt")
    service.save(path)
    loaded = TrafficForecasterService.load(path)
    for slot in range(120):  # Slots 0..119 observed; the next arrival is in slot 120
        loaded.observe_slot(trace[slot], 0.0)
    probs = loaded.predict_next()["arrival_probs"]
    # High probability in the arrival slot, low in the other slots of the horizon
    assert np.argmax(probs) == 0
    assert probs[0] > 0.8 and probs[1:].max() < 0.2


def test_forecaster_histories_are_independent() -> None:
    """Environments share the model but not the history."""
    service = TrafficForecasterService(PredictorConfig(hidden_dim=8))
    # Shared weights, but an arrival seen by one must not reach the other.
    first, second = service.spawn(), service.spawn()
    first.observe_slot(1000.0, 1000.0)
    assert first.model is second.model
    assert np.any(first._history.get_window())
    assert not np.any(second._history.get_window())


def test_forecaster_wrapper_observes_every_slot() -> None:
    """The wrapper passes every simulated slot to the predictor."""
    service = TrafficForecasterService(PredictorConfig(hidden_dim=8))
    env = ForecasterAugmentedEnv(NRPuschCgDrxEnv(EnvConfig(episode_slots=200)), service)
    env.reset(seed=0)
    obs, *_ = env.step(env.action_space.sample())
    # One environment step simulates 20 slots.
    assert service._slot_idx == 20
    assert env.observation_space.contains(obs)


def test_per_ue_view_matches_the_original_environment() -> None:
    """The per-UE view changes the presentation, not the simulation."""
    from stable_baselines3.common.vec_env import DummyVecEnv

    from src.env.multi_ue_env import MultiUEEnvConfig, MultiUENRPuschEnv
    from src.models.per_ue_ppo import PerUEVecEnv

    def make() -> MultiUENRPuschEnv:
        """Create a short environment with a fixed seed."""
        return MultiUENRPuschEnv(MultiUEEnvConfig(episode_slots=60, seed=5))

    env, view = make(), PerUEVecEnv(DummyVecEnv([make]))
    obs, _ = env.reset()
    rows = view.reset()
    assert rows.shape == (7, 36)  # 6 UEs + 1 cell agent; 14 own + 7 cell + 14 mean + 1 flag
    rng = np.random.default_rng(0)
    for step in range(3):
        # Features of UE 2 must reach agent 2, and the last agent must be the cell.
        np.testing.assert_allclose(rows[2, :14], obs[28:42])
        assert list(rows[:, -1]) == [0] * 6 + [1]
        actions = rng.integers(0, view.action_space.nvec, size=(7, 7))
        flat = np.concatenate([actions[:6, :5].ravel(), actions[6, 5:]])
        obs, reward, _, truncated, info = env.step(flat)
        rows, rewards, dones, infos = view.step(actions)
        # Same simulation; the shares of the UEs add up to the cell reward.
        np.testing.assert_allclose(rewards[:6], info["ue_rewards"], rtol=1e-5)
        assert rewards[:6].sum() == pytest.approx(reward, rel=1e-5)
        assert rewards[6] == pytest.approx(reward / 6, rel=1e-5)
    # At the end every agent needs its own last observation for bootstrapping.
    assert truncated and dones.all()
    np.testing.assert_allclose(infos[2]["terminal_observation"][:14], obs[28:42])
    assert all(row["TimeLimit.truncated"] for row in infos)


def test_unknown_ppo_setting_is_rejected() -> None:
    """Misspelled PPO settings raise an error."""
    # A misspelled setting must not be silently ignored.
    with pytest.raises(ValueError, match="Unknown PPO"):
        resolve_ppo_config({"learning_rat": 1e-3})


def test_single_ue_pipeline(monkeypatch, tmp_path, small_config) -> None:
    """Train, benchmark, reload and plot the single-UE agent."""
    # Predictor, baselines, PPO training and evaluation in one run
    _run(
        monkeypatch, train_ppo,
        "--config", small_config, "--train-predictor", "--output-dir", tmp_path,
    )
    out = tmp_path / "xr"
    results = json.loads((out / "benchmark_results.json").read_text())["results"]
    # 8 baselines + PPO
    assert len(results) == 9 and "PPO+GRU" in results
    assert (out / "best_model" / "best_model.zip").exists()

    # The saved agent must load and return valid actions.
    model, normalizer = load_ppo_agent(out, lambda: NRPuschCgDrxEnv())
    obs = np.zeros((1, 15), dtype=np.float32)
    action, _ = model.predict(normalizer.normalize_obs(obs))
    assert normalizer.action_space.contains(action[0])

    figures = generate_all_plots(out / "benchmark_results.json")
    assert len(figures) == 3 and all(f.stat().st_size > 0 for f in figures)


def test_multi_ue_pipeline(monkeypatch, tmp_path, small_config) -> None:
    """Train, benchmark and plot the multi-UE agent."""
    # Baselines, PPO training in subprocesses, evaluation and figures
    _run(monkeypatch, train_multi_ue, "--config", small_config, "--output-dir", tmp_path)
    results_path = tmp_path / "multi_ue_benchmark_results.json"
    assert "PPO-MultiUE-CG-DRX" in json.loads(results_path.read_text())
    assert (tmp_path / "ppo_agent.zip").exists()
    figures = generate_all_multi_ue_figures(results_path, tmp_path / "figures")
    assert len(figures) == 4 and all(f.stat().st_size > 0 for f in figures)


def test_cdf_and_trace_figures(tmp_path) -> None:
    """The latency CDF and the slot trace are drawn."""
    from src.baselines import get_readme_baselines

    # The first window (slots 0-19) is recorded but not plotted.
    env = NRPuschCgDrxEnv(EnvConfig(episode_slots=400))
    trace = record_trace(env, get_readme_baselines()[1], num_slots=200)
    assert [row["slot"] for row in trace] == list(range(20, 220))
    assert plot_slot_trace(trace, tmp_path / "trace.png").stat().st_size > 0
    # A policy without delivered packets must not break the figure.
    cdf = plot_latency_cdf({"a": [1.0, 2.0], "empty": []}, 10.0, tmp_path / "cdf.png")
    assert cdf.stat().st_size > 0
