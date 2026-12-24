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
    # Call main() as if the script was started from the command line.
    monkeypatch.setattr(sys, "argv", ["prog", *map(str, argv)])
    module.main()


@pytest.fixture
def small_config(tmp_path):
    path = tmp_path / "small.yaml"
    path.write_text(SMALL)
    return path


@pytest.mark.parametrize("arch", ["gru", "tcn"])
def test_predictor_learns_periodic_arrivals(arch: str, tmp_path) -> None:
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
    service = TrafficForecasterService(PredictorConfig(hidden_dim=8))
    # Shared weights, but an arrival seen by one must not reach the other.
    first, second = service.spawn(), service.spawn()
    first.observe_slot(1000.0, 1000.0)
    assert first.model is second.model
    assert np.any(first._history.get_window())
    assert not np.any(second._history.get_window())


def test_forecaster_wrapper_observes_every_slot() -> None:
    service = TrafficForecasterService(PredictorConfig(hidden_dim=8))
    env = ForecasterAugmentedEnv(NRPuschCgDrxEnv(EnvConfig(episode_slots=200)), service)
    env.reset(seed=0)
    obs, *_ = env.step(env.action_space.sample())
    # One environment step simulates 20 slots.
    assert service._slot_idx == 20
    assert env.observation_space.contains(obs)


def test_shared_policy_treats_ues_alike_and_reloads(tmp_path) -> None:
    import torch
    from stable_baselines3 import PPO

    from src.env.multi_ue_env import MultiUENRPuschEnv
    from src.models.shared_ue_policy import SharedUEPolicy

    env = MultiUENRPuschEnv()
    layout = {"num_ues": 6, "per_ue_dim": 14, "hidden": 16}
    model = PPO(SharedUEPolicy, env, policy_kwargs=layout, n_steps=16, batch_size=16, seed=0)
    torch.nn.init.normal_(model.policy.mlp_extractor.ue_head[-1].weight)  # Leave the uniform start

    # 6 UEs x 14 features = 84 entries, followed by the cell features
    obs = torch.rand(3, env.observation_space.shape[0])
    order = [3, 1, 2, 0, 5, 4]
    swapped = torch.cat([obs[:, :84].reshape(3, 6, 14)[:, order].flatten(1), obs[:, 84:]], dim=1)

    # Logits of all action heads, joined in action order
    def logits(policy, x):
        out = policy.get_distribution(x).distribution
        return torch.cat([d.logits for d in out], dim=1)

    per_ue = int(env.action_space.nvec[:5].sum())
    base = logits(model.policy, obs)
    ues = base[:, : 6 * per_ue].reshape(3, 6, per_ue)
    # Reordering the UEs must reorder their actions and leave the cell actions unchanged.
    expected = torch.cat([ues[:, order].flatten(1), base[:, 6 * per_ue :]], dim=1)
    torch.testing.assert_close(logits(model.policy, swapped), expected)

    # A saved policy must be rebuilt with the same layout and weights.
    model.save(tmp_path / "shared.zip")
    loaded = PPO.load(tmp_path / "shared.zip")
    torch.testing.assert_close(logits(loaded.policy, obs), base)


def test_unknown_ppo_setting_is_rejected() -> None:
    # A misspelled setting must not be silently ignored.
    with pytest.raises(ValueError, match="Unknown PPO"):
        resolve_ppo_config({"learning_rat": 1e-3})


def test_single_ue_pipeline(monkeypatch, tmp_path, small_config) -> None:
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
    # Baselines, PPO training in subprocesses, evaluation and figures
    _run(monkeypatch, train_multi_ue, "--config", small_config, "--output-dir", tmp_path)
    results_path = tmp_path / "multi_ue_benchmark_results.json"
    assert "PPO-MultiUE-CG-DRX" in json.loads(results_path.read_text())
    figures = generate_all_multi_ue_figures(results_path, tmp_path / "figures")
    assert len(figures) == 4 and all(f.stat().st_size > 0 for f in figures)


def test_cdf_and_trace_figures(tmp_path) -> None:
    from src.baselines import get_readme_baselines

    # The first window (slots 0-19) is recorded but not plotted.
    env = NRPuschCgDrxEnv(EnvConfig(episode_slots=400))
    trace = record_trace(env, get_readme_baselines()[1], num_slots=200)
    assert [row["slot"] for row in trace] == list(range(20, 220))
    assert plot_slot_trace(trace, tmp_path / "trace.png").stat().st_size > 0
    # A policy without delivered packets must not break the figure.
    cdf = plot_latency_cdf({"a": [1.0, 2.0], "empty": []}, 10.0, tmp_path / "cdf.png")
    assert cdf.stat().st_size > 0
