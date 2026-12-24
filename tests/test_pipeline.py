#!/usr/bin/env python3

"""
End-to-end tests: traffic predictor, PPO training, the CLI scripts and the figures.

Author: Rajib Dash
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

import train_multi_ue
import train_ppo
from src.env.nr_pusch_env import EnvConfig, ForecasterAugmentedEnv, NRPuschCgDrxEnv
from src.models.ppo_agent import load_ppo_agent, resolve_ppo_config
from src.models.traffic_predictor import PredictorConfig, TrafficForecasterService
from src.utils.plot_multi_ue import generate_all_multi_ue_figures
from src.utils.plotting import generate_all_plots
from src.utils.visualizer import plot_latency_cdf, plot_slot_trace, record_trace

SMALL = """
simulation: {episode_slots: 200, eval_episodes: 1}
predictor: {pretrain_slots: 600, epochs: 1, hidden_dim: 8}
ppo: {total_timesteps: 64, n_steps: 32, batch_size: 16, n_epochs: 1, net_arch: [8], eval_freq: 32}
ppo_multi_ue: {total_timesteps: 64, n_steps: 16, batch_size: 16, net_arch: [8]}
"""


def _run(monkeypatch, module, *argv) -> None:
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
    trace = np.zeros(1500, dtype=np.float32)
    trace[::10] = 128.0
    service = TrafficForecasterService(PredictorConfig(architecture=arch, dropout=0.0, learning_rate=0.01))
    service.train(service.build_dataset_from_trace(trace), epochs=8, batch_size=64)
    path = str(tmp_path / "predictor.pt")
    service.save(path)
    loaded = TrafficForecasterService.load(path)
    for slot in range(120):  # Slots 0..119 observed; the next arrival is in slot 120
        loaded.observe_slot(trace[slot], 0.0)
    probs = loaded.predict_next()["arrival_probs"]
    assert np.argmax(probs) == 0
    assert probs[0] > 0.8 and probs[1:].max() < 0.2


def test_forecaster_histories_are_independent() -> None:
    service = TrafficForecasterService(PredictorConfig(hidden_dim=8))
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
    assert service._slot_idx == 20
    assert env.observation_space.contains(obs)


def test_unknown_ppo_setting_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown PPO"):
        resolve_ppo_config({"learning_rat": 1e-3})


def test_single_ue_pipeline(monkeypatch, tmp_path, small_config) -> None:
    _run(
        monkeypatch, train_ppo,
        "--config", small_config, "--train-predictor", "--output-dir", tmp_path,
    )
    out = tmp_path / "xr"
    results = json.loads((out / "benchmark_results.json").read_text())["results"]
    assert len(results) == 9 and "PPO+GRU" in results
    assert (out / "best_model" / "best_model.zip").exists()

    model, normalizer = load_ppo_agent(out, lambda: NRPuschCgDrxEnv())
    obs = np.zeros((1, 15), dtype=np.float32)
    action, _ = model.predict(normalizer.normalize_obs(obs))
    assert normalizer.action_space.contains(action[0])

    figures = generate_all_plots(out / "benchmark_results.json")
    assert len(figures) == 3 and all(f.stat().st_size > 0 for f in figures)


def test_multi_ue_pipeline(monkeypatch, tmp_path, small_config) -> None:
    _run(monkeypatch, train_multi_ue, "--config", small_config, "--output-dir", tmp_path)
    results_path = tmp_path / "multi_ue_benchmark_results.json"
    assert "PPO-MultiUE-CG-DRX" in json.loads(results_path.read_text())
    figures = generate_all_multi_ue_figures(results_path, tmp_path / "figures")
    assert len(figures) == 4 and all(f.stat().st_size > 0 for f in figures)


def test_cdf_and_trace_figures(tmp_path) -> None:
    from src.baselines import get_readme_baselines

    env = NRPuschCgDrxEnv(EnvConfig(episode_slots=400))
    trace = record_trace(env, get_readme_baselines()[1], num_slots=200)
    assert [row["slot"] for row in trace] == list(range(20, 220))
    assert plot_slot_trace(trace, tmp_path / "trace.png").stat().st_size > 0
    cdf = plot_latency_cdf({"a": [1.0, 2.0], "empty": []}, 10.0, tmp_path / "cdf.png")
    assert cdf.stat().st_size > 0
