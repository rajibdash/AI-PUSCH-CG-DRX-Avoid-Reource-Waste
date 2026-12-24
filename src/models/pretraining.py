#!/usr/bin/env python3

"""
Supervised pre-training of the traffic predictor on synthetic arrival traces.

Author: Rajib Dash
"""

from __future__ import annotations

from typing import Any, Dict

import torch

from src.env.nr_pusch_env import EnvConfig
from src.env.traffic_models import build_traffic_generator, generate_arrival_trace
from src.models.traffic_predictor import PredictorConfig, TrafficForecasterService
from src.utils.config import section_to_dataclass

# Training settings in the `predictor` section; all other keys define the model.
_PREDICTOR_RUN_KEYS = ("pretrain_slots", "epochs", "batch_size", "pos_weight")


def pretrain_traffic_forecaster(
    cfg: Dict[str, Any], env_cfg: EnvConfig, seed: int
) -> TrafficForecasterService:
    """
    Train the GRU/TCN forecaster on a synthetic trace of the configured traffic.

    Args:
        cfg: merged YAML configuration
        env_cfg: defines the traffic to imitate
        seed: seed of the model and of the trace
    """
    section = dict(cfg.get("predictor", {}))
    # Separate the training settings from the model hyperparameters.
    run = {key: section.pop(key) for key in _PREDICTOR_RUN_KEYS if key in section}
    # Seed before building the model so that its initial weights are reproducible.
    torch.manual_seed(seed)
    service = TrafficForecasterService(section_to_dataclass(PredictorConfig, section, "predictor"))

    # Generate the same kind of traffic as the environment will produce.
    num_slots = int(run.pop("pretrain_slots", 40_000))
    generator = build_traffic_generator(
        env_cfg.traffic_profile,
        slot_duration_ms=env_cfg.scheduler.slot_duration_ms,
        seed=seed,
        overrides=env_cfg.traffic_params,
    )
    arrivals = generate_arrival_trace(generator, num_slots)
    # Approximate the queue with a constant drain for a realistic buffer feature.
    buffers = arrivals.copy()
    for t in range(1, num_slots):
        buffers[t] = max(0.0, buffers[t - 1] + arrivals[t] - 1500.0)

    print(
        f"[Forecaster] Pre-training {service.cfg.architecture.upper()} on "
        f"{num_slots} {env_cfg.traffic_profile.upper()} slots..."
    )
    history = service.train(service.build_dataset_from_trace(arrivals, buffers), **run)
    print(f"[Forecaster] Final training loss: {history['total_loss'][-1]:.4f}")
    return service
