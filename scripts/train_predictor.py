#!/usr/bin/env python3

"""
Pre-train the GRU/TCN traffic predictor on synthetic traces and score it on a held-out one.

The Brier score (mean squared error of the arrival probability, lower is better) is
compared with a constant forecast at the average arrival rate: a skill of 0 means the
model learned nothing beyond that rate, 1 is a perfect forecast.

Author: Rajib Dash
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.env.traffic_models import build_traffic_generator, generate_arrival_trace  # noqa: E402
from src.utils.config import apply_overrides, build_env_config, load_config  # noqa: E402
from train_ppo import pretrain_traffic_forecaster  # noqa: E402


def main() -> None:
    """Train the predictor, score it on an unseen trace and save the checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--config", nargs="+", default=[], metavar="YAML")
    parser.add_argument("--traffic", choices=["xr", "iiot", "mmpp"])
    parser.add_argument("--arch", choices=["gru", "tcn"])
    parser.add_argument("--slots", type=int, help="Training trace length in slots.")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", help="Checkpoint path (.pt).")
    args = parser.parse_args()

    cfg = apply_overrides(
        load_config(args.config),
        {
            ("traffic", "profile"): args.traffic,
            ("simulation", "seed"): args.seed,
            ("predictor", "architecture"): args.arch,
            ("predictor", "pretrain_slots"): args.slots,
            ("predictor", "epochs"): args.epochs,
        },
    )
    env_cfg = build_env_config(cfg)
    seed = int(cfg["simulation"]["seed"])
    service = pretrain_traffic_forecaster(cfg, env_cfg, seed)

    held_out = generate_arrival_trace(
        build_traffic_generator(
            env_cfg.traffic_profile,
            env_cfg.scheduler.slot_duration_ms,
            seed=seed + 1,
            overrides=env_cfg.traffic_params,
        ),
        5000,
    )
    x, arrivals, _ = service.build_dataset_from_trace(held_out).tensors
    service.model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(service.model(x)[0]).numpy()
    y = arrivals.numpy()
    brier = float(np.mean((probs - y) ** 2))
    reference = float(y.mean() * (1.0 - y.mean()))
    print(
        f"[Held-out] arrival rate={y.mean():.4f} | mean forecast={probs.mean():.4f} | "
        f"Brier={brier:.4f} | constant-rate Brier={reference:.4f} | "
        f"skill={1.0 - brier / reference:.3f}"
    )

    default = Path(cfg["simulation"]["output_dir"]) / env_cfg.traffic_profile / "traffic_predictor.pt"
    output = Path(args.output) if args.output else default
    output.parent.mkdir(parents=True, exist_ok=True)
    service.save(str(output))
    print(f"[Output] Saved predictor to {output}")


if __name__ == "__main__":
    main()
