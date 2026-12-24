#!/usr/bin/env python3

"""
YAML configuration loading shared by the training, evaluation and predictor scripts.

The files in ``configs/`` are merged in order, then optional user files, then CLI
overrides. Section keys must match the dataclass fields they configure: unknown
keys raise ``ValueError`` so a misspelled parameter cannot be silently ignored.

Author: Rajib Dash
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import MISSING, fields
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Type, TypeVar

import yaml

from src.env.mac_scheduler import PowerModelConfig, SchedulerConfig
from src.env.multi_ue_env import MultiUEEnvConfig, MultiUERewardWeights, UEProfileConfig
from src.env.nr_pusch_env import EnvConfig, RewardWeights
from src.env.phy_channel import ChannelConfig

# Root of the repository, so that configs/ is found from any directory
REPO_ROOT = Path(__file__).resolve().parents[2]
# Merged in this order; a later file overrides the earlier ones.
DEFAULT_CONFIG_FILES = tuple(
    REPO_ROOT / "configs" / name
    for name in (
        "env_default.yaml",
        "traffic_xr.yaml",
        "traffic_iiot.yaml",
        "traffic_mmpp.yaml",
        "train_ppo.yaml",
    )
)

# Top-level sections allowed in a YAML file.
SECTIONS = (
    "simulation", "traffic", "channel", "scheduler", "power", "reward_weights",
    "multi_ue", "predictor", "ppo", "ppo_multi_ue",
)
# Keys of `simulation` that steer the scripts rather than the environment.
RUN_KEYS = ("seed", "eval_episodes", "output_dir")
# Keys of `multi_ue` handled explicitly in build_multi_ue_config().
_MULTI_UE_SPECIAL = ("scheduler", "reward_weights", "ue_profiles")

# Type of the dataclass built by section_to_dataclass()
T = TypeVar("T")


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Return `base` updated recursively with `override`; lists are replaced."""
    # Copy, so that neither input is modified.
    merged = deepcopy(base)
    for key, value in override.items():
        # Merge nested sections key by key; replace everything else.
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(extra_files: Optional[Iterable[str | Path]] = None) -> Dict[str, Any]:
    """Merge the default YAML files with optional `extra_files` (later files win)."""
    cfg: Dict[str, Any] = {}
    for path in (*DEFAULT_CONFIG_FILES, *(extra_files or ())):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        # safe_load never executes code; an empty file counts as an empty mapping.
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a mapping of sections at the top level")
        # Check each file separately, so the error message names the faulty one.
        _check_keys(data, SECTIONS, str(path))
        cfg = deep_merge(cfg, data)
    return cfg


def _check_keys(data: Dict[str, Any], allowed: Iterable[str], where: str) -> None:
    """
    Raise ValueError if `data` has keys outside `allowed`.

    Args:
        data: mapping to check
        allowed: valid keys
        where: name of the section or file for error messages
    """
    unknown = sorted(set(data) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown key(s) {unknown} in {where}; expected {sorted(allowed)}")


def _to_tuple(value: Any) -> Any:
    """
    Convert (nested) YAML lists to the tuples used by the dataclasses.

    Args:
        value: value read from YAML
    """
    return tuple(_to_tuple(v) for v in value) if isinstance(value, (list, tuple)) else value


def section_to_dataclass(cls: Type[T], section: Optional[Dict[str, Any]], where: str, **extra: Any) -> T:
    """
    Instantiate dataclass `cls` from a YAML section, rejecting unknown keys.

    Args:
        section: its YAML section
        where: name of the section or file for error messages
    """
    section = dict(section or {})
    defaults = {f.name: f.default for f in fields(cls)}  # type: ignore[arg-type]
    _check_keys(section, defaults, where)
    kwargs: Dict[str, Any] = {}
    for key, value in section.items():
        default = defaults[key]
        if default is not MISSING and isinstance(default, float) and value is not None:
            value = float(value)  # PyYAML reads "3e-4" as a string and "10" as an int
        kwargs[key] = _to_tuple(value)
    # `extra` holds nested objects that were already built by the caller.
    kwargs.update(extra)
    return cls(**kwargs)


def _simulation_section(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Return the environment settings of `simulation`, without the script settings.

    Args:
        cfg: merged YAML configuration
    """
    return {k: v for k, v in cfg.get("simulation", {}).items() if k not in RUN_KEYS}


def build_env_config(cfg: Dict[str, Any]) -> EnvConfig:
    """
    Build the single-UE environment configuration.

    Args:
        cfg: merged YAML configuration
    """
    # Only the parameters of the selected traffic profile are used.
    traffic = cfg.get("traffic", {})
    profile = str(traffic.get("profile", "xr"))
    return section_to_dataclass(
        EnvConfig,
        _simulation_section(cfg),
        "simulation",
        traffic_profile=profile,
        traffic_params=dict(traffic.get(profile, {})),
        channel=section_to_dataclass(ChannelConfig, cfg.get("channel"), "channel"),
        scheduler=section_to_dataclass(SchedulerConfig, cfg.get("scheduler"), "scheduler"),
        power=section_to_dataclass(PowerModelConfig, cfg.get("power"), "power"),
        reward_weights=section_to_dataclass(
            RewardWeights, cfg.get("reward_weights"), "reward_weights"
        ),
    )


def build_multi_ue_config(cfg: Dict[str, Any], seed: Optional[int] = None) -> MultiUEEnvConfig:
    """
    Build the shared-carrier multi-UE environment configuration.

    Args:
        cfg: merged YAML configuration
        seed: seed of the first episode; None = random
    """
    multi = dict(cfg.get("multi_ue", {}))
    traffic = cfg.get("traffic", {})
    # Set aside the keys that need their own conversion.
    special = {key: multi.pop(key) for key in _MULTI_UE_SPECIAL if key in multi}

    # `multi_ue.scheduler` overrides the shared scheduler section for this environment.
    scheduler_section = {**cfg.get("scheduler", {}), **special.get("scheduler", {})}
    scheduler = section_to_dataclass(SchedulerConfig, scheduler_section, "scheduler")

    # Use the simulation settings that exist in both environments.
    shared = {
        key: value
        for key, value in _simulation_section(cfg).items()
        if key in {f.name for f in fields(MultiUEEnvConfig)}
    }
    extra: Dict[str, Any] = {}
    if "ue_profiles" in special:
        profiles = []
        # Each UE starts from the defaults of its traffic type; its own values win.
        for idx, spec in enumerate(special["ue_profiles"]):
            spec = {"ue_id": idx, **spec}
            kind = str(spec.get("traffic_type", "xr"))
            params = {**traffic.get(kind, {}), **spec.pop("traffic_params", {})}
            profiles.append(
                section_to_dataclass(
                    UEProfileConfig, spec, f"multi_ue.ue_profiles[{idx}]", traffic_params=params
                )
            )
        extra["ue_profiles"] = profiles

    return section_to_dataclass(
        MultiUEEnvConfig,
        # Precedence from low to high: scheduler, simulation, multi_ue.
        {"total_carrier_prbs": scheduler.total_prbs, **shared, **multi},
        "multi_ue",
        scheduler=scheduler,
        channel=section_to_dataclass(ChannelConfig, cfg.get("channel"), "channel"),
        power=section_to_dataclass(PowerModelConfig, cfg.get("power"), "power"),
        reward_weights=section_to_dataclass(
            MultiUERewardWeights, special.get("reward_weights"), "multi_ue.reward_weights"
        ),
        seed=seed,
        **extra,
    )


def apply_overrides(cfg: Dict[str, Any], overrides: Dict[Sequence[str], Any]) -> Dict[str, Any]:
    """
    Set ``{("section", "key"): value}`` entries whose value is not None.

    Args:
        cfg: configuration to copy and change
        overrides: new values by (section, key)
    """
    merged = deepcopy(cfg)
    for (section, key), value in overrides.items():
        # None means that the command-line option was not given.
        if value is not None:
            merged.setdefault(section, {})[key] = value
    return merged
