#!/usr/bin/env python3

"""
Gymnasium API compliance, determinism, traffic, configuration and baseline tests.

Author: Rajib Dash
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from src.baselines import get_benchmark_baselines
from src.baselines.multi_ue import get_multi_ue_baselines
from src.env.multi_ue_env import MultiUEEnvConfig, MultiUENRPuschEnv
from src.env.nr_pusch_env import EnvConfig, NRPuschCgDrxEnv
from src.env.traffic_models import build_traffic_generator, generate_arrival_trace
from src.utils.config import build_env_config, build_multi_ue_config, load_config
from src.utils.evaluation import evaluate_policy

# All traffic models; most tests run once for each
PROFILES = ("xr", "iiot", "mmpp")


def _make_env(kind: str, slots: int = 200):
    """Create a short single-UE or multi-UE environment."""
    # Short episodes of 200 slots (10 decisions) keep the tests fast.
    if kind == "multi":
        return MultiUENRPuschEnv(MultiUEEnvConfig(episode_slots=slots))
    return NRPuschCgDrxEnv(EnvConfig(traffic_profile=kind, episode_slots=slots))


def _rollout(env, seed: int):
    """Play one episode with random actions."""
    # Seed the random actions too; otherwise two rollouts could never match.
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    observations, rewards, done = [obs], [], False
    while not done:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        # Every observation must be valid, not only the first one.
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        observations.append(obs)
        rewards.append(reward)
        done = terminated or truncated
    return np.array(observations), np.array(rewards), info["episode_summary"]


@pytest.mark.parametrize("kind", [*PROFILES, "multi"])
class TestEnvironments:
    """Checks that apply to every environment and traffic model."""

    def test_gymnasium_api(self, kind: str) -> None:
        """The environment passes the official Gymnasium checker."""
        # Official Gymnasium checker: spaces, return types, seeding
        check_env(_make_env(kind), skip_render_check=True)

    def test_same_seed_reproduces_episode(self, kind: str) -> None:
        """Equal seeds give equal episodes, other seeds do not."""
        # Two runs with the same seed and one with a different seed
        obs_a, rew_a, _ = _rollout(_make_env(kind), seed=7)
        obs_b, rew_b, _ = _rollout(_make_env(kind), seed=7)
        obs_c, _, _ = _rollout(_make_env(kind), seed=8)
        np.testing.assert_array_equal(obs_a, obs_b)
        np.testing.assert_array_equal(rew_a, rew_b)
        assert not np.array_equal(obs_a, obs_c)

    def test_episode_length_and_kpi_bounds(self, kind: str) -> None:
        """Episodes have the right length and all ratios are valid."""
        _, rewards, summary = _rollout(_make_env(kind), seed=3)
        assert len(rewards) == 10  # 200 slots / 20-slot decision window
        # Ratios outside [0, 1] would reveal an accounting error.
        for key in (
            "cg_idle_ratio", "prb_utilization_efficiency", "prb_waste_ratio", "packet_drop_rate",
            "prb_collision_ratio", "ue_sleep_ratio", "gnb_cell_dtx_sleep_ratio",
            "gnb_cell_drx_sleep_ratio",
        ):
            assert 0.0 <= summary[key] <= 1.0, key
        # Used and wasted capacity must add up to the reserved capacity.
        if summary["total_cg_prbs_allocated"] > 0:
            total = summary["prb_utilization_efficiency"] + summary["prb_waste_ratio"]
            assert total == pytest.approx(1.0)


@pytest.mark.parametrize("profile", PROFILES)
def test_traffic_generators_emit_valid_packets(profile: str) -> None:
    """Every packet has a size, a delay budget and the right slot."""
    # 200 ms are long enough for every profile to produce packets.
    generator = build_traffic_generator(profile, seed=123)
    packets = [(slot, pkt) for slot in range(400) for pkt in generator.step(slot)]
    assert packets
    for slot, pkt in packets:
        assert pkt.size_bytes > 0 and pkt.pdb_slots > 0 and pkt.arrival_slot == slot


def test_xr_frame_rate_matches_configuration() -> None:
    """The XR model produces the configured frame rate."""
    # 60 fps for 10 s = 600 frames; jitter may move a few across the borders.
    trace = generate_arrival_trace(build_traffic_generator("xr", seed=1), 20_000)  # 10 s
    assert np.count_nonzero(trace) == pytest.approx(600, abs=3)


@pytest.mark.parametrize("profile", PROFILES)
def test_baselines_run_cleanly(profile: str) -> None:
    """All single-UE baselines complete and report consistent KPIs."""
    # Eight policies with unique names, because the names are the result keys.
    baselines = get_benchmark_baselines()
    assert len({p.name for p in baselines}) == 8
    for policy in baselines:
        delays = []
        kpis = evaluate_policy(policy, lambda: _make_env(profile), n_episodes=2, delays_ms=delays)
        assert kpis["slots"] == 200
        # One delay per delivered packet; the KPI is the mean over 2 episodes.
        assert len(delays) == 2 * kpis["packets_delivered"]


def test_multi_ue_baselines_run_cleanly() -> None:
    """All multi-UE baselines complete with a per-UE breakdown."""
    for policy in get_multi_ue_baselines(_make_env("multi")):
        kpis = evaluate_policy(policy, lambda: _make_env("multi"), n_episodes=1)
        # The per-UE breakdown must keep the order and labels of the fleet.
        assert [ue["ue_id"] for ue in kpis["per_ue"]] == list(range(6))
        assert kpis["per_ue"][2]["traffic_type"] == "iiot"


def test_cg_is_aligned_only_with_assistance_information() -> None:
    """The gNB knows the arrival times of periodic IIoT traffic, but not of XR or MMPP."""
    env = MultiUENRPuschEnv(MultiUEEnvConfig(episode_slots=200))
    env.reset(seed=0)
    known = [source.assistance_info() is not None for source in env.sim.traffic]
    assert known == [False, False, True, True, False, False]
    assert env._aligned_offset(0, 10) is None
    # Give UE 2 (IIoT) an 8-PRB grant with its traffic cycle of 10 slots.
    action = np.zeros(env.action_space.shape, dtype=np.int64)
    action[10:15] = [env.sched.cg_period_choices.index(10), 2, 0, 2, 0]
    env.step(action)
    assert env.mac.ues[2].cg.slot_offset == env.sim.traffic[2]._offset_slot


class TestConfig:
    """Loading, merging and validating the YAML files."""

    def test_yaml_defaults_match_code_defaults(self) -> None:
        """The YAML files document the dataclass defaults, so the two must not drift."""
        cfg = load_config()
        single = build_env_config(cfg)
        # Traffic parameters live in the generators, so compare them separately.
        assert replace(single, traffic_params={}) == EnvConfig()
        generator = build_traffic_generator("xr")
        for key, value in single.traffic_params.items():
            assert getattr(generator, key) == value

        # Same comparison for the multi-UE environment
        multi = build_multi_ue_config(cfg)
        profiles = [replace(p, traffic_params={}) for p in multi.ue_profiles]
        assert replace(multi, ue_profiles=profiles) == MultiUEEnvConfig()

    def test_extra_file_overrides_defaults(self, tmp_path) -> None:
        """A user file replaces only the values it contains."""
        # "1e1" checks that numbers PyYAML reads as strings are converted.
        extra = tmp_path / "extra.yaml"
        extra.write_text(
            "traffic: {profile: iiot, iiot: {pdb_ms: 2.0}}\nchannel: {mean_sinr_db: 1e1}\n"
        )
        env_cfg = build_env_config(load_config([extra]))
        assert env_cfg.traffic_params["pdb_ms"] == 2.0
        # Keys that the extra file does not mention keep their defaults.
        assert env_cfg.traffic_params["payload_bytes"] == 128
        assert env_cfg.channel.mean_sinr_db == 10.0

    @pytest.mark.parametrize("text", ["scheduler: {cg_periodicities: [1]}", "phy: {total_prbs: 1}"])
    def test_unknown_keys_are_rejected(self, tmp_path, text: str) -> None:
        """Misspelled keys raise an error."""
        # A misspelled key and a misspelled section must both raise an error.
        extra = tmp_path / "extra.yaml"
        extra.write_text(text)
        with pytest.raises(ValueError, match="Unknown key"):
            build_env_config(load_config([extra]))
