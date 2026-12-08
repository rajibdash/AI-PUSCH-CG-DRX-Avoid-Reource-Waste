#!/usr/bin/env python3

""" Author: Rajib Dash """

"""Unit and integration tests for 3GPP NR MAC Scheduler, CG Waste Accounting, and Gymnasium Env."""

""" Not finalized yet """

from __future__ import annotations

import numpy as np
import pytest

from src.agents.baselines import (
    DynamicGrantOnlyPolicy,
    HeuristicTrafficAwarePolicy,
    StaticCGPolicy,
    StaticCGWithDRXPolicy,
)
from src.env.mac_scheduler import (
    CGConfig,
    DRXConfig,
    MACConfig,
    NRMacScheduler,
    calculate_tbs_bytes,
)
from src.env.nr_pusch_env import EnvConfig, NRPuschCgDrxEnv
from src.env.traffic_models import (
    IIoTTrafficGenerator,
    MMPPBurstyTrafficGenerator,
    XRTrafficGenerator,
)
from src.utils.metrics import EpisodeMetricsTracker


class TestTBSCalculation:
    """Verify 3GPP TS 38.214 Section 5.1.3.2 Transport Block Size computation."""

    def test_zero_prb_returns_zero_tbs(self) -> None:
        assert calculate_tbs_bytes(n_prb=0, mcs=10) == 0

    def test_tbs_monotonic_with_prbs_and_mcs(self) -> None:
        tbs_low_prb = calculate_tbs_bytes(n_prb=4, mcs=10)
        tbs_high_prb = calculate_tbs_bytes(n_prb=24, mcs=10)
        assert 0 < tbs_low_prb < tbs_high_prb

        tbs_low_mcs = calculate_tbs_bytes(n_prb=12, mcs=4)
        tbs_high_mcs = calculate_tbs_bytes(n_prb=12, mcs=20)
        assert 0 < tbs_low_mcs < tbs_high_mcs

    def test_tbs_byte_aligned(self) -> None:
        for prb in (1, 6, 15, 50, 100):
            for mcs in (0, 7, 14, 27):
                tbs = calculate_tbs_bytes(n_prb=prb, mcs=mcs)
                assert isinstance(tbs, int)
                assert tbs > 0


class TestCGWasteAccounting:
    """Verify Configured Grant resource waste mechanics (idle, partial padding, repetitions)."""

    def _make_scheduler(
        self,
        autonomous_tx: bool = True,
        k_rep: int = 1,
        period_slots: int = 10,
        n_prb: int = 20,
    ) -> NRMacScheduler:
        mac_cfg = MACConfig(slot_duration_ms=0.5, total_prbs=106, max_harq_procs=8)
        sched = NRMacScheduler(mac_cfg=mac_cfg, rng=np.random.default_rng(42))
        sched.configure_cg(
            CGConfig(
                enabled=True,
                period_slots=period_slots,
                n_prb=n_prb,
                mcs=12,
                k_rep=k_rep,
                autonomous_tx=autonomous_tx,
            )
        )
        sched.configure_drx(DRXConfig(enabled=False))
        return sched

    def test_idle_cg_occasion_with_autonomous_skip_vs_padding_bsr(self) -> None:
        # Case A: autonomousTx=True -> UE skips empty CG occasion (no PUSCH power spent, PRBs still reserved)
        sched_skip = self._make_scheduler(autonomous_tx=True, period_slots=10, n_prb=20)
        telem_skip = sched_skip.step(slot_idx=0, sinr_db=20.0)
        assert telem_skip.cg_occasion is True
        assert telem_skip.cg_skipped is True
        assert telem_skip.cg_prbs_allocated == 20
        assert telem_skip.cg_prbs_idle == 20
        assert telem_skip.cg_prbs_useful == 0

        # Case B: autonomousTx=False -> UE transmits Padding BSR on empty CG occasion
        sched_pad = self._make_scheduler(autonomous_tx=False, period_slots=10, n_prb=20)
        telem_pad = sched_pad.step(slot_idx=0, sinr_db=20.0)
        assert telem_pad.cg_occasion is True
        assert telem_pad.cg_skipped is False
        assert telem_pad.cg_prbs_allocated == 20
        assert telem_pad.cg_prbs_idle == 20
        assert telem_pad.ue_state == "TX_DATA"

    def test_partial_prb_padding_and_repetition_waste(self) -> None:
        # Allocate 24 PRBs with K=2 repetitions -> 48 PRB-slots total per occasion
        sched = self._make_scheduler(autonomous_tx=True, k_rep=2, period_slots=10, n_prb=24)
        # Enqueue a tiny 64-byte packet so TBS is heavily under-utilized
        sched.enqueue_packet(size_bytes=64, arrival_slot=0, pdb_slots=40)

        telem = sched.step(slot_idx=0, sinr_db=25.0)
        assert telem.cg_occasion is True
        assert telem.cg_skipped is False
        assert telem.cg_prbs_allocated == 48
        assert telem.cg_prbs_repetition_waste == 24
        assert telem.cg_prbs_useful > 0
        assert telem.cg_prbs_padding_waste > 0
        # Exact conservation of allocated CG PRB-slots
        total_accounted = (
            telem.cg_prbs_useful
            + telem.cg_prbs_idle
            + telem.cg_prbs_padding_waste
            + telem.cg_prbs_repetition_waste
        )
        assert total_accounted == telem.cg_prbs_allocated


class TestTrafficGenerators:
    """Verify XR, IIoT, and MMPP traffic models produce valid packets."""

    @pytest.mark.parametrize(
        "gen_cls",
        [XRTrafficGenerator, IIoTTrafficGenerator, MMPPBurstyTrafficGenerator],
    )
    def test_traffic_generation_over_horizon(self, gen_cls) -> None:
        gen = gen_cls(slot_duration_ms=0.5, rng=np.random.default_rng(123))
        total_bytes = 0
        for slot in range(400):
            packets = gen.step(slot)
            for pkt in packets:
                assert pkt.size_bytes > 0
                assert pkt.arrival_slot == slot
                assert pkt.pdb_slots > 0
                total_bytes += pkt.size_bytes
        assert total_bytes > 0


class TestGymEnvironmentAndBaselines:
    """End-to-end checks on Gymnasium API compliance, metrics bounds, and baseline policies."""

    @pytest.mark.parametrize("traffic_type", ["xr", "iiot", "mmpp"])
    def test_env_reset_step_and_metrics_bounds(self, traffic_type: str) -> None:
        cfg = EnvConfig(traffic_type=traffic_type, episode_slots=200, decision_period_slots=20)
        env = NRPuschCgDrxEnv(config=cfg, seed=7)

        obs, info = env.reset()
        assert env.observation_space.contains(obs)
        assert isinstance(info, dict)

        terminated = False
        truncated = False
        steps = 0
        while not (terminated or truncated):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(obs)
            assert np.isfinite(reward)
            steps += 1

        assert steps == 10
        assert truncated is True

        summary = info["episode_summary"]
        assert 0.0 <= summary["cg_idle_ratio"] <= 1.0
        assert 0.0 <= summary["prb_utilization_eff"] <= 1.0
        assert 0.0 <= summary["prb_waste_ratio"] <= 1.0
        assert np.isclose(
            summary["prb_utilization_eff"] + summary["prb_waste_ratio"],
            1.0 if summary["total_cg_prbs_allocated"] > 0 else 0.0,
            atol=1e-5,
        )
        assert 0.0 <= summary["ue_deep_sleep_ratio"] <= 1.0

    @pytest.mark.parametrize(
        "policy_cls",
        [
            DynamicGrantOnlyPolicy,
            StaticCGPolicy,
            StaticCGWithDRXPolicy,
            HeuristicTrafficAwarePolicy,
        ],
    )
    def test_baseline_policies_run_cleanly(self, policy_cls) -> None:
        env = NRPuschCgDrxEnv(
            config=EnvConfig(traffic_type="xr", episode_slots=160, decision_period_slots=20),
            seed=99,
        )
        policy = policy_cls(env.action_space)
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = policy.predict(obs, deterministic=True)
            assert env.action_space.contains(action)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        assert "episode_summary" in info
