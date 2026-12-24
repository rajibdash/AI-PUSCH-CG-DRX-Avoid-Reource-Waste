#!/usr/bin/env python3

"""
Unit tests for TBS calculation, CG waste accounting and Dynamic Grant fallback.

Author: Rajib Dash
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pytest

from src.env.mac_scheduler import CellPatternConfig, NRMacScheduler, SchedulerConfig
from src.env.phy_channel import (
    PowerModelConfig,
    compute_bler,
    compute_tbs_bytes,
    prbs_for_bytes,
    select_mcs,
)
from src.env.traffic_models import Packet
from src.utils.metrics import EpisodeMetricsTracker, cg_prb_shares


def _packet(size: int, slot: int = 0, pdb_slots: int = 40, packet_id: int = 0) -> Packet:
    return Packet(packet_id, slot, size, size, pdb_slots)


def _scheduler(
    period: int = 10, prbs: int = 20, reps: int = 1, mcs: int = 12, **cfg: Any
) -> NRMacScheduler:
    mac = NRMacScheduler(config=SchedulerConfig(**cfg))
    mac.apply_ai_action(
        0,
        dict(
            cg_active=True, periodicity_slots=period, num_prbs=prbs, mcs_index=mcs, repetitions=reps
        ),
    )
    return mac


def _run(mac: NRMacScheduler, slots: int, start: int = 0, bler: float = 0.0) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(42)
    return [
        mac.step_slot(slot, bler_per_ue=np.full(mac.num_ues, bler), rng=rng)
        for slot in range(start, start + slots)
    ]


def _total(stats: List[Dict[str, Any]], key: str) -> float:
    return sum(s[key] for s in stats)


class TestTransportBlocks:
    def test_zero_prb_returns_zero_tbs(self) -> None:
        assert compute_tbs_bytes(0, 10) == 0

    def test_monotonic_with_prbs_and_mcs(self) -> None:
        assert 0 < compute_tbs_bytes(4, 10) < compute_tbs_bytes(24, 10)
        assert 0 < compute_tbs_bytes(12, 4) < compute_tbs_bytes(12, 20)

    @pytest.mark.parametrize("payload", [1, 64, 1200, 5000])
    @pytest.mark.parametrize("mcs", [0, 10, 28])
    def test_prbs_for_bytes_is_the_smallest_fit(self, payload: int, mcs: int) -> None:
        n = prbs_for_bytes(payload, mcs)
        assert compute_tbs_bytes(n, mcs) >= payload
        assert compute_tbs_bytes(n - 1, mcs) < payload

    def test_link_adaptation_meets_target_bler(self) -> None:
        for sinr in (0.0, 8.0, 16.0, 24.0):
            assert compute_bler(sinr, select_mcs(sinr, 0.1)) <= 0.1 + 1e-9

    def test_combining_lowers_bler(self) -> None:
        assert compute_bler(5.0, 12, num_combined=2) < compute_bler(5.0, 12)


class TestCGWaste:
    def test_empty_occasion_is_skipped_but_still_reserved(self) -> None:
        slot = _run(_scheduler(autonomous_tx=True), 1)[0]
        assert slot["cg_occasions_total"] == slot["cg_occasions_idle"] == 1
        assert slot["cg_occasions_skipped"] == 1
        assert slot["cg_prbs_allocated"] == slot["cg_prbs_wasted_idle"] == 20
        assert slot["ue_power_states"] == ["ACTIVE"]

    def test_empty_occasion_without_skipping_sends_padding_bsr(self) -> None:
        slot = _run(_scheduler(autonomous_tx=False), 1)[0]
        assert slot["cg_occasions_skipped"] == 0
        assert slot["cg_occasions_padding_bsr"] == 1
        assert slot["cg_prbs_wasted_idle"] == 20
        assert slot["padding_bytes_transmitted"] > 0
        assert slot["ue_power_states"] == ["TX"]

    def test_partial_and_repetition_waste_are_conserved(self) -> None:
        mac = _scheduler(prbs=24, reps=2)
        mac.enqueue_packets(0, [_packet(64)])
        stats = _run(mac, 2)
        assert _total(stats, "cg_prbs_allocated") == 48
        assert _total(stats, "cg_prbs_wasted_rep") == 24
        assert _total(stats, "cg_prbs_utilized") > 0
        assert _total(stats, "cg_prbs_wasted_partial") > 0
        accounted = sum(
            _total(stats, key)
            for key in (
                "cg_prbs_utilized", "cg_prbs_wasted_idle",
                "cg_prbs_wasted_partial", "cg_prbs_wasted_rep",
            )
        )
        assert accounted == pytest.approx(48)
        assert _total(stats, "delivered_bytes") == 64

    def test_prb_shares_sum_to_one(self) -> None:
        mac = _scheduler(period=4, prbs=24, reps=2)
        mac.enqueue_packets(0, [_packet(64)])
        tracker = EpisodeMetricsTracker()
        for slot in _run(mac, 40):
            tracker.update(slot)
        assert sum(cg_prb_shares(tracker.summary()).values()) == pytest.approx(1.0)
        assert set(cg_prb_shares(EpisodeMetricsTracker().summary()).values()) == {0.0}

    def test_expiry_during_bundle_does_not_credit_later_packet(self) -> None:
        """Regression: a transport block must only deliver packets it was built from."""
        mac = _scheduler(period=8, prbs=16, reps=4)
        mac.enqueue_packets(0, [_packet(100, pdb_slots=1, packet_id=0)])
        stats = _run(mac, 3)
        mac.enqueue_packets(0, [_packet(100, slot=3, packet_id=1)])
        stats += _run(mac, 1, start=3)
        assert _total(stats, "dropped_packets") == 0
        assert _total(stats, "completed_packets") == _total(stats, "late_packets") == 1
        assert [p.packet_id for p in mac.ues[0].packet_queue] == [1]

    def test_overlapping_grants_collide_and_priority_wins(self) -> None:
        mac = NRMacScheduler(
            num_ues=2, config=SchedulerConfig(total_prbs=50), priority_weights=[1.0, 2.0]
        )
        for ue in range(2):
            mac.apply_ai_action(
                ue, dict(cg_active=True, periodicity_slots=4, num_prbs=40, mcs_index=10)
            )
        slot = _run(mac, 1)[0]
        assert [s["cg_prbs_allocated"] for s in slot["per_ue"]] == [10, 40]
        assert slot["cg_prbs_collided"] == 30


class TestDynamicGrant:
    def test_grant_follows_sr_after_processing_delay(self) -> None:
        mac = NRMacScheduler()  # CG starts deactivated
        mac.enqueue_packets(0, [_packet(200)])
        stats = _run(mac, 8)
        assert [s["slot"] for s in stats if s["sr_count"]] == [0]
        assert [s["slot"] for s in stats if s["dg_grants"]] == [4]
        assert _total(stats, "cg_occasions_total") == 0
        assert _total(stats, "delivered_bytes") == 200

    def test_underprovisioned_cg_falls_back_to_dg(self) -> None:
        mac = _scheduler(period=16, prbs=4, mcs=4)
        mac.enqueue_packets(0, [_packet(2000)])
        stats = _run(mac, 10)
        assert _total(stats, "cg_occasions_underprovisioned") == 1
        assert _total(stats, "dg_grants") >= 1
        assert _total(stats, "delivered_bytes") == 2000

    def test_expired_packets_are_dropped(self) -> None:
        mac = NRMacScheduler()
        mac.enqueue_packets(0, [_packet(200, pdb_slots=2)])
        stats = _run(mac, 6)
        assert _total(stats, "dropped_packets") == 1
        assert mac.ues[0].buffer_bytes == 0


def _pattern(cycle: int = 16, on: int = 2, align: bool = True) -> CellPatternConfig:
    return CellPatternConfig(enabled=True, cycle_slots=cycle, on_slots=on, align_to_cg=align)


ALWAYS_ON = CellPatternConfig(enabled=False)


class TestCellDtxDrx:
    """Cell DTX gates the downlink (grants), Cell DRX the uplink (SR and CG)."""

    @staticmethod
    def _sr_and_grant_slots(dtx: CellPatternConfig, drx: CellPatternConfig):
        mac = NRMacScheduler()
        mac.configure_cell(dtx=dtx, drx=drx)
        _run(mac, 3)
        mac.enqueue_packets(0, [_packet(200, slot=3)])
        stats = _run(mac, 25, start=3)
        return (
            [s["slot"] for s in stats if s["sr_count"]],
            [s["slot"] for s in stats if s["dg_grants"]],
        )

    def test_drx_delays_sr(self) -> None:
        assert self._sr_and_grant_slots(ALWAYS_ON, ALWAYS_ON) == ([4], [8])
        assert self._sr_and_grant_slots(ALWAYS_ON, _pattern()) == ([16], [20])

    def test_dtx_does_not_delay_sr_or_its_grant(self) -> None:
        assert self._sr_and_grant_slots(_pattern(), ALWAYS_ON) == ([4], [8])

    @pytest.mark.parametrize(
        "dtx, drx, grant_slot", [(ALWAYS_ON, _pattern(), 4), (_pattern(), ALWAYS_ON, 16)]
    )
    def test_only_dtx_delays_grant_for_new_data(self, dtx, drx, grant_slot) -> None:
        # The BSR in the CG transport block of slot 0 requests a grant for slot 4.
        mac = _scheduler(period=32, prbs=4, mcs=4)
        mac.configure_cell(dtx=dtx, drx=drx)
        mac.enqueue_packets(0, [_packet(400)])
        stats = _run(mac, 20)
        assert [s["slot"] for s in stats if s["dg_grants"]] == [grant_slot]

    def test_retransmission_grant_ignores_dtx(self) -> None:
        mac = NRMacScheduler()
        mac.configure_cell(dtx=_pattern(cycle=32), drx=ALWAYS_ON)
        mac.enqueue_packets(0, [_packet(200)])
        stats = _run(mac, 5, bler=1.0) + _run(mac, 10, start=5)
        assert [s["slot"] for s in stats if s["dg_grants"]] == [4, 12]

    def test_only_unaligned_drx_suppresses_cg_occasions(self) -> None:
        for dtx, drx, used, suppressed in (
            (_pattern(8), ALWAYS_ON, 4, 0),
            (ALWAYS_ON, _pattern(8), 4, 0),
            (ALWAYS_ON, _pattern(8, align=False), 1, 3),
        ):
            mac = _scheduler(period=2)
            mac.configure_cell(dtx=dtx, drx=drx)
            stats = _run(mac, 8)
            assert _total(stats, "cg_occasions_total") == used
            assert _total(stats, "cg_occasions_suppressed") == suppressed

    def test_each_direction_sleeps_and_saves_energy_on_its_own(self) -> None:
        def summary(dtx: CellPatternConfig, drx: CellPatternConfig):
            mac = NRMacScheduler()
            mac.configure_cell(dtx=dtx, drx=drx)
            tracker = EpisodeMetricsTracker()
            for slot in _run(mac, 32):
                tracker.update(slot)
            kpis = tracker.summary()
            sleep = (kpis["gnb_cell_dtx_sleep_ratio"], kpis["gnb_cell_drx_sleep_ratio"])
            return sleep, kpis["gnb_energy_mj"]

        on, e_on = summary(ALWAYS_ON, ALWAYS_ON)
        dtx, e_dtx = summary(_pattern(), ALWAYS_ON)
        drx, e_drx = summary(ALWAYS_ON, _pattern())
        both, e_both = summary(_pattern(), _pattern())
        assert (on, dtx, drx, both) == ((0, 0), (0.875, 0), (0, 0.875), (0.875, 0.875))
        assert e_both < e_dtx < e_drx < e_on
        assert (e_on - e_dtx) + (e_on - e_drx) == pytest.approx(e_on - e_both)

    def test_power_model_matches_readme_states(self) -> None:
        power = PowerModelConfig()
        assert power.gnb_slot_energy_mj(True, True, 0, 1.0) == pytest.approx(180.0)
        assert power.gnb_slot_energy_mj(False, False, 0, 1.0) == pytest.approx(45.0)
