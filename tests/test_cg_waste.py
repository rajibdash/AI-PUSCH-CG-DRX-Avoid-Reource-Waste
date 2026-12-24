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
    """Create a test packet."""
    # Packet with short defaults; its size is also its remaining size.
    return Packet(packet_id, slot, size, size, pdb_slots)


def _scheduler(
    period: int = 10, prbs: int = 20, reps: int = 1, mcs: int = 12, **cfg: Any
) -> NRMacScheduler:
    """Create a single-UE scheduler with an active CG."""
    # One UE with an active CG; extra keywords go to SchedulerConfig.
    mac = NRMacScheduler(config=SchedulerConfig(**cfg))
    mac.apply_ai_action(
        0,
        dict(
            cg_active=True, periodicity_slots=period, num_prbs=prbs, mcs_index=mcs, repetitions=reps
        ),
    )
    return mac


def _run(mac: NRMacScheduler, slots: int, start: int = 0, bler: float = 0.0) -> List[Dict[str, Any]]:
    """Simulate several slots with a fixed block error rate."""
    # bler=0 makes every transmission succeed, bler=1 makes every one fail.
    rng = np.random.default_rng(42)
    return [
        mac.step_slot(slot, bler_per_ue=np.full(mac.num_ues, bler), rng=rng)
        for slot in range(start, start + slots)
    ]


def _total(stats: List[Dict[str, Any]], key: str) -> float:
    """Add up one counter over several slots."""
    # Sum one counter over all simulated slots.
    return sum(s[key] for s in stats)


class TestTransportBlocks:
    """Transport block size, PRB sizing and link adaptation."""

    def test_zero_prb_returns_zero_tbs(self) -> None:
        """Without PRBs there is no transport block."""
        assert compute_tbs_bytes(0, 10) == 0

    def test_monotonic_with_prbs_and_mcs(self) -> None:
        """The block size grows with PRBs and MCS."""
        # More PRBs or a higher MCS must carry more data.
        assert 0 < compute_tbs_bytes(4, 10) < compute_tbs_bytes(24, 10)
        assert 0 < compute_tbs_bytes(12, 4) < compute_tbs_bytes(12, 20)

    @pytest.mark.parametrize("payload", [1, 64, 1200, 5000])
    @pytest.mark.parametrize("mcs", [0, 10, 28])
    def test_prbs_for_bytes_is_the_smallest_fit(self, payload: int, mcs: int) -> None:
        """The PRB count is sufficient and minimal."""
        # n PRBs are enough, n - 1 are not.
        n = prbs_for_bytes(payload, mcs)
        assert compute_tbs_bytes(n, mcs) >= payload
        assert compute_tbs_bytes(n - 1, mcs) < payload

    def test_link_adaptation_meets_target_bler(self) -> None:
        """The selected MCS respects the BLER target."""
        # The selected MCS must keep the 10% target from poor to good links.
        for sinr in (0.0, 8.0, 16.0, 24.0):
            assert compute_bler(sinr, select_mcs(sinr, 0.1)) <= 0.1 + 1e-9

    def test_combining_lowers_bler(self) -> None:
        """Combining copies makes decoding more reliable."""
        # Two combined copies must be more reliable than one.
        assert compute_bler(5.0, 12, num_combined=2) < compute_bler(5.0, 12)


class TestCGWaste:
    """Accounting of idle, partial and repetition waste."""

    def test_empty_occasion_is_skipped_but_still_reserved(self) -> None:
        """A skipped occasion costs PRBs but no UE energy."""
        # No data: the UE stays silent, but its 20 PRBs are lost for others.
        slot = _run(_scheduler(autonomous_tx=True), 1)[0]
        assert slot["cg_occasions_total"] == slot["cg_occasions_idle"] == 1
        assert slot["cg_occasions_skipped"] == 1
        assert slot["cg_prbs_allocated"] == slot["cg_prbs_wasted_idle"] == 20
        assert slot["ue_power_states"] == ["ACTIVE"]

    def test_empty_occasion_without_skipping_sends_padding_bsr(self) -> None:
        """Without skipping an empty occasion is transmitted."""
        # Without skipping the UE wastes transmit energy on padding as well.
        slot = _run(_scheduler(autonomous_tx=False), 1)[0]
        assert slot["cg_occasions_skipped"] == 0
        assert slot["cg_occasions_padding_bsr"] == 1
        assert slot["cg_prbs_wasted_idle"] == 20
        assert slot["padding_bytes_transmitted"] > 0
        assert slot["ue_power_states"] == ["TX"]

    def test_partial_and_repetition_waste_are_conserved(self) -> None:
        """The waste categories add up to the reserved PRBs."""
        # 64 bytes in a 24-PRB grant sent twice: 2 x 24 = 48 PRBs are reserved.
        mac = _scheduler(prbs=24, reps=2)
        mac.enqueue_packets(0, [_packet(64)])
        stats = _run(mac, 2)
        assert _total(stats, "cg_prbs_allocated") == 48
        assert _total(stats, "cg_prbs_wasted_rep") == 24
        assert _total(stats, "cg_prbs_utilized") > 0
        assert _total(stats, "cg_prbs_wasted_partial") > 0
        # Every reserved PRB belongs to exactly one category.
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
        """Useful and wasted shares cover all CG PRBs."""
        # A mix of used and idle occasions, so that several shares are non-zero.
        mac = _scheduler(period=4, prbs=24, reps=2)
        mac.enqueue_packets(0, [_packet(64)])
        tracker = EpisodeMetricsTracker()
        for slot in _run(mac, 40):
            tracker.update(slot)
        assert sum(cg_prb_shares(tracker.summary()).values()) == pytest.approx(1.0)
        # Without any CG PRBs all shares are 0 instead of failing.
        assert set(cg_prb_shares(EpisodeMetricsTracker().summary()).values()) == {0.0}

    def test_expiry_during_bundle_does_not_credit_later_packet(self) -> None:
        """Regression: a transport block must only deliver packets it was built from."""
        # Packet 0 expires while its 4-slot bundle is on air ...
        mac = _scheduler(period=8, prbs=16, reps=4)
        mac.enqueue_packets(0, [_packet(100, pdb_slots=1, packet_id=0)])
        stats = _run(mac, 3)
        # ... and packet 1 arrives before the bundle ends.
        mac.enqueue_packets(0, [_packet(100, slot=3, packet_id=1)])
        stats += _run(mac, 1, start=3)
        # Packet 0 completes late; packet 1 is still waiting.
        assert _total(stats, "dropped_packets") == 0
        assert _total(stats, "completed_packets") == _total(stats, "late_packets") == 1
        assert [p.packet_id for p in mac.ues[0].packet_queue] == [1]

    def test_overlapping_grants_collide_and_priority_wins(self) -> None:
        """On a full carrier the UE with higher priority is served first."""
        # Two UEs request 40 PRBs each on a 50-PRB carrier.
        mac = NRMacScheduler(
            num_ues=2, config=SchedulerConfig(total_prbs=50), priority_weights=[1.0, 2.0]
        )
        for ue in range(2):
            mac.apply_ai_action(
                ue, dict(cg_active=True, periodicity_slots=4, num_prbs=40, mcs_index=10)
            )
        slot = _run(mac, 1)[0]
        # UE 1 has the higher priority and gets all 40 PRBs, UE 0 the remaining 10.
        assert [s["cg_prbs_allocated"] for s in slot["per_ue"]] == [10, 40]
        assert slot["cg_prbs_collided"] == 30


class TestDynamicGrant:
    """Scheduling Request, Dynamic Grant and packet expiry."""

    def test_grant_follows_sr_after_processing_delay(self) -> None:
        """An SR leads to a grant after the processing delay."""
        mac = NRMacScheduler()  # CG starts deactivated
        mac.enqueue_packets(0, [_packet(200)])
        stats = _run(mac, 8)
        # SR in slot 0, grant after the default processing delay of 4 slots
        assert [s["slot"] for s in stats if s["sr_count"]] == [0]
        assert [s["slot"] for s in stats if s["dg_grants"]] == [4]
        assert _total(stats, "cg_occasions_total") == 0
        assert _total(stats, "delivered_bytes") == 200

    def test_underprovisioned_cg_falls_back_to_dg(self) -> None:
        """Data that does not fit into CG gets a Dynamic Grant."""
        # 4 PRBs cannot carry 2000 bytes, so the BSR must trigger a Dynamic Grant.
        mac = _scheduler(period=16, prbs=4, mcs=4)
        mac.enqueue_packets(0, [_packet(2000)])
        stats = _run(mac, 10)
        assert _total(stats, "cg_occasions_underprovisioned") == 1
        assert _total(stats, "dg_grants") >= 1
        assert _total(stats, "delivered_bytes") == 2000

    def test_expired_packets_are_dropped(self) -> None:
        """Packets beyond their delay budget leave the queue."""
        # The first grant comes in slot 4, after the 2-slot delay budget.
        mac = NRMacScheduler()
        mac.enqueue_packets(0, [_packet(200, pdb_slots=2)])
        stats = _run(mac, 6)
        assert _total(stats, "dropped_packets") == 1
        assert mac.ues[0].buffer_bytes == 0


class TestOptionalProcedures:
    """Procedures that are enabled for the multi-UE cell only."""

    @pytest.mark.parametrize("enabled, grants", [(False, []), (True, [8])])
    def test_failed_cg_block_is_resent_by_dynamic_grant(self, enabled, grants) -> None:
        """A NACK on CG triggers a grant after one HARQ round trip."""
        mac = _scheduler(period=32, cg_retx_by_dg=enabled)
        mac.enqueue_packets(0, [_packet(100)])
        # The CG block in slot 0 fails; the next occasion would only come in slot 32.
        stats = _run(mac, 1, bler=1.0) + _run(mac, 19, start=1)
        assert [s["slot"] for s in stats if s["dg_grants"]] == grants

    @pytest.mark.parametrize("delay, requests", [(0, []), (4, [8])])
    def test_sr_delay_limits_the_wait_for_cg(self, delay, requests) -> None:
        """With a long CG period, urgent data requests a grant instead of waiting."""
        mac = _scheduler(period=32, cg_sr_delay_slots=delay)
        _run(mac, 1)
        mac.enqueue_packets(0, [_packet(100, slot=1)])
        # The packet is older than 4 slots in slot 6; the next SR opportunity is slot 8.
        stats = _run(mac, 19, start=1)
        assert [s["slot"] for s in stats if s["sr_count"]] == requests

    @pytest.mark.parametrize("enabled, grants", [(False, [4, 16, 17]), (True, [4, 5, 6])])
    def test_backlog_suspends_cell_dtx(self, enabled, grants) -> None:
        """A UE with a backlog is served without waiting for the next Cell DTX window."""
        mac = NRMacScheduler(config=SchedulerConfig(dg_max_prbs=4, cell_dtx_backlog_hold=enabled))
        mac.configure_cell(dtx=_pattern(), drx=CellPatternConfig(enabled=False))
        # 2000 bytes need many 4-PRB grants; the cell is only active in slots 0-1 of 16.
        mac.enqueue_packets(0, [_packet(2000)])
        stats = _run(mac, 20)
        assert [s["slot"] for s in stats if s["dg_grants"]][:3] == grants

    def test_backlog_does_not_reach_a_sleeping_ue(self) -> None:
        """Suspending Cell DTX does not override the C-DRX sleep of the UE itself."""
        mac = NRMacScheduler(config=SchedulerConfig(cell_dtx_backlog_hold=True))
        ue = mac.ues[0]
        ue.dtx_hold = True
        # The held UE is reachable while awake, but not in DRX sleep.
        for awake in (True, False):
            ue.drx_ctrl.is_awake = awake
            assert mac._monitors_grant(ue, 5) is awake


def _pattern(cycle: int = 16, on: int = 2, align: bool = True) -> CellPatternConfig:
    """Create an enabled Cell DTX or Cell DRX pattern."""
    # By default the cell is active in slots 0-1 of every 16.
    return CellPatternConfig(enabled=True, cycle_slots=cycle, on_slots=on, align_to_cg=align)


# Disabled pattern: the cell never sleeps
ALWAYS_ON = CellPatternConfig(enabled=False)


class TestCellDtxDrx:
    """Cell DTX gates the downlink (grants), Cell DRX the uplink (SR and CG)."""

    @staticmethod
    def _sr_and_grant_slots(dtx: CellPatternConfig, drx: CellPatternConfig):
        """Return the slots of the SRs and of the grants for one packet."""
        # The packet arrives in slot 3, just after the active window has closed.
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
        """Cell DRX delays the SR and therefore its grant."""
        # SR opportunities come every 4 slots; Cell DRX holds the SR until slot 16.
        assert self._sr_and_grant_slots(ALWAYS_ON, ALWAYS_ON) == ([4], [8])
        assert self._sr_and_grant_slots(ALWAYS_ON, _pattern()) == ([16], [20])

    def test_dtx_does_not_delay_sr_or_its_grant(self) -> None:
        """Cell DTX affects neither the SR nor its answer."""
        # The gNB always answers an SR, even outside its Cell DTX window.
        assert self._sr_and_grant_slots(_pattern(), ALWAYS_ON) == ([4], [8])

    @pytest.mark.parametrize(
        "dtx, drx, grant_slot", [(ALWAYS_ON, _pattern(), 4), (_pattern(), ALWAYS_ON, 16)]
    )
    def test_only_dtx_delays_grant_for_new_data(self, dtx, drx, grant_slot) -> None:
        """A grant without SR waits for the Cell DTX window."""
        # The BSR in the CG transport block of slot 0 requests a grant for slot 4.
        mac = _scheduler(period=32, prbs=4, mcs=4)
        mac.configure_cell(dtx=dtx, drx=drx)
        mac.enqueue_packets(0, [_packet(400)])
        # Slot 4 is outside the window: Cell DTX moves the grant to slot 16.
        stats = _run(mac, 20)
        assert [s["slot"] for s in stats if s["dg_grants"]] == [grant_slot]

    def test_retransmission_grant_ignores_dtx(self) -> None:
        """HARQ retransmissions are granted at any time."""
        mac = NRMacScheduler()
        mac.configure_cell(dtx=_pattern(cycle=32), drx=ALWAYS_ON)
        mac.enqueue_packets(0, [_packet(200)])
        # The first attempt in slot 4 fails; the retransmission follows after 8 slots of RTT.
        stats = _run(mac, 5, bler=1.0) + _run(mac, 10, start=5)
        assert [s["slot"] for s in stats if s["dg_grants"]] == [4, 12]

    def test_only_unaligned_drx_suppresses_cg_occasions(self) -> None:
        """CG occasions are lost only if the receiver is not aligned to them."""
        # Occasions in slots 0, 2, 4 and 6; the window covers slots 0-1. Only unaligned Cell DRX
        # loses the three outside it.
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
        """Transmitter and receiver sleep and save energy independently."""
        # Sleep ratios (DTX, DRX) and gNB energy of an idle cell
        def summary(dtx: CellPatternConfig, drx: CellPatternConfig):
            """Return the sleep ratios and the gNB energy for one pattern pair."""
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
        # Active in 2 of 16 slots, i.e. asleep in 87.5% of them
        assert (on, dtx, drx, both) == ((0, 0), (0.875, 0), (0, 0.875), (0.875, 0.875))
        # The transmitter draws more power, so Cell DTX saves more; the savings add up.
        assert e_both < e_dtx < e_drx < e_on
        assert (e_on - e_dtx) + (e_on - e_drx) == pytest.approx(e_on - e_both)

    def test_power_model_matches_readme_states(self) -> None:
        """Fully awake and fully asleep power match the README."""
        # Watts x 1 ms = mJ, so the energies equal the power values of the README.
        power = PowerModelConfig()
        assert power.gnb_slot_energy_mj(True, True, 0, 1.0) == pytest.approx(180.0)
        assert power.gnb_slot_energy_mj(False, False, 0, 1.0) == pytest.approx(45.0)
