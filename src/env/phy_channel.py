#!/usr/bin/env python3

"""
Uplink PHY abstraction for the 5G NR PUSCH CG + DTX/DRX simulator.

Provides:
  - 3GPP TS 38.214 Table 5.1.3.1-1 MCS table and simplified TBS computation
  - Time-correlated Rayleigh/Rician fading with bandwidth-dependent SINR
  - Logistic SINR-to-BLER curves with Chase-combining gain and link adaptation
  - UE / gNB power-state model used for energy accounting

Author: Rajib Dash
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

# 3GPP TS 38.214 Table 5.1.3.1-1 (64-QAM table): modulation order Q_m and
# target code rate R x 1024 for MCS indices 0..28.
MCS_QM = np.array([2] * 10 + [4] * 7 + [6] * 12, dtype=np.int64)
# Target code rates of the same table
MCS_RATE_X1024 = np.array(
    [
        120, 157, 193, 251, 308, 379, 449, 526, 602, 679,
        340, 378, 434, 490, 553, 616, 658,
        438, 466, 517, 567, 616, 666, 719, 772, 822, 873, 910, 948,
    ],
    dtype=np.float64,
)
# Spectral efficiency in information bits per resource element.
MCS_SE_TABLE = MCS_QM * MCS_RATE_X1024 / 1024.0
# Highest valid MCS index (28)
MAX_MCS_INDEX = len(MCS_SE_TABLE) - 1

RE_PER_PRB_SLOT = 168  # 12 subcarriers x 14 OFDM symbols

# Logistic BLER curve: 50% BLER at (offset + slope * MCS) dB.
BLER_SNR_OFFSET_DB = -4.0
# Extra SINR needed per MCS step
BLER_SNR_SLOPE_DB_PER_MCS = 0.95
# How fast the BLER falls around the 50% point
BLER_STEEPNESS_PER_DB = 1.6
# Limits that keep the BLER away from exactly 0 and 1
BLER_FLOOR = 1e-5
# Upper limit of the BLER
BLER_CEIL = 0.99


def usable_re_per_prb(dmrs_overhead_ratio: float = 0.107) -> int:
    """
    Data resource elements per PRB per slot after DMRS overhead.

    Args:
        dmrs_overhead_ratio: share of the resource elements used by DMRS
    """
    return int(round(RE_PER_PRB_SLOT * (1.0 - dmrs_overhead_ratio)))


def compute_tbs_bytes(num_prbs: int, mcs_index: int, re_per_prb: int = 150) -> int:
    """
    Transport block size in bytes: floor(N_PRB * N_RE * R * Q_m), byte aligned.

    Args:
        num_prbs: number of allocated PRBs
        mcs_index: MCS index, 0 to 28
        re_per_prb: data resource elements per PRB and slot
    """
    if num_prbs <= 0:
        return 0
    # Information bits = resource elements x spectral efficiency, rounded down to bytes.
    mcs = int(np.clip(mcs_index, 0, MAX_MCS_INDEX))
    n_info = num_prbs * re_per_prb * MCS_SE_TABLE[mcs]
    # 24 bits is the smallest transport block size in TS 38.214.
    tbs_bits = max(24, int(np.floor(n_info / 8.0)) * 8)
    return tbs_bits // 8


def prbs_for_bytes(payload_bytes: int, mcs_index: int, re_per_prb: int = 150) -> int:
    """
    Smallest PRB count whose transport block carries `payload_bytes`.

    Args:
        payload_bytes: bytes to be carried
        mcs_index: MCS index, 0 to 28
        re_per_prb: data resource elements per PRB and slot
    """
    if payload_bytes <= 0:
        return 0
    mcs = int(np.clip(mcs_index, 0, MAX_MCS_INDEX))
    bits_per_prb = re_per_prb * MCS_SE_TABLE[mcs]
    # Closed-form estimate ...
    n = max(1, int(np.ceil(payload_bytes * 8.0 / bits_per_prb)))
    # ... corrected upwards, because the transport block size is rounded down to bytes.
    while compute_tbs_bytes(n, mcs, re_per_prb) < payload_bytes:
        n += 1
    return n


def combining_gain_db(num_combined: int, gain_db_per_doubling: float = 3.0) -> float:
    """
    Chase-combining SINR gain for `num_combined` copies of a transport block.

    Args:
        num_combined: received copies of the block that are combined
        gain_db_per_doubling: SINR gain in dB for twice the copies
    """
    return float(gain_db_per_doubling * np.log2(max(1, num_combined)))


def required_sinr_db(mcs_index: int) -> float:
    """
    SINR at which the given MCS reaches 50% BLER.

    Args:
        mcs_index: MCS index, 0 to 28
    """
    mcs = int(np.clip(mcs_index, 0, MAX_MCS_INDEX))
    return BLER_SNR_OFFSET_DB + BLER_SNR_SLOPE_DB_PER_MCS * mcs


def compute_bler(
    sinr_db: float,
    mcs_index: int,
    num_combined: int = 1,
    gain_db_per_doubling: float = 3.0,
) -> float:
    """
    Block error rate from a logistic SINR-to-BLER curve with combining gain.

    Args:
        sinr_db: SINR in dB
        mcs_index: MCS index, 0 to 28
        num_combined: received copies of the block that are combined
        gain_db_per_doubling: SINR gain in dB for twice the copies
    """
    # Repetitions and retransmissions raise the effective SINR.
    effective = sinr_db + combining_gain_db(num_combined, gain_db_per_doubling)
    # Distance in dB from the 50% BLER point, scaled by the steepness of the curve.
    exponent = BLER_STEEPNESS_PER_DB * (effective - required_sinr_db(mcs_index))
    # Limit the exponent to avoid a floating-point overflow.
    bler = 1.0 / (1.0 + np.exp(np.clip(exponent, -60.0, 60.0)))
    return float(np.clip(bler, BLER_FLOOR, BLER_CEIL))


def select_mcs(sinr_db: float, target_bler: float = 0.1, num_combined: int = 1) -> int:
    """
    Link adaptation: highest MCS whose predicted BLER is at most `target_bler`.

    Args:
        sinr_db: SINR in dB
        target_bler: highest accepted block error rate
        num_combined: received copies of the block that are combined
    """
    target = float(np.clip(target_bler, BLER_FLOOR, BLER_CEIL))
    # Invert the logistic BLER curve: SINR above the 50% point needed for the target.
    margin_db = np.log((1.0 - target) / target) / BLER_STEEPNESS_PER_DB
    effective = sinr_db + combining_gain_db(num_combined)
    mcs = np.floor((effective - margin_db - BLER_SNR_OFFSET_DB) / BLER_SNR_SLOPE_DB_PER_MCS + 1e-9)
    return int(np.clip(mcs, 0, MAX_MCS_INDEX))


@dataclass
class ChannelConfig:
    """Per-UE uplink channel parameters."""

    mean_sinr_db: float = 14.0             # Mean per-PRB SINR while not power limited
    rician_k_db: Optional[float] = 6.0     # Rician K-factor; None -> Rayleigh fading
    ar1_rho: float = 0.97                  # Slot-to-slot fading correlation
    power_limited_prbs: int = 32           # Allocation at which the UE reaches max power
    min_sinr_db: float = -10.0             # Lower limit in deep fades
    max_sinr_db: float = 40.0              # Upper limit of the receiver


class UplinkChannel:
    """
    Time-correlated flat-fading uplink channel.

    The complex gain h_t follows a first-order Gauss-Markov process with a
    Rician line-of-sight component. Power control keeps the per-PRB SINR at its
    mean up to `power_limited_prbs`; wider allocations spread the maximum
    transmit power and lose 10*log10(N_PRB / power_limited_prbs) dB.
    """

    def __init__(
        self, config: Optional[ChannelConfig] = None, rng: Optional[np.random.Generator] = None
    ) -> None:
        """
        Split unit channel power between line-of-sight and scatter by the K-factor.

        Args:
            config: channel parameters; None = the defaults
            rng: random generator; None keeps or creates a private one
        """
        self.cfg = config or ChannelConfig()
        self.rng = rng if rng is not None else np.random.default_rng()
        # K = 0 means no line of sight, i.e. Rayleigh fading.
        if self.cfg.rician_k_db is None:
            k_lin = 0.0
        else:
            k_lin = 10.0 ** (self.cfg.rician_k_db / 10.0)
        # LoS and scatter powers sum to 1, so mean_sinr_db stays the average SINR.
        self._los = np.sqrt(k_lin / (k_lin + 1.0))
        self._scatter_scale = np.sqrt(1.0 / (k_lin + 1.0))
        self._scatter = 0j
        self.fading_db = 0.0
        self.reset()

    def _draw_scatter(self) -> complex:
        """Draw a unit-power complex Gaussian sample."""
        # Variance 0.5 in each of the real and imaginary parts gives unit power.
        return complex(self.rng.normal(0.0, np.sqrt(0.5)), self.rng.normal(0.0, np.sqrt(0.5)))

    def _update_fading_db(self) -> None:
        """Convert the current complex gain to a power gain in dB."""
        h = self._los + self._scatter_scale * self._scatter
        # The floor avoids log(0) in a perfect fade.
        self.fading_db = float(10.0 * np.log10(max(abs(h) ** 2, 1e-6)))

    def reset(self, rng: Optional[np.random.Generator] = None) -> None:
        """
        Draw a new independent fading state.

        Args:
            rng: random generator; None keeps or creates a private one
        """
        if rng is not None:
            self.rng = rng
        self._scatter = self._draw_scatter()
        self._update_fading_db()

    def step(self) -> float:
        """Advance the fading process by one slot and return the fading gain in dB."""
        rho = float(np.clip(self.cfg.ar1_rho, 0.0, 1.0))
        # Weights rho and sqrt(1 - rho^2) keep the average scatter power at 1.
        self._scatter = rho * self._scatter + np.sqrt(1.0 - rho**2) * self._draw_scatter()
        self._update_fading_db()
        return self.fading_db

    def sinr_db(self, num_prbs: Optional[int] = None) -> float:
        """Instantaneous per-PRB SINR for an allocation of `num_prbs` PRBs."""
        sinr = self.cfg.mean_sinr_db + self.fading_db
        # Beyond the power limit, doubling the PRBs costs 3 dB per PRB.
        if num_prbs and num_prbs > self.cfg.power_limited_prbs:
            sinr -= 10.0 * np.log10(num_prbs / self.cfg.power_limited_prbs)
        return float(np.clip(sinr, self.cfg.min_sinr_db, self.cfg.max_sinr_db))

    def tx_power_dbm(self, num_prbs: int, max_power_dbm: float) -> float:
        """Radiated power needed for `num_prbs` PRBs, capped at `max_power_dbm`."""
        # At or above the power limit the UE already transmits at maximum power.
        if num_prbs <= 0 or num_prbs >= self.cfg.power_limited_prbs:
            return max_power_dbm
        return float(max_power_dbm - 10.0 * np.log10(self.cfg.power_limited_prbs / num_prbs))


@dataclass
class PowerModelConfig:
    """UE and gNB power states (README section 4.2)."""

    ue_tx_base_mw: float = 250.0           # Baseband + RF power while transmitting PUSCH
    ue_pa_factor: float = 2.5              # PA power drawn per mW radiated
    ue_tx_power_dbm: float = 23.0          # Maximum radiated PUSCH power
    ue_rx_pdcch_mw: float = 120.0          # PDCCH monitoring / DRX on-duration
    ue_light_sleep_mw: float = 15.0        # Short sleep, fast wake-up
    ue_deep_sleep_mw: float = 1.5          # Long sleep, costs wake-up energy
    ue_wake_transition_mj: float = 0.35    # DEEP_SLEEP -> awake transition energy
    gnb_active_w: float = 180.0            # Cell active (PUSCH RX / blind CG detection)
    gnb_per_prb_w: float = 0.25            # PRB-proportional baseband processing
    gnb_micro_sleep_w: float = 45.0        # Cell-DTX/DRX micro-sleep
    # Share of (active - micro-sleep) power drawn by the transmitter. Modeling
    # assumption: the rest belongs to the receiver.
    gnb_tx_power_share: float = 0.8

    def ue_tx_mw_at(self, tx_power_dbm: float) -> float:
        """
        UE power draw in a PUSCH slot: P_base,TX + alpha_PA * P_tx.

        Args:
            tx_power_dbm: radiated power in dBm
        """
        return self.ue_tx_base_mw + self.ue_pa_factor * 10.0 ** (tx_power_dbm / 10.0)

    @property
    def ue_tx_mw(self) -> float:
        """UE power draw in a PUSCH slot at maximum transmit power."""
        return self.ue_tx_mw_at(self.ue_tx_power_dbm)

    def ue_state_power_mw(self, state: str, tx_power_dbm: Optional[float] = None) -> float:
        """
        UE power draw in a state; TX assumes maximum power unless one is given.

        Args:
            state: "TX", "ACTIVE", "LIGHT_SLEEP" or "DEEP_SLEEP"
            tx_power_dbm: radiated power in dBm
        """
        if state == "TX":
            return self.ue_tx_mw if tx_power_dbm is None else self.ue_tx_mw_at(tx_power_dbm)
        if state == "ACTIVE":
            return self.ue_rx_pdcch_mw
        if state == "LIGHT_SLEEP":
            return self.ue_light_sleep_mw
        return self.ue_deep_sleep_mw

    def ue_slot_energy_mj(
        self, state: str, slot_duration_ms: float, tx_power_dbm: Optional[float] = None
    ) -> float:
        """
        UE energy for one slot in the given power state (mW x ms = uJ).

        Args:
            state: "TX", "ACTIVE", "LIGHT_SLEEP" or "DEEP_SLEEP"
            slot_duration_ms: slot length in ms
            tx_power_dbm: radiated power in dBm
        """
        return self.ue_state_power_mw(state, tx_power_dbm) * slot_duration_ms / 1000.0

    def gnb_slot_energy_mj(
        self,
        tx_active: bool,
        rx_active: bool,
        processed_prbs: float,
        slot_duration_ms: float,
    ) -> float:
        """
        gNB energy for one slot (W x ms = mJ).

        Args:
            tx_active: True if the transmitter is awake
            rx_active: True if the receiver is awake
            processed_prbs: PRBs received in the slot
            slot_duration_ms: slot length in ms
        """
        # Start from the sleep power, then add the share of each direction that is awake.
        awake_w = self.gnb_active_w - self.gnb_micro_sleep_w
        power_w = self.gnb_micro_sleep_w
        if tx_active:
            power_w += self.gnb_tx_power_share * awake_w
        if rx_active:
            power_w += (1.0 - self.gnb_tx_power_share) * awake_w
            # Baseband processing scales with the PRBs actually received.
            power_w += self.gnb_per_prb_w * processed_prbs
        return power_w * slot_duration_ms

    def ue_max_slot_energy_mj(self, slot_duration_ms: float) -> float:
        """
        Largest UE energy per slot, used to normalize rewards.

        Args:
            slot_duration_ms: slot length in ms
        """
        return self.ue_tx_mw * slot_duration_ms / 1000.0

    def gnb_max_slot_energy_mj(self, total_prbs: int, slot_duration_ms: float) -> float:
        """
        Largest gNB energy per slot, used to normalize rewards.

        Args:
            total_prbs: carrier size in PRBs
            slot_duration_ms: slot length in ms
        """
        return (self.gnb_active_w + self.gnb_per_prb_w * total_prbs) * slot_duration_ms
