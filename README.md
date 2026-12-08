## ai-pusch-cg-drx-scheduler
AI-Assisted Joint Configured Grant (CG) &amp; DTX/DRX Uplink (PUSCH) Scheduling, reducing resource waste.

### Focus and optimization

**Target Standards:** 3GPP Rel-17 / Rel-18 (5G-Advanced) & Rel-19/6G AI-Native RAN  
**Optimization Domain:** Uplink PUSCH Resource Allocation, Energy Efficiency, and Ultra-Reliable Low-Latency Communications/traffic (URLLC / XR / IIoT)

---

## 1. Executive Summary & Problem Statement

In 5G NR and 5G-Advanced uplink scheduling, achieving deterministic sub-millisecond or few-millisecond latency alongside high energy efficiency presents a fundamental trade-off:

1. **Dynamic Grant (DG) Scheduling:** The UE must send a Scheduling Request (SR) over PUCCH, wait for the gNB to process and return an Uplink Grant via PDCCH (`DCI 0_0`/`0_1`), and then transmit on PUSCH. While spectrum-efficient, this handshake introduces **4–10 ms of signaling latency** and forces the UE to continuously monitor PDCCH.
   
2. **Configured Grant (CG) Scheduling:** The gNB pre-allocates periodic PUSCH time-frequency resources via RRC (Type 1) or RRC + DCI activation (Type 2). The UE transmits immediately upon packet arrival without an SR/PDCCH handshake. However, static CG provisioning under bursty, jittered (e.g., 60/120 fps Extended Reality), or event-driven traffic causes severe **CG Resource Waste** (allocated PRBs left unused) and **Excessive Energy Consumption** (UE waking up during C-DRX sleep to check/skip occasions, and gNB keeping RF/baseband receive chains active).
   
3. **Discontinuous Transmission/Reception (DTX/DRX) Misalignment:** Both UE-level Connected-mode DRX (C-DRX) and 3GPP Rel-18 **Cell-DTX/DRX** (network energy saving) define active and sleep windows. If CG occasions fall outside active windows—or force premature wake-ups—latency spikes or energy savings collapse.

### Project Objective
Design and simulate a **Two-Timescale AI-Assisted Uplink Scheduler** (aligned with O-RAN Near-RT RIC / MAC Scheduler architecture) that jointly optimizes:
* **Configured Grant parameters** (periodicity $P_{\text{CG}}$, PRB allocation $N_{\text{PRB}}$, MCS index $I_{\text{MCS}}$, and multi-PUSCH bundle size $K_{\text{rep}}$).
* **UE C-DRX & gNB Cell-DTX/DRX active/sleep schedules** (`drx-onDurationTimer`, `drx-InactivityTimer`, and cell-level sleep masks).

---
