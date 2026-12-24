<div align="center">

# AI-Assisted Joint Configured Grant (CG) & DTX/DRX Uplink (PUSCH) Scheduler and Simulator for 5G NR

Reducing Configured Grant resource waste, latency and energy use with reinforcement learning.

[![CI](https://github.com/rajibdash/AI-PUSCH-CG-DRX-Avoid-Reource-Waste/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/rajibdash/AI-PUSCH-CG-DRX-Avoid-Reource-Waste/actions/workflows/ci.yml) [![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/) [![Gymnasium](https://img.shields.io/badge/Gymnasium-0.29%2B-0081A5)](https://gymnasium.farama.org/) [![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO-4B8BBE)](https://stable-baselines3.readthedocs.io/) [![3GPP Rel-18](https://img.shields.io/badge/3GPP-Rel--18-005EB8)](#18-references) [![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

</div>

---

## Focus and optimization

**Target Standards:** 3GPP Rel-17 / Rel-18 (5G-Advanced) & Rel-19/6G AI-Native RAN  
**Optimization Domain:** Uplink PUSCH Resource Allocation, Energy Efficiency, and Ultra-Reliable Low-Latency Communications/traffic (URLLC / XR / IIoT)

## Quick Start

```bash
pip install -r requirements.txt
python scripts/train_ppo.py --traffic xr --skip-ppo   # compare the baselines, no training
python scripts/evaluate.py --traffic xr               # same, plus all figures
python scripts/train_ppo.py --traffic xr              # train and benchmark the PPO agent
```

See [Installation](#10-installation) and [Usage](#11-usage) for details.

## Table of Contents

**Design**

- [1. Executive Summary & Problem Statement](#1-executive-summary--problem-statement)
- [2. Deep Dive: Configured Grant (CG) Resource Waste](#2-deep-dive-configured-grant-cg-resource-waste)
- [3. System Architecture & 3GPP Protocol Model](#3-system-architecture--3gpp-protocol-model)
- [4. Mathematical & MDP Formulation](#4-mathematical--mdp-formulation)
- [5. Traffic Models & Simulation Scenarios](#5-traffic-models--simulation-scenarios)
- [6. AI Architecture & Baseline Algorithms](#6-ai-architecture--baseline-algorithms)
- [7. Evaluation Metrics & Expected Plots](#7-evaluation-metrics--expected-plots)

**Repository and roadmap**

- [8. GitHub Repository Structure](#8-github-repository-structure)
- [9. Step-by-Step Implementation Roadmap](#9-step-by-step-implementation-roadmap)

**Using the simulator**

- [10. Installation](#10-installation)
- [11. Usage](#11-usage)
- [12. Configuration](#12-configuration)
- [13. Environment Interface](#13-environment-interface)

**Status and results**

- [14. Implementation Status](#14-implementation-status)
- [15. Benchmark Results](#15-benchmark-results)
- [16. Testing](#16-testing)

**Reference**

- [17. Glossary](#17-glossary)
- [18. References](#18-references)
- [19. Author & License](#19-author--license)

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

## 2. Deep Dive: Configured Grant (CG) Resource Waste

### 2.1 Why Static Configured Grants Cause Waste
Unlike Dynamic Grants—where the gNB allocates exact Physical Resource Blocks (PRBs) after receiving a Buffer Status Report (BSR)—a Configured Grant reserves periodic time-frequency slots **in advance**, regardless of whether the UE actually has data in its uplink buffer.

When traffic is **aperiodic**, **bursty**, or exhibits **packet arrival jitter** (such as Extended Reality video frames arriving at $16.67\text{ ms} \pm 4\text{ ms}$), static CG provisioning creates a structural mismatch between reserved capacity and instantaneous demand.

### 2.2 Taxonomy of CG Resource Waste

```
Time (Slots) ──►  [Slot 0]    [Slot 1]    [Slot 2]    [Slot 3]    [Slot 4]    [Slot 5]
CG Occasions ──►  |==CG 1==|              |==CG 2==|              |==CG 3==|
UE Buffer    ──►  (Empty)                 [ 400 B ]               [ 2500 B ]
Outcome      ──►  100% IDLE WASTE         PARTIAL WASTE           UNDER-PROVISIONING
                  (0% Utilized)           (Padding / Low Fill)    (Buffer Overflow + BSR)
```

CG resource waste manifests in four distinct physical and protocol-level mechanisms:

1. **Idle / Empty CG Occasions (Temporal Over-Provisioning):**
   * **Mechanism:** To guarantee low latency under jitter, operators configure short CG periodicities (e.g., $P_{\text{CG}} = 1\text{ ms}$ or $2\text{ ms}$). When packets arrive every $10\text{–}20\text{ ms}$, **80% to 95% of CG occasions occur while the UE buffer is empty**.
   * **3GPP Skipping Behavior (`cg-RetransmissionTimer` / Rel-16+ Autonomous Skip):** Even if the UE is configured to skip PUSCH transmission when its buffer is empty (saving UE TX power), the gNB MAC scheduler **cannot safely reassign those reserved PRBs** to other UEs unless it performs blind energy/DMRS detection on the uplink slot—which still consumes gNB RF/baseband processing power and leaves the spectrum unutilized.
   * **BSR Padding Overhead (Legacy/Non-Skip Mode):** If autonomous skipping is disabled, the UE must transmit a MAC PDU containing only a **Padding Buffer Status Report (Padding BSR)** using full transmit power and occupying all allocated PRBs with zero user payload.

2. **Partial PRB Under-Utilization (Spatial / Payload Over-Provisioning):**
   * **Mechanism:** A CG occasion is provisioned with a fixed Transport Block Size ($\text{TBS}_{\text{CG}}$) sized for peak packet bursts (e.g., I-frames in XR or emergency telemetry). When smaller packets arrive (e.g., P-frames or keep-alive messages), the MAC layer fills the remaining transport block capacity with **MAC padding bits**.
   * **Impact:** Spectrum efficiency drops sharply because every PRB in the CG allocation carries padded zeros while still generating inter-cell uplink interference across the full allocated bandwidth.

3. **Unnecessary Repetitions & Conservative MCS Waste:**
   * **Mechanism:** To meet $99.999\%$ reliability without HARQ feedback delays, CG Type 1/2 often uses **PUSCH Repetition Type A/B** ($K_{\text{rep}} \in \{2, 4, 8\}$ consecutive slots) and a low, worst-case Modulation and Coding Scheme ($I_{\text{MCS}}$).
   * **Impact:** When the UE is in good radio conditions (high SINR), transmitting 4 repetitions at QPSK consumes $4\times$ the time-frequency resources and $4\times$ the UE power amplifier energy needed for a single 64-QAM transmission.

4. **Under-Provisioning Cascading Waste (CG + Dynamic Grant Double Overhead):**
   * **Mechanism:** If the AI or static scheduler under-estimates a burst size ($\text{TBS}_{\text{CG}} < B_t$), the UE transmits what fits in the CG slot, appends a **Regular BSR** inside the MAC subheader, and must still wait for a **Dynamic Grant (PDCCH)** to clear the remaining queue.
   * **Impact:** The system suffers both the latency penalty of dynamic scheduling and the control-channel overhead of DCI signaling, negating the core benefit of CG.

### 2.3 Quantitative Metrics for CG Resource Waste

To rigorously evaluate the AI scheduler in simulation, define the following slot- and episode-level waste metrics:

* **CG Occasion Idle Ratio ($\eta_{\text{idle}}$):** Fraction of configured CG occasions where zero user payload bits were transmitted:
  $$\eta_{\text{idle}} = \frac{\sum_{t \in \mathcal{T}_{\text{CG}}} \mathbb{I}(D_t^{\text{tx}} = 0)}{|\mathcal{T}_{\text{CG}}|}$$
* **PRB Utilization Efficiency ($\eta_{\text{PRB}}$) & PRB Waste Ratio ($W_{\text{PRB}}$):** Ratio of actual payload bits sent vs. total transport block bit capacity reserved across all CG slots:
  $$\eta_{\text{PRB}} = \frac{\sum_{t \in \mathcal{T}_{\text{CG}}} D_t^{\text{tx}}}{\sum_{t \in \mathcal{T}_{\text{CG}}} \text{TBS}(N_{\text{PRB}, t}, I_{\text{MCS}, t})}, \qquad W_{\text{PRB}} = 1 - \eta_{\text{PRB}}$$
* **Effective Goodput per Allocated PRB ($\text{SE}_{\text{eff}}$):** Bits successfully decoded (ACKed) at the gNB divided by total reserved CG PRBs (penalizing both empty slots and BLER packet drops):
  $$\text{SE}_{\text{eff}} = \frac{\sum_{t \in \mathcal{T}_{\text{CG}}} D_t^{\text{tx}} \cdot \mathbb{I}(\text{ACK}_t = 1)}{\sum_{t \in \mathcal{T}_{\text{CG}}} N_{\text{PRB}, t}} \quad [\text{bits/PRB}]$$
* **Control & Padding Overhead Ratio ($O_{\text{MAC}}$):** Fraction of transmitted CG bits occupied by MAC headers, Padding BSRs, and padding zeros rather than higher-layer SDU payload.

### 2.4 How AI Solves CG Waste (Predictive Just-in-Time Provisioning)

Instead of static worst-case provisioning, the AI framework eliminates CG waste through two synergistic mechanisms:

1. **Traffic-Aware Predictive Gating:** A temporal neural predictor (GRU/TCN) forecasts exact packet arrival windows ($\hat{A}_{t+1:t+H}$) and payload sizes ($\hat{S}_{t+1:t+H}$). The DRL policy shifts CG activation (Type 2 DCI activation/deactivation) and aligns $P_{\text{CG}}$ with predicted arrival bursts, suppressing empty CG occasions during idle gaps.
   
2. **Channel- & Buffer-Matched TBS Sizing:** Using instantaneous CQI/SINR estimates and predicted queue depth, the policy dynamically selects $(N_{\text{PRB}}, I_{\text{MCS}}, K_{\text{rep}})$ so that $\text{TBS} \approx B_t$, minimizing MAC padding while avoiding buffer overflow.

---

## 3. System Architecture & 3GPP Protocol Model

### 3.1 System Architecture & AI Control Loop

The simulation models a single-cell or multi-cell 5G NR gNB serving $N$ UEs with 
heterogeneous traffic profiles (XR video/pose, IIoT deterministic telemetry, and Best-Effort background traffic).

```
+-----------------------------------------------------------------------------------+
|                                  gNB MAC / PHY                                    |
|                                                                                   |
|  +---------------------------+      +------------------------------------------+  |
|  |  Traffic & Channel State  |      |     AI-Assisted Joint Scheduler          |  |
|  |  Observer (Per-UE & Cell) |----->|  1. Traffic Predictor (GRU / Transformer)|  |
|  |  - BSR & Arrival History  |      |  2. DRL Policy Agent (PPO / SAC / MAPPO) |  |
|  |  - SINR, CQI, BLER, HARQ  |      +------------------------------------------+  |
|  |  - Empty CG Skip Rate     |                         |                          |
|  +---------------------------+                         v                          |
|                ^                        +--------------------------------------+  |
|                |                        |   Action Decoder & Config Mapper     |  |
|                |                        |   - CG Periodicity (P_CG) & Offset   |  |
|                |                        |   - PRB Allocation & MCS Index       |  |
|                |                        |   - C-DRX Cycle & OnDuration         |  |
|                |                        |   - Cell-DTX Active Mask             |  |
|                |                        +--------------------------------------+  |
|                |                                       |                          |
|  +---------------------------+                         | (CS-RNTI DCI / RRC)      |
|  |   PUSCH Receiver & PHY    |<------------------------+                          |
|  |   - SINR-to-BLER Lookup   |                                                    |
|  |   - HARQ-ACK / NACK       |                                                    |
|  +---------------------------+                                                    |
+-----------------------------------------------------------------------------------+
                 ^                                       |
                 | (PUSCH Data / DMRS / UCI-BSR)         | (PDCCH / CG Config)
                 |                                       v
+-----------------------------------------------------------------------------------+
|                              UE MAC / PHY & Battery Model                         |
|  - Packet Arrival Generator (XR / IIoT / Bursty) & RLC/MAC Queue                  |
|  - Power State Machine: Deep Sleep | Light Sleep | RX-Monitor | TX-PUSCH (P_tx)   |
+-----------------------------------------------------------------------------------+

```

### 3.2 Dual-Timescale Control Architecture (O-RAN Aligned)

To match realistic 5G-Advanced / O-RAN deployments, the simulator separates control into two timescales:

```
+-------------------------------------------------------------------+
|  Near-RT RIC / AI-RAN Controller (Slow Loop: 10 ms - 100 ms)      |
|  - Traffic Pattern & Burst Predictor (GRU / TCN)                  |
|  - DRL Policy Network (PPO / SAC)                                 |
|  - Outputs: CG Config (P_CG, N_PRB, MCS, K_rep) & DRX Cycle/Timers|
+---------------------------------+---------------------------------+
                                  | Action Vector a_k
                                  v
+-------------------------------------------------------------------+
|  gNB MAC / PHY Real-Time Engine (Fast Loop: 0.5 ms Slot Level)    |
|  - 3GPP CG Type 1/2 State Machine & Unused CG Skipping            |
|  - UE C-DRX & Rel-18 Cell-DTX/DRX Timer State Machine             |
|  - Dynamic Grant Fallback (SR -> BSR -> DCI 0_1 -> PUSCH)         |
|  - Uplink Channel (TDL/CDL Fading, SINR, BLER, HARQ Chase Comb.)  |
+-------------------------------------------------------------------+

```

### 3.3 3GPP Protocol Mechanics Modeled
1. **Configured Grant (3GPP TS 38.321 / 38.214):**
   * **CG Type 1:** RRC-configured periodicity $P_{\text{CG}} \in \{1, 2, 4, 5, 8, 10, 16, 20\}$ slots, time-domain offset $O_{\text{CG}}$, PRB allocation $N_{\text{PRB}}$, MCS index $I_{\text{MCS}}$, and repetition factor $K_{\text{rep}} \in \{1, 2, 4\}$.
   * **CG Type 2:** Semi-persistent activation/deactivation via CS-RNTI scrambled DCI, allowing the AI agent to turn CG on/off dynamically on a 10 ms boundary without RRC reconfiguration delay.
   * **Unused CG Skipping (`autonomousTx`):** If UE buffer $B_t = 0$ at a CG occasion, the UE skips PUSCH transmission (saving UE TX power), while the gNB still expends blind-detection baseband energy unless Cell-DTX/DRX suppresses the occasion.
   * **Dynamic Grant (DG) Fallback:** If $B_t > \text{TBS}_{\text{CG}}$ or no CG is active, the UE triggers an SR at the next PUCCH opportunity, incurs a configurable gNB processing delay ($T_{\text{proc}} = 4$ slots), and receives a DG.
2. **UE C-DRX & Rel-18 Cell-DTX/DRX (3GPP TS 38.321):**
   * **UE C-DRX States:** `ACTIVE` (monitoring PDCCH / transmitting PUSCH), `LIGHT_SLEEP` (short DRX cycle, fast wake-up), `DEEP_SLEEP` (long DRX cycle, minimal power, wake-up transition penalty $E_{\text{wake}}$).
   * **Timers:** `drx-onDurationTimer` ($T_{\text{on}}$), `drx-InactivityTimer` ($T_{\text{inact}}$), `drx-HARQ-RTT-TimerUL`, and `drx-RetransmissionTimerUL`.
   * **Cell-DTX/DRX (3GPP Rel-18):** Network-level periodic active/non-active pattern at the gNB. During Cell-DTX/DRX non-active periods, the gNB turns off RF power amplifiers/receive chains, prohibiting non-urgent CG transmissions unless aligned with active windows.

---

## 4. Mathematical & MDP Formulation

### 4.1 Time Discretization & Channel Model
* **Numerology:** $\mu = 1$ ($30\text{ kHz}$ subcarrier spacing), slot duration $\Delta t = 0.5\text{ ms}$.
* **Decision Step:** One RL step $k$ spans $W = 20$ slots ($10\text{ ms}$).
* **Uplink SINR & Link Adaptation:** For UE $u$ in slot $t$, instantaneous SINR $\gamma_{u,t}$ follows a correlated Rayleigh/Rician fading process with path loss $L_u$:
  $$\gamma_{u,t} = \frac{P_{\text{tx}, u, t} \cdot |h_{u,t}|^2 \cdot L_u}{N_0 \cdot N_{\text{PRB}} \cdot B_{\text{sc}} + I_{u,t}}$$
* **Transport Block Size (TBS):** Computed via simplified 3GPP TS 38.214 scaling:
  $$\text{TBS}(N_{\text{PRB}}, I_{\text{MCS}}) = \lfloor N_{\text{PRB}} \cdot N_{\text{RE}} \cdot R(I_{\text{MCS}}) \cdot Q_m(I_{\text{MCS}}) \rfloor$$
* **BLER & HARQ:** Block Error Rate $\epsilon(\gamma_{u,t}, I_{\text{MCS}}, K_{\text{rep}})$ is modeled via logistic sigmoid SINR-to-BLER lookup curves with Chase Combining gain ($+3\text{ dB}$ per retransmission/repetition).

### 4.2 Power & Energy Consumption Model
Total system energy $E_{\text{total}, k}$ over decision window $W$ combines UE and gNB energy consumption:

1. **UE Power States ($P_{\text{UE}, t}$ in mW):**
   * **PUSCH TX Active:** $P_{\text{TX}} = P_{\text{base,TX}} + \alpha_{\text{PA}} \cdot P_{\text{tx}, u, t}$ (e.g., $250\text{ mW} + \text{PA power}$ up to $23\text{ dBm}$)
   * **PDCCH Active / DRX On-Duration:** $P_{\text{ON}} = 120\text{ mW}$
   * **Light Sleep:** $P_{\text{LS}} = 15\text{ mW}$
   * **Deep Sleep:** $P_{\text{DS}} = 1.5\text{ mW}$
   * **State Transition Energy:** $E_{\text{trans}}$ incurred when transitioning from `DEEP_SLEEP` $\rightarrow$ `ACTIVE`.

2. **gNB Power States ($P_{\text{gNB}, t}$ in W):**
   * **Cell Active (PUSCH RX / Blind CG Detection):** $P_{\text{gNB,act}} = 180\text{ W}$ (plus PRB-proportional baseband processing $\beta_{\text{PRB}} \cdot N_{\text{PRB}}$)
   * **Cell-DTX/DRX Micro-Sleep:** $P_{\text{gNB,sleep}} = 45\text{ W}$

### 4.3 Markov Decision Process (MDP) Definition

#### State Space ($s_k \in \mathcal{S}$)
At decision step $k$ (every $10\text{ ms}$), the state vector $s_k$ aggregates per-UE and cell-level telemetry:
* **Queue & Traffic Features:** Normalized current buffer occupancy $B_{u,k}/B_{\max}$, head-of-line (HoL) packet delay $d^{\text{HoL}}_{u,k}/D_{\max}$, mean and variance of packet inter-arrival times over the last $50\text{ ms}$, and **AI Traffic Predictor output** (predicted arrival probability $\hat{p}_{u, k+1}$ and expected burst size $\hat{S}_{u, k+1}$).
* **Channel Features:** Filtered uplink SINR $\bar{\gamma}_{u,k}$, SINR variance $\sigma^2_{\gamma, u, k}$, and recent HARQ NACK rate.
* **Protocol & Energy State:** Current DRX sleep ratio, CG utilization rate $\eta_{\text{PRB}, k-1}$, CG idle waste ratio $\eta_{\text{idle}, k-1}$, and remaining Cell-DTX/DRX cycle phase.

#### Action Space ($a_k \in \mathcal{A}$)
Hybrid / Multi-Discrete action vector selected by the RL policy:
1. **CG Mode & Periodicity ($a_{\text{CG}}$):** `0` (Deactivate CG / DG-only), `1` ($P_{\text{CG}}=1\text{ ms}$), `2` ($P_{\text{CG}}=2\text{ ms}$), `3` ($P_{\text{CG}}=5\text{ ms}$), `4` ($P_{\text{CG}}=10\text{ ms}$).
2. **CG Resource Size ($a_{\text{PRB}}$):** Discrete PRB allocation levels $\{4, 8, 16, 32, 64\}$ PRBs.
3. **Link Adaptation & Repetition ($a_{\text{MCS}}, a_{\text{rep}}$):** Target BLER offset / MCS index and repetition count $K_{\text{rep}} \in \{1, 2, 4\}$.
4. **DRX / Cell-DTX Alignment ($a_{\text{DRX}}$):** `drx-onDurationTimer` ($\{2, 4, 8, 10\}$ slots), `drx-InactivityTimer` ($\{0, 4, 10, 20\}$ slots), and Cell-DTX active mask offset aligned to CG occasions.

#### Multi-Objective Reward Function ($r_k$)
The reward balances **latency/reliability**, **UE + gNB energy efficiency**, and **CG resource waste**:

$$r_k = - w_1 \underbrace{\left( \frac{\bar{D}_k}{D_{\text{target}}} + \lambda_{\text{viol}} \cdot \mathbb{I}(D_{99, k} > D_{\text{target}}) \right)}_{\text{Latency \& SLA Violation Penalty}} - w_2 \underbrace{\left( \frac{E_{\text{UE}, k}}{E_{\text{UE,max}}} + \alpha_{\text{gNB}} \frac{E_{\text{gNB}, k}}{E_{\text{gNB,max}}} \right)}_{\text{Joint Energy Penalty}} - w_3 \underbrace{\left( \eta_{\text{idle}, k} + W_{\text{PRB}, k} \right)}_{\text{CG Resource Waste Penalty}} - w_4 \underbrace{\frac{N_{\text{DCI}, k}}{N_{\text{DCI,max}}}}_{\text{Signaling Overhead}}$$

*Note: Weights $(w_1, w_2, w_3, w_4)$ can be varied in simulation to generate a **Pareto Frontier** comparing Latency vs. Energy vs. Spectrum Efficiency.*

---

## 5. Traffic Models & Simulation Scenarios

To validate robustness across diverse 5G-Advanced/6G workloads, implement four synthetic traffic generators in `src/env/traffic_models.py`:

| Scenario | Traffic Type | Arrival Pattern | Packet Size | Latency Budget ($D_{\text{target}}$) | Key Challenge |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Scenario A** | **XR / Cloud Gaming (60/120 fps)** | Quasi-periodic ($16.67\text{ ms}$ or $8.33\text{ ms}$) + Truncated Gaussian Jitter ($\sigma = 2\text{ ms}$) | Heavy-tailed (I-frames: $4\text{ KB}$, P-frames: $800\text{ B}$) | $10\text{ ms}$ (99% reliability) | Jitter causes CG misses or excessive wake-ups; burst size variance causes PRB waste. |
| **Scenario B** | **IIoT Deterministic Control** | Strictly periodic ($2\text{ ms}$ or $5\text{ ms}$) | Fixed small ($128\text{ B}$) | $2\text{ ms}$ (99.999% reliability) | High reliability requires repetitions/low MCS without wasting PRBs. |
| **Scenario C** | **Bursty Event-Driven / Telemetry** | Markov-Modulated Poisson Process (MMPP: Idle state vs. Burst state) | Exponential ($200\text{ B} - 2\text{ KB}$) | $20\text{ ms}$ | Static CG wastes $>85\%$ PRBs during idle phases; DG is too slow during bursts. |
| **Scenario D** | **Mixed Multi-UE Cell (8–16 UEs)** | Combination of XR + IIoT + eMBB background UEs | Mixed | Per-slice QoS | Contention for shared PRB pool and Cell-DTX/DRX synchronization across UEs. |

---

## 6. AI Architecture & Baseline Algorithms

### 6.1 Two-Stage AI Scheduler (`src/models/`)
1. **Stage 1 — Uplink Traffic & Burst Predictor (Supervised / Self-Supervised):**
   * **Architecture:** Lightweight 2-layer **GRU** or **Temporal Convolutional Network (TCN)** taking the past $L=50$ slots of binary packet arrival indicators, packet sizes, and inter-arrival deltas.
   * **Output:** Predicted probability of arrival in the next $H=20$ slots and expected byte volume $\hat{S}_{t+1:t+H}$.
2. **Stage 2 — Joint CG & DRX Policy Network (Deep Reinforcement Learning):**
   * **Primary Algorithm:** **Proximal Policy Optimization (PPO)** with Multi-Discrete action heads (via Stable-Baselines3 or custom PyTorch implementation) for stable convergence.
   * **Secondary Algorithm (Comparison):** **Soft Actor-Critic (SAC)** (Gumbel-Softmax relaxation for discrete actions) or **DQN with Action Branching**.

### 6.2 Baselines for Benchmarking (`src/baselines/`)
Every experiment must compare the AI Scheduler against four standard baselines:
1. **DG-Only + Standard C-DRX:** Pure Dynamic Grant (SR + BSR + DCI) with fixed `drx-onDuration = 4 ms`, `drx-Inactivity = 10 ms`, and no Cell-DTX.
2. **Static Aggressive CG + Short DRX:** Fixed $P_{\text{CG}} = 1\text{ ms}$, peak PRB sizing, and short DRX cycle (achieves minimum latency, worst CG waste and energy).
3. **Static Conservative CG + Long DRX:** Fixed $P_{\text{CG}} = 10\text{ ms}$, average PRB sizing, and long DRX cycle (saves energy, violates latency during jitter/bursts).
4. **Rule-Based Threshold Heuristic:** Activates CG Type 2 when queue depth $> Q_{\text{th}}$ and extends `drx-InactivityTimer` based on exponential moving average of arrivals.

---

## 7. Evaluation Metrics & Expected Plots

Your GitHub simulation repository should automatically generate the following evaluation metrics and publication-ready plots:

1. **Latency CDF & Tail Latency ($P_{50}, P_{95}, P_{99}, P_{99.9}$):** Cumulative distribution of end-to-end uplink packet delay (from packet arrival in UE buffer to successful ACK at gNB).
2. **Energy Efficiency Gains (%):**
   * UE Battery/Energy reduction (%) relative to Static Aggressive CG.
   * gNB Radio/Baseband Energy reduction (%) via Rel-18 Cell-DTX/DRX alignment.
3. **CG Resource Waste Breakdown:** Stacked bar chart comparing **Utilized Payload PRBs**, **MAC Padding Waste**, and **Empty/Skipped CG Occasion Waste** across all baselines and the AI scheduler.
4. **Pareto Frontier Plot:** 2D scatter/curve showing **99th-Percentile Latency (ms)** vs. **Total System Energy (mJ/packet)** across varying reward weightings $(w_1, w_2, w_3)$.
5. **Time-Series Trace Visualization:** A $100\text{ ms}$ slot-by-slot Gantt chart showing packet arrivals, UE C-DRX state (`ACTIVE`/`SLEEP`), Cell-DTX state, CG occasions, and PUSCH transmissions.

---

## 8. GitHub Repository Structure

```text
AI-PUSCH-CG-DRX-Avoid-Reource-Waste/
├── README.md                     # Project overview, installation, quickstart & results
├── .github/workflows/ci.yml      # CI: compile, lint and test every push to main
├── LICENSE                       # MIT License
├── requirements.txt              # torch, gymnasium, stable-baselines3, numpy, scipy, matplotlib, pyyaml, tensorboard, pytest
├── configs/
│   ├── env_default.yaml          # 3GPP numerology, PRB grid, power model & timer parameters
│   ├── traffic_xr.yaml           # XR 60/120fps jittered traffic configuration
│   ├── traffic_iiot.yaml         # Deterministic URLLC/IIoT traffic configuration
│   ├── traffic_mmpp.yaml         # Bursty MMPP traffic configuration
│   └── train_ppo.yaml            # Hyperparameters for GRU predictor & PPO agent
├── src/                          # Each package below also has an __init__.py
│   ├── __init__.py
│   ├── env/
│   │   ├── nr_pusch_env.py       # Single UE Gymnasium environment (step, reset, state/reward calculation)
│   │   ├── mac_scheduler.py      # 3GPP CG Type 1/2, DG fallback, BSR & HARQ state machine
│   │   ├── drx_controller.py     # UE C-DRX & Rel-18 Cell-DTX/DRX timer logic
│   │   ├── phy_channel.py        # Uplink SINR fading, TBS lookup, BLER curves & power model
│   │   ├── multi_ue_env.py       # Shared carrier multi UE Gymnasium environment
│   │   └── traffic_models.py     # XR, IIoT, MMPP bursty & multi-UE traffic generators
│   ├── models/
│   │   ├── traffic_predictor.py  # PyTorch GRU/TCN arrival & burst size predictor
│   │   ├── pretraining.py        # Predictor pre-training on synthetic traces
│   │   ├── per_ue_ppo.py         # Multi-UE training view: one agent per UE, shared weights
│   │   └── ppo_agent.py          # Multi-discrete Actor-Critic network & PPO trainer
│   ├── baselines/
│   │   ├── policies.py           # Single-UE baselines (DG-Only, Static CG, CG+DRX, Heuristic)
│   │   ├── static_cg.py          # Static CG + DRX baselines
│   │   ├── dynamic_grant.py      # Pure DG baseline
│   │   ├── heuristic_sched.py    # Queue-threshold rule-based baseline
│   │   └── multi_ue.py           # Multi-UE reference policies
│   ├── utils/
│   │   ├── config.py             # YAML loading, merging & validation
│   │   ├── evaluation.py         # Policy rollouts & KPI tables
│   │   └── metrics.py            # KPI & CG waste trackers (idle ratio, PRB waste, tail latency)
│   └── visualization/
│       ├── plot_multi_ue.py      # Multi-UE CG waste, collision, QoS & heatmap visualizer
│       ├── plotting.py           # Single-UE CG waste & Pareto frontier visualizer
│       └── visualizer.py         # Latency CDF & slot-level Gantt trace plotter
├── scripts/
│   ├── train_predictor.py        # Pre-train traffic predictor on offline traces
│   ├── train_ppo.py              # Single-UE YAML-driven benchmark & PPO training runner
│   ├── train_multi_ue.py         # Multi-UE baseline benchmark & PPO training runner
│   ├── train_rl.py               # Train PPO agent in nr_pusch_env (alias of train_ppo.py)
│   └── evaluate.py               # Run benchmarks & generate comparison plots
└── tests/
    ├── __init__.py
    ├── test_drx_timers.py        # Unit tests for 3GPP C-DRX & Cell-DTX state transitions
    ├── test_cg_waste.py          # Unit tests verifying CG waste & TBS padding calculations
    ├── test_env_step.py          # Gymnasium API compliance & determinism tests
    └── test_pipeline.py          # Predictor, PPO, script & figure end-to-end tests
```

---

## 9. Step-by-Step Implementation Roadmap

> Draft: details may change during implementation. Section 14 shows the current status.

1. **Phase 1 — Core 3GPP MAC/PHY & DRX Simulator (Weeks 1–2):**
   * Implement `phy_channel.py`, `drx_controller.py`, and `mac_scheduler.py` with exact slot-level ($\Delta t = 0.5\text{ ms}$) state transitions.
   * Validate timer edge cases (`drx-onDurationTimer`, `drx-InactivityTimer`, CG skipping, and DG fallback) using `pytest`.
     
2. **Phase 2 — Traffic Generators & Baselines (Week 3):**
   * Implement XR jittered, IIoT, and MMPP traffic models. UL traffic.
   * Benchmark the 4 non-AI baselines and log baseline CG waste and latency CDFs.
     
3. **Phase 3 — Traffic Predictor & DRL Integration (Weeks 4–5):**
   * Train the GRU traffic predictor (`traffic_predictor.py`) on XR and MMPP arrival traces.
   * Wrap the simulator in `nr_pusch_env.py` (`gymnasium.Env`) and train the Multi-Discrete PPO agent (`train_rl.py`).
     
4. **Phase 4 — Ablation Studies & Documentation (Week 6):**
   * Run ablation tests: *(a) AI without Traffic Predictor*, *(b) AI without Cell-DTX/DRX control*, and *(c) Full Joint AI Scheduler*.
   * Generate final plots and publish clean documentation in `README.md`.

---

## 10. Installation

Requires Python 3.10 or newer (tested with Python 3.12 on macOS).

```bash
git clone https://github.com/rajibdash/AI-PUSCH-CG-DRX-Avoid-Reource-Waste.git
cd AI-PUSCH-CG-DRX-Avoid-Reource-Waste
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 11. Usage

Run every command from the repository root. Results go to `results/`, which git ignores.

### 11.1 Commands

| Task | Command |
| :--- | :--- |
| Compare the baselines (no training) | `python scripts/train_ppo.py --traffic xr --skip-ppo` |
| Train and benchmark PPO | `python scripts/train_ppo.py --traffic xr --timesteps 150000` |
| Same, with the traffic predictor in the loop | `python scripts/train_ppo.py --traffic xr --train-predictor --predictor-arch gru` |
| Multi-UE cell: baselines and PPO | `python scripts/train_multi_ue.py` |
| Train and score only the predictor | `python scripts/train_predictor.py --traffic iiot --arch tcn` |
| Benchmark baselines and draw all figures | `python scripts/evaluate.py --traffic xr` |
| Same, including a trained agent | `python scripts/evaluate.py --traffic xr --model-dir results/xr` |
| Redraw the figures of a benchmark | `python -m src.visualization.plotting --results results/xr/benchmark_results.json` |
| Draw the multi-UE figures | `python -m src.visualization.plot_multi_ue` |
| Follow training in TensorBoard | `tensorboard --logdir results` |

`--traffic` accepts `xr`, `iiot` or `mmpp`. `scripts/train_rl.py` is an alias of `train_ppo.py`. If an agent was trained with `--train-predictor`, also pass `--predictor results/<traffic>/traffic_predictor.pt` to `scripts/evaluate.py`.

### 11.2 Output Files

| File | Content |
| :--- | :--- |
| `results/<traffic>/benchmark_results.json` | KPIs of every policy, averaged over the evaluation episodes |
| `results/<traffic>/resolved_config.yaml` | Complete configuration of the run |
| `results/<traffic>/ppo_agent.zip`, `vec_normalize.pkl` | Trained agent and its observation normalizer (both are needed) |
| `results/<traffic>/best_model/` | Agent with the best intermediate evaluation |
| `results/<traffic>/traffic_predictor.pt` | Predictor checkpoint |
| `results/<traffic>/evaluation/figures/` | CG waste breakdown, latency/energy trade-off, KPI dashboard, latency CDF, slot trace |
| `results/multi_ue/multi_ue_benchmark_results.json` | Cell-level KPIs with a per-UE breakdown |

---

## 12. Configuration

All scripts merge the files in `configs/`, then any files passed with `--config`, then the command-line options. Later values win. A misspelled key stops the run with an error.

| File | Sections |
| :--- | :--- |
| `env_default.yaml` | `simulation`, `channel`, `scheduler`, `power`, `reward_weights`, `multi_ue` |
| `traffic_xr.yaml`, `traffic_iiot.yaml`, `traffic_mmpp.yaml` | `traffic.<profile>` generator parameters |
| `train_ppo.yaml` | `predictor`, `ppo`, `ppo_multi_ue` |

To change parameters, write a small file with only the differences:

```yaml
# my_experiment.yaml
channel: {mean_sinr_db: 8.0}
traffic:
  iiot: {pdb_ms: 2.0}
simulation: {cell_drx_control: false}
```

```bash
python scripts/train_ppo.py --traffic iiot --config my_experiment.yaml
```

The three ablations of Phase 4 (section 9) map to these settings:

| Ablation | How to run |
| :--- | :--- |
| (a) AI without Traffic Predictor | Omit `--train-predictor` |
| (b) AI without Cell-DTX/DRX control | `simulation: {cell_dtx_control: false, cell_drx_control: false}` with `--train-predictor` |
| (c) Full Joint AI Scheduler | `--train-predictor` |

---

## 13. Environment Interface

One environment step is one slow-loop decision of 20 slots (10 ms). An episode is 2000 slots (1 s), or 100 decisions.

### 13.1 Single-UE Environment (`NRPuschCgDrxEnv`)

**Action:** `MultiDiscrete([6, 5, 5, 3, 5, 2, 2])`

| Index | Parameter | Values |
| :---: | :--- | :--- |
| 0 | CG period (slots) | 0 (CG off, DG only), 2, 4, 8, 16, 32 |
| 1 | CG PRBs | 4, 8, 16, 32, 64 |
| 2 | CG MCS index | 4, 10, 16, 22, 27 |
| 3 | CG repetitions | 1, 2, 4 |
| 4 | UE DRX cycle (slots) | 0 (always active), 8, 16, 32, 64 |
| 5 | Cell DTX (gNB transmitter) | 0 = always on, 1 = follows the UE DRX cycle |
| 6 | Cell DRX (gNB receiver) | 0 = always on, 1 = follows the UE DRX cycle |

**Observation:** 15 features scaled to [0, 1]

| Index | Feature | Index | Feature |
| :---: | :--- | :---: | :--- |
| 0 | Buffer occupancy | 8 | UE active ratio, last window |
| 1 | Head-of-line delay / delay budget | 9 | gNB transmitter active ratio, last window |
| 2 | Recent arrival volume (50 ms) | 10 | Recent HARQ NACK rate |
| 3 | Inter-arrival burstiness | 11 | Arrival probability, next slot |
| 4 | Instantaneous SINR | 12 | Arrival probability, next window |
| 5 | Average SINR | 13 | Expected arrival bytes, next window |
| 6 | CG idle ratio, last window | 14 | gNB receiver active ratio, last window |
| 7 | PRB waste ratio, last window | | |

Features 11–13 are estimated from the arrival history. With `--train-predictor` they come from the GRU/TCN model, where feature 12 is the highest per-slot probability in the horizon.

**Reward:** the weighted sum below, computed per window. The weights are in `reward_weights`.

| Term | Weight | Definition |
| :--- | ---: | :--- |
| Throughput | +1.0 | Delivered bytes / 4000 |
| Latency | −1.5 | Larger of mean and head-of-line delay / delay budget, capped at 2 |
| Drops | −5.0 | Dropped / finished packets |
| UE energy | −0.8 | Relative to continuous transmission at full power |
| gNB energy | −0.4 | Relative to a fully loaded active cell |
| CG idle | −0.6 | Empty CG occasions / slots |
| PRB waste | −0.7 | Wasted CG PRBs / carrier PRBs |
| Signaling | −0.15 | DCIs / slots |

### 13.2 Multi-UE Environment (`MultiUENRPuschEnv`)

The default fleet has six UEs on a 106-PRB carrier: two XR, two IIoT and two MMPP, with priorities 1.5, 2.0 and 0.8 and mean SINRs from 9 to 16 dB. If CG reservations exceed the carrier, higher-priority UEs are served first and the shortfall counts as a **PRB collision**.

* **Action:** five indices per UE (CG period, CG PRBs, repetitions, MCS offset, DRX profile), then one Cell DTX and one Cell DRX period for the cell. The MCS is link-adapted to the average SINR, then shifted by the offset.
* **Observation:** 14 features per UE plus 7 cell features: PRB load, collision ratio, gNB transmitter active ratio, mean buffer, maximum head-of-line delay, CG-reserved PRB share, and gNB receiver active ratio.
* **Scheduler procedures:** four options, enabled in `multi_ue.scheduler` for this cell and off in the single-UE scenarios (sections 15.1–15.3):

  | Option | Effect |
  | :--- | :--- |
  | `cg_align_to_arrivals` | Starts CG occasions in the slots in which packets of the UE arrive. The gNB knows them only for periodic IIoT traffic, from TSC assistance information (TS 23.501) |
  | `cg_retx_by_dg` | Resends a failed CG block with a Dynamic Grant after one HARQ round trip instead of waiting for the next occasion |
  | `cg_sr_delay_slots` | Lets a UE with CG send an SR after 4 slots at the latest, so alarms do not wait for a long CG period |
  | `cell_dtx_backlog_hold` | Suspends Cell DTX for a UE until its queue is empty; costs one DCI |

* **Baselines (`src/baselines/multi_ue.py`):** priority-based DG only, static CG, static CG + DRX, and a traffic-aware heuristic.
* **PPO agent (`src/models/per_ue_ppo.py`):** every UE is an agent that receives its own share of the reward (`info["ue_rewards"]`; the shares add up to the cell reward), and one more agent selects the Cell DTX and Cell DRX periods. All agents share one network. With a single reward for the whole cell, PPO switched CG on or off for all UEs alike, whatever the reward weights.
* **Reward weights:** set in `multi_ue.reward_weights` (`configs/env_default.yaml`). `w_prb_waste` steers the grant size and `w_cg_idle` the willingness to use CG: with `w_prb_waste` at 3 or 5 instead of 1.5, three of four training runs gave up CG. **Open limit:** the grant size differs between training seeds (PRB utilization 25% and 39% in one test). Raising the waste costs gradually during training made it consistent (45–48%), but smaller grants missed more deadlines (1.3% instead of 0.9%) and lowered the reward, so this is not used.

### 13.3 Cell DTX and Cell DRX

The simulator schedules uplink data only (PUSCH); there is no PDSCH. The two Rel-18 cell patterns are controlled independently and act on different parts of the uplink procedure:

| | Cell DTX (gNB transmitter, downlink) | Cell DRX (gNB receiver, uplink) |
| :--- | :--- | :--- |
| Held back outside the active window | Dynamic Grants for new data | Scheduling Requests |
| Still allowed | Grants answering an SR, HARQ retransmission grants, CG (de)activation | CG occasions (see below), ongoing repetitions, PUSCH scheduled by a grant |
| KPI | `gnb_cell_dtx_sleep_ratio` | `gnb_cell_drx_sleep_ratio` |
| Ablation switch | `simulation.cell_dtx_control` | `simulation.cell_drx_control` |

By default the gNB wakes its receiver for every CG occasion. With `scheduler.cell_drx_align_to_cg: false`, UEs instead skip CG occasions outside the Cell DRX window. The rules follow the RAN2 working drafts of the Rel-18 MAC changes, not a clause-by-clause check of the final TS 38.321.

### 13.4 Minimal Example

```python
from src.env.nr_pusch_env import EnvConfig, NRPuschCgDrxEnv

env = NRPuschCgDrxEnv(EnvConfig(traffic_profile="xr"))
obs, _ = env.reset(seed=0)
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    done = terminated or truncated
print(info["episode_summary"]["cg_idle_ratio"])
```

---

## 14. Implementation Status

### 14.1 Roadmap Status

| Item | Status |
| :--- | :--- |
| MAC/PHY/DRX simulator, traffic models, metrics (Phases 1–2) | Done |
| Four README baselines, plus four reference policies in `src/baselines/policies.py` | Done |
| GRU/TCN predictor and single-UE PPO agent (Phase 3) | Done |
| Multi-UE PPO agent | Done; uses CG for periodic IIoT traffic only (section 15) |
| Ablation runs (Phase 4) | Configurable (section 12), results not published |
| Pareto frontier over reward weights (section 7, plot 4) | Not automated: the figure compares policies at one weighting |
| SAC / DQN comparison agents (section 6.1) | Not implemented |

### 14.2 Differences Between the Design and the Code

Sections 1–7 describe the target design. The code currently differs in these points:

| Topic | Design | Code |
| :--- | :--- | :--- |
| CG periods | 1, 2, 5, 10 ms | 1, 2, 4, 8, 16 ms; the multi-UE cell adds 5 ms |
| DRX action | On-duration and inactivity timer chosen separately | One DRX cycle; on-duration is 25% of it (at most 8 slots), inactivity timer fixed at 4 slots |
| Light sleep | Short DRX cycle | One DRX cycle; sleep is light near the next on-duration or while the HARQ RTT timer runs |
| Reward | Section 4.3 formula | Section 13.1 table: adds throughput and drops, no P99 term |
| XR frame size | I-frames 4 KB, P-frames 800 B | Truncated normal: mean 1200 B, range 200–4000 B |
| IIoT | 2 ms budget, strictly periodic | 5 ms budget, plus rare 640 B alarms with a 3 ms budget |
| MMPP packet size | 200 B – 2 KB | Exponential, mean 512 B, clipped to 64–3000 B |
| Mixed cell | 8–16 UEs with eMBB background | Six UEs by default, no eMBB; set `multi_ue.ue_profiles` to change |
| Channel | TDL/CDL, multi-cell interference | Single cell, flat Rician/Rayleigh fading correlated over time |

### 14.3 Modeling Assumptions

* Latency percentiles cover delivered packets only. Packets that exceed their delay budget are dropped, so read latency together with the drop rate.
* The gNB always recognizes a skipped CG occasion. PUSCH DTX detection errors (missed detection, false alarm) and missed DCIs are not modeled.
* Each UE has one HARQ process, and a CG transport block is built from the queue at the start of its occasion.
* `power.gnb_tx_power_share` (0.8) splits the 135 W between the active and micro-sleep states into 108 W for the transmitter and 27 W for the receiver. This split is an assumption, not a 3GPP value.
* `cg_align_to_arrivals` assumes exact TSC assistance information: no clock drift between the application and the gNB. The observation of the agent is still idealized: it contains the true queue size, delay and arrival history of every UE.
* `cell_dtx_backlog_hold` simplifies the Rel-18 deactivation of Cell DTX by DCI: it applies to one UE instead of the whole cell.
* The UE monitors PDCCH according to its own C-DRX cycle; it saves no extra power while Cell DTX is non-active.
* The gNB draws 180 W while active, whatever the load. With a single low-rate UE, gNB energy per MB is therefore very high and dominates total energy.
* The `Queue-Threshold` baseline activates CG above 320 buffered bytes, so 128-byte IIoT packets alone never trigger it.

---

## 15. Benchmark Results

Measured with the default configuration and seed 42: 5 evaluation episodes of 1 s per policy, with the same traffic and fading for every policy. PPO ran for 150,000 timesteps per single-UE scenario and 32,768 for the multi-UE cell, without the traffic predictor. Reproduce with `python scripts/train_ppo.py --traffic <xr|iiot|mmpp>` and `python scripts/train_multi_ue.py`.

**Summary**

* **Single UE:** PPO has the best reward in all three scenarios and drops no packets (to the table's precision). It is not the best on every KPI: for XR, for example, Static-Aggressive-CG has about half the P99 latency, and several baselines use less gNB energy.
* **CG waste:** PPO reaches this in different ways. For XR it raises PRB utilization to 37%. For MMPP it turns CG off and relies on Dynamic Grants, so it has no CG waste at all. For IIoT 78% of its CG occasions are still empty.
* **Multi-UE:** PPO has the best reward (-26.3, against -52.9 for the best baseline; -25.6 against -52.4 with seed 7). It gives CG only to the periodic IIoT UEs, with a period of 10 slots that matches their traffic, and serves XR and bursty UEs with Dynamic Grants. Fewer than 1% of the CG occasions stay empty. Compared with PriorityDGOnly, deadline violations fall from 2.2% to 0.8%, gNB energy per MB by 36%, UE energy per MB by 17% and signaling (DCIs) by 16%, while P99 latency is slightly higher (8.5 instead of 8.0 ms). The grant size still depends on the training run: PRB utilization is 25% with seed 42 and 58% with seed 7, where deadline violations are 1.2%.
* **Traffic predictor:** nearly perfect for periodic IIoT traffic, but barely better than a constant forecast for XR and MMPP.

These are results of one training seed and few episodes. Repeat them with several seeds before drawing firm conclusions.

"Cell DTX %" and "Cell DRX %" are the shares of slots in which the gNB transmitter and receiver sleep. "Viol. %" counts dropped and late packets. For the predictor, skill is 1 − Brier / constant-rate Brier: 0 is no better than the average arrival rate, 1 is perfect.

### 15.1 Scenario A: XR

| Policy | Reward | Mbps | P99 ms | Drop % | CG idle % | PRB util % | UE sleep % | Cell DTX % | Cell DRX % | UE mJ/MB | gNB J/MB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DG-Only+C-DRX | -68.6 | 0.567 | 8.15 | 0.3 | 0.0 | 0.0 | 43.5 | 0.0 | 0.0 | 1553 | 2548 |
| Static-Aggressive-CG | -90.2 | 0.570 | 4.15 | 0.0 | 92.1 | 5.3 | 62.6 | 0.0 | 0.0 | 1848 | 2646 |
| Static-Conservative-CG | -216.4 | 0.447 | 10.40 | 47.7 | 42.6 | 52.6 | 68.3 | 86.9 | 82.3 | 1483 | 1153 |
| Queue-Threshold | -84.8 | 0.560 | 9.39 | 2.0 | 67.2 | 30.4 | 47.7 | 73.5 | 63.6 | 1869 | 1205 |
| DG-Only | -108.6 | 0.535 | 10.05 | 8.4 | 0.0 | 0.0 | 32.4 | 72.0 | 72.0 | 1770 | 1245 |
| Static-CG-NoDRX | -71.6 | 0.570 | 5.39 | 0.0 | 83.4 | 11.5 | 0.0 | 0.0 | 0.0 | 2074 | 2562 |
| Static-CG+DRX | -65.9 | 0.561 | 9.76 | 2.3 | 66.6 | 23.0 | 61.8 | 74.9 | 68.6 | 1533 | 1166 |
| Heuristic-Adaptive | -69.2 | 0.567 | 9.36 | 0.7 | 77.7 | 12.5 | 58.9 | 73.4 | 60.5 | 1922 | 1221 |
| PPO | -57.2 | 0.568 | 8.50 | 0.0 | 34.6 | 37.4 | 44.8 | 64.3 | 0.1 | 1680 | 1563 |

### 15.2 Scenario B: IIoT

| Policy | Reward | Mbps | P99 ms | Drop % | CG idle % | PRB util % | UE sleep % | Cell DTX % | Cell DRX % | UE mJ/MB | gNB J/MB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DG-Only+C-DRX | -161.3 | 0.216 | 3.80 | 4.4 | 0.0 | 0.0 | 6.6 | 0.0 | 0.0 | 4902 | 6687 |
| Static-Aggressive-CG | -114.8 | 0.226 | 3.37 | 0.0 | 77.2 | 2.0 | 59.0 | 0.0 | 0.0 | 4598 | 6653 |
| Static-Conservative-CG | -350.5 | 0.116 | 5.20 | 46.9 | 0.6 | 18.7 | 57.7 | 87.2 | 82.6 | 7935 | 4456 |
| Queue-Threshold | -296.8 | 0.140 | 5.20 | 36.8 | 42.7 | 17.0 | 12.3 | 69.8 | 69.0 | 6968 | 4995 |
| DG-Only | -293.8 | 0.140 | 5.30 | 35.2 | 0.0 | 0.0 | 11.3 | 68.7 | 68.7 | 6939 | 5040 |
| Static-CG-NoDRX | -131.4 | 0.219 | 5.00 | 3.5 | 52.4 | 4.3 | 0.0 | 0.0 | 0.0 | 7204 | 6677 |
| Static-CG+DRX | -172.0 | 0.197 | 5.20 | 12.9 | 17.7 | 7.5 | 55.9 | 74.6 | 68.4 | 5461 | 3342 |
| Heuristic-Adaptive | -198.5 | 0.190 | 5.24 | 15.5 | 39.7 | 10.3 | 49.3 | 72.7 | 59.5 | 5058 | 3683 |
| PPO | -77.3 | 0.226 | 2.48 | 0.0 | 78.2 | 5.5 | 64.2 | 68.6 | 18.3 | 3249 | 3633 |

### 15.3 Scenario C: Bursty MMPP

| Policy | Reward | Mbps | P99 ms | Drop % | CG idle % | PRB util % | UE sleep % | Cell DTX % | Cell DRX % | UE mJ/MB | gNB J/MB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DG-Only+C-DRX | -33.6 | 0.873 | 6.85 | 0.0 | 0.0 | 0.0 | 45.4 | 0.0 | 0.0 | 1029 | 1659 |
| Static-Aggressive-CG | -74.9 | 0.873 | 4.08 | 0.0 | 84.3 | 7.6 | 61.7 | 0.0 | 0.0 | 1436 | 1729 |
| Static-Conservative-CG | -77.2 | 0.749 | 20.19 | 14.0 | 41.3 | 47.2 | 67.3 | 86.6 | 81.9 | 963 | 694 |
| Queue-Threshold | -33.8 | 0.873 | 14.48 | 0.2 | 59.9 | 36.0 | 49.9 | 73.6 | 66.1 | 1265 | 768 |
| DG-Only | -37.9 | 0.873 | 14.89 | 0.1 | 0.0 | 0.0 | 39.3 | 72.7 | 72.7 | 1093 | 757 |
| Static-CG-NoDRX | -50.9 | 0.873 | 7.09 | 0.0 | 75.8 | 13.5 | 0.0 | 0.0 | 0.0 | 1524 | 1675 |
| Static-CG+DRX | -28.2 | 0.873 | 13.15 | 0.0 | 62.8 | 23.3 | 63.1 | 74.8 | 68.6 | 1059 | 753 |
| Heuristic-Adaptive | -36.2 | 0.870 | 11.07 | 0.1 | 68.4 | 17.4 | 59.1 | 73.5 | 63.2 | 1291 | 785 |
| PPO | -21.2 | 0.873 | 8.98 | 0.0 | 0.0 | 0.0 | 49.4 | 72.0 | 0.0 | 1000 | 944 |

### 15.4 Scenario D: Six-UE Mixed Cell

| Policy | Reward | CG idle % | PRB util % | Collis. % | P99 ms | Viol. % | UE sleep % | Cell DTX % | Cell DRX % | UE mJ/MB | gNB J/MB |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PriorityDGOnly | -52.9 | 0.0 | 0.0 | 0.0 | 8.03 | 2.2 | 0.0 | 0.0 | 0.0 | 1993 | 420 |
| StaticMultiUECG | -69.2 | 67.3 | 16.7 | 0.0 | 8.70 | 0.7 | 0.0 | 0.0 | 0.0 | 2201 | 429 |
| StaticMultiUECG+DRX | -59.7 | 63.7 | 18.7 | 0.0 | 10.60 | 1.0 | 39.2 | 68.5 | 46.8 | 1829 | 230 |
| TrafficAwareMultiUE | -67.3 | 59.4 | 27.5 | 0.0 | 10.30 | 2.0 | 35.4 | 0.5 | 0.5 | 1697 | 424 |
| PPO-MultiUE-CG-DRX | -26.3 | 0.1 | 24.6 | 0.0 | 8.46 | 0.8 | 29.1 | 60.7 | 0.0 | 1656 | 269 |

### 15.5 Traffic Predictor (GRU)

| Traffic | Brier score | Constant-rate forecast | Skill |
| :--- | ---: | ---: | ---: |
| XR | 0.0276 | 0.0291 | 0.049 |
| IIOT | 0.0010 | 0.0908 | 0.989 |
| MMPP | 0.0744 | 0.0787 | 0.054 |

---

## 16. Testing

```bash
python -m pytest
```

| File | Covers |
| :--- | :--- |
| `test_drx_timers.py` | C-DRX timers, sleep states, cell pattern |
| `test_cg_waste.py` | TBS, idle/padding/repetition waste, collisions, DG fallback, Cell DTX and Cell DRX |
| `test_env_step.py` | Gymnasium API, seeding, traffic models, baselines, configuration |
| `test_pipeline.py` | Predictor, PPO training, command-line scripts, figures |

`.github/workflows/ci.yml` compiles, lints and tests every push and pull request to `main` on Python 3.10 and 3.12. Full training and the benchmarks are not part of it.

---

## 17. Glossary

| Term | Meaning | Term | Meaning |
| :--- | :--- | :--- | :--- |
| BLER | Block Error Rate | MCS | Modulation and Coding Scheme |
| BSR | Buffer Status Report | MMPP | Markov-Modulated Poisson Process |
| CG / DG | Configured / Dynamic Grant | PDB | Packet Delay Budget |
| C-DRX | Connected-mode Discontinuous Reception | PRB | Physical Resource Block |
| DCI | Downlink Control Information | PUSCH | Physical Uplink Shared Channel |
| DTX | Discontinuous Transmission | SR | Scheduling Request |
| HARQ | Hybrid Automatic Repeat Request | TBS | Transport Block Size |

---

## 18. References

* **3GPP TS 38.214:** physical layer procedures for data (MCS table, TBS)
* **3GPP TS 38.321:** MAC protocol (Configured Grant, DRX, SR, BSR)
* **3GPP TR 38.838:** XR evaluations for NR (basis of the XR traffic model)
* **3GPP TS 22.104:** cyber-physical control applications (basis of the IIoT traffic model)

---

## 19. Author & License

**Author:** Rajib Dash

Released under the [MIT License](LICENSE).
